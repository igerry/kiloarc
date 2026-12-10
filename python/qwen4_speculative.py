"""Greedy generation with the checkpoint's MTP layer and reversible verification."""
from collections import OrderedDict, deque
import ctypes as c
import sys
from types import SimpleNamespace
import weakref

import torch

from qwen4_chunk_prefill import ChunkPrefill
from qwen4_draft import DraftGraph, DraftPredictor
from qwen4_mtp_graph import make_speed_pair


class SpeculativeDecoder:
    # Above the dense budget, verify on the decoder's own K/V (no copy at the request's capacity).
    share_decoder_kv = True

    def __init__(self,engine,kernel,drafts=1):
        if not 1<=drafts<=3:
            raise ValueError("MTP proposes one to three draft tokens")
        self.engine, self.kernel, self.draft_count = engine, kernel, drafts
        self.refused = False
        self.predictor = DraftPredictor(engine.source,engine.model,engine.head,engine.ops,kernel)
        self.warm_targets, self.warm_drafts, self.warm_rounds, self.warm_rows = {}, {}, {}, {}
        self.graphs = OrderedDict()
        self.rows_graphs, self.rows_refused = OrderedDict(), set()
        # Above the dense budget the verification graph reads and writes the K/V of the
        # request's own decoder instead of a copy at its capacity. The graph keeps that
        # storage; a later long request decodes in it (and reuses the graph) once every
        # session and decoder that used it is gone.
        self.bound_rows, self.kv_owners = None, ()
        self.drafts = OrderedDict()
        self.mapped_embeddings = None

    def _prefix(self, capacity, cache, history):
        engine = self.engine
        return ChunkPrefill(engine.model, engine.ops, capacity, cache=cache, position=len(history),
                            track_index=engine.sparse, allow_sparse=engine.sparse)

    def _target(self, seed, history, *, workspace=None, graph_pool=None):
        engine = self.engine
        dense = seed.capacity <= engine.dense_budget
        ops = engine.ops
        fuse_residuals = dense and hasattr(ops.library, "qwen4_residual_norm_decode_batch")
        weighted = getattr(ops, "native_qsa_stage", None) == "weighted"
        screen = engine.screen_head if dense and getattr(engine.screen_head, "refine_pair", None) else None
        return make_speed_pair(seed, engine.head, history, engine.shared, self.kernel,
                               track_index=engine.sparse, retain_residual=True,
                               fuse_residuals=fuse_residuals, share_qsa_projections=dense and weighted,
                               fuse_final=fuse_residuals and hasattr(ops.library, "qwen4_hc_final_batch"),
                               workspace=workspace, graph_pool=graph_pool, screen=screen)

    def _rows_target(self, seed, history, rows=None, *, workspace=None, graph_pool=None, kv=None):
        """The verification graph of several rows, or None where it is not supported."""
        rows = rows or self.draft_count+1
        from qwen4_mtp_rows import TargetRowsGraph
        try:
            return TargetRowsGraph(seed, self.engine.head, history, self.engine.shared, rows,
                                   track_index=self.engine.sparse, workspace=workspace, graph_pool=graph_pool,
                                   kv=kv)
        except ValueError as error:
            if not self.refused:
                print(f"MTP: one draft per step at {seed.capacity} slots ({error})", file=sys.stderr, flush=True)
                self.refused = True
            return None

    def warmup(self, cache, history):
        engine = self.engine
        # Keep the real 64-slot attention shapes used by the paired arithmetic.
        # State and temporary memory are reused within each graph family.
        cap = min(engine.capacity, engine.dense_budget, 2048)
        sizes = sorted(set(range(64, cap+1, 64)) | {cap}, reverse=True)
        target_pool, draft_pool = torch.xpu.graph_pool_handle(), torch.xpu.graph_pool_handle()
        round_pool = None
        if self.engine.screen_head is not None and getattr(self.engine.screen_head,"refine_pair",None):
            self.mapped_embeddings = MappedDraftEmbeddings.create(self.predictor)
            if self.mapped_embeddings is not None:
                round_pool = torch.xpu.graph_pool_handle()
        target_workspace = draft_workspace = rows_workspace = None
        rows_pool = torch.xpu.graph_pool_handle() if self.draft_count>1 else None
        for capacity in sizes:
            seed = self._prefix(capacity, cache, history)
            rows = (self._rows_target(seed, history, workspace=rows_workspace, graph_pool=rows_pool)
                    if self.draft_count>1 else None)
            if rows is not None:
                rows.step(history + [0]*rows.rows, force_reject=True)
                rows.reset(seed, history)
                rows_workspace = rows_workspace or rows.cache
                self.warm_rows[capacity] = rows
            target = self._target(seed, history, workspace=target_workspace, graph_pool=target_pool)
            target.step(history + [0, 0], force_reject=True)
            draft = DraftGraph(self.predictor, capacity, engine.screen_head,
                               workspace=draft_workspace, graph_pool=draft_pool)
            draft.warmup(self.draft_count+1)
            if target_workspace is None:
                target_workspace, draft_workspace = target.cache, draft
            self.warm_targets[capacity], self.warm_drafts[capacity] = target, draft
            if round_pool is not None and rows is None:
                target.reset(seed,history,wait=False)
                self.warm_rounds[capacity] = SpeculativeRound(
                    target,draft,self.mapped_embeddings,history,round_pool)


    def draft_prefill(self, ids, capacity):
        if self.engine.ops.prepare_draft_kv is None:
            return None
        return DraftPrefill(self.predictor, ids, min(capacity, len(ids)),
                            sparse=capacity>self.predictor.layer.self_attn.indexer.token_budget,
                            first=self.engine.dense_budget, chunk=self.engine.sparse_chunk)

    def request(self, run, cache, history, residual, first, *, prefilled=None, sampling=None, rng=None,
                small_sampler=None, rope_delta=0, owner=None):
        """The speculative state of one request, or None when MTP cannot serve it."""
        capacity = run.positions.numel()
        sampled = sampling is not None and not sampling.greedy
        rows = None
        if self.draft_count>1 or sampled or rope_delta:
            # Sampled requests and requests with images verify on the multi-row graph,
            # also with one draft.
            rows = self._rows_for(capacity, cache, history, self.draft_count+1, run=run, owner=owner)
            if rows is not None:
                rows.set_rope_delta(rope_delta)
        if rows is not None:
            return self._draft_request(rows, capacity, history, residual, first, prefilled,
                                       lambda target, draft, hidden, **kw: ChainRequest(
                                           target, draft, history, hidden, first, self.draft_count,
                                           sampling=sampling if sampled else None, rng=rng,
                                           small_sampler=small_sampler))
        if sampled or rope_delta:
            return None
        target = self.warm_targets.get(capacity)
        if target is None:
            target = self.graphs.get(capacity)
        if target is None:
            if len(self.graphs)>=2:
                self.graphs.popitem(last=False)
            seed = self._prefix(capacity, cache, history)
            target = self.graphs[capacity] = self._target(seed, history)
        else:
            target.reset_cache(cache,len(history),wait=False)
        if capacity in self.graphs:
            self.graphs.move_to_end(capacity)
        return self._draft_request(target, capacity, history, residual, first, prefilled,
                                   lambda target, draft, hidden, **kw: SpeculativeRequest(
                                       target, draft, history, hidden, first, **kw))

    def _decoder_kv(self, run):
        """The decoder's K/V per attention layer and their capacity, when verification can share them."""
        attention = getattr(run, "attention", None)
        if not attention or not self.engine.sparse:
            return None, 0
        kv = {i: (layer.keys, layer.values) for i, layer in attention.items()}
        sizes = {keys.size(2) for keys, _ in kv.values()} | {values.size(2) for _, values in kv.values()}
        if len(sizes) != 1:
            return None, 0
        return kv, sizes.pop()

    def _bound(self, run, capacity, count):
        """The verification graph bound to this decoder's K/V, or None."""
        rows = self.bound_rows
        if rows is None or run is None or capacity<=self.engine.dense_budget or count!=self.draft_count+1:
            return None
        kv, slots = self._decoder_kv(run)
        if kv is None or slots!=rows.capacity or any(
                rows.cache.keys.get(i) is None or rows.cache.keys[i].data_ptr()!=keys.data_ptr()
                or rows.cache.values[i].data_ptr()!=values.data_ptr() for i, (keys, values) in kv.items()):
            return None
        return rows

    def hold_decoder_kv(self, *owners):
        """Keep the bound K/V from being claimed while any of ``owners`` is alive."""
        refs = []
        for owner in owners:
            if owner is not None:
                try:
                    refs.append(weakref.ref(owner))
                except TypeError:
                    # An owner that cannot be watched keeps the storage for good.
                    refs.append(lambda owner=owner: owner)
        self.kv_owners = tuple(refs) + tuple(r for r in self.kv_owners if r() is not None)

    def claim_decoder_kv(self, session, slots):
        """The bound graph's K/V for the decoder of a new long request, whose prefill then
        writes the prompt into them: only when no session or decoder that used them is
        alive and the storage has ``slots`` positions. None otherwise."""
        rows = self.bound_rows
        if (not self.share_decoder_kv or rows is None or rows.capacity!=slots
                or any(owner() is not None for owner in self.kv_owners)):
            return None
        self.kv_owners = ()
        self.hold_decoder_kv(session)
        return {i: (keys, rows.cache.values[i]) for i, keys in rows.cache.keys.items()}

    def _rows_for(self, capacity, cache, history, count, *, run=None, owner=None):
        """A verification graph of ``count`` rows at this capacity, reset to the history."""
        if len(history)+count>capacity:
            return None
        if (self.share_decoder_kv and run is not None and capacity>self.engine.dense_budget
                and count==self.draft_count+1):
            kv, slots = self._decoder_kv(run)
            if kv is not None and slots>=capacity and (slots, count) not in self.rows_refused:
                rows = self._bound(run, capacity, count)
                if rows is not None:
                    self.hold_decoder_kv(run, owner)
                    rows.reset_cache(cache, len(history), wait=False)
                    return rows
                self.bound_rows, self.kv_owners = None, ()
                rows = self._rows_target(self._prefix(slots, cache, history), history, count, kv=kv)
                if rows is None:
                    self.rows_refused.add((slots, count))
                    return None
                self.bound_rows = rows
                self.hold_decoder_kv(run, owner)
                return rows
        key = capacity, count
        rows = self.warm_rows.get(capacity) if count==self.draft_count+1 else None
        rows = rows or self.rows_graphs.get(key)
        if rows is None:
            if key in self.rows_refused:
                return None
            if len(self.rows_graphs)>=2:
                self.rows_graphs.popitem(last=False)
            rows = self._rows_target(self._prefix(capacity, cache, history), history, count)
            if rows is None:
                self.rows_refused.add(key)
                return None
            self.rows_graphs[key] = rows
        else:
            rows.reset_cache(cache,len(history),wait=False)
        if key in self.rows_graphs:
            self.rows_graphs.move_to_end(key)
        return rows

    def suspend(self, request):
        """Keep what a request needs to speculate again after it decoded with others."""
        draft = request.draft
        if draft.sparse or draft.rope_base:
            return None
        if getattr(request, "proposal", None) is not None:
            # The fused round has already added the committed rows to the draft.
            return MtpResume(draft, None, [])
        return MtpResume(draft, request.hidden, request.following)

    def resume(self, run, history, saved, first, *, spare, sampling=None, rng=None, small_sampler=None,
               rope_delta=0):
        """Speculate again from the state of ordinary decoding, or return None."""
        if not saved.usable or not saved.ids or saved.ids[-1]!=first:
            return None
        capacity, length = run.positions.numel(), len(history)
        sampled = sampling is not None and not sampling.greedy
        multi = self.draft_count>1 or sampled or rope_delta
        if multi:
            count = self.draft_count+1
            target = self.warm_rows.get(capacity) if length+count<=capacity else None
            target = target or self._bound(run, capacity, count) or self.rows_graphs.get((capacity, count))
            if target is None or length+count>capacity:
                return None
            target.set_rope_delta(rope_delta)
        else:
            target = self.warm_targets.get(capacity) or self.graphs.get(capacity)
            if target is None or length+2>capacity:
                return None
        draft = self.warm_drafts.get(saved.capacity) or self.drafts.get(saved.capacity)
        if draft is None or saved.length+len(saved.ids)>draft.capacity:
            return None
        target.reset_cache(decoder_state(run, length, target), length, wait=False)
        draft.set_position_base(0)
        draft.keys[:, :, :saved.length].copy_(saved.keys)
        draft.values[:, :, :saved.length].copy_(saved.values)
        draft.keys[:, :, saved.length:].zero_()
        draft.values[:, :, saved.length:].zero_()
        draft.length = saved.length
        hidden, ids = torch.cat(saved.rows, dim=1), saved.ids
        # Add the rows decoded without MTP to the draft cache; the last ones stay pending,
        # as after an ordinary speculative step.
        keep = len(ids) - ((len(ids)-1) % 4 + 1)
        for start in range(0, keep, 4):
            draft.proposal(hidden[:, start:start+4], ids[start:start+4])
        pending = hidden[:, keep:]
        if multi:
            request = ChainRequest(target, draft, history, pending, first, self.draft_count,
                                   sampling=sampling if sampled else None, rng=rng, small_sampler=small_sampler)
            request.uniforms = spare
        else:
            request = SpeculativeRequest(target, draft, history, pending, first)
        request.following = list(ids[keep:])
        return request

    def _draft_request(self, target, capacity, history, residual, first, prefilled, make):
        # The draft attends to the whole context, as the target does.
        draft_capacity = capacity
        draft = self.warm_drafts.get(draft_capacity)
        if draft is None:
            if draft_capacity not in self.drafts:
                if len(self.drafts)>=2:
                    self.drafts.popitem(last=False)
                self.drafts[draft_capacity] = DraftGraph(self.predictor,draft_capacity,self.engine.screen_head)
            self.drafts.move_to_end(draft_capacity)
            draft = self.drafts[draft_capacity]
        draft.set_position_base(0)
        if prefilled is not None:
            draft.reset(prefilled)
            return make(target,draft,residual,fused=self.warm_rounds.get(capacity))
        retained = self.predictor.session(storage=(draft.keys,draft.values))
        if len(history)>1:
            if draft.sparse:
                begin = 0
                while begin<len(history)-1:
                    width = self.engine.dense_budget if begin==0 else self.engine.sparse_chunk
                    end = min(begin+width,len(history)-1)
                    retained.append(residual[:,begin:end],history[begin+1:end+1],sparse=True,cache_only=True)
                    begin = end
            else:
                retained.append(residual[:,:-1],history[1:],cache_only=True,seed_index=False)
        draft.reset(retained)
        return make(target,draft,residual[:,-1:])


class MappedDraftEmbeddings:
    def __init__(self, host, gather):
        self.host, self.gather = host, gather

    @classmethod
    def create(cls, predictor):
        ops, table = predictor.ops, predictor.embeddings
        symbol = getattr(ops.library,"qwen4_read_draft_embeddings",None)
        if predictor.decode is None or symbol is None or getattr(table,"parts",0) != 1:
            return None
        weight = table.src.tensor(table.name(0))
        if weight.dtype != torch.bfloat16 or weight.size(1) != 2048:
            return None
        try:
            host = torch.empty(weight.shape,dtype=weight.dtype,pin_memory=True)
        except RuntimeError:
            return None
        supported = ops.library.qwen4_host_input_supported
        supported.argtypes, supported.restype = [c.c_void_p,c.c_void_p],c.c_int
        stream = torch.xpu.current_stream(predictor.device)
        if not supported(stream.sycl_queue,host.data_ptr()):
            return None
        host.copy_(weight)
        return cls(host,ops.bind(symbol,3))

    def __call__(self, ids, out):
        # DecodeOps.bind selects the submission stream from its first tensor.
        self.gather(out,ids,self.host)


class SpeculativeRound:
    """Verify on device and prepare the following round before one readback."""
    def __init__(self, target, draft, embeddings, history, pool):
        self.target, self.draft = target, draft
        self.graph = torch.xpu.XPUGraph()
        # The native gather captures raw addresses. Keep this destination
        # alive independently of the graph's temporary allocation pool.
        self.draft_input = draft.keys.new_empty((1,2,2048))
        captured = []
        hook = target.model.hyper_connection_mixer.register_forward_pre_hook(
            lambda _module, args: captured.append(args[0]))
        target._stage(history+[0,0],False)
        try:
            with torch.xpu.graph(self.graph,pool=pool):
                result, self.hidden, _ = target._forward()
                self.residual = captured[-1]
                accepted, winner = result.unbind()
                following = torch.stack((torch.where(accepted.bool(),target.ids[0,1],winner),winner))
                embeddings(following,self.draft_input)
                draft.position.copy_(target.position-1-accepted)
                positions = draft.position+draft.slots[:2]
                output = draft.predictor.decode(self.residual,self.draft_input,positions,draft,accepted.reshape(1))
                score = draft.screen(output)[0]
                proposal = 0x7fffffff-(score & 0x7fffffff)
                self.results = torch.stack((accepted,winner,proposal)).flatten()
        finally:
            hook.remove()
        # Instantiate and exercise the graph before the server accepts requests.
        self.graph.replay()
        target.stream.synchronize()

    def step(self, inputs):
        target = self.target
        if target.failed or target.length+2>target.capacity:
            raise RuntimeError("fused verification needs a usable target and room for two positions")
        target._stage(inputs,False)
        target.failed = True
        self.graph.replay()
        accepted, token, proposal = self.results.tolist()
        target.length += 1+accepted
        self.draft.length = target.length
        target.last_accepted = bool(accepted)
        target.hidden, target.residual = self.hidden, self.residual
        target.failed = False
        return bool(accepted), token, proposal


class DraftPrefill:
    """Project the draft prefix on the model stream as target residuals arrive."""

    def __init__(self, predictor, ids, capacity, *, sparse, first=2048, chunk=512):
        self.ids, self.sparse = ids, sparse
        self.first, self.chunk = first, chunk
        keys = torch.empty((1, 2, capacity, 256), device=predictor.device, dtype=torch.bfloat16)
        self.seed = predictor.session(storage=(keys, torch.empty_like(keys)))
        self.offset, self.last = 0, None

    def _boundary(self, begin):
        """End of the draft piece starting at ``begin``: the dense budget first, then sparse
        chunks, as a draft prefix built after prefill is cut."""
        if not self.sparse:
            return len(self.ids)
        if begin < self.first:
            return self.first
        return begin + self.chunk - (begin - self.first) % self.chunk

    def capture(self, _module, inputs):
        rows = inputs[0]
        end = self.offset + rows.size(1)
        if end > len(self.ids):
            raise RuntimeError("draft prefill received extra target positions")
        right = min(end, len(self.ids)-1)
        begin = self.offset
        while begin < right:
            # Prefill chunks need not match the draft's pieces: cut at the same positions
            # whatever the target's chunking, so the draft cache does not depend on it.
            stop = min(right, self._boundary(begin))
            following = self.ids[begin+1:stop+1]
            self.seed.append(rows[:, begin-self.offset:stop-self.offset], following, sparse=self.sparse,
                             cache_only=True, seed_index=self.sparse)
            begin = stop
        if end == len(self.ids):
            self.last = rows[:, -1:].clone()
        self.offset = end

    def finish(self):
        if self.last is None or self.seed.length != len(self.ids)-1:
            raise RuntimeError("draft prefill did not receive every target position")
        return self.last, self.seed


class SpeculativeRequest:
    def __init__(self,target,draft,history,hidden,first,*,fused=None):
        self.target,self.draft = target,draft
        self.fused, self.proposal = fused, None
        self.history = history.copy()
        self.prefix_tokens = len(history)
        self.hidden,self.following = hidden,[first]
        self.recent = deque(maxlen=8)
        self.verified = self.accepted = 0

    def step(self, current, remaining=None):
        proposal = self.proposal
        if proposal is None:
            proposal = self.draft.proposal(self.hidden,self.following)
        inputs = self.history+[current,proposal]
        if self.fused is not None and self.verified>=8 and remaining!=2:
            accepted, next_token, self.proposal = self.fused.step(inputs)
        else:
            step = self.target.step(inputs)
            accepted, next_token = step.accepted, step.next_token
            self.proposal = None
        self.history.append(current)
        self.verified += 1
        self.recent.append(accepted)
        if accepted:
            self.accepted += 1
            self.history.append(proposal)
            self.hidden = self.target.residual[:,:2]
            self.following = [proposal,next_token]
        else:
            self.hidden = self.target.residual[:,:1]
            self.following = [next_token]
        return self.following[:]

    def commit(self, session, length=None):
        if self.verified:
            drop = _overshoot(self.history, length)
            session.last_hidden = self.target.copy_to_single(session.run,prefix_tokens=self.prefix_tokens,drop=drop)
            session.cached = self.history[:len(self.history)-drop]


def _overshoot(history, length):
    """Committed positions past ``length``, the positions single-step decoding would have
    consumed when the request stopped; they all come from the last verification step."""
    return 0 if length is None else max(0, len(history)-length)


class ChainRequest:
    """Verify a chain of drafts per step; the accepted prefix and the target's next token commit."""

    def __init__(self, target, draft, history, hidden, first, drafts, *, sampling=None, rng=None,
                 small_sampler=None):
        self.target, self.draft, self.drafts = target, draft, drafts
        self.history = history.copy()
        self.prefix_tokens = len(history)
        self.hidden, self.following = hidden, [first]
        self.recent = deque(maxlen=8)
        self.verified = self.accepted = 0
        # A sampled request draws one uniform number per generated token, in order, as
        # without MTP. Numbers drawn for rejected rows serve the following positions.
        self.sampling, self.rng, self.small_sampler = sampling, rng, small_sampler
        self.uniforms = deque()

    def step(self, current, remaining=None):
        proposals = self.draft.chain(self.hidden, self.following, self.drafts)
        uniforms = None
        if self.sampling is not None:
            while len(self.uniforms) < self.drafts+1:
                self.uniforms.append(min(self.rng.random(),1-2**-24))
            uniforms = list(self.uniforms)
        accepted, next_token = self.target.step(self.history+[current]+proposals, sampling=self.sampling,
                                                uniforms=uniforms, small_sampler=self.small_sampler)
        for _ in range(accepted+1 if self.sampling is not None else 0):
            self.uniforms.popleft()
        self.history.append(current)
        self.history.extend(proposals[:accepted])
        self.verified += 1
        self.accepted += accepted
        self.recent.append(accepted)
        self.hidden = self.target.residual[:, :accepted+1]
        self.following = proposals[:accepted]+[next_token]
        return self.following[:]

    def commit(self, session, length=None):
        if self.verified:
            drop = _overshoot(self.history, length)
            session.last_hidden = self.target.copy_to_single(session.run,prefix_tokens=self.prefix_tokens,drop=drop)
            session.cached = self.history[:len(self.history)-drop]
        # Ordinary decoding continues with the numbers this request drew but did not use.
        session.spare_uniforms = self.uniforms


class MtpResume:
    """A suspended request's draft cache and the rows it decodes without MTP."""
    LIMIT = 2048

    def __init__(self, draft, hidden, following):
        self.capacity, self.length = draft.capacity, draft.length
        self.keys = draft.keys[:, :, :self.length].clone()
        self.values = draft.values[:, :, :self.length].clone()
        self.rows = [] if hidden is None else [hidden.clone()]
        self.ids = list(following)
        self.usable = True

    def record(self, residual, token):
        """The multi-stream state of one decoded position and the token that follows it."""
        if not self.usable:
            return
        if len(self.ids) >= self.LIMIT:
            self.usable = False
            self.rows.clear()
            return
        self.rows.append(residual.clone())
        self.ids.append(int(token))


def decoder_state(run, length, target):
    """The committed state of an ordinary decoder, in the cache layout verification resets from."""
    layers = []
    for i, layer in enumerate(run.cache.layers):
        attention = run.attention.get(i)
        if attention is None:
            layers.append(layer)
            continue
        state = SimpleNamespace(keys=attention.keys[:, :, :length], values=attention.values[:, :, :length],
                                compressed_states={}, compression_tails={})
        if target.cache.track_index:
            raw, pooled = target.cache.raw[i], target.cache.pooled[i]
            tail, pools = getattr(attention, "tail", None), getattr(attention, "pools", None)
            group = target.group_size
            state.compression_tails["indexer"] = (tail if tail is not None and tail.shape[-1] == raw.shape[-1]
                                                   else raw.new_zeros((1, group, raw.size(-1))))
            groups = length // group
            state.compressed_states["indexer"] = (pools[:, :groups] if pools is not None
                                                  else pooled.new_zeros((1, groups, pooled.size(-1))))
        layers.append(state)
    return SimpleNamespace(layers=layers)
