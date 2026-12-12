"""Greedy generation with the checkpoint's MTP layer and reversible verification."""
from collections import OrderedDict, deque
import ctypes as c
import sys
import weakref

import torch

from qwen4_chunk_prefill import ChunkPrefill
from qwen4_draft import DraftGraph, DraftPredictor
from qwen4_mtp_graph import make_speed_pair


# Temporaries of building the verification and draft graphs when a request speculates again (graph capture, the
# allocator's slack); counted with them by the memory gate. Measured on the B70: the peak stays within 70 MiB of
# what the graphs keep.
MTP_RESUME_SLACK_BYTES = 128 * 2**20


def _draft_layout(predictor):
    """Key-value heads, head width and dtype of the MTP layer's attention cache, from the checkpoint's
    configuration (the activation dtype, in which the layer writes its keys and values)."""
    config = predictor.config
    width = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    dtype = getattr(config, "dtype", None) or getattr(config, "torch_dtype", None) or torch.bfloat16
    if isinstance(dtype, str):
        dtype = getattr(torch, dtype)
    return config.num_key_value_heads, width, dtype


def draft_kv(predictor, positions):
    """Empty draft K/V storage (keys, values) for ``positions`` positions in the MTP layer's layout."""
    heads, width, dtype = _draft_layout(predictor)
    keys = torch.empty((1, heads, positions, width), device=predictor.device, dtype=dtype)
    return keys, torch.empty_like(keys)


def draft_kv_bytes(predictor, positions):
    """Device bytes of draft K/V for ``positions`` positions (see draft_kv)."""
    heads, width, dtype = _draft_layout(predictor)
    return 2 * heads * width * dtype.itemsize * positions


class Extended:
    """A committed history followed by a step's new IDs, without copying the history: a
    verification step reads only its length and the last few IDs."""
    __slots__ = ("base", "extra")

    def __init__(self, base, extra):
        self.base, self.extra = base, extra

    def __len__(self):
        return len(self.base) + len(self.extra)

    def __getitem__(self, index):
        size, split = len(self), len(self.base)
        if isinstance(index, slice):
            start, stop, step = index.indices(size)
            if step != 1:
                raise ValueError("history views take contiguous slices")
            if stop <= start:
                return []
            if start >= split:
                return self.extra[start - split:stop - split]
            return self.base[start:min(stop, split)] + self.extra[:max(0, stop - split)]
        if index < 0:
            index += size
        if not 0 <= index < size:
            raise IndexError("history index out of range")
        return self.base[index] if index < split else self.extra[index - split]

    def __iter__(self):
        yield from self.base
        yield from self.extra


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
        # Fused rounds read the draft embeddings from a pinned host copy of the table (1 GB). Only the
        # single-row verification graph uses them: create the copy when the first such round is built.
        fused = self.engine.screen_head is not None and getattr(self.engine.screen_head,"refine_pair",None)
        round_pool = None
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
            if fused and rows is None and round_pool is None:
                self.mapped_embeddings = MappedDraftEmbeddings.create(self.predictor)
                fused = self.mapped_embeddings is not None
                if fused:
                    round_pool = torch.xpu.graph_pool_handle()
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
                small_sampler=None, rope_delta=0, owner=None, draft=None):
        """The speculative state of one request, or None when MTP cannot serve it. ``draft``: the request's own
        draft graph, kept while it decoded without MTP (``prefilled`` then holds its state)."""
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
                                       lambda target, graph, hidden, **kw: ChainRequest(
                                           target, graph, history, hidden, first, self.draft_count,
                                           sampling=sampling if sampled else None, rng=rng,
                                           small_sampler=small_sampler), draft=draft)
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
                                   lambda target, graph, hidden, **kw: SpeculativeRequest(
                                       target, graph, history, hidden, first, **kw), draft=draft)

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
        self.kv_owners = tuple(refs) + tuple(r for r in self.kv_owners if _holds(r()))

    def bound_in_use(self):
        """Whether a session or decoder that uses the bound K/V is alive. A session holds them
        while it keeps a decoder: an ended request's invalidated session no longer does."""
        return any(_holds(owner()) for owner in self.kv_owners)

    def claimable(self, slots):
        """Whether claim_decoder_kv would now hand over K/V of ``slots`` positions."""
        rows = self.bound_rows
        return (self.share_decoder_kv and rows is not None and rows.capacity==slots
                and not self.bound_in_use())

    def bound_kv_bytes(self):
        """Device bytes of the bound K/V that no request uses (a long request claims or frees them)."""
        rows = self.bound_rows
        if rows is None or self.bound_in_use():
            return 0
        return sum(tensor.untyped_storage().nbytes()
                   for tensors in (rows.cache.keys, rows.cache.values) for tensor in tensors.values())

    def release_bound(self):
        """Drop the bound K/V and their verification graph when no request uses them. Call on the
        model stream's turn. Returns whether anything was dropped."""
        if self.bound_rows is None or self.bound_in_use():
            return False
        self.bound_rows, self.kv_owners = None, ()
        return True

    def drop_graphs(self, above=0):
        """Drop the cached verification and draft graphs of more than ``above`` slots (the warmed
        graphs stay). Call on the model stream's turn."""
        for graphs in (self.graphs, self.drafts):
            for key in [key for key in graphs if key>above]:
                del graphs[key]
        for key in [key for key in self.rows_graphs if key[0]>above]:
            del self.rows_graphs[key]

    def release_idle(self, *, keep_bound=False):
        """Drop the graphs and K/V above the dense budget kept only for reuse by a later long request;
        ``keep_bound`` keeps the bound K/V for a request about to claim them."""
        with self.engine.gpu_turn():
            if not keep_bound:
                self.release_bound()
            self.drop_graphs(self.engine.dense_budget)

    def claim_decoder_kv(self, session, slots):
        """The bound graph's K/V for the decoder of a new long request, whose prefill then
        writes the prompt into them: only when no session or decoder that used them is
        alive and the storage has ``slots`` positions. None otherwise."""
        rows = self.bound_rows
        if not self.share_decoder_kv or rows is None or rows.capacity!=slots or self.bound_in_use():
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
        """What a speculating request keeps while it decodes with others (see MtpResume)."""
        draft = request.draft
        state = MtpResume(self.predictor, draft.capacity, first=self.engine.dense_budget,
                          chunk=self.engine.sparse_chunk)
        if draft.sparse:
            # A long request's draft graph is its own: no other request may take it from the cache meanwhile.
            if self.drafts.get(draft.capacity) is draft:
                del self.drafts[draft.capacity]
            state.hold(draft)
        else:
            # Dense draft graphs share one workspace.
            state.copy(draft)
        if getattr(request, "proposal", None) is None:
            # Unless the fused round has already added them, the rows of the last step follow.
            state.add(request.hidden.clone(), request.following)
        return state

    def waiting(self, capacity, seed, rows, following):
        """The state of a request that waits to speculate: a draft seed (None: empty) of a draft graph of
        ``capacity`` positions, and rows after it with the tokens that follow them."""
        state = MtpResume(self.predictor, capacity, first=self.engine.dense_budget, chunk=self.engine.sparse_chunk,
                          seed=seed)
        state.add(rows, following)
        return state

    def give_back(self, state):
        """Return a held draft graph to the cache, where ended requests' graphs are dropped as usual."""
        graph = state.graph
        state.graph = None
        if graph is not None and graph.capacity not in self.drafts:
            if len(self.drafts) >= 2:
                self.drafts.popitem(last=False)
            self.drafts[graph.capacity] = graph

    def _draft_request(self, target, capacity, history, residual, first, prefilled, make, draft=None):
        # The draft attends to the whole context, as the target does.
        draft_capacity = capacity
        if draft is not None and draft.capacity == draft_capacity:
            if draft_capacity not in self.drafts and len(self.drafts) >= 2:
                self.drafts.popitem(last=False)
            self.drafts[draft_capacity] = draft
            self.drafts.move_to_end(draft_capacity)
        else:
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


def _holds(owner):
    """Whether a K/V owner still uses them: a live decoder, or a session that keeps a decoder."""
    return owner is not None and getattr(owner, "run", owner) is not None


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
        self.seed = predictor.session(storage=draft_kv(predictor, capacity))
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
        inputs = Extended(self.history,[current,proposal])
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
        accepted, next_token = self.target.step(Extended(self.history,[current]+proposals), sampling=self.sampling,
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
    """What a request that does not speculate keeps, so that it can speculate once it decodes alone: the draft state
    of the positions folded so far (``seed``, a draft session; a long request suspended while speculating keeps its
    own draft graph, ``graph``, which holds the storage) and the multi-stream rows of the positions after them, each
    with the token that follows its position. The rows are folded into the seed every FOLD rows, so the state grows
    by the draft K/V of each position (2 KiB with this checkpoint) however long the request decodes with others."""
    FOLD = 256

    def __init__(self, predictor, capacity, *, first, chunk, seed=None):
        self.predictor, self.capacity = predictor, capacity
        self.sparse = capacity > predictor.layer.self_attn.indexer.token_budget
        self.first, self.chunk = first, chunk
        self.seed, self.graph = seed, None
        self.rows, self.ids = [], []

    @property
    def length(self):
        """Positions covered: the folded ones and the rows after them."""
        return (0 if self.seed is None else self.seed.length) + len(self.ids)

    def hold(self, graph):
        """Keep a draft graph and fold into its storage."""
        self.graph = graph
        self.seed = self._session(graph.keys, graph.values, graph.length)
        if graph.sparse:
            layer = self.seed.cache.layers[0]
            ratio = self.predictor.layer.self_attn.indexer.compress_ratio
            layer.compressed_states["indexer"] = graph.pools[:, :graph.length//ratio]
            layer.compression_tails["indexer"] = graph.tail.clone()

    def copy(self, graph):
        """Copy a shared dense draft graph's K/V."""
        self.seed = self._session(graph.keys.clone(), graph.values.clone(), graph.length)

    def _session(self, keys, values, length):
        session = self.predictor.session(storage=(keys, values))
        layer = session.cache.layers[0]
        if not layer.is_initialized:
            layer.lazy_initialization(keys, values)
        layer.keys, layer.values = keys[:, :, :length], values[:, :, :length]
        session.length = length
        return session

    def add(self, rows, ids):
        """Rows (1, n, hidden) the caller does not overwrite, and the n tokens that follow their positions."""
        if rows.size(1) != len(ids):
            raise ValueError("every draft row needs the token that follows it")
        self.rows.append(rows)
        self.ids.extend(int(token) for token in ids)

    def record(self, residual, token):
        """The multi-stream state of one decoded position and the token that follows it."""
        self.add(residual.clone(), [token])

    def due(self):
        return len(self.ids) > self.FOLD

    def fold(self, keep=1):
        """Project all rows but the last ``keep`` into the draft cache, in the pieces a draft prefill uses."""
        count = len(self.ids) - keep
        if count <= 0:
            return
        hidden = torch.cat(self.rows, dim=1) if len(self.rows) > 1 else self.rows[0]
        seed = self._room(count)
        offset = 0
        while offset < count:
            begin = seed.length
            stop = begin + count - offset
            if self.sparse:
                boundary = self.first if begin < self.first else begin + self.chunk - (begin - self.first) % self.chunk
                stop = min(stop, boundary)
            take = stop - begin
            seed.append(hidden[:, offset:offset+take], self.ids[offset:offset+take], sparse=self.sparse,
                        cache_only=True, seed_index=self.sparse)
            offset += take
        self.rows = [hidden[:, count:].clone()]
        self.ids = self.ids[count:]

    def _room(self, count):
        """The seed, with storage for ``count`` more positions."""
        seed = self.seed
        if seed is None:
            self.seed = seed = self._session(*draft_kv(self.predictor, min(self.capacity, max(count, 1024))), 0)
            return seed
        keys, values = seed.storage
        size = keys.size(2)
        if seed.length + count <= size:
            return seed
        if self.graph is not None or seed.length + count > self.capacity:
            raise RuntimeError("the draft state exceeds the request's capacity")
        grown = min(self.capacity, max(seed.length + count, 2 * size))
        new_keys = keys.new_empty((*keys.shape[:2], grown, keys.size(-1)))
        new_values = torch.empty_like(new_keys)
        # The cache's views hold the folded positions (without the draft K/V kernel a session appends to its cache
        # instead of the storage).
        layer = seed.cache.layers[0]
        new_keys[:, :, :seed.length].copy_(layer.keys[:, :, :seed.length])
        new_values[:, :, :seed.length].copy_(layer.values[:, :, :seed.length])
        seed.storage = new_keys, new_values
        layer.keys, layer.values = new_keys[:, :, :seed.length], new_values[:, :, :seed.length]
        return seed

    def growth_bytes(self):
        """Device bytes folding the pending rows may add to the seed's storage."""
        if self.graph is not None:
            return 0
        if self.seed is None:
            return draft_kv_bytes(self.predictor, min(self.capacity, max(len(self.ids), 1024)))
        size = self.seed.storage[0].size(2)
        if self.seed.length + len(self.ids) <= size:
            return 0
        return draft_kv_bytes(self.predictor, min(self.capacity, max(self.seed.length + len(self.ids), 2 * size)))
