"""Append unpadded tokens to a request with retained Qwen4 model state."""
from contextlib import ExitStack
from functools import cached_property, partial
from threading import Lock
from unittest.mock import patch

import torch
from torch.nn import functional as F
from transformers.cache_utils import DynamicCache

import qwen4_kv
from qwen4_dense_w8 import W8Linear
from qwen4_long_prompt import dense_causal_attention


def fixed_rows_projection(project, x, *, rows=1024):
    # A fixed GEMM shape keeps oneDNN's BF16 accumulation order stable.
    if x.size(-2) == rows:
        return project(x)
    output = []
    for tile in x.split(rows, dim=-2):
        n = tile.size(-2)
        padded = F.pad(tile,(0,0,0,rows-n)) if n != rows else tile
        output.append(project(padded)[...,:n,:])
    return output[0] if len(output)==1 else torch.cat(output,dim=-2)


# The native sparse prompt kernels (index and attention) take at most this many query rows.
NATIVE_SPARSE_ROWS = 1024

# Chunks of at least this many rows run the hyper connections with the fused row kernels. Shorter prompts keep
# the module path, which batched prefill reproduces bit for bit.
FUSED_HC_ROWS = 64


class FusedHyperConnections:
    """Layer and final-mixer forwards that use the fused hyper-connection kernels.

    The combine of one block also normalizes the input of the next, as decoding does.
    """

    def __init__(self, model, ops):
        self.model,self.ops = model,ops
        self.carry = {}

    def install(self, stack):
        self.carry.clear()
        for index,layer in enumerate(self.model.layers):
            stack.enter_context(patch.object(layer,"forward",partial(self.layer,index)))
        mixer = self.model.hyper_connection_mixer
        stack.enter_context(patch.object(mixer,"forward",self.mixer))

    def carried(self, x):
        return self.carry["norm"] if self.carry.get("x") is x else None

    def layer(self, index, hidden_states, position_embeddings, attention_mask=None, conv_mask=None, cache=None,
              ple_input_ids=None, **kwargs):
        layers,ops = self.model.layers,self.ops
        layer = layers[index]
        norm = None
        if layer.ple is not None:
            hidden_states = hidden_states + layer.ple(hidden_states,ple_input_ids,cache,conv_mask=conv_mask,**kwargs)
        else:
            norm = self.carried(hidden_states)
        self.carry.clear()
        inp,residual,inject = ops.mix(layer.attn_hyper_connection,hidden_states,norm)
        if layer.layer_type == "linear_attention":
            value = layer.linear_attn(inp,cache=cache,attention_mask=conv_mask,**kwargs)
        else:
            value,_ = layer.self_attn(inp,position_embeddings,attention_mask=attention_mask,cache=cache,**kwargs)
        x,norm = ops.combine_norm(layer.mlp_hyper_connection,residual,value,inject)
        inp,residual,inject = ops.mix(layer.mlp_hyper_connection,x,norm)
        value = layer.mlp(inp)
        following = layers[index+1] if index+1 < len(layers) else None
        if following is not None and following.ple is not None:
            return ops.residual(residual,value,inject)
        block = self.model.hyper_connection_mixer if following is None else following.attn_hyper_connection
        x,norm = ops.combine_norm(block,residual,value,inject)
        self.carry.update(x=x,norm=norm)
        return x

    def mixer(self, hyper_input):
        block,ops = self.model.hyper_connection_mixer,self.ops
        norm = self.carried(hyper_input)
        self.carry.clear()
        tokens = hyper_input.size(1)
        if norm is None:
            norm = torch.empty_like(hyper_input)
            ops.hc_norm(hyper_input,block.hc_norm.weight,norm,eps=block.hc_norm.eps,tokens=tokens)
        low = F.silu(block.input_mix_weight_down(norm)*.25)
        out = norm.new_empty((*norm.shape[:-1],2048))
        ops.hc_combine(norm,block.input_mix_weight_up(low),out,tokens=tokens)
        return out


def pair_mix(forward, hidden):
    output = forward(hidden.expand(-1,2,-1).contiguous())
    if isinstance(output,tuple):
        return tuple(value[:,:1] for value in output)
    return output[:,:1]


def pair_experts(forward, hidden, ids, weights):
    # The control executes one valid position. Pad only the stateless expert
    # worktile so the one- and two-position calls use the same arithmetic.
    return forward(hidden.expand(2,-1).contiguous(),
                   ids.expand(2,-1).contiguous(),weights.expand(2,-1).contiguous())[:1]


class ChunkPrefill:
    """Eager continuation inside the existing dense QSA budget."""

    def __init__(self, model, ops, capacity=None, *, cache=None, position=0, track_index=True,
                 allow_sparse=False, fixed_kv=None, kv_slots=0, packed_kv=None, packed_slots=None, own_packed=False):
        self.model = model
        self.ops = ops
        self.device = model.rotary_emb.inv_freq.device
        # The scoped forward overrides belong to the model, so shared
        # continuation requests must not install them concurrently.
        self.lock = model.__dict__.setdefault("_kiloarc_prefill_lock", Lock())
        self.stream = torch.xpu.current_stream(self.device)
        if (cache is None) != (position == 0):
            raise ValueError("a retained cache requires its nonzero committed length")
        self.cache = DynamicCache(config=model.config) if cache is None else cache
        self.position = position
        self.track_index = track_index
        self.allow_sparse = allow_sparse
        self.fixed_kv,self.kv_slots = fixed_kv,kv_slots
        self.packed_kv = packed_kv
        # A fresh long prefill packs its K/V into a workspace of its own; ``own_packed`` gives a continuation
        # one too (it packs the retained prefix on first use).
        if (self.packed_kv is None and fixed_kv is not None and (own_packed or (not position and kv_slots>=8192))
                and getattr(ops,"sparse_prompt_packed",None) is not None):
            self.packed_kv = {}
        self.failed = False
        self.resume_rows = ops.bind(ops.library.delta_rows_resume, 8, count=True)
        snapshot = getattr(ops.library,"delta_rows_verify",None)
        self.snapshot_rows = ops.bind(snapshot,9,count=True) if snapshot is not None else None
        self.experts = [layer.mlp.experts for layer in model.layers]
        self.attention_blocks = [layer.self_attn for layer in model.layers if hasattr(layer, "self_attn")]
        self.delta_blocks = [layer.linear_attn for layer in model.layers if hasattr(layer, "linear_attn")]
        self.fixed_projections = [model.hyper_connection_mixer]
        self.mixers = [model.hyper_connection_mixer]
        for layer in model.layers:
            self.mixers.extend((layer.attn_hyper_connection,layer.mlp_hyper_connection))
            if layer.ple is not None:
                self.fixed_projections.extend((layer.ple.key_proj,layer.ple.value_proj))
            self.fixed_projections.extend((
                layer.attn_hyper_connection.block_inject_weight,layer.mlp_hyper_connection.block_inject_weight
            ))
        if not self.attention_blocks or any(block.prompt_rows is None for block in self.delta_blocks):
            raise ValueError("continuation requires the Qwen4 prompt kernels")
        budget = min(block.indexer.token_budget for block in self.attention_blocks)
        self.capacity = capacity if capacity is not None else budget
        limit = model.config.max_position_embeddings if allow_sparse else budget
        if not 1 <= self.capacity <= limit:
            raise ValueError(f"invalid continuation capacity {self.capacity}")
        # A packed workspace of this prefill alone covers only the prompt (packed_slots),
        # not the K/V slots kept for decoding.
        self.packed_slots = self.capacity if packed_kv is not None else (packed_slots or kv_slots)
        self.dense_budget = budget
        self.fused_hc = FusedHyperConnections(model,ops)

    @cached_property
    def control_projections(self):
        linears = [m for m in self.model.modules() if isinstance(m,(torch.nn.Linear,W8Linear))]
        return list(dict.fromkeys(self.fixed_projections[1:]+linears))

    @cached_property
    def future(self):
        positions = torch.arange(min(self.capacity,self.dense_budget),device=self.device)
        return positions[None,:]>positions[:,None]

    def attention(self, block, positions, counts, pair, hidden_states, position_embeddings, cache, **kwargs):
        n = hidden_states.size(1)
        keys = hidden_states.new_empty((1, 2, n, qwen4_kv.width()))
        values = torch.empty_like(keys)
        q, gate = self.ops.attention_inputs(block, hidden_states, position_embeddings, positions, keys, values)
        end = self.position+n
        if self.fixed_kv is None:
            keys, values = cache.update(keys, values, block.layer_idx)
        else:
            index = block.layer_idx
            if index not in self.fixed_kv:
                storage = hidden_states.new_empty((1,2,self.kv_slots,qwen4_kv.width()))
                self.fixed_kv[index] = storage,torch.empty_like(storage)
            key_buffer,value_buffer = self.fixed_kv[index]
            key_buffer[:,:,self.position:end].copy_(keys)
            value_buffer[:,:,self.position:end].copy_(values)
            keys,values = key_buffer[:,:,:end],value_buffer[:,:,:end]
            layer = cache.layers[index]
            if not layer.is_initialized:
                layer.lazy_initialization(keys,values)
            layer.keys,layer.values = keys,values
        if self.allow_sparse:
            from qwen4_sparse import prefill_index, sparse_projection
            native_layout = (self.position >= 2048 and block.indexer.compress_ratio == 4
                             and block.indexer.token_budget == 2048)
            if (native_layout and n > NATIVE_SPARSE_ROWS and getattr(self.ops,"prompt_index",None) is not None
                    and getattr(self.ops,"sparse_prompt",None) is not None):
                return self.sparse_pieces(block,q,gate,keys,values,hidden_states,position_embeddings,counts,cache)
            native_layout = native_layout and n <= NATIVE_SPARSE_ROWS
            native = None
            if native_layout and getattr(self.ops,"prompt_index",None) is not None:
                native = partial(self.ops.sparse_prompt_indices,prefix=self.position)
            indices = prefill_index(block.indexer, hidden_states, position_embeddings, counts, cache,
                                    choose=end > block.indexer.token_budget,native=native,prefix=self.position)
            if indices is None:
                return dense_causal_attention(block,q,gate,keys,values,self.future[self.position:end,:end],ops=self.ops,
                                              causal_offset=self.position)
            if native_layout and getattr(self.ops,"sparse_prompt",None) is not None:
                mixed = self.ops.sparse_prompt_attention(q,keys,values,gate,indices,block.scaling,
                                                         packed=self.packed_workspace(block,q,keys,end))
                return block.o_proj(mixed), None
            return sparse_projection(block,q,gate,keys,values,indices), None
        # Carry the true compressed keys, group-start RoPE and pending tail.
        # All causal keys still fit the budget on this path.
        if self.track_index:
            block.indexer(hidden_states, position_embeddings, counts, cache=cache)
        # Keep both matrix shapes and the absolute query row stable across appends.
        # Only real K/V are stored in the request cache and passed to the indexer.
        if end != self.capacity:
            keys = F.pad(keys,(0,0,0,self.capacity-end))
            values = F.pad(values,(0,0,0,self.capacity-end))
        if pair:
            future = self.future[self.position:end]
            if n == 1:
                q = F.pad(q,(0,0,0,1))
                future = future.expand(2,-1)
            return dense_causal_attention(block,q,gate,keys,values,future,slice(0,n))
        if n != self.capacity:
            q = F.pad(q,(0,0,self.position,self.capacity-end))
        return dense_causal_attention(block,q,gate,keys,values,self.future,slice(self.position,end))

    def packed_workspace(self, block, q, keys, end):
        """The layer's packed K/V workspace and its covered group count; covers up to ``end`` afterwards."""
        if self.packed_kv is None:
            return None
        index = block.layer_idx
        workspace = self.packed_kv.get(index)
        if workspace is None:
            shape = ((2,(self.packed_slots+3)//4,16,64) if not qwen4_kv.is_rows(keys)
                     else (2,(self.packed_slots+3)//4,qwen4_kv.packed_width()))
            workspace = q.new_empty(shape),q.new_empty(shape),0
        packed_keys,packed_values,covered = workspace
        self.packed_kv[index] = packed_keys,packed_values,end
        return packed_keys,packed_values,covered//4

    def sparse_pieces(self, block, q, gate, keys, values, hidden_states, position_embeddings, counts, cache):
        """Index and attend a long sparse chunk in pieces the native kernels take, exactly as consecutive chunks of
        that size would; the projections around it still see the whole chunk."""
        from qwen4_sparse import prefill_index
        n = hidden_states.size(1)
        mixed = []
        for offset in range(0,n,NATIVE_SPARSE_ROWS):
            rows = min(NATIVE_SPARSE_ROWS,n-offset)
            start,stop = self.position+offset,self.position+offset+rows
            piece = slice(offset,offset+rows)
            rope = tuple(t[:,piece] for t in position_embeddings)
            native = partial(self.ops.sparse_prompt_indices,prefix=start)
            indices = prefill_index(block.indexer,hidden_states[:,piece],rope,counts,cache,choose=True,
                                    native=native,prefix=start)
            context = keys[:,:,:stop],values[:,:,:stop]
            mixed.append(self.ops.sparse_prompt_attention(
                q[:,:,piece].contiguous(),*context,gate[:,piece],indices,block.scaling,
                packed=self.packed_workspace(block,q,keys,stop)))
        return block.o_proj(torch.cat(mixed,dim=1)), None

    def delta(self, block, snapshot, hidden_states, cache, attention_mask=None, **kwargs):
        rows = self.snapshot_rows if snapshot else None
        return block.long_prompt(hidden_states,cache,resume_rows=self.resume_rows,snapshot_rows=rows)

    def append(self, ids, *, position_ids=None, inputs_embeds=None):
        with self.lock, torch.xpu.stream(self.stream):
            return self._append(ids, position_ids=position_ids, inputs_embeds=inputs_embeds)

    def append_verify_control(self, token):
        """Compute one valid position with the verifier's two-row worktile."""
        with self.lock, torch.xpu.stream(self.stream):
            hidden = self._append([token],pair=True)
            self._discard_incomplete_pools()
            return hidden

    def verify_pair(self, ids, accept):
        """Evaluate two real positions, then commit one or both via accept(hidden)."""
        if len(ids) != 2 or self.snapshot_rows is None:
            raise ValueError("two-position verification requires the DeltaNet snapshot ABI")
        with self.lock, torch.xpu.stream(self.stream):
            if self.failed or not self.position or self.position+2 > self.capacity:
                raise ValueError("verification requires a usable prefix and two free positions")
            self._discard_incomplete_pools()
            self.cache.activate_past_recording(recurrent_states_to_keep=1)
            try:
                hidden = self._append(ids,pair=True,snapshot=True)
            except BaseException:
                self.failed = True
                raise
            try:
                accepted = bool(accept(hidden))
            except BaseException:
                self._finish_pair(-2)
                raise
            self._finish_pair(0 if accepted else -1)
            return hidden[:,:2 if accepted else 1]

    def _finish_pair(self, drop):
        try:
            self.cache.crop(drop)
            for layer in self.cache.layers:
                layer.record_past = False
            self.position += drop
            self._discard_incomplete_pools()
        except BaseException:
            self.failed = True
            raise

    def _discard_incomplete_pools(self):
        # A raw unfinished group belongs only to the tail. HF can keep a
        # placeholder pooled key for it, which is masked during selection.
        for block in self.attention_blocks:
            layer = self.cache.layers[block.layer_idx]
            full_groups = self.position//block.indexer.compress_ratio
            layer.compressed_states["indexer"] = layer.compressed_states["indexer"][:,:full_groups]

    def _append(self, ids, *, pair=False, snapshot=False, position_ids=None, inputs_embeds=None):
        if self.failed:
            raise RuntimeError("a failed append invalidated the request cache")
        n = len(ids)
        end = self.position + n
        if not n or end > self.capacity:
            raise ValueError(f"append requires 1–{self.capacity-self.position} more tokens")
        tokens = torch.tensor([ids], dtype=torch.long, device=self.device)
        positions = torch.arange(end, device=self.device)
        local = positions[:n]
        query = positions[self.position:].view(1, -1) if position_ids is None else position_ids
        counts = torch.arange(end+1, device=self.device).view(1, -1)
        try:
            with ExitStack() as stack:
                if (not pair and not self.allow_sparse) or (pair and n == 1):
                    projections = self.control_projections if pair else self.fixed_projections
                    for module in projections:
                        forward = partial(fixed_rows_projection,module.forward,rows=2 if pair else 1024)
                        stack.enter_context(patch.object(module,"forward",forward))
                if pair and n == 1:
                    for mixer in self.mixers:
                        stack.enter_context(patch.object(mixer,"forward",partial(pair_mix,mixer.forward)))
                    for expert in self.experts:
                        stack.enter_context(patch.object(expert,"forward",partial(pair_experts,expert.forward)))
                if not pair and n >= FUSED_HC_ROWS:
                    self.fused_hc.install(stack)
                for block in self.attention_blocks:
                    fn = partial(self.attention,block,local,counts,pair)
                    stack.enter_context(patch.object(block,"forward",fn))
                for block in self.delta_blocks:
                    fn = partial(self.delta,block,snapshot)
                    stack.enter_context(patch.object(block,"forward",fn))
                inputs = (dict(input_ids=tokens) if inputs_embeds is None
                          else dict(inputs_embeds=inputs_embeds, ple_input_ids=tokens))
                result = self.model(**inputs, position_ids=query, cache=self.cache,
                                    attention_mask={"indexed_attention": None, "linear_attention": None},
                                    use_cache=True)
        except BaseException:
            # Earlier layers may already have appended. Reject reuse of a partial cache.
            self.failed = True
            raise
        self.position = end
        return result.last_hidden_state
