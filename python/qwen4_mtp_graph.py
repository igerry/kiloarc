"""Fixed two-position target graph with device-side greedy cache commit."""
from contextlib import ExitStack
from functools import partial
from unittest.mock import patch

import torch
from torch.nn.functional import pad, silu
from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_rotary_pos_emb

import qwen4_kv
from qwen4_long_prompt import dense_causal_attention
from qwen4_mtp_target import TargetStep
from qwen4_sparse import project_index, sparse_decode_values
from qwen4_static import HostPLE, MappedInputRows, StagedInputs, project_head


class PairCache:
    """Stable K/V storage and both outcomes of a speculative step."""

    def __init__(self, prefix, position, capacity, group_size, *, track_index=True, workspace=None, raw_slots=None):
        self.position = position
        self.capacity = capacity
        self.group_size = group_size
        # Two groups when both rows' raw keys are written before pooling; one group when
        # the native index update handles the rows one after the other.
        self.raw_slots = raw_slots or 2*group_size
        self.accepted = torch.ones_like(position, dtype=torch.bool)
        self.conv = {}
        self.recurrent = {}
        self.keys, self.values = {}, {}
        self.raw, self.pooled = {}, {}
        self.track_index = track_index
        if workspace is not None:
            # Warm dense graphs execute serially. Each capacity needs its own
            # contiguous head stride, but the committed state can share storage.
            for i, keys in workspace.keys.items():
                width = keys.size(-1)
                size = 2 * capacity * width
                self.keys[i] = keys.view(-1)[:size].view(1, 2, capacity, width)
                self.values[i] = workspace.values[i].view(-1)[:size].view_as(self.keys[i])
                if track_index:
                    self.raw[i] = workspace.raw[i]
                    self.pooled[i] = workspace.pooled[i][:, :capacity // group_size + 1]
            self.conv, self.recurrent = workspace.conv, workspace.recurrent
            return
        for i, layer in enumerate(prefix.cache.layers):
            if hasattr(layer, "compressed_states"):
                self.keys[i] = layer.keys.new_zeros((1, 2, capacity, layer.keys.size(-1)))
                self.values[i] = torch.zeros_like(self.keys[i])
                if self.track_index:
                    tail = layer.compression_tails["indexer"]
                    self.raw[i] = tail.new_zeros((1,self.raw_slots,tail.size(-1)))
                    pooled = layer.compressed_states["indexer"]
                    # The extra row absorbs writes on steps without a new full group.
                    self.pooled[i] = pooled.new_zeros((1, capacity // group_size + 1, pooled.size(-1)))
            else:
                for idx, value in layer.conv_states.items():
                    if value is not None:
                        self.conv[i, idx] = pad(value, (1, 0))
                state = layer.recurrent_states[0]
                self.recurrent[i] = torch.empty_like(state), torch.empty_like(state)

    def reset(self, prefix):
        self.reset_cache(prefix.cache,prefix.position)

    def reset_cache(self, cache, length):
        self.position.fill_(length)
        self.accepted.fill_(True)
        groups, remainder = divmod(length, self.group_size)
        for i, layer in enumerate(cache.layers):
            if i in self.keys:
                for name in ("keys", "values"):
                    dst = getattr(self, name)[i]
                    qwen4_kv.copy_(dst[:,:,:length], getattr(layer,name))
                    dst[:,:,length:].zero_()
                if self.track_index:
                    self.raw[i].zero_()
                    # Only the unfinished group is read on the next step.
                    start = (length-remainder)%self.raw_slots
                    self.raw[i][:,start:start+remainder].copy_(layer.compression_tails["indexer"][:,:remainder])
                    self.pooled[i][:, :groups].copy_(layer.compressed_states["indexer"][:, :groups])
            else:
                for idx, value in layer.conv_states.items():
                    if value is not None:
                        self.conv[i, idx][..., 1:].copy_(value)
                self.recurrent[i][1].copy_(layer.recurrent_states[0])

    def get_conv_state(self, layer_idx, state_idx=0):
        options = self.conv[layer_idx, state_idx]
        return torch.where(self.accepted, options[..., 1:], options[..., :-1])

    def update_conv_state(self, value, layer_idx, state_idx=0, **kwargs):
        previous = self.get_conv_state(layer_idx, state_idx)
        joined = torch.cat((previous, value), dim=-1)
        options = self.conv[layer_idx, state_idx]
        options.copy_(joined[..., -options.size(-1):])
        return joined

    def get_recurrent_state(self, layer_idx):
        first, last = self.recurrent[layer_idx]
        return torch.where(self.accepted, last, first)

    def is_recording_past(self, layer_idx):
        return True

    def compressed_tail(self, layer, length):
        count = length % self.group_size
        start = (length-count)%self.raw_slots
        tail = self.raw[layer][:,start:start+count]
        return pad(tail, (0, 0, 0, self.group_size-count))


class TargetPairGraph:
    """Verify two positions against a single retained request."""

    def __init__(self, prefix, head, history, *, hc_mix=None, delta_pair=None, moe_pair=None, qsa_decode=None,
                 track_index=True, fuse_residuals=False, share_qsa_projections=False, packed_final=None,
                 workspace=None, graph_pool=None, screen=None, native_ple=False):
        self.screen = screen
        # Use the single-step PLE kernels row by row (ShortDecode.ple_cached), so that
        # each row rounds exactly as an ordinary decode step does.
        self.native_ple = native_ple
        self.hc_mix, self.delta_pair, self.moe_pair = hc_mix, delta_pair, moe_pair
        self.qsa_decode = qsa_decode
        self.share_qsa_projections = share_qsa_projections
        self.packed_final = packed_final
        self.model, self.head, self.ops = prefix.model, head, prefix.ops
        self.residual_norm = None
        if fuse_residuals:
            if any(work is None for work in (hc_mix, delta_pair, moe_pair, qsa_decode)):
                raise ValueError("paired residual fusion requires the native decode path")
            self.residual_norm = self.ops.bind(self.ops.library.qwen4_residual_norm_decode_batch,
                                               6, epsilon=True, count=True)
        self.capacity = prefix.capacity
        self.lock, self.stream = prefix.lock, prefix.stream
        self.attention_blocks = prefix.attention_blocks
        self.sparse = self.capacity > min(block.indexer.token_budget for block in self.attention_blocks)
        if self.sparse and not track_index:
            raise ValueError("sparse two-position verification requires compressed-key state")
        self.delta_blocks = prefix.delta_blocks
        self.ple_blocks = [layer.ple for layer in self.model.layers if layer.ple is not None]
        sizes = {block.indexer.compress_ratio for block in self.attention_blocks}
        if len(sizes) != 1 or min(sizes) < 2 or len(self.ple_blocks) != 1 or prefix.snapshot_rows is None:
            raise ValueError("unsupported Qwen4 two-position cache or missing snapshot kernel")
        self.group_size = sizes.pop()
        if self.capacity < self.group_size:
            raise ValueError("graph capacity must hold at least one QSA group")
        self.resume_rows, self.snapshot_rows = prefix.resume_rows, prefix.snapshot_rows
        device = prefix.device
        with self.lock, torch.xpu.stream(self.stream):
            self._check_prefix(prefix, history)
            data = head if torch.is_tensor(head) else head.scales
            self.slots = torch.arange(self.capacity, device=device)
            self.position = self.slots.new_zeros(1)
            self.offsets = self.slots[:2]
            self.group_offsets = torch.arange(self.group_size, device=device)
            self.ids = self.slots.new_empty((1, 2))
            self.host_ids = torch.empty((1, 2), dtype=torch.long, pin_memory=True)
            self.force_reject = self.slots.new_zeros(1, dtype=torch.bool)
            self.host_reject = torch.empty(1, dtype=torch.bool, pin_memory=True)
            self.staged_reject = None
            self.rope = self.model.rotary_emb(data, self.slots.view(1, 1, -1))
            ple = HostPLE(self.ple_blocks[0].ple_embedding)
            mapped = MappedInputRows(self.model.embed_tokens, ple.table, self.ops)
            self.inputs = StagedInputs(self.model, ple, 2, data, mapped)
            indexer = self.attention_blocks[0].indexer
            # The index query and pooled keys of each row come from the kernel of ordinary
            # sparse decoding (ops.update_sparse_index), so both rows select the same keys.
            # Below the dense budget too: the committed index then equals the one that
            # single-step decoding defers and flushes with the same arithmetic.
            self.native_index = (track_index and getattr(self.ops, "index_update", None) is not None
                                 and self.group_size == 4
                                 and (indexer.index_n_heads, indexer.index_kv_heads, indexer.index_head_dim)
                                 == (4, 1, 128))
            self.cache = PairCache(prefix,self.position,self.capacity,self.group_size,track_index=track_index,
                                   raw_slots=self.group_size if self.native_index else None,
                                   workspace=workspace)
            self._reset(prefix, history)
            self._stage(history + [0, 0], False)
            self._forward()
            self._reset(prefix, history)
            self.graph = torch.xpu.XPUGraph()
            with torch.xpu.graph(self.graph, pool=graph_pool):
                self.results, self.hidden, self.logits = self._forward()
            self.independent_hidden = self.hidden
            self._reset(prefix, history)
            self.stream.synchronize()
            self.failed = False

    def _check_prefix(self, prefix, history):
        if (prefix.model is not self.model or prefix.capacity != self.capacity or prefix.failed
                or len(history) != prefix.position or not 0 < prefix.position <= self.capacity-2):
            raise ValueError("graph needs a usable prefix of the same model and capacity")

    def _reset(self, prefix, history):
        self._check_prefix(prefix, history)
        self.cache.reset(prefix)
        self.length = prefix.position
        self.last_accepted = None

    def reset(self, prefix, history, *, wait=True):
        self._check_prefix(prefix, history)
        self.reset_cache(prefix.cache,prefix.position,wait=wait)

    def reset_cache(self, cache, length, *, wait=True):
        if not 0 < length <= self.capacity-2:
            raise ValueError("verification needs a committed prefix and two free slots")
        with self.lock, torch.xpu.stream(self.stream):
            self.failed = True
            self.cache.reset_cache(cache,length)
            if wait:
                self.stream.synchronize()
            self.length = length
            self.last_accepted = None
            self.failed = False

    def _stage(self, history, force_reject):
        self.inputs.stage(history)
        self.host_ids[0, 0], self.host_ids[0, 1] = history[-2:]
        self.ids.copy_(self.host_ids,non_blocking=True)
        if force_reject!=self.staged_reject:
            self.host_reject[0] = force_reject
            self.force_reject.copy_(self.host_reject,non_blocking=True)
            self.staged_reject = force_reject

    def _ple(self, block, input_ids, cache, **kwargs):
        cache.update_conv_state(input_ids, block.layer_idx, state_idx=2)
        return self.inputs.ple_value

    def _ple_rows(self, block, hidden_states, input_ids, cache, conv_mask=None, **kwargs):
        """The PLE term of both rows with the kernels and row order of ShortDecode.ple_cached.

        Returns gated + conv(normed) for each row; the caller adds it to the layer input, which
        rounds like the fused add of the single step. The convolution reads a copy of the
        retained window, so the cache keeps both outcomes as for the reference path.
        """
        ops = self.ops
        cache.update_conv_state(input_ids, block.layer_idx, state_idx=2)

        def norm(module, v):
            out = torch.empty_like(v)
            ops.hc_norm(v, module.weight, out, eps=module.eps, tokens=1)
            return out
        history = cache.get_conv_state(block.layer_idx, state_idx=1).contiguous()
        terms, normed_rows = [], []
        # -0 is the exact additive identity, so the kernel's fused add returns the term itself.
        minus_zero = torch.full_like(hidden_states[:, :1], -0.0)
        for j in range(2):
            x = hidden_states[:, j:j+1].contiguous()
            value = self.inputs.ple_value[:, j:j+1]
            key = norm(block.norm_key, block.key_proj(value))
            query = norm(block.norm_query, x)
            gated = torch.empty_like(x)
            ops.ple_gate(key, query, block.value_proj(value), ops.sigmoid_lut, gated)
            normed = norm(block.norm_conv, gated)
            term = torch.empty_like(x)
            ops.ple_conv_add(normed, history, block.conv1d.weight, ops.silu_lut, gated, minus_zero, term)
            terms.append(term)
            normed_rows.append(normed)
        cache.update_conv_state(torch.cat(normed_rows, dim=1).transpose(1, 2), block.layer_idx, state_idx=1)
        return torch.cat(terms, dim=1)

    def _delta(self, block, hidden_states, cache, **kwargs):
        if self.delta_pair is not None:
            return self.delta_pair(block, hidden_states, cache)
        return block.long_prompt(hidden_states, cache, resume_rows=self.resume_rows,
                                 snapshot_rows=self.snapshot_rows,
                                 snapshot_state=cache.recurrent[block.original.layer_idx])

    def _attention(self, block, positions, future, group, group_positions, hidden_states,
                   position_embeddings, cache, **kwargs):
        i = block.layer_idx
        kv = cache.keys[i], cache.values[i]
        if self.qsa_decode is None:
            q, gate = self.ops.attention_inputs(block, hidden_states, self.rope, positions, *kv)
        if cache.track_index and self.native_index:
            index_query = torch.cat([self.ops.update_sparse_index(block.indexer, hidden_states[:, j:j+1], self.rope,
                                                                  positions[j:j+1], cache.raw[i], cache.pooled[i])
                                     for j in range(2)], dim=1)
        elif cache.track_index:
            # The dense budget admits every causal key. Only the indexer's retained
            # keys are needed here, using the same group mean, norm and start RoPE.
            indexer = block.indexer
            width = indexer.index_kv_heads * indexer.index_head_dim
            cos, sin = position_embeddings
            if self.sparse:
                index_query, raw_states = project_index(indexer,hidden_states,position_embeddings)
            else:
                raw_key = indexer.index_qk_proj(hidden_states)[..., -width:]
                raw_states = torch.cat((raw_key,cos,sin),dim=-1)
            cache.raw[i].index_copy_(1,positions.remainder(cache.raw_slots),raw_states)
            raw, group_cos, group_sin = cache.raw[i].index_select(1,group_positions.remainder(cache.raw_slots)).split(
                (width, cos.size(-1), sin.size(-1)), dim=-1)
            pooled = indexer.k_layernorm(raw.float().mean(dim=1, keepdim=True).to(raw.dtype))
            pooled = apply_rotary_pos_emb(pooled.unsqueeze(2), cos=group_cos[:, :1], sin=group_sin[:, :1],
                                         unsqueeze_dim=2).squeeze(2)
            cache.pooled[i].index_copy_(1, group, pooled)
        if self.sparse:
            decode = None if self.qsa_decode is None else self.qsa_decode[i]
            if decode is not None:
                q,gate = self.ops.attention_inputs(block,hidden_states,self.rope,positions,*kv,
                                                   decode.decode_q,decode.decode_qkv)
            if (getattr(self.ops,"native_qsa_stage",None)=="weighted"
                    and getattr(self.ops,"native_weighted_pair",None) is not None
                    and self.ops.live_index_pair is not None and self.ops.live_gather_pair is not None
                    and block.indexer.compress_ratio==4 and block.indexer.token_budget==2048):
                mixed = self.ops.sparse_attention_pair(q,*kv,gate,positions,index_query,cache.pooled[i],
                                                       self.capacity,block.scaling)
                return (block.o_proj if decode is None else decode.decode_o)(mixed),None
            # The later row may complete a group that the earlier row cannot
            # see. Each selection uses the causal length of its own position.
            rows = [sparse_decode_values(self.ops,block,q[:,:,j:j+1],gate[:,j:j+1],*kv,index_query[:,j:j+1],
                                         cache.pooled[i],positions[j:j+1],self.capacity) for j in range(2)]
            return (block.o_proj if decode is None else decode.decode_o)(torch.cat(rows,dim=1)),None
        if self.qsa_decode is None:
            return dense_causal_attention(block, q, gate, *kv, future)
        decode = self.qsa_decode[i]
        if self.share_qsa_projections:
            q, gate = self.ops.attention_inputs(block, hidden_states, self.rope, positions, *kv,
                                               decode.decode_q, decode.decode_qkv)
            # Share the weight projections as in independent-request batching.
            # Each attention keeps the one-row dot and weighting order.
            rows = [decode.attend(q[:, :, j:j+1], gate[:, j:j+1], positions[j:j+1], future[j], *kv,
                                  dense_av=False,compatible=self.screen is not None)
                    for j in range(2)]
            return decode.decode_o(torch.cat(rows, dim=1)), None
        rows = [decode(hidden_states[:, j:j+1], positions[j:j+1], self.rope, future[j], state=kv, dense_av=False)
                for j in range(2)]
        return torch.cat(rows, dim=1), None

    def _hc_mix(self, block, hidden):
        mixed, residual, raw_inject = self.hc_mix(block, hidden)
        # Transformers adds the residual with a gate; native decode takes the raw projection.
        return mixed, residual, 2 * torch.sigmoid(raw_inject / block.hc_count)

    def _moe(self, index, hidden):
        return self.moe_pair(index, hidden)

    def _combine_norm(self, block, residual, value, inject):
        combined, norm = torch.empty_like(residual), torch.empty_like(residual)
        self.residual_norm(residual, block.hc_norm.weight, norm, value, inject, combined,
                           eps=block.hc_norm.eps, tokens=2)
        return combined, norm

    def _native_layer(self, index, following, carry, positions, future, group, group_positions,
                      hidden_states, position_embeddings, *, cache, ple_input_ids, **kwargs):
        layer = self.model.layers[index]
        if layer.ple is not None:
            hidden_states = hidden_states + layer.ple(hidden_states, ple_input_ids, cache, conv_mask=None)
        inp, residual, inject = self.hc_mix(layer.attn_hyper_connection, hidden_states, carry[0])
        if hasattr(layer, "linear_attn"):
            value = self._delta(layer.linear_attn, inp, cache)
        else:
            value, _ = self._attention(layer.self_attn, positions, future, group, group_positions,
                                       inp, position_embeddings, cache)
        hidden, norm = self._combine_norm(layer.mlp_hyper_connection, residual, value, inject)
        inp, residual, inject = self.hc_mix(layer.mlp_hyper_connection, hidden, norm)
        value = self.moe_pair(index, inp)
        if following is None:
            if self.packed_final is not None:
                hidden, carry[0] = self._combine_norm(self.model.hyper_connection_mixer, residual, value, inject)
                return hidden
            carry[0] = None
            return self.ops.residual(residual, value, inject)
        if following.ple is not None:
            carry[0] = None
            return self.ops.residual(residual, value, inject)
        hidden, carry[0] = self._combine_norm(following.attn_hyper_connection, residual, value, inject)
        return hidden

    def _winners(self, hidden):
        if self.screen is not None:
            return self.screen.pair_winners(hidden[0]), None
        logits = project_head(hidden, self.head)
        return logits.argmax(-1).reshape(2), logits

    def _forward(self):
        positions = self.position + self.offsets
        future = None if self.sparse else self.slots[None,:]>positions[:,None]
        group = group_positions = None
        if self.cache.track_index:
            complete = (self.position + 2) // self.group_size
            group = (complete - 1).clamp_min(0)
            group_positions = group * self.group_size + self.group_offsets
            group = torch.where(complete > self.position // self.group_size, group, self.capacity // self.group_size)
        with ExitStack() as stack:
            for ple in self.ple_blocks:
                if self.native_ple:
                    stack.enter_context(patch.object(ple, "forward", partial(self._ple_rows, ple)))
                else:
                    stack.enter_context(patch.object(ple.ple_embedding, "forward", partial(self._ple, ple)))
            if self.residual_norm is not None:
                # This state is local to graph construction. At replay the
                # kernels read the previous layer's captured norm buffer.
                carry = [None]
                if self.packed_final is not None:
                    block = self.model.hyper_connection_mixer
                    final = self.ops.bind(self.ops.library.qwen4_hc_final_batch, 5, count=True)
                    def final_mix(x):
                        norm = carry[0]
                        low = silu(block.input_mix_weight_down(norm) * .25)
                        out = x.new_empty((1,2,2048))
                        final(low, self.packed_final, norm, self.ops.sigmoid_lut, out, tokens=2)
                        return out
                    stack.enter_context(patch.object(block, "forward", final_mix))
                layers = list(self.model.layers)
                for i, (layer, following) in enumerate(zip(layers, layers[1:] + [None], strict=True)):
                    fn = partial(self._native_layer, i, following, carry, positions, future, group, group_positions)
                    stack.enter_context(patch.object(layer, "forward", fn))
            else:
                if self.hc_mix is not None:
                    for layer in self.model.layers:
                        for block in (layer.attn_hyper_connection, layer.mlp_hyper_connection):
                            stack.enter_context(patch.object(block, "forward", partial(self._hc_mix, block)))
                if self.moe_pair is not None:
                    for i, layer in enumerate(self.model.layers):
                        stack.enter_context(patch.object(layer.mlp, "forward", partial(self._moe, i)))
                for block in self.attention_blocks:
                    fn = partial(self._attention, block, positions, future, group, group_positions)
                    stack.enter_context(patch.object(block, "forward", fn))
                for block in self.delta_blocks:
                    stack.enter_context(patch.object(block, "forward", partial(self._delta, block)))
            result = self.model(inputs_embeds=self.inputs.embedding, ple_input_ids=self.ids,
                                position_ids=positions.view(1, 2), cache=self.cache, use_cache=True,
                                attention_mask={"indexed_attention": None, "linear_attention": None})
        hidden = result.last_hidden_state
        winners, logits = self._winners(hidden)
        target, bonus = winners.unbind()
        accepted = (target == self.ids[0, 1]) & ~self.force_reject
        self.cache.accepted.copy_(accepted)
        # Later replays choose the retained snapshots using the old decision.
        self.position.add_(1 + accepted.long())
        return torch.stack((accepted.long(), torch.where(accepted, bonus, target))).flatten(), hidden, logits

    def step(self, history, *, force_reject=False):
        with self.lock, torch.xpu.stream(self.stream):
            if self.failed:
                raise RuntimeError("reset the target graph after a failed replay")
            if len(history) != self.length + 2 or self.length + 2 > self.capacity:
                raise ValueError("graph step needs the retained history followed by two input IDs")
            self._stage(history, force_reject)
            self.failed = True
            self.graph.replay()
            accepted, token = self.results.tolist()
            self.hidden = self.independent_hidden
            if hasattr(self,"independent_residual"):
                self.residual = self.independent_residual
            self.length += 1 + accepted
            self.last_accepted = bool(accepted)
            self.failed = False
            return TargetStep(self.last_accepted,token)

    def copy_to_single(self, run, *, prefix_tokens=0, drop=0):
        """Publish committed state; the caller may already own a matching prefix.

        ``drop`` leaves out the last accepted rows of the last step: the request stopped
        before the positions single-step decoding would have consumed."""
        if self.failed or self.last_accepted is None or run.model is not self.model:
            raise ValueError("the target graph has no committed step for this request")
        if not 0 <= drop <= int(self.last_accepted):
            raise ValueError("only accepted rows of the last step can be left out")
        with self.lock, torch.xpu.stream(self.stream):
            length = self.length-drop
            if not 0<=prefix_tokens<=length:
                raise ValueError("commit prefix exceeds the retained target state")
            prefix_groups = prefix_tokens//self.group_size
            for i,attention in run.attention.items():
                attention.keys[:,:,prefix_tokens:length].copy_(self.cache.keys[i][:,:,prefix_tokens:length])
                attention.values[:,:,prefix_tokens:length].copy_(self.cache.values[i][:,:,prefix_tokens:length])
                if hasattr(attention,"pools"):
                    groups = length//self.group_size
                    attention.pools[:,prefix_groups:groups].copy_(self.cache.pooled[i][:,prefix_groups:groups])
                    attention.pools[:,groups:].zero_()
                    attention.tail.copy_(self.cache.compressed_tail(i,length))
                    # Any deferred ordinary rows begin after this exact prefix.
                    attention.indexed_length = length
            accepted = int(self.last_accepted)-drop
            states, journals, lengths = [], [], []
            conv, conv_sources = [], []
            ids, id_sources = [], []
            for i in self.cache.recurrent:
                layer = run.cache.layers[i]
                lengths.append(layer.cumulative_length_linear)
                states.append(layer.recurrent_states[0])
                journals.append(self.cache.recurrent[i][accepted])
                for idx,value in layer.conv_states.items():
                    if value is not None:
                        state = self.cache.conv[i,idx][...,accepted:accepted+value.size(-1)]
                        if value.dtype == torch.int64:
                            ids.append(value)
                            id_sources.append(state)
                        else:
                            conv.append(value)
                            conv_sources.append(state)
            if lengths:
                torch._foreach_copy_(lengths, [(self.position-drop).view_as(lengths[0])]*len(lengths))
                torch._foreach_copy_(states, journals)
            if conv:
                torch._foreach_copy_(conv, conv_sources)
            if ids:
                torch._foreach_copy_(ids, id_sources)
            return self.hidden[:,accepted].clone()


def make_speed_pair(prefix, head, history, run, kernel, *, track_index=False,
                    retain_residual=False, fuse_residuals=False, share_qsa_projections=False,
                    fuse_final=False, workspace=None, graph_pool=None, screen=None):
    from qwen4_mtp_delta import NativeDeltaPair
    from qwen4_mtp_hc import NativeHCMix
    from qwen4_mtp_moe import NativeMoEPair

    residual = []
    with ExitStack() as stack:
        if retain_residual:
            hook = run.model.hyper_connection_mixer.register_forward_pre_hook(
                lambda _module, inputs: residual.append(inputs[0]))
            stack.callback(hook.remove)
        graph = TargetPairGraph(prefix,head,history,hc_mix=NativeHCMix(run.ops,run.ops.library,2),
                               delta_pair=NativeDeltaPair(run.ops,kernel),moe_pair=NativeMoEPair(run,kernel),
                               qsa_decode=run.attention,track_index=track_index,fuse_residuals=fuse_residuals,
                               share_qsa_projections=share_qsa_projections, packed_final=run.ops.hc_up_weights.get(
                                   run.model.hyper_connection_mixer) if fuse_final else None,
                               workspace=workspace,graph_pool=graph_pool,screen=screen,
                               native_ple=bool(getattr(run, "cached_ple_layers", None)))
    if retain_residual:
        graph.residual = graph.independent_residual = residual[-1]
    return graph
