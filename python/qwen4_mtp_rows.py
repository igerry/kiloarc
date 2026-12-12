"""Verify two to four consecutive positions of one request (MTP with several draft tokens).

The rows are the current token followed by K = rows-1 draft tokens. Every row uses the
arithmetic of an ordinary decode step: weight projections and experts run with the
row-invariant kernels of independent-request batching, attention and the PLE run row by
row with the single-step kernels, and the DeltaNet recurrence and convolutions process
the rows in order, keeping the state after every row. Draft j is accepted when it equals
the target's choice after row j-1 and every earlier draft was accepted; the committed
state is the snapshot after the last accepted row.
"""
import ctypes as c
from contextlib import ExitStack
from functools import partial
from unittest.mock import patch

import torch
from torch.nn.functional import pad, silu
from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_rotary_pos_emb

import qwen4_kv
from qwen4_sparse import sparse_decode_values
from qwen4_static import HostPLE, MappedInputRows, StagedInputs, project_head

SUFFIX = {2: "_pair", 3: "_three", 4: "_four"}


class RowsCache:
    """K/V at fixed addresses, the DeltaNet states, and convolution journals.

    ``accepted`` holds the number of drafts accepted by the previous step (0..K); the
    next step's convolution windows start after that row. After a reset it is K, the last row.

    Each DeltaNet state is kept lazily: ``recurrent[i]`` holds the state before the previous
    step, ``packed_prev[i]`` that step's projected rows and ``pending`` how many of them were
    accepted (0 after a reset). The next verification applies them in place before its own
    rows, which it computes without writing any state.
    """

    def __init__(self, prefix, position, capacity, group_size, rows, *, track_index=True, workspace=None,
                 raw_slots=None, kv=None):
        self.position, self.capacity, self.group_size, self.rows = position, capacity, group_size, rows
        self.extra = rows - 1
        # Two groups when every row's raw key is written before pooling (dense); one group,
        # the single-step tail, when the native index update handles the rows in order.
        self.raw_slots = raw_slots or 2 * group_size
        self.accepted = torch.full_like(position, self.extra)
        self.pending = torch.zeros_like(position)
        self.packed = self.packed_cur = self.packed_prev = None
        self.conv, self.recurrent = {}, {}
        self.keys, self.values, self.raw, self.pooled = {}, {}, {}, {}
        self.track_index = track_index
        if workspace is not None:
            # Warm graphs of one request run one at a time; graphs of smaller
            # capacities share the storage of the largest one.
            if (workspace.rows != rows or workspace.track_index != track_index or workspace.capacity < capacity
                    or workspace.raw_slots != self.raw_slots):
                raise ValueError("verification workspace differs in rows, index state or capacity")
            for i, keys in workspace.keys.items():
                width = keys.size(-1)
                size = 2 * capacity * width
                self.keys[i] = keys.view(-1)[:size].view(1, 2, capacity, width)
                self.values[i] = workspace.values[i].view(-1)[:size].view_as(self.keys[i])
                if track_index:
                    self.raw[i] = workspace.raw[i]
                    self.pooled[i] = workspace.pooled[i][:, :capacity // group_size + 1]
            self.conv, self.recurrent = workspace.conv, workspace.recurrent
            self.pending, self.packed = workspace.pending, workspace.packed
            self.packed_cur, self.packed_prev = workspace.packed_cur, workspace.packed_prev
            return
        for i, layer in enumerate(prefix.cache.layers):
            if hasattr(layer, "compressed_states"):
                if kv is not None:
                    # The decoder's own K/V: verification writes each row past the committed
                    # length and reads each row up to its own position, as the decoder does.
                    keys, values = kv[i]
                    shape = (1, 2, capacity, layer.keys.size(-1))
                    if (keys.shape != shape or values.shape != shape or keys.dtype != layer.keys.dtype
                            or values.dtype != layer.values.dtype
                            or not keys.is_contiguous() or not values.is_contiguous()):
                        raise ValueError("the decoder's K/V differ in layout from the verification cache")
                    self.keys[i], self.values[i] = keys, values
                else:
                    self.keys[i] = layer.keys.new_zeros((1, 2, capacity, layer.keys.size(-1)))
                    self.values[i] = torch.zeros_like(self.keys[i])
                if track_index:
                    tail = layer.compression_tails["indexer"]
                    self.raw[i] = tail.new_zeros((1, self.raw_slots, tail.size(-1)))
                    pooled = layer.compressed_states["indexer"]
                    self.pooled[i] = pooled.new_zeros((1, capacity // group_size + 1, pooled.size(-1)))
            else:
                for idx, value in layer.conv_states.items():
                    if value is not None:
                        self.conv[i, idx] = pad(value, (self.extra, 0)).contiguous()
                self.recurrent[i] = torch.empty_like(layer.recurrent_states[0])
        # The fused DeltaNet projection rows ([QKV, Z, alpha, beta], 12352 wide) of this step and
        # the previous one, for every DeltaNet layer: one tensor each, copied in one operation.
        if self.recurrent:
            layers = sorted(self.recurrent)
            state = self.recurrent[layers[0]]
            self.packed = state.new_empty((2, len(layers), 1, rows, 12352), dtype=torch.bfloat16)
            self.packed_cur = {i: self.packed[0, k] for k, i in enumerate(layers)}
            self.packed_prev = {i: self.packed[1, k] for k, i in enumerate(layers)}

    def reset_cache(self, cache, length):
        self.position.fill_(length)
        self.accepted.fill_(self.extra)
        self.pending.zero_()
        groups, remainder = divmod(length, self.group_size)
        for i, layer in enumerate(cache.layers):
            if i in self.keys:
                for name in ("keys", "values"):
                    dst, src = getattr(self, name)[i], getattr(layer, name)
                    if src.data_ptr() == dst.data_ptr():
                        # Shared with the decoder: the committed rows are already in place.
                        continue
                    qwen4_kv.copy_(dst[:, :, :length], src)
                    dst[:, :, length:].zero_()
                if self.track_index:
                    self.raw[i].zero_()
                    start = (length - remainder) % self.raw_slots
                    self.raw[i][:, start:start + remainder].copy_(layer.compression_tails["indexer"][:, :remainder])
                    self.pooled[i][:, :groups].copy_(layer.compressed_states["indexer"][:, :groups])
            else:
                for idx, value in layer.conv_states.items():
                    if value is not None:
                        self.conv[i, idx][..., self.extra:].copy_(value)
                self.recurrent[i].copy_(layer.recurrent_states[0])

    def window(self, options, width):
        # Window starting at journal tap `accepted` (device-side choice).
        return options.unfold(-1, width, 1).index_select(-2, self.accepted).squeeze(-2)

    def get_conv_state(self, layer_idx, state_idx=0):
        options = self.conv[layer_idx, state_idx]
        return self.window(options, options.size(-1) - self.extra)

    def update_conv_state(self, value, layer_idx, state_idx=0, **kwargs):
        previous = self.get_conv_state(layer_idx, state_idx)
        joined = torch.cat((previous, value), dim=-1)
        options = self.conv[layer_idx, state_idx]
        options.copy_(joined[..., -options.size(-1):])
        return joined

    def get_recurrent_state(self, layer_idx):
        raise NotImplementedError("verification states are lazy; NativeRowsDelta reads them")

    def commit_rows(self, accepted):
        """After a verification: its accepted rows become the pending rows of the next one."""
        if self.packed is not None:
            self.pending.copy_(accepted + 1)
            # A kernel, not a device memcpy: graph replay of a large memcpy between expandable-segment
            # allocations crashed the host on the B70.
            torch.bitwise_or(self.packed[0].view(torch.int16), 0, out=self.packed[1].view(torch.int16))

    def is_recording_past(self, layer_idx):
        return True

    def compressed_tail(self, layer, length):
        count = length % self.group_size
        start = (length - count) % self.raw_slots
        return pad(self.raw[layer][:, start:start + count], (0, 0, 0, self.group_size - count))


class NativeRowsHC:
    """HC mixing for R rows with the batched-decode kernels."""

    def __init__(self, ops, rows):
        lib = ops.library
        self.ops, self.rows = ops, rows
        self.down = ops.bind(getattr(lib, "qwen4_w8_hc_down_staged" + SUFFIX[rows]), 8)
        self.up = ops.bind(getattr(lib, "qwen4_w8_hc_up_mix_g32" + SUFFIX[rows]), 6)
        self.norm = ops.bind(lib.qwen4_hc_norm_decode_batch, 3, epsilon=True, count=True)

    def __call__(self, block, x, norm=None):
        if norm is None:
            norm = torch.empty_like(x)
            self.norm(x, block.hc_norm.weight, norm, eps=block.hc_norm.eps, tokens=self.rows)
        low = x.new_empty((1, self.rows, 256))
        inject = x.new_empty((1, self.rows, 4))
        mixed = x.new_empty((1, self.rows, 2048))
        dots = x.new_empty((self.rows, 65536), dtype=torch.float32)
        down, up = block.input_mix_weight_down, block.input_mix_weight_up
        self.down(norm, down.data, down.scales, block.block_inject_weight.weight, self.ops.silu_quarter,
                  dots, low, inject)
        self.up(low, up.data, up.scales, norm, self.ops.sigmoid_lut, mixed)
        return mixed, x, inject


class NativeRowsMoE:
    def __init__(self, run, rows):
        self.ops, self.layers, self.rows = run.ops, run.mlp, rows
        lib = self.ops.library
        route = lib.qwen4_route_with_shared_gate_batch
        route.argtypes, route.restype = self.ops.route_with_gate.argtypes, c.c_int
        self.route = route
        experts = next(iter(self.layers.values())).block.experts
        self.gate = self.ops.bind(experts.kernel(lib, "qwen4_gate_xmx_shared_down" + SUFFIX[rows]), 8)
        self.finish = self.ops.bind(experts.kernel(lib, "qwen4_down_xmx_bf16"), 8, count=True)

    def __call__(self, index, x):
        rows = self.rows
        control = self.layers[index]
        x = x.reshape(rows, 2048).contiguous()
        router, gate, up = control.packed(x).split((256, 512, 512), dim=-1)
        scalar = x.new_empty((rows, 1))
        weights, ids, active = self.ops.shared_inputs(router, gate, up, control.block.gate.norm_topk_prob,
                                                      scalar=(x, control.scalar_weight, scalar),
                                                      scalar_launch=self.route)
        expert, down = control.block.experts, control.combined_shared_down
        act, shared, out = x.new_empty((rows, 8, 512)), torch.empty_like(x), torch.empty_like(x)
        self.gate(x, ids, expert.gate_packets, act, active, down.data, down.scales, shared)
        self.finish(ids, weights, expert.down_packets, act, out, shared, scalar, self.ops.sigmoid_lut, tokens=rows)
        return out.view(1, rows, 2048)


class NativeRowsDelta:
    def __init__(self, ops, rows):
        self.ops, self.rows = ops, rows
        lib = ops.library
        self.project = lib.qwen4_w8_project_conv_rows
        self.project.argtypes = [c.c_void_p] * 9 + [c.c_size_t, c.c_char_p, c.c_size_t]
        self.project.restype = c.c_int
        self.update = lib.qwen4_delta_step_rows_lazy
        self.update.argtypes = [c.c_void_p] * 8 + [c.c_size_t, c.c_char_p, c.c_size_t]
        self.update.restype = c.c_int
        self.flush_rows = lib.qwen4_delta_flush_rows
        self.flush_rows.argtypes = [c.c_void_p] * 6 + [c.c_char_p, c.c_size_t]
        self.flush_rows.restype = c.c_int
        self.blocks = {}

    def flush(self, cache, count):
        """Apply the first ``count`` (device tensor) pending rows to every state in place."""
        error = c.create_string_buffer(256)
        queue = torch.xpu.current_stream(count.device).sycl_queue
        for idx, state in cache.recurrent.items():
            block = self.blocks[idx]
            if self.flush_rows(queue, cache.packed_prev[idx].data_ptr(), block.A_log.data_ptr(),
                               block.dt_bias.data_ptr(), count.data_ptr(), state.data_ptr(), error, len(error)):
                raise RuntimeError(error.value.decode())
        cache.pending.zero_()

    def __call__(self, delta, x, cache):
        rows = self.rows
        block = delta.original
        idx = block.layer_idx
        proj = delta.packed_in
        journal = cache.conv[idx, 0]
        self.blocks[idx] = block
        if proj.out_features != 12352:
            raise ValueError("unexpected DeltaNet projection width")
        packed = cache.packed_cur[idx]
        result = x.new_empty((1, rows, 4096))
        norm = torch.empty_like(result)
        error = c.create_string_buffer(256)
        queue = torch.xpu.current_stream(x.device).sycl_queue
        if self.project(queue, proj.data.data_ptr(), proj.scales.data_ptr(), x.contiguous().data_ptr(),
                        journal.data_ptr(), block.conv1d.weight.data_ptr(), self.ops.conv_silu.data_ptr(),
                        cache.accepted.data_ptr(), packed.data_ptr(), rows, error, len(error)):
            raise RuntimeError(error.value.decode())
        if self.update(queue, packed.data_ptr(), cache.packed_prev[idx].data_ptr(), block.A_log.data_ptr(),
                       block.dt_bias.data_ptr(), cache.pending.data_ptr(), cache.recurrent[idx].data_ptr(),
                       result.data_ptr(), rows, error, len(error)):
            raise RuntimeError(error.value.decode())
        gate = packed[:, :, 8192:12288].contiguous()
        self.ops.prompt_delta_norm(result, gate, block.norm.weight, norm, eps=block.norm.variance_epsilon,
                                   tokens=rows)
        return delta.packed_out(norm)


class TargetRowsGraph:
    """Verify R = K+1 positions of a retained request."""

    # Attention for all rows in one submission per stage, sparse and dense tier (row arithmetic unchanged).
    batch_sparse = True
    batch_dense = True

    def __init__(self, prefix, head, history, run, rows, *, track_index=True, workspace=None, graph_pool=None,
                 kv=None):
        if rows not in SUFFIX:
            raise ValueError("verification takes two to four rows")
        self.rows = rows
        self.model, self.head, self.ops = prefix.model, head, prefix.ops
        self.capacity = prefix.capacity
        self.lock, self.stream = prefix.lock, prefix.stream
        self.attention_blocks = prefix.attention_blocks
        self.sparse = self.capacity > min(block.indexer.token_budget for block in self.attention_blocks)
        self.delta_blocks = prefix.delta_blocks
        self.ple_blocks = [layer.ple for layer in self.model.layers if layer.ple is not None]
        sizes = {block.indexer.compress_ratio for block in self.attention_blocks}
        if len(sizes) != 1 or min(sizes) < 2 or len(self.ple_blocks) != 1:
            raise ValueError("unsupported Qwen4 cache layout")
        self.group_size = sizes.pop()
        ops = self.ops
        indexer = self.attention_blocks[0].indexer
        # Each row updates the compressed index with the kernel of single-step decoding, also
        # below the dense budget: the committed index then equals the one that single-step
        # decoding defers and flushes with the same arithmetic.
        self.native_index = (track_index and getattr(ops, "index_update", None) is not None
                             and self.group_size == 4
                             and (indexer.index_n_heads, indexer.index_kv_heads, indexer.index_head_dim)
                             == (4, 1, 128))
        if self.sparse and not self.native_index:
            raise ValueError("sparse multi-row verification needs the native index update")
        if not (hasattr(ops.library, "qwen4_delta_step_rows_lazy") and hasattr(ops.library, "qwen4_hc_final_batch")
                and getattr(run, "cached_ple_layers", None) and getattr(ops, "invariant_qsa", None) is not None):
            raise ValueError("multi-row verification needs the native decode kernels")
        self.qsa_decode = run.attention
        self.hc = NativeRowsHC(ops, rows)
        self.moe = NativeRowsMoE(run, rows)
        self.delta = NativeRowsDelta(ops, rows)
        self.residual_norm = ops.bind(ops.library.qwen4_residual_norm_decode_batch, 6, epsilon=True, count=True)
        self.final = ops.bind(ops.library.qwen4_hc_final_batch, 5, count=True)
        self.packed_final = ops.hc_up_weights.get(self.model.hyper_connection_mixer)
        if self.packed_final is None:
            raise ValueError("multi-row verification needs the packed final HC weights")
        device = prefix.device
        with self.lock, torch.xpu.stream(self.stream):
            self._check_prefix(prefix, history)
            data = head if torch.is_tensor(head) else head.scales
            self.slots = torch.arange(self.capacity, device=device)
            self.position = self.slots.new_zeros(1)
            self.offsets = self.slots[:rows]
            self.group_offsets = torch.arange(self.group_size, device=device)
            self.ids = self.slots.new_empty((1, rows))
            self.host_ids = torch.empty((1, rows), dtype=torch.long, pin_memory=True)
            self.force_reject = self.slots.new_zeros(1, dtype=torch.bool)
            self.host_reject = torch.empty(1, dtype=torch.bool, pin_memory=True)
            self.staged_reject = None
            self.rope_input, self.rope_delta = data, 0
            self.rope = self.model.rotary_emb(data, self.slots.view(1, 1, -1))
            ple = HostPLE(self.ple_blocks[0].ple_embedding)
            mapped = MappedInputRows(self.model.embed_tokens, ple.table, ops)
            self.inputs = StagedInputs(self.model, ple, rows, data, mapped)
            self.cache = RowsCache(prefix, self.position, self.capacity, self.group_size, rows,
                                   track_index=track_index, workspace=workspace,
                                   raw_slots=self.group_size if self.native_index else None, kv=kv)
            self.saved_tails = {}
            self.winners = self.slots.new_zeros(rows)
            self.uniforms = torch.zeros(rows, dtype=torch.float32, device=device)
            self.host_uniforms = torch.empty(rows, dtype=torch.float32, pin_memory=True)
            self.samplers = {}
            residual = []
            hook = self.model.hyper_connection_mixer.register_forward_pre_hook(
                lambda _module, inputs: residual.append(inputs[0]))
            try:
                self._reset(prefix, history)
                self._stage(history + [0] * rows, False)
                self._forward()
                self._decide()
                self._reset(prefix, history)
                self.graph = torch.xpu.XPUGraph()
                with torch.xpu.graph(self.graph, pool=graph_pool):
                    self.hidden, self.logits = self._forward()
                self.decision = torch.xpu.XPUGraph()
                with torch.xpu.graph(self.decision):
                    self.results = self._decide()
            finally:
                hook.remove()
            self.residual = residual[-1]
            self._reset(prefix, history)
            self.stream.synchronize()
            self.failed = False

    def _check_prefix(self, prefix, history):
        if (prefix.model is not self.model or prefix.capacity != self.capacity or prefix.failed
                or len(history) != prefix.position or not 0 < prefix.position <= self.capacity - self.rows):
            raise ValueError("graph needs a usable prefix of the same model and capacity")

    def _reset(self, prefix, history):
        self._check_prefix(prefix, history)
        self.cache.reset_cache(prefix.cache, prefix.position)
        self.length = prefix.position
        self.last_accepted = None

    def reset(self, prefix, history, *, wait=True):
        self._check_prefix(prefix, history)
        self.reset_cache(prefix.cache, prefix.position, wait=wait)

    def reset_cache(self, cache, length, *, wait=True):
        if not 0 < length <= self.capacity - self.rows:
            raise ValueError("verification needs a committed prefix and free slots for every row")
        with self.lock, torch.xpu.stream(self.stream):
            self.failed = True
            self.cache.reset_cache(cache, length)
            if wait:
                self.stream.synchronize()
            self.length = length
            self.last_accepted = None
            self.failed = False

    def set_rope_delta(self, delta):
        """Decode positions of a request with images are offset by the image's M-RoPE delta."""
        if delta == self.rope_delta:
            return
        with self.lock, torch.xpu.stream(self.stream):
            positions = (self.slots + delta).view(1, 1, -1)
            for dst, src in zip(self.rope, self.model.rotary_emb(self.rope_input, positions), strict=True):
                dst.copy_(src)
        self.rope_delta = delta

    def _stage(self, history, force_reject):
        self.inputs.stage(history)
        for j, token in enumerate(history[-self.rows:]):
            self.host_ids[0, j] = token
        self.ids.copy_(self.host_ids, non_blocking=True)
        if force_reject != self.staged_reject:
            self.host_reject[0] = force_reject
            self.force_reject.copy_(self.host_reject, non_blocking=True)
            self.staged_reject = force_reject

    def _ple_rows(self, block, hidden_states, input_ids, cache, conv_mask=None, **kwargs):
        """Each row's PLE term with the kernels and order of ShortDecode.ple_cached."""
        ops = self.ops
        cache.update_conv_state(input_ids, block.layer_idx, state_idx=2)

        def norm(module, v):
            out = torch.empty_like(v)
            ops.hc_norm(v, module.weight, out, eps=module.eps, tokens=1)
            return out
        history = cache.get_conv_state(block.layer_idx, state_idx=1).contiguous()
        if ops.ple_rows is not None:
            # All rows per launch; the row kernels keep each row's single-row arithmetic, and the
            # W8 projections are row-invariant.
            gate_rows, conv_rows, norm_rows = ops.ple_rows
            rows = self.rows

            def norm_all(module, v):
                out = torch.empty_like(v)
                norm_rows(v, module.weight, out, eps=module.eps, tokens=rows)
                return out
            x = hidden_states.contiguous()
            value = self.inputs.ple_value[:, :rows].contiguous()
            key = norm_all(block.norm_key, block.key_proj(value))
            query = norm_all(block.norm_query, x)
            gated = torch.empty_like(x)
            gate_rows(key, query, block.value_proj(value), ops.sigmoid_lut, gated, tokens=rows)
            normed = norm_all(block.norm_conv, gated)
            terms = torch.empty_like(x)
            conv_rows(normed, history, block.conv1d.weight, ops.silu_lut, gated,
                      torch.full_like(x, -0.0), terms, tokens=rows)
            cache.update_conv_state(normed.transpose(1, 2), block.layer_idx, state_idx=1)
            return terms
        terms, normed_rows = [], []
        minus_zero = torch.full_like(hidden_states[:, :1], -0.0)
        for j in range(self.rows):
            x = hidden_states[:, j:j + 1].contiguous()
            value = self.inputs.ple_value[:, j:j + 1]
            key = norm(block.norm_key, block.key_proj(value))
            query = norm(block.norm_query, x)
            gated = torch.empty_like(x)
            ops.ple_gate(key, query, block.value_proj(value), ops.sigmoid_lut, gated)
            normed = norm(block.norm_conv, gated)
            term = torch.empty_like(x)
            ops.ple_conv_add(normed, history, block.conv1d.weight, ops.silu_lut, gated, minus_zero, term)
            terms.append(term)
            # The kernel shifts this row into the copied window for the next row.
            normed_rows.append(normed)
        cache.update_conv_state(torch.cat(normed_rows, dim=1).transpose(1, 2), block.layer_idx, state_idx=1)
        return torch.cat(terms, dim=1)

    def _attention(self, block, positions, future, group, group_positions, hidden_states, cache):
        i = block.layer_idx
        kv = cache.keys[i], cache.values[i]
        decode = self.qsa_decode[i]
        if self.sparse:
            return self._sparse_attention(block, decode, positions, hidden_states, cache)
        if self.native_index:
            self._update_index(block, positions, hidden_states, cache)
        elif cache.track_index:
            indexer = block.indexer
            width = indexer.index_kv_heads * indexer.index_head_dim
            cos, sin = (part.index_select(1, positions) for part in self.rope)
            raw_key = indexer.index_qk_proj(hidden_states)[..., -width:]
            raw_states = torch.cat((raw_key, cos, sin), dim=-1)
            cache.raw[i].index_copy_(1, positions.remainder(cache.raw_slots), raw_states)
            raw, group_cos, group_sin = cache.raw[i].index_select(1, group_positions.remainder(cache.raw_slots)).split(
                (width, cos.size(-1), sin.size(-1)), dim=-1)
            pooled = indexer.k_layernorm(raw.float().mean(dim=1, keepdim=True).to(raw.dtype))
            pooled = apply_rotary_pos_emb(pooled.unsqueeze(2), cos=group_cos[:, :1], sin=group_sin[:, :1],
                                         unsqueeze_dim=2).squeeze(2)
            cache.pooled[i].index_copy_(1, group, pooled)
        q, gate = self.ops.attention_inputs(block, hidden_states, self.rope, positions, *kv,
                                           decode.decode_q, decode.decode_qkv)
        if self._batched_dense():
            # Each row's K/V is written above; each row reads up to its own position,
            # with the arithmetic of single-step decoding, in one submission per stage.
            value = self.ops.dense_attention_rows(q, *kv, gate, positions, future.size(1), block.scaling)
            return decode.decode_o(value)
        rows = [decode.attend(q[:, :, j:j + 1], gate[:, j:j + 1], positions[j:j + 1], future[j], *kv,
                              dense_av=False, compatible=False)
                for j in range(self.rows)]
        return decode.decode_o(torch.cat(rows, dim=1))

    def _batched_dense(self):
        # The rows take the path single-step decoding takes (invariant attention) only.
        return (self.batch_dense and 2 <= self.rows <= 4 and getattr(self.ops, "dense_rows_ready", False)
                and getattr(self.ops, "invariant_qsa", None) is not None
                and getattr(self.ops, "sigmoid_lut", None) is not None)

    def _update_index(self, block, positions, hidden_states, cache):
        """Update the compressed index row by row as single-step decoding does; returns each
        row's index query."""
        i = block.layer_idx
        tail, pools = cache.raw[i], cache.pooled[i]
        # The tail keeps one slot per position modulo the group size, so a rejected row can
        # overwrite a committed position's slot; the step restores those slots afterwards.
        self.saved_tails[i] = tail.clone()
        return [self.ops.update_sparse_index(block.indexer, hidden_states[:, j:j + 1], self.rope,
                                             positions[j:j + 1], tail, pools)
                for j in range(self.rows)]

    def _sparse_attention(self, block, decode, positions, hidden_states, cache):
        """Each row as in single-step sparse decoding: update the compressed index with the
        row, then select and attend by the row's own causal length."""
        i = block.layer_idx
        kv = cache.keys[i], cache.values[i]
        pools = cache.pooled[i]
        q, gate = self.ops.attention_inputs(block, hidden_states, self.rope, positions, *kv,
                                           decode.decode_q, decode.decode_qkv)
        queries = self._update_index(block, positions, hidden_states, cache)
        if self._batched_sparse(block, queries, pools):
            # Every row's index is updated first; each row selects only the groups its
            # own causal length completes, so one submission per stage serves all rows.
            value = self.ops.sparse_attention_rows(q, *kv, gate, positions, torch.cat(queries, dim=1),
                                                   pools, self.capacity, block.scaling)
            return decode.decode_o(value)
        rows = [sparse_decode_values(self.ops, block, q[:, :, j:j + 1], gate[:, j:j + 1], *kv, queries[j],
                                     pools, positions[j:j + 1], self.capacity)
                for j in range(self.rows)]
        return decode.decode_o(torch.cat(rows, dim=1))

    def _batched_sparse(self, block, queries, pools):
        indexer = block.indexer
        return (self.batch_sparse and getattr(self.ops, "sparse_rows_ready", False) and 2 <= self.rows <= 4
                and self.capacity > indexer.token_budget and indexer.compress_ratio == 4
                and indexer.token_budget == 2048
                and all(query.shape == (1, 1, 4, 128) and query.dtype == torch.bfloat16 for query in queries)
                and pools.dtype == torch.bfloat16)

    def _restore_tails(self, positions, accepted):
        written = (positions.remainder(self.group_size)[:, None] == self.group_offsets[None, :])
        kept = (written & (self.offsets <= accepted)[:, None]).any(0).view(1, -1, 1)
        for i, saved in self.saved_tails.items():
            tail = self.cache.raw[i]
            tail.copy_(torch.where(kept, tail, saved))

    def _combine_norm(self, block, residual, value, inject):
        combined, norm = torch.empty_like(residual), torch.empty_like(residual)
        self.residual_norm(residual, block.hc_norm.weight, norm, value, inject, combined,
                           eps=block.hc_norm.eps, tokens=self.rows)
        return combined, norm

    def _layer(self, index, following, carry, positions, future, group, group_positions,
               hidden_states, position_embeddings, *, cache, ple_input_ids, **kwargs):
        layer = self.model.layers[index]
        if layer.ple is not None:
            hidden_states = hidden_states + layer.ple(hidden_states, ple_input_ids, cache, conv_mask=None)
        inp, residual, inject = self.hc(layer.attn_hyper_connection, hidden_states, carry[0])
        if hasattr(layer, "linear_attn"):
            value = self.delta(layer.linear_attn, inp, cache)
        else:
            value = self._attention(layer.self_attn, positions, future, group, group_positions, inp, cache)
        hidden, norm = self._combine_norm(layer.mlp_hyper_connection, residual, value, inject)
        inp, residual, inject = self.hc(layer.mlp_hyper_connection, hidden, norm)
        value = self.moe(index, inp)
        if following is None:
            hidden, carry[0] = self._combine_norm(self.model.hyper_connection_mixer, residual, value, inject)
            return hidden
        if following.ple is not None:
            carry[0] = None
            return self.ops.residual(residual, value, inject)
        hidden, carry[0] = self._combine_norm(following.attn_hyper_connection, residual, value, inject)
        return hidden

    def _forward(self):
        rows = self.rows
        positions = self.position + self.offsets
        future = self.slots[None, :] > positions[:, None]
        group = group_positions = None
        if self.cache.track_index and not self.native_index:
            complete = (self.position + rows) // self.group_size
            group = (complete - 1).clamp_min(0)
            group_positions = group * self.group_size + self.group_offsets
            group = torch.where(complete > self.position // self.group_size, group, self.capacity // self.group_size)
        carry = [None]
        with ExitStack() as stack:
            for ple in self.ple_blocks:
                stack.enter_context(patch.object(ple, "forward", partial(self._ple_rows, ple)))
            block = self.model.hyper_connection_mixer

            def final_mix(x):
                norm = carry[0]
                low = silu(block.input_mix_weight_down(norm) * .25)
                out = x.new_empty((1, rows, 2048))
                self.final(low, self.packed_final, norm, self.ops.sigmoid_lut, out, tokens=rows)
                return out
            stack.enter_context(patch.object(block, "forward", final_mix))
            layers = list(self.model.layers)
            for i, (layer, following) in enumerate(zip(layers, layers[1:] + [None], strict=True)):
                fn = partial(self._layer, i, following, carry, positions, future, group, group_positions)
                stack.enter_context(patch.object(layer, "forward", fn))
            result = self.model(inputs_embeds=self.inputs.embedding, ple_input_ids=self.ids,
                                position_ids=positions.view(1, rows), cache=self.cache, use_cache=True,
                                attention_mask={"indexed_attention": None, "linear_attention": None})
        hidden = result.last_hidden_state
        logits = project_head(hidden, self.head).reshape(rows, -1)
        self.winners.copy_(logits.argmax(-1))
        return hidden, logits

    def _decide(self):
        """Accept the drafts that equal the target's choices up to the first difference,
        and commit the state after the last accepted row."""
        positions = self.position + self.offsets
        winners = self.winners
        matches = (self.ids[0, 1:] == winners[:-1]) & ~self.force_reject
        accepted = matches.long().cumprod(0).sum().reshape(1)
        if self.native_index:
            self._restore_tails(positions, accepted)
        self.cache.accepted.copy_(accepted)
        self.cache.commit_rows(accepted)
        self.position.add_(1 + accepted)
        token = winners.index_select(0, accepted)
        return torch.cat((accepted, token))

    def _sampler(self, sampling, small_sampler):
        """A graph that replaces the greedy choices by each row's sample, drawn with the
        request's settings and the uniform number of that position."""
        key = (sampling.temperature, sampling.top_k, sampling.top_p, small_sampler is not None)
        graph = self.samplers.get(key)
        if graph is None:
            def sample():
                self.winners.copy_(torch.stack([
                    sampling.select(self.logits[j], self.uniforms[j:j + 1], small_sampler=small_sampler).reshape(())
                    for j in range(self.rows)]))
            sample()
            graph = torch.xpu.XPUGraph()
            with torch.xpu.graph(graph):
                sample()
            if len(self.samplers) >= 4:
                self.samplers.pop(next(iter(self.samplers)))
            self.samplers[key] = graph
        return graph

    def step(self, history, *, force_reject=False, sampling=None, uniforms=None, small_sampler=None):
        """history: committed IDs, then the current token and K drafts; ``uniforms`` gives each
        row's draw when ``sampling`` samples. Returns (accepted drafts, next token)."""
        with self.lock, torch.xpu.stream(self.stream):
            if self.failed:
                raise RuntimeError("reset the target graph after a failed replay")
            if len(history) != self.length + self.rows or self.length + self.rows > self.capacity:
                raise ValueError("graph step needs the retained history followed by every row's input ID")
            sampled = sampling is not None and not sampling.greedy
            if sampled and len(uniforms) != self.rows:
                raise ValueError("a sampled step needs one uniform number per row")
            self._stage(history, force_reject)
            self.failed = True
            self.graph.replay()
            if sampled:
                self.host_uniforms.copy_(torch.tensor(uniforms, dtype=torch.float32))
                self.uniforms.copy_(self.host_uniforms, non_blocking=True)
                self._sampler(sampling, small_sampler).replay()
            self.decision.replay()
            accepted, token = self.results.tolist()
            self.length += 1 + accepted
            self.last_accepted = accepted
            self.failed = False
            return accepted, token

    def copy_to_single(self, run, *, prefix_tokens=0, drop=0):
        """Publish the committed state to the single-step decoder.

        ``drop`` leaves out the last accepted rows of the last step: the request stopped
        before the positions single-step decoding would have consumed."""
        if self.failed or self.last_accepted is None or run.model is not self.model:
            raise ValueError("the target graph has no committed step for this request")
        if not 0 <= drop <= self.last_accepted:
            raise ValueError("only accepted rows of the last step can be left out")
        with self.lock, torch.xpu.stream(self.stream):
            length = self.length - drop
            if drop and self.native_index:
                # Restore the tail slots that the left-out rows wrote.
                start = self.length - 1 - self.last_accepted
                kept = torch.full((1,), self.last_accepted - drop, dtype=torch.long, device=self.slots.device)
                self._restore_tails(self.offsets + start, kept)
            prefix_groups = prefix_tokens // self.group_size
            for i, attention in run.attention.items():
                if attention.keys.data_ptr() != self.cache.keys[i].data_ptr():
                    attention.keys[:, :, prefix_tokens:length].copy_(self.cache.keys[i][:, :, prefix_tokens:length])
                if attention.values.data_ptr() != self.cache.values[i].data_ptr():
                    attention.values[:, :, prefix_tokens:length].copy_(
                        self.cache.values[i][:, :, prefix_tokens:length])
                if hasattr(attention, "pools"):
                    groups = length // self.group_size
                    attention.pools[:, prefix_groups:groups].copy_(self.cache.pooled[i][:, prefix_groups:groups])
                    attention.pools[:, groups:].zero_()
                    attention.tail.copy_(self.cache.compressed_tail(i, length))
                    attention.indexed_length = length
            accepted = self.last_accepted - drop
            # The states hold the state before the last step: apply its rows up to the last kept one.
            # pending is 0 once flushed, so publishing twice applies nothing twice.
            self.delta.flush(self.cache, (self.cache.pending - drop).clamp_(min=0))
            for i, state in self.cache.recurrent.items():
                layer = run.cache.layers[i]
                layer.cumulative_length_linear.copy_((self.position - drop).view_as(layer.cumulative_length_linear))
                layer.recurrent_states[0].copy_(state)
                for idx, value in layer.conv_states.items():
                    if value is not None:
                        value.copy_(self.cache.conv[i, idx][..., accepted:accepted + value.size(-1)])
            return self.hidden[:, accepted].clone()
