"""Replace the single-token DeltaNet step of the 35B text model with one Xe2 recurrence."""
import ctypes as c

import torch
from torch import nn
from qwen4_dense_w8 import W8Linear
from torch.nn import functional as F
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    causal_conv1d_fn, causal_conv1d_forward, l2norm,
)

# Smallest prompt piece for the chunked DeltaNet recurrence (0 turns it off).
CHUNK_ROWS = 64


def initial_delta_chunk(q, k, v, decay, beta, future):
    """One short chunk starting with zero recurrent state."""
    n = q.size(1)
    def key_heads(t):
        return t.reshape(1, n, 16, 128).transpose(1, 2).repeat_interleave(2, dim=1).float()
    q = l2norm(key_heads(q)) * (128 ** -.5)
    k = l2norm(key_heads(k))
    v = v.reshape(1, n, 32, 128).transpose(1, 2).float()
    beta = beta.transpose(1, 2).float().unsqueeze(-1)
    log_decay = decay.transpose(1, 2).cumsum(dim=-1)
    pairwise = (log_decay.unsqueeze(-1) - log_decay.unsqueeze(-2)).masked_fill(future, float("-inf")).exp()
    transposed = k.transpose(-1, -2)
    system = ((k * beta) @ transposed) * pairwise
    values = torch.linalg.solve_triangular(system, v * beta, upper=False, unitriangular=True)
    output = (((q @ transposed) * pairwise) @ values).transpose(1, 2)
    last_keys = k * (log_decay[..., -1:] - log_decay).exp().unsqueeze(-1)
    return output, last_keys.transpose(-1, -2) @ values

class DecodeDelta(nn.Module):
    def __init__(self, block, launch, ops, block_gemv=None, w8=None, fixed_stride=False, prompt_rows=None):
        super().__init__()
        self.original, self.launch, self.ops = block, launch, ops
        self.prompt_rows = prompt_rows
        self.chunk_rows = CHUNK_ROWS
        self.prompt_min = 64
        self.long_prompt_calls = 0
        projections = (block.in_proj_qkv, block.in_proj_z, block.in_proj_a, block.in_proj_b)
        self.widths = [p.out_features for p in projections]
        if self.widths != [8192, 4096, 32, 32] or any(p.bias is not None for p in projections):
            raise ValueError("unsupported grouped DeltaNet layout")
        self.packed_in = self.packed_out = None
        self.fused_conv = None
        if w8 is not None:
            self.packed_in = W8Linear.join(projections)
            if ops is not None and (self.packed_in.out_features, self.packed_in.in_features,
                                    self.packed_in.scales.size(1)) == (12352,2048,64):
                self.fused_conv = ops.bind(ops.library.qwen4_w8_project_conv,8)
                if not hasattr(ops, "conv_silu"):
                    ops.conv_silu = self.packed_in.scales.new_empty(65536)
                    ops.bind(ops.library.qwen4_conv_silu_table,1)(ops.conv_silu)
            start = 0
            for name, width in zip(("in_proj_qkv","in_proj_z","in_proj_a","in_proj_b"),self.widths):
                setattr(block,name,self.packed_in.rows_view(start,start+width))
                start += width
            self.packed_out = block.out_proj
        elif block_gemv is None:
            self.register_buffer("merged", torch.cat([p.weight for p in projections]), persistent=False)
        else:
            from qwen4_bf16 import BlockLinear
            self.packed_in = BlockLinear(torch.cat([p.weight for p in projections]), block_gemv, fixed_stride)
            self.packed_out = (block.out_proj if hasattr(block.out_proj, "scales") else
                               BlockLinear(block.out_proj.weight, block_gemv, fixed_stride))
        self.merge_long_prompt = isinstance(self.packed_in, W8Linear) and hasattr(self.packed_in.launch, "packed_prompt")

    def prompt(self, x, cache, future):
        block = self.original
        n = x.size(1)
        merged_prompt = hasattr(block.in_proj_qkv,"scales")
        if merged_prompt:
            qkv, z, alpha, beta_logits = self.packed_in(x).split(self.widths,dim=-1)
            qkv = qkv.contiguous()
        else:
            qkv = block.in_proj_qkv(x)
        conv = cache.get_conv_state(block.layer_idx)
        if (self.ops is not None and qkv.is_contiguous() and qkv.dtype == torch.bfloat16
                and conv.shape == (1, 8192, 4) and conv.is_contiguous()
                and block.conv1d.bias is None and block.activation == "silu"):
            filtered = torch.empty_like(qkv)
            self.ops.prompt_conv(qkv, conv, block.conv1d.weight, filtered, tokens=n)
            filtered = F.silu(filtered)
        else:
            padded = F.pad(qkv.transpose(1, 2), (max(0, conv.size(-1) - n), 0))
            conv.copy_(padded[..., -conv.size(-1):])
            filtered = causal_conv1d_fn(padded, block.conv1d.weight.squeeze(1), block.conv1d.bias,
                                        activation=block.activation)[:, :, -n:].transpose(1, 2)
        cache.layers[block.layer_idx].cumulative_length_linear.fill_(n)
        q, k, v = filtered.split((2048, 2048, 4096), -1)
        if not merged_prompt:
            alpha, beta_logits = block.in_proj_a(x), block.in_proj_b(x)
        beta = beta_logits.sigmoid()
        decay = -block.A_log.float().exp() * F.softplus(alpha.float() + block.dt_bias)
        state = cache.get_recurrent_state(block.layer_idx)
        if self.ops is not None and filtered.is_contiguous() and filtered.dtype == torch.bfloat16:
            unit = l2norm(filtered[..., :4096].reshape(n, 32, 128).float()).contiguous()
            log_decay = decay.transpose(1, 2).cumsum(dim=-1)
            pairwise = (log_decay.unsqueeze(-1) - log_decay.unsqueeze(-2)).masked_fill(future, float("-inf")).exp()
            last_decay = (log_decay[..., -1:] - log_decay).exp().contiguous()
            operands = unit.new_empty((5, 1, 32, n, 128))
            self.ops.delta_operands(unit, filtered, beta.contiguous(), last_decay, operands, tokens=n)
            query, key, scaled_key, scaled_value, last_key = operands.unbind()
            kt = key.transpose(-1, -2)
            triangular = (scaled_key @ kt) * pairwise
            values = torch.linalg.solve_triangular(triangular, scaled_value, upper=False, unitriangular=True)
            out = (((query @ kt) * pairwise) @ values).transpose(1, 2)
            last = last_key.transpose(-1, -2) @ values
        else:
            out, last = initial_delta_chunk(q, k, v, decay, beta, future)
        state.copy_(last)
        if not merged_prompt:
            z = block.in_proj_z(x)
        return block.out_proj(block.norm(out.to(z.dtype).reshape(-1, 128), z.reshape(-1, 128)).reshape_as(z))

    def short_zero_prompt(self, x, cache, **kwargs):
        block = self.original
        n = x.size(1)
        if n <= 4 and self.merge_long_prompt:
            mixed, z, alpha, beta_logits = self.packed_in(x).split(self.widths, dim=-1)
            mixed = mixed.contiguous()
        else:
            mixed = block.in_proj_qkv(x)
            z = block.in_proj_z(x)
            beta_logits = block.in_proj_b(x)
            alpha = block.in_proj_a(x)
        mixed = mixed.transpose(1, 2)
        beta = beta_logits.sigmoid()
        filtered = causal_conv1d_forward(block.conv1d, mixed, cache, block.layer_idx,
                                         activation=block.activation, **kwargs).transpose(1, 2)
        q, k, v = filtered.split((2048, 2048, 4096), dim=-1)
        decay = -block.A_log.float().exp() * F.softplus(alpha.float() + block.dt_bias)
        def key_heads(tensor):
            grouped = tensor.reshape(1, n, 16, 128).repeat_interleave(2, dim=2)
            return l2norm(grouped.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format),
                          dim=-1, eps=1e-6)
        if n == 2 or (n == 4 and self.ops.delta_zero_pair is not None):
            qk = filtered[..., :4096].reshape(1, n, 32, 128).transpose(1, 2)
            qk = l2norm(qk.to(torch.float32, memory_format=torch.contiguous_format), dim=-1, eps=1e-6)
            q, k = (part.repeat_interleave(2, dim=1) for part in qk.split(16, dim=1))
            q = q * (128 ** -.5)
        else:
            q = key_heads(q) * (128 ** -.5)
            k = key_heads(k)
        v = v.reshape(1, n, 32, 128).transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        beta = beta.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        decay = decay.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        # Keep the reference's QK shape for one token. Align longer short
        # chunks to a power of two. In a fresh cache every term involving
        # the previous recurrent state is zero.
        slots = 64 if n == 1 else 1 << (n - 1).bit_length()
        pad = slots - n
        if pad:
            q, k, v = (F.pad(t, (0, 0, 0, pad)) for t in (q, k, v))
            beta, decay = (F.pad(t, (0, pad)) for t in (beta, decay))
        q, k, v, beta, decay = (t.unsqueeze(2) for t in (q, k, v, beta, decay))
        scaled_v = v * beta.unsqueeze(-1)
        if n == 1:
            score = (q @ k.transpose(-1, -2))[:, :, 0, 0, 0, None]
            row = scaled_v[:, :, 0, 0]
            out = (score * row).unsqueeze(1)
            state = k[:, :, 0, 0, :, None] * row[:, :, None, :]
        else:
            if self.ops.short_delta_mask is None:
                self.ops.short_delta_mask = torch.ones(16, 16, dtype=torch.bool, device=x.device).triu_(1)
            log_decay = decay.cumsum(dim=3)
            pairwise = (log_decay.unsqueeze(4) - log_decay.unsqueeze(3))
            pairwise = pairwise.masked_fill(self.ops.short_delta_mask[:slots, :slots], float("-inf")).exp()
            kt = k.transpose(-1, -2)
            system = (k * beta.unsqueeze(-1)) @ kt
            attn = q @ kt
            pair = self.ops.delta_zero_pair
            if n == 2 and pair is not None:
                out = k.new_empty((1, 2, 32, 128))
                state = k.new_empty((1, 32, 128, 128))
                pair(k, attn, system, pairwise, scaled_v, out, state)
            else:
                system = system * pairwise
                attn = attn * pairwise
                if n == 2:
                    first = scaled_v[..., 0, :]
                    second = torch.addcmul(scaled_v[..., 1, :], system[..., 1, :1], first, value=-1)
                    updates = torch.stack((first, second), dim=-2)
                else:
                    updates = torch.linalg.solve_triangular(system, scaled_v, upper=False, unitriangular=True)
                last_key = k * (log_decay[..., -1:] - log_decay).exp().unsqueeze(-1)
                out = (attn[:, :, 0] @ updates[:, :, 0])[:, :, :n].transpose(1, 2)
                state = last_key[:, :, 0].transpose(-1, -2) @ updates[:, :, 0]
        cache.update_recurrent_state(state, block.layer_idx)
        out = out.to(z.dtype, memory_format=torch.contiguous_format)
        return block.out_proj(block.norm(out.reshape(-1, 128), z.reshape(-1, 128)).reshape_as(z))

    @property
    def strided_prompt(self):
        """Whether prompt_features can read qkv and z in place in the merged projection output."""
        ops = self.ops
        return (self.merge_long_prompt and getattr(ops,"prompt_conv_strided",None) is not None
                and getattr(ops,"prompt_conv_resume_strided",None) is not None
                and getattr(ops,"prompt_delta_norm_strided",None) is not None)

    def project_prompt(self, x, strided=False):
        block = self.original
        if self.merge_long_prompt:
            qkv, z, alpha, beta_logits = self.packed_in(x).split(self.widths,dim=-1)
            if strided:
                return qkv,z,alpha,beta_logits
            return qkv.contiguous(),z.contiguous(),alpha,beta_logits
        return (block.in_proj_qkv(x).contiguous(),block.in_proj_z(x),
                block.in_proj_a(x),block.in_proj_b(x))

    def long_prompt(self, x, cache, *, resume_rows=None, snapshot_rows=None, snapshot_state=None):
        features = self.prompt_features(self.project_prompt(x,strided=self.strided_prompt),cache,resume_rows=resume_rows,
                                        snapshot_rows=snapshot_rows,snapshot_state=snapshot_state)
        return self.original.out_proj(features)

    def prompt_features(self, projections, cache, *, resume_rows=None, snapshot_rows=None, snapshot_state=None):
        block = self.original
        qkv,z,alpha,beta_logits = projections
        n = qkv.size(1)
        initial = cache.get_recurrent_state(block.layer_idx) if resume_rows is not None else None
        if snapshot_rows is not None and (n != 2 or initial is None or not cache.is_recording_past(block.layer_idx)):
            raise ValueError("speculative DeltaNet needs two positions and a recording cache")
        history = cache.get_conv_state(block.layer_idx) if initial is not None else None
        if initial is not None and (initial.shape != (1,32,128,128) or initial.dtype != torch.float32
                                    or history is None or history.shape != (1,8192,4)):
            raise ValueError("invalid retained DeltaNet state")
        valid = getattr(cache,"kiloarc_prompt_valid",None)
        resume_conv = getattr(self.ops,"prompt_conv_resume",None)
        in_place = (initial is not None and n>=16 and resume_conv is not None and valid is None
                    and snapshot_rows is None and snapshot_state is None
                    and history.is_contiguous() and initial.is_contiguous()
                    and not cache.is_recording_past(block.layer_idx))
        # qkv and z are either contiguous or, from project_prompt(strided=True), columns of one wider row.
        stride = qkv.stride(1)
        if (qkv.stride(2) != 1 or z.stride(2) != 1 or z.stride(1) != stride
                or (stride != 8192 and getattr(self.ops,"prompt_conv_strided",None) is None)):
            qkv, z = qkv.contiguous(), z.contiguous()
            stride = 8192
        if in_place:
            filtered = qkv.new_empty(qkv.shape)
            if stride == 8192:
                resume_conv(qkv,history,block.conv1d.weight,filtered,tokens=n)
            else:
                self.ops.prompt_conv_resume_strided(qkv,history,block.conv1d.weight,filtered,tokens=n,stride=stride)
            history.copy_(qkv[:, -4:, :].transpose(1,2))
            cache.layers[block.layer_idx].cumulative_length_linear.add_(n)
        else:
            conv_input = qkv if history is None else torch.cat((history.transpose(1,2),qkv),dim=1)
            cache.update_conv_state(qkv.transpose(1,2),block.layer_idx,state_idx=0,conv_kernel_size=4)
            conv = cache.get_conv_state(block.layer_idx)
            # Preserve the speculative journal while producing the final four taps.
            state = conv.contiguous() if snapshot_rows is None else qkv.new_empty((1,8192,4))
            filtered = conv_input.new_empty(conv_input.shape)
            if conv_input.stride(1) == 8192:
                self.ops.prompt_conv(conv_input,state,block.conv1d.weight,filtered,tokens=conv_input.size(1))
            else:
                self.ops.prompt_conv_strided(conv_input,state,block.conv1d.weight,filtered,
                                             tokens=conv_input.size(1),stride=conv_input.stride(1))
            if initial is not None:
                filtered = filtered[:, -n:, :].contiguous()
            if snapshot_rows is None and state is not conv:
                conv.copy_(state)
        if valid is not None:
            tail = qkv.index_select(1,valid+cache.kiloarc_prompt_conv_taps).transpose(1,2)
            conv.copy_(tail)
            length = cache.layers[block.layer_idx].cumulative_length_linear
            length.copy_(valid.reshape_as(length))
        fused = (hasattr(self.ops,'prompt_delta_inputs') and hasattr(self.ops,'silu_lut')
                 and block.norm.activation == 'sigmoid')
        # Pieces of at least chunk_rows use the chunked recurrence; shorter ones (and batched prefill,
        # 17 to 63 rows) keep the token-serial kernel.
        chunked = (fused and self.chunk_rows and n >= self.chunk_rows and valid is None
                   and snapshot_rows is None and getattr(self.ops,'delta_chunks',None) is not None)
        if fused:
            q = filtered.new_empty((n,16,128),dtype=torch.float32)
            k = torch.empty_like(q)
            v = filtered.new_empty((n,32,128))
            decay = q.new_empty((n,32))
            beta = filtered.new_empty((n,32))
            inputs = self.ops.prompt_delta_inputs_log if chunked else self.ops.prompt_delta_inputs
            inputs(filtered,self.ops.silu_lut,alpha.contiguous(),beta_logits.contiguous(),
                   block.A_log,block.dt_bias,q,k,v,decay,beta,tokens=n)
        else:
            beta = beta_logits.sigmoid()
            decay = (-block.A_log.float().exp() * F.softplus(alpha.float() + block.dt_bias)).exp()
            q, k, v = F.silu(filtered).split((2048, 2048, 4096), dim=-1)
            q = l2norm(q.reshape(1,n,16,128).float()) * (128 ** -.5)
            k = l2norm(k.reshape(1,n,16,128).float())
        out = torch.empty_like(z)
        if in_place:
            # Each native work-item reads and writes only its own column.
            last = initial
        else:
            last = (torch.empty((1,32,128,128),device=qkv.device,dtype=torch.float32)
                    if snapshot_state is None else snapshot_state[1])
        operands = (q.contiguous(), k.contiguous(), v.contiguous(), decay.contiguous(),
                    beta.contiguous(), out, last)
        if chunked:
            self.ops.delta_chunks(*operands,None if initial is None else initial.contiguous())
        elif snapshot_rows is not None:
            first = torch.empty_like(last) if snapshot_state is None else snapshot_state[0]
            snapshot_rows(*operands,initial.contiguous(),first,tokens=n)
            if snapshot_state is None:
                # The eager journal owns these independently allocated snapshots.
                layer = cache.layers[block.layer_idx]
                layer.recurrent_states_history[0].extend((initial,first))
                layer.recurrent_states[0] = last
        elif initial is not None:
            resume_rows(*operands,initial.contiguous(),tokens=n)
        elif valid is None:
            self.prompt_rows(*operands,tokens=n)
        else:
            cache.kiloarc_prompt_rows(*operands,valid,tokens=n)
        if snapshot_rows is None and not in_place:
            cache.update_recurrent_state(last,block.layer_idx)
        self.long_prompt_calls += 1
        if fused:
            norm = torch.empty_like(out)
            if stride == 8192:
                self.ops.prompt_delta_norm(out,z,block.norm.weight,norm,eps=block.norm.variance_epsilon,tokens=n)
            else:
                self.ops.prompt_delta_norm_strided(out,z,block.norm.weight,norm,eps=block.norm.variance_epsilon,
                                                   tokens=n,stride=stride)
            return norm
        return block.norm(out.reshape(-1,128), z.reshape(-1,128)).reshape_as(z)

    def forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        block = self.original
        n = hidden_states.size(1)
        native_prompt = self.prompt_rows is not None and n >= self.prompt_min
        short_prompt = self.ops is not None and 1 <= n <= 16
        if ((native_prompt or short_prompt) and hidden_states.size(0) == 1
                and hidden_states.device.type == "xpu" and hidden_states.dtype == torch.bfloat16
                and attention_mask is None and cache is not None and all(v is None for v in kwargs.values())
                and cache.get_conv_state(block.layer_idx) is None and cache.get_recurrent_state(block.layer_idx) is None
                and not cache.is_recording_past(block.layer_idx) and not cache.get_recurrent_states_to_keep(block.layer_idx)
                and block.conv1d.bias is None and block.activation == "silu"
                and block.conv1d.weight.shape == (8192,1,4) and block.conv1d.weight.is_contiguous()
                and block.conv1d.weight.dtype == hidden_states.dtype):
            if native_prompt:
                return self.long_prompt(hidden_states, cache)
            return self.short_zero_prompt(hidden_states, cache, **kwargs)
        if hidden_states.shape[:2] != (1, 1) or cache is None or attention_mask is not None:
            return block(hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)
        state = cache.get_recurrent_state(block.layer_idx, state_idx=0)
        if state is None:
            return block(hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)
        if state.shape != (1, 32, 128, 128) or state.dtype != torch.float32:
            raise ValueError(f"unsupported recurrent state {state.shape} {state.dtype}")
        dt = hidden_states.dtype
        direct = (self.ops is not None and dt == torch.bfloat16 and block.activation == "silu"
                  and block.norm.activation == "sigmoid" and not cache.is_recording_past(block.layer_idx))
        length = None
        if direct:
            conv = cache.get_conv_state(block.layer_idx)
            if conv.shape != (1, 8192, 4) or not conv.is_contiguous() or not state.is_contiguous():
                raise ValueError("unexpected DeltaNet cache layout")
            if self.fused_conv is not None:
                counter = cache.layers[block.layer_idx].cumulative_length_linear
                if counter.dtype == torch.int64 and counter.numel() == 1 and counter.device == hidden_states.device:
                    length = counter
        if length is not None:
            projected = hidden_states.new_empty((1,1,self.packed_in.out_features))
            self.fused_conv(self.packed_in.data, self.packed_in.scales, hidden_states.contiguous(), conv,
                            block.conv1d.weight, self.ops.conv_silu, length, projected)
        else:
            projected = (self.packed_in(hidden_states) if self.packed_in is not None
                         else F.linear(hidden_states, self.merged))
        qkv, z, alpha, beta = projected.split(self.widths, dim=-1)
        if direct:
            if length is None:
                activation = torch.empty_like(qkv)
                self.ops.conv(qkv, conv, block.conv1d.weight, activation)
                qkv = activation
                cache.increase_count(block.layer_idx, 0)
        else:
            qkv = causal_conv1d_forward(block.conv1d, qkv.transpose(1, 2), cache, block.layer_idx,
                                        activation=block.activation, **kwargs).contiguous()
        operands = (qkv, alpha, beta, block.A_log, block.dt_bias)
        if dt not in (torch.float16, torch.bfloat16) or any(t.dtype != dt or not t.is_contiguous() for t in operands):
            raise ValueError("unexpected DeltaNet input dtype or strides")
        next_state = state if direct else torch.empty_like(state, memory_format=torch.contiguous_format)
        out = torch.empty_like(z).reshape(32, 128)
        self.update_state(*operands, state.contiguous(), next_state, out)
        if direct:
            norm = torch.empty_like(out)
            self.ops.delta_norm(out, z, block.norm.weight, norm, eps=block.norm.variance_epsilon)
        else:
            cache.update_recurrent_state(next_state, block.layer_idx)
            norm = block.norm(out, z.reshape(32, 128))
        out_proj = self.packed_out if self.packed_out is not None else block.out_proj
        return out_proj(norm.reshape(1, 1, 4096))

    def update_state(self, qkv, alpha, beta, a_log, dt_bias, state, next_state, out):
        tensors = (qkv, alpha, beta, a_log, dt_bias, state, next_state, out)
        stream = torch.xpu.current_stream(qkv.device)
        err = c.create_string_buffer(512)
        if self.launch(stream.sycl_queue, *(t.data_ptr() for t in tensors),
                       int(qkv.dtype == torch.bfloat16), err, len(err)):
            raise RuntimeError(err.value.decode())


def install_delta(model, library, ops=None, block_linear=False, w8=None, fixed_stride=False,
                  reverse_merge=False, long_prompt=False, prompt_min=64):
    launch = library.qwen4_delta_step
    launch.argtypes = [c.c_void_p] * 9 + [c.c_int, c.c_char_p, c.c_size_t]
    launch.restype = c.c_int
    gemv = None
    if block_linear:
        from qwen4_bf16 import BlockLinear
        gemv = BlockLinear.bind(library, fixed_stride, reverse_merge)
    rows = ops.bind(library.delta_rows, 7, count=True) if long_prompt else None
    for layer in model.layers:
        if hasattr(layer, "linear_attn"):
            layer.linear_attn = DecodeDelta(layer.linear_attn, launch, ops, gemv, w8, fixed_stride, rows)
            layer.linear_attn.prompt_min = prompt_min
