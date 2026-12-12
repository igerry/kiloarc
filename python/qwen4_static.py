"""A fixed-buffer batch-one decode schedule for a single, unpadded W4A16 request."""
from contextlib import contextmanager
import ctypes as c
import math
import time

import torch
from torch.nn import functional as F
from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_rotary_pos_emb

import qwen4_kv
from qwen4_slice import PROMPT


class HostPLE:
    def __init__(self, embedding):
        self.table = embedding.ngram_embedding
        self.mult = embedding.layer_multipliers.cpu().tolist()
        self.sizes = embedding.ngram_heads_vocab_sizes.cpu().tolist()
        self.offsets = embedding.ngram_heads_offsets.cpu().tolist()
        self.heads = embedding.heads_per_ngram
        self.eos = embedding.eos_token_id

    def indices(self, history):
        # Python intermediates are unbounded. The model hashes with int64 XOR
        # and applies signed remainder before adding the head offset.
        context = [history[-1]]
        for prev in reversed(history[-len(self.mult):-1]):
            if prev == self.eos or len(context) == len(self.mult):
                break
            context.append(prev)
        context.extend([self.eos] * (len(self.mult) - len(context)))
        mixed = context[0] * self.mult[0]
        ids = []
        for idx in range(1, len(self.mult)):
            mixed ^= context[idx] * self.mult[idx]
            signed = (mixed + (1 << 63)) % (1 << 64) - (1 << 63)
            start = (idx - 1) * self.heads
            for h in range(start, start + self.heads):
                ids.append(signed % self.sizes[h] + self.offsets[h])
        return ids


class MappedInputRows:
    def __init__(self, embedding, table, ops):
        self.stage_rows = ops.stage_rows
        self.embedding = embedding.src.tensor(embedding.name(0))
        self.shards = [table.src.tensor(table.name(i)) for i in range(table.parts)]
        self.height, self.width = self.shards[0].shape
        if (self.embedding.dtype != torch.bfloat16 or self.embedding.size(1) != 2048
                or not self.embedding.is_contiguous() or table.scale.numel() != 1):
            raise ValueError("unexpected host input embedding")
        from qwen4_prompt_ple import ple_addresses
        self.addresses, self.block_addresses = ple_addresses(table, self.shards)
        self.format = table.format
        self.total_rows = sum(s.size(0) for s in self.shards)
        self.lut = table.lut()

    def fill(self, tokens, rows, out):
        n = len(tokens)
        if (min(tokens) < 0 or max(tokens) >= self.embedding.size(0) or min(rows) < 0
                or max(rows) >= self.total_rows or out.numel() != n * 2048 + len(rows) * self.width):
            raise ValueError("input row or staging size outside the checkpoint layout")
        ids = (c.c_int64 * n)(*tokens)
        indices = (c.c_int64 * len(rows))(*rows)
        self.stage_rows(self.embedding.data_ptr(), self.addresses, self.lut.data_ptr(), ids, indices,
                        out.data_ptr(), n, len(rows) // n, self.height, self.width,
                        self.block_addresses, self.format)


class HostDecodeInput:
    """Stable pinned request data, consumed before each generated ID returns to the host."""
    def __init__(self, mapped, ple, library):
        self.buffer = torch.empty(4100,dtype=torch.bfloat16,pin_memory=True)
        self.mapped, self.ple = mapped,ple
        array = lambda values: (c.c_int64*len(values))(*values)
        self.mult, self.sizes, self.offsets = map(array,(ple.mult,ple.sizes,ple.offsets))
        self.fill = library.qwen4_stage_one
        self.fill.argtypes = [c.c_void_p]*7 + [c.c_int64]*4 + [c.c_size_t]*3 + [c.c_void_p, c.c_int]
        self.fill.restype = None
        self.args = (mapped.embedding.data_ptr(),mapped.addresses,mapped.lut.data_ptr(),
                     self.mult,self.sizes,self.offsets,self.buffer.data_ptr())
        self.limit = mapped.embedding.size(0)
        self.height, self.width = mapped.height,mapped.width

    def stage(self, history, token=None):
        pos = len(history)
        if token is None:
            token = history[-1]
            pos -= 1
        if not 0 <= token < self.limit:
            raise ValueError("input token outside embedding table")
        prev = history[pos-1] if pos else self.ple.eos
        older = history[pos-2] if pos>1 and prev!=self.ple.eos else self.ple.eos
        self.fill(*self.args,token,prev,older,pos,self.ple.heads,self.height,self.width,
                  self.mapped.block_addresses,self.mapped.format)


class StagedInputs:
    """One ordered host-to-device transfer for token and n-gram embeddings."""
    def __init__(self, model, ple, n, head, mapped):
        self.model, self.ple, self.n = model, ple, n
        self.mapped = mapped
        h, d = model.config.hidden_size, model.config.ple_embed_dim
        self.device = head.new_empty((n * (h + d),))
        self.host = torch.empty_like(self.device, device="cpu", pin_memory=True)
        self.embedding = self.device[:n*h].view(1, n, h)
        self.ple_value = self.device[n*h:].view(1, n, d)

    def fill_host(self, history):
        n = self.n
        tokens = history[-n:]
        rows = []
        for end in range(len(history) - n + 1, len(history) + 1):
            rows.extend(self.ple.indices(history[max(0, end - len(self.ple.mult)):end]))
        if self.mapped is not None:
            self.mapped.fill(tokens, rows, self.host)
        else:
            h = self.embedding.numel()
            self.host[:h].copy_(self.model.embed_tokens(torch.tensor([tokens])).reshape(-1))
            self.host[h:].copy_(self.ple.table(torch.tensor(rows)).reshape(-1))

    def stage(self, history):
        self.fill_host(history)
        self.device.copy_(self.host, non_blocking=True)


class CachedAttention:
    def __init__(self, block, prefix, capacity, ops, *, shared=None, allow_sparse=False, decode_kv=None):
        self.block, self.ops = block, ops
        self.use_dense_av = True
        self.compatible_av = False
        if shared is not None:
            self.decode_q, self.decode_o = shared.decode_q, shared.decode_o
            self.qkv, self.decode_qkv = shared.qkv, shared.decode_qkv
        else:
            self.decode_q, self.decode_o = block.q_proj, block.o_proj
            self.qkv = None
            if ops is not None and hasattr(block.q_proj, "scales"):
                from qwen4_dense_w8 import W8Linear
                self.qkv = W8Linear.join((block.q_proj, block.k_proj, block.v_proj))
                block.q_proj = self.decode_q = self.qkv.rows_view(0, 8192)
                block.k_proj = self.qkv.rows_view(8192, 8704)
                block.v_proj = self.qkv.rows_view(8704, 9216)
            self.decode_qkv = self.qkv
            if ops is not None and ops.qsa_fixed is not None:
                from qwen4_bf16 import BlockLinear
                if ops.merged_qkv:
                    weight = torch.cat((block.q_proj.weight, block.k_proj.weight, block.v_proj.weight))
                    self.decode_qkv = BlockLinear(weight, ops.qsa_fixed, fixed_stride=True)
                else:
                    self.decode_q = BlockLinear(block.q_proj.weight, ops.qsa_fixed, fixed_stride=True)
                if hasattr(block.o_proj, "weight"):
                    self.decode_o = BlockLinear(block.o_proj.weight, ops.qsa_fixed, fixed_stride=True)
        if not allow_sparse and capacity > block.indexer.token_budget:
            raise ValueError("dense causal selection requires all keys to fit the QSA budget")
        def allocate(t):
            out = qwen4_kv.allocate_like(t, capacity) if ops is not None else t.new_zeros(
                (*t.shape[:-2], capacity, t.shape[-1]))
            qwen4_kv.copy_(out[..., :t.shape[-2], :], t)
            return out
        if decode_kv is None:
            self.keys, self.values = allocate(prefix.keys), allocate(prefix.values)
        else:
            self.keys, self.values = decode_kv
            prefix_tokens = prefix.keys.size(-2)
            self.keys[...,prefix_tokens:,:].zero_()
            self.values[...,prefix_tokens:,:].zero_()

    def prompt(self, x, pos, rope, mask):
        block = self.block
        n = x.size(1)
        q, gate = self.ops.attention_inputs(block, x, rope, pos, self.keys, self.values, qkv=self.qkv)
        k, v = qwen4_kv.dense(self.keys[:, :, :n], self.values[:, :, :n])
        k = k.repeat_interleave(block.num_key_value_groups, dim=1)
        v = v.repeat_interleave(block.num_key_value_groups, dim=1)
        scores = (q @ k.transpose(-1, -2)) * block.scaling
        p = torch.softmax(scores.masked_fill(mask, float("-inf")), dim=-1, dtype=torch.float32).to(x.dtype)
        values = (p @ v).transpose(1, 2).reshape(1, n, -1)
        return block.o_proj(values * torch.sigmoid(gate.reshape_as(values)))

    def __call__(self, x, pos, rope, mask, *, state=None, dense_av=True):
        block = self.block
        cache_keys, cache_values = (self.keys, self.values) if state is None else state
        if self.ops is not None:
            q, gate = self.ops.attention_inputs(block, x, rope, pos, cache_keys, cache_values, self.decode_q, self.decode_qkv)
        else:
            shape = (1, 1, -1, block.head_dim)
            q, gate = block.q_proj(x).view(1, 1, -1, 2 * block.head_dim).chunk(2, dim=-1)
            q = block.q_norm(q).transpose(1, 2)
            k = block.k_norm(block.k_proj(x).view(shape)).transpose(1, 2)
            v = block.v_proj(x).view(shape).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, *rope)
            cache_keys.index_copy_(2, pos, k)
            cache_values.index_copy_(2, pos, v)
        return self.decode_o(self.attend(q,gate,pos,mask,cache_keys,cache_values,dense_av=dense_av))

    def attend(self, q, gate, pos, mask, cache_keys, cache_values, *, dense_av=True, compatible=False):
        block = self.block
        if (getattr(self.ops,"invariant_qsa",None) is not None and q.size(2)==1
                and getattr(self.ops,"sigmoid_lut",None) is not None):
            # Same arithmetic for every slot count: the generation limit,
            # MTP and batching do not change a request's output.
            return self.ops.invariant_attention(q,cache_keys,cache_values,gate,pos,mask.numel(),block.scaling)
        if mask.numel()>128:
            # Above 128 slots attention always runs on the native QSA kernels.
            return self.ops.native_attention(q,cache_keys,cache_values,gate,pos,mask.numel(), block.scaling, mask=mask,
                                             dense=dense_av and self.use_dense_av,
                                             compatible=compatible or (dense_av and self.compatible_av))
        keys, values = qwen4_kv.dense(cache_keys[:,:,:mask.numel()], cache_values[:,:,:mask.numel()])
        if qwen4_kv.is_rows(cache_values):
            cache_values = values
        grouped = q.reshape(1,keys.shape[1],-1,block.head_dim)
        dots = torch.matmul(grouped,keys.transpose(-1,-2))
        if self.ops is not None and self.ops.short_attention is not None and mask.numel()<=128:
            return self.ops.weighted_values(dots,cache_values,gate,pos,block.scaling)
        scores = dots*block.scaling
        weights = torch.softmax(scores.masked_fill(mask,float("-inf")),dim=-1,dtype=torch.float32).to(q.dtype)
        output = torch.matmul(weights,values).reshape(1,1,-1)
        return output*torch.sigmoid(gate.reshape_as(output))


class ShortDecode:
    def __init__(self, model, head, cache, capacity, ops, active_slots=None, mapped_decode=False, *, shared=None,
                 allow_sparse=False, defer_index=False, decode_kv=None):
        self.model, self.cache = model, cache
        self.output_head = head
        if not torch.is_tensor(head):
            head = head.scales
        self.head = head
        self.pos = torch.zeros(1, dtype=torch.long, device=head.device)
        positions = torch.arange(capacity,device=head.device)
        self.slot_positions = positions
        self.positions = positions[:active_slots]
        self.cached_ple_layers = set()
        if ops is not None and ops.route_and_activate is not None:
            for i, layer in enumerate(model.layers):
                ple = layer.ple
                if ple is None:
                    continue
                history = cache.get_conv_state(i,state_idx=1)
                if (history is not None and history.shape == (1,8192,9) and history.is_contiguous()
                        and history.dtype == torch.bfloat16 and ple.conv1d.dilation == (3,)
                        and ple.conv1d.weight.shape == (8192,1,4) and ple.conv1d.bias is None
                        and not cache.is_recording_past(i)):
                    self.cached_ple_layers.add(i)
        self.screen_head = None
        self.retain_hidden = False
        self.layer_trace = None
        self.rope = None
        if shared is not None and shared.rope is not None and shared.rope[0].size(1) == capacity:
            self.rope = shared.rope
        elif ops is not None:
            self.rope = model.rotary_emb(head, positions.reshape(1, 1, -1))
            if self.rope[0].shape != (1, capacity, 64):
                raise ValueError("unexpected Qwen4 rotary dimensions")
        if shared is not None:
            self.host_ple, self.mapped = shared.host_ple, shared.mapped
        else:
            self.host_ple = HostPLE(model.layers[1].ple.ple_embedding)
            self.mapped = MappedInputRows(model.embed_tokens, self.host_ple.table, ops) if ops is not None else None
        self.inputs = StagedInputs(model, self.host_ple, 1, head, self.mapped)
        self.embedding, self.ple_value = self.inputs.embedding, self.inputs.ple_value
        self.ops = ops
        self.host_decode = None
        if (mapped_decode and ops is not None and self.rope is not None and len(self.host_ple.mult)==3
                and self.mapped.width*len(self.host_ple.sizes)==2048
                and len(self.host_ple.sizes)==2*self.host_ple.heads
                and len(self.host_ple.offsets)==len(self.host_ple.sizes)
                and all(0 < size and 0 <= offset <= self.mapped.total_rows-size
                        for size, offset in zip(self.host_ple.sizes,self.host_ple.offsets))):
            staging = HostDecodeInput(self.mapped,self.host_ple,ops.library)
            support = ops.library.qwen4_host_input_supported
            support.argtypes, support.restype = [c.c_void_p,c.c_void_p],c.c_int
            if support(torch.xpu.current_stream(head.device).sycl_queue,staging.buffer.data_ptr()):
                self.host_decode = staging
                self.read_host = ops.bind(ops.library.qwen4_read_host_input,4)
        self.mlp = {} if shared is None else shared.mlp
        self.attention = {}
        final_mix = model.hyper_connection_mixer
        final_up = getattr(final_mix,"input_mix_weight_up",None)
        self.cached_final_mix = (ops is not None and ops.hc_up is not None
                                 and hasattr(final_up, "weight")
                                 and final_up.weight.dtype == torch.bfloat16)
        if self.cached_final_mix and shared is None:
            ops.pack_hc_up(final_mix)
        for i, layer in enumerate(model.layers):
            if ops is not None and shared is None:
                from qwen4_pointwise import SharedAndRouted
                self.mlp[i] = SharedAndRouted(layer.mlp, ops)
                if ops.hc_up is not None:
                    ops.pack_hc_up(layer.attn_hyper_connection)
                    ops.pack_hc_up(layer.mlp_hyper_connection)
            if hasattr(layer, "self_attn"):
                weights = None if shared is None else shared.attention[i]
                args = (layer.self_attn, cache.layers[i], capacity, ops)
                if allow_sparse:
                    from qwen4_sparse import SparseCachedAttention
                    self.attention[i] = SparseCachedAttention(
                        *args, shared=weights, defer_index=defer_index,
                        decode_kv=None if decode_kv is None else decode_kv[i])
                else:
                    self.attention[i] = CachedAttention(*args, shared=weights)

    def reset(self, prefix, *, retained=0):
        # Captured commands hold these addresses. A continuation already
        # owns the committed prefix, so refresh only the appended KV.
        for i, layer in enumerate(prefix.layers):
            if i in self.attention:
                attn = self.attention[i]
                length = layer.keys.shape[-2]
                if layer.keys.data_ptr()!=attn.keys.data_ptr():
                    qwen4_kv.copy_(attn.keys[..., retained:length, :], layer.keys[..., retained:, :])
                if layer.values.data_ptr()!=attn.values.data_ptr():
                    qwen4_kv.copy_(attn.values[..., retained:length, :], layer.values[..., retained:, :])
                reset_index = getattr(attn, "reset_index", None)
                if reset_index is not None:
                    reset_index(layer, retained=retained)
            else:
                cached = self.cache.layers[i]
                cached.cumulative_length_linear.copy_(layer.cumulative_length_linear)
                for field in ("conv_states", "recurrent_states"):
                    for index, src in getattr(layer, field).items():
                        if src is not None:
                            getattr(cached, field)[index].copy_(src)

    def stage(self, history, token=None):
        if self.host_decode is not None:
            self.host_decode.stage(history, token)
            return
        pos = len(history) - 1
        if token is not None:
            pos += 1
            # PLE needs only its n-gram tail, while RoPE uses the absolute slot.
            keep = len(self.host_ple.mult) - 1
            history = [*(history[-keep:] if keep else []), token]
        self.inputs.stage(history)
        self.pos.fill_(pos)

    def combine(self, residual, value, inject):
        if self.ops is not None:
            return self.ops.residual(residual, value, inject)
        return residual + (value.unsqueeze(-2) * inject.unsqueeze(-1)).flatten(-2)

    def final_mix(self, x, norm):
        block = self.model.hyper_connection_mixer
        low = torch.nn.functional.silu(block.input_mix_weight_down(norm)*.25)
        out = norm.new_empty((1,1,2048))
        self.ops.hc_up(low,self.ops.hc_up_weights[block],norm,self.ops.sigmoid_lut,out)
        return out

    def ple_reference(self, ple, x, ple_value):
        key = ple.norm_key(ple.key_proj(ple_value)).unflatten(-1,(ple.hc_count,ple.hidden_size))
        query = ple.norm_query(x).unflatten(-1,(ple.hc_count,ple.hidden_size))
        gate = (key*query).sum(-1,keepdim=True)/ple.hidden_size**0.5
        gate = (gate.abs().clamp_min(1e-6).sqrt()*gate.sign()).sigmoid()
        gated = (gate*ple.value_proj(ple_value).unsqueeze(-2)).flatten(-2)
        return x+(gated+ple._short_conv(ple.norm_conv(gated),self.cache))

    def ple_cached(self, ple, x, ple_value):
        def norm(module, v):
            out = torch.empty_like(v)
            self.ops.hc_norm(v,module.weight,out,eps=module.eps,tokens=1)
            return out
        key = norm(ple.norm_key,ple.key_proj(ple_value))
        query = norm(ple.norm_query,x)
        gated = torch.empty_like(x)
        self.ops.ple_gate(key,query,ple.value_proj(ple_value),self.ops.sigmoid_lut,gated)
        out = torch.empty_like(x)
        history = self.cache.get_conv_state(ple.layer_idx,state_idx=1)
        self.ops.ple_conv_add(norm(ple.norm_conv,gated),history,ple.conv1d.weight,
                              self.ops.silu_lut,gated,x,out)
        return out

    def decode_inputs(self):
        ple_value = self.ple_value
        if self.host_decode is not None:
            x = self.embedding.new_empty((1,1,8192))
            self.read_host(x,ple_value,self.pos,self.host_decode.buffer)
        else:
            x = self.embedding.repeat(1,1,self.model.config.hc_count)
        rope = self.rope or self.model.rotary_emb(self.embedding,self.pos.reshape(1,1,1))
        return x,ple_value,rope,self.positions>self.pos

    def step(self, prompt=None, *, return_logits=False):
        if prompt is None:
            x,ple_value,rope,mask = self.decode_inputs()
        else:
            embedding,ple_value,pos,mask = prompt
            rope = self.rope
            x = embedding.repeat(1,1,self.model.config.hc_count)
        mix = self.ops.mix if self.ops is not None else lambda block, value, norm=None: block(value)
        norm = None
        for i, layer in enumerate(self.model.layers):
            if layer.ple is not None:
                ple = layer.ple
                if prompt is not None:
                    self.cache.get_conv_state(i, state_idx=1).zero_()
                if prompt is None and i in self.cached_ple_layers:
                    x = self.ple_cached(ple,x,ple_value)
                else:
                    x = self.ple_reference(ple,x,ple_value)
            inp, residual, inject = mix(layer.attn_hyper_connection, x, norm)
            if i in self.attention:
                attn = self.attention[i]
                value = attn(inp, self.pos, rope, mask) if prompt is None else attn.prompt(inp, pos, rope, mask)
            else:
                value = (layer.linear_attn(inp, cache=self.cache) if prompt is None
                         else layer.linear_attn.prompt(inp, self.cache, mask))
            if self.ops is not None:
                x, norm = self.ops.combine_norm(layer.mlp_hyper_connection, residual, value, inject)
            else:
                x = self.combine(residual, value, inject)
            inp, residual, inject = mix(layer.mlp_hyper_connection, x, norm)
            value = self.mlp.get(i, layer.mlp)(inp)
            if self.ops is not None and i+1 < len(self.model.layers) and self.model.layers[i+1].ple is None:
                block = self.model.layers[i+1].attn_hyper_connection
                x, norm = self.ops.combine_norm(block, residual, value, inject)
            elif i+1 == len(self.model.layers) and prompt is None and self.cached_final_mix:
                x, norm = self.ops.combine_norm(self.model.hyper_connection_mixer,residual,value,inject)
            else:
                x, norm = self.combine(residual, value, inject), None
            if self.layer_trace is not None:
                self.layer_trace[i] = (x, *self.mlp[i].route_inputs)
        mixed = (self.final_mix(x,norm) if prompt is None and self.cached_final_mix
                 else self.model.hyper_connection_mixer(x))
        if self.retain_hidden:
            self.final_hidden = mixed[:, -1]
            # The multi-stream state before the final mixer is the MTP draft's input.
            self.final_residual = x[:, -1:]
        if self.screen_head is not None and not return_logits:
            return self.screen_head(mixed[:, -1])
        logits = project_head(mixed[:, -1], self.output_head)
        return logits if return_logits else logits.argmax(-1)

    def resolve(self, result):
        return self.screen_head.resolve(result) if self.screen_head is not None else int(result)


class PromptGraph:
    """Reusable graph for one unpadded prompt length; inputs are supplied per request."""
    def __init__(self, run, warm_ids):
        self.run = run
        n = len(warm_ids)
        self.inputs = StagedInputs(run.model, run.host_ple, n, run.head, run.mapped)
        self.embedding, self.ple_value = self.inputs.embedding, self.inputs.ple_value
        pos = torch.arange(n, device=run.head.device)
        args = (self.embedding, self.ple_value, pos, pos[None, :] > pos[:, None])
        self.stage(warm_ids)
        run.step(args)
        self.graph = torch.xpu.XPUGraph()
        with torch.xpu.graph(self.graph):
            self.result = run.step(args)
        self.graph.replay()
        self.args = args

    def stage(self, ids):
        self.inputs.stage(ids)

    def __call__(self, ids):
        start = time.perf_counter()
        self.stage(ids)
        self.host_stage_s = time.perf_counter() - start
        self.graph.replay()
        return self.run.resolve(self.result)


def project_head(x, head):
    return F.linear(x, head) if torch.is_tensor(head) else head(x)


def top_pair(logits):
    scores = logits.flatten().float().cpu()
    ids = scores.argsort(descending=True, stable=True)[:2].tolist()
    first, second = (float(scores[i]) for i in ids)
    ulp = math.ldexp(1., max(math.frexp(abs(first))[1] - 8, -133)) if first else 2.**-133
    gap = first - second
    return dict(ids=ids, logits=[first, second], gap=gap, bf16_ulp=ulp,
                within_two_bf16_ulps=gap <= 2*ulp)


@contextmanager
def deterministic_prefill_mode(enabled):
    if not enabled:
        yield
        return
    previous = torch.backends.mkldnn.deterministic
    torch.backends.mkldnn.deterministic = True
    try:
        yield
    finally:
        torch.backends.mkldnn.deterministic = previous


def decode_static(model, head, device, count, capture, ops, prompt_ids, capture_prompt=False, screen_head=None,
                  inspect_hidden=None, inspect_layers=None, profile_stages=False, sample_steps=(), repetitions=1,
                  warm_ids=None, long_qsa=False, long_graph=False, deterministic_prefill=False,
                  short_prompt_limit=16, long_prompt_min=64):
    if count < 2 or len(prompt_ids) + count > 2048:
        raise ValueError("static decoding requires one unpadded request that fits the 2048-token context")

    submitted = read_back = 0.
    long = None
    def backbone(ids):
        tokens = torch.tensor([ids], device=device)
        if not qwen4_kv.quantized():
            return model(input_ids=tokens, use_cache=True)
        from transformers.cache_utils import DynamicCache
        with qwen4_kv.quantizing_cache(DynamicCache(config=model.config)) as cache:
            return model(input_ids=tokens, cache=cache, use_cache=True)
    def prefill(ids):
        nonlocal submitted, read_back
        with deterministic_prefill_mode(deterministic_prefill and len(ids) >= long_prompt_min):
            pre = long.backbone(ids) if long is not None else backbone(ids)
            winner = project_head(pre.last_hidden_state[:, -1], head).argmax(-1)
        submitted = time.perf_counter()
        first = int(winner)
        read_back = time.perf_counter()
        return pre.cache, first

    capacity = 2048
    torch.xpu.synchronize()
    before = time.perf_counter()
    # Initialize the service with a distinct prompt. Only the command graph
    # and allocations survive; the measured request supplies all initial state.
    if warm_ids is None:
        warm_ids = list(reversed(PROMPT)) if list(reversed(PROMPT)) != prompt_ids else PROMPT
    warm_mid = repetitions > 1 and long_qsa and not long_graph and long_prompt_min <= len(prompt_ids) < 64
    if (long_graph or warm_mid) and len(prompt_ids) >= long_prompt_min:
        if len(warm_ids) != len(prompt_ids):
            warm_ids = (warm_ids * ((len(prompt_ids) + len(warm_ids) - 1) // len(warm_ids)))[:len(prompt_ids)]
        if warm_ids == prompt_ids:
            warm_ids = [(warm_ids[0] + 1) % model.config.vocab_size, *warm_ids[1:]]
    # For an intermediate H2 request, allocate from a short primer before warming H2 itself.
    warm, token = prefill(PROMPT if warm_mid else warm_ids)
    # Reserve all KV slots, but a request can only read the prefix it can reach.
    needed = max(len(warm_ids) + 1, len(prompt_ids) + count - 1 + int(profile_stages))
    active_slots = min(capacity, ((needed + 63) // 64) * 64)
    run = ShortDecode(model, head, warm, capacity, ops, active_slots, mapped_decode=True)
    run.screen_head = screen_head
    prompt_graph = None
    prompt_graph_setup = 0.
    if (long_qsa or long_graph) and len(prompt_ids) >= long_prompt_min:
        from qwen4_long_prompt import LongPrompt
        long = LongPrompt(run, len(prompt_ids))
        if long_graph:
            started = time.perf_counter()
            if len(warm_ids) != len(prompt_ids) or warm_ids == prompt_ids:
                raise ValueError("long graph needs an independent warmup at the requested length")
            with deterministic_prefill_mode(deterministic_prefill):
                long.capture(warm_ids)
            prompt_graph_setup = time.perf_counter() - started
            prompt_graph = long
        elif warm_mid:
            warm, token = prefill(warm_ids)
            run.reset(warm)
    if capture_prompt and len(prompt_ids) <= short_prompt_limit:
        synthetic = (warm_ids * ((len(prompt_ids) + len(warm_ids) - 1) // len(warm_ids)))[:len(prompt_ids)]
        if synthetic == prompt_ids:
            synthetic[0] = (synthetic[0] + 1) % model.config.vocab_size
        prompt_graph = PromptGraph(run, synthetic)
    run.stage([*warm_ids, token])
    run.retain_hidden = inspect_hidden is not None or bool(sample_steps)
    if inspect_layers is not None:
        run.layer_trace = {}
        for mlp in run.mlp.values():
            mlp.trace_route = True
    run.step()
    graph_seconds = 0.0
    graph = None
    if capture:
        capture_start = time.perf_counter()
        graph = torch.xpu.XPUGraph()
        with torch.xpu.graph(graph):
            result = run.step()
        graph.replay()
        torch.xpu.synchronize()
        graph_seconds = time.perf_counter() - capture_start
    torch.xpu.synchronize()
    warmup = time.perf_counter() - before
    samples = []
    previous_ids = None
    for _ in range(repetitions):
        before = time.perf_counter()
        if prompt_graph is None:
            prefix, first = prefill(prompt_ids)
            run.reset(prefix)
        else:
            first = prompt_graph(prompt_ids)
        torch.xpu.synchronize()
        prefill_s = time.perf_counter() - before
        if prompt_graph is None:
            submit_s, wait_s = submitted - before, read_back - submitted
        history = [*prompt_ids, first]
        start = time.perf_counter()
        host_stage_s = 0.0
        for _ in range(count - 1):
            stage_start = time.perf_counter()
            run.stage(history)
            host_stage_s += time.perf_counter() - stage_start
            if graph is None:
                token = run.step()
            else:
                graph.replay()
                token = result
            history.append(run.resolve(token))
        elapsed = time.perf_counter() - start
        generated = history[len(prompt_ids):]
        if previous_ids is not None and generated != previous_ids:
            raise ValueError(f"greedy IDs differ on repetition {len(samples) + 1}")
        previous_ids = generated
        samples.append(dict(prefill_s=prefill_s, prefill_tokens_s=len(prompt_ids)/prefill_s,
                            decode_seconds=elapsed, decode_tokens_s=(count-1)/elapsed,
                            decode_host_stage_s=host_stage_s))
        if prompt_graph is None:
            samples[-1].update(prefill_to_readback_s=submit_s, prefill_readback_s=wait_s,
                               prefill_cache_reset_s=prefill_s-submit_s-wait_s)
        if prompt_graph is not None:
            samples[-1]["prefill_host_stage_s"] = prompt_graph.host_stage_s
    from qwen4_timing import summarize
    timing = summarize(samples)
    if inspect_layers is not None:
        inspect_layers(run.layer_trace, history[:-1])
    diagnostics = {}
    if inspect_hidden is not None:
        diagnostics["head_probe"] = inspect_hidden(run.final_hidden)
    if profile_stages:
        from qwen4_stage_profile import profile_step
        diagnostics["stage_profile"] = profile_step(run, history)
    if sample_steps:
        # Rebuild the request state after timing, then feed the actual IDs
        # from the measured request. Each selected score uses that step's head.
        if prompt_graph is None:
            prefix, replay_first = prefill(prompt_ids)
            run.reset(prefix)
        else:
            replay_first = prompt_graph(prompt_ids)
        if replay_first != first:
            raise ValueError("diagnostic prefill differs from the measured request")
        logit_samples = []
        for step in range(2, max(sample_steps) + 1):
            stop = len(prompt_ids) + step - 1
            run.stage(history[:stop])
            if graph is None:
                replay = run.step()
            else:
                graph.replay()
                replay = result
            if run.resolve(replay) != history[stop]:
                raise ValueError(f"diagnostic replay diverged at output {step}")
            if step in sample_steps:
                pair = top_pair(project_head(run.final_hidden, head))
                if pair["ids"][0] != history[stop]:
                    raise ValueError(f"diagnostic head diverged at output {step}")
                logit_samples.append(dict(step=step, **pair))
        diagnostics["logit_samples"] = logit_samples
    return dict(prompt=prompt_ids, ids=history[len(prompt_ids):], prefill_s=timing["prefill_s"]["median"], decode_steps=count - 1,
                decode_seconds=timing["decode_seconds"]["median"], decode_tokens_s=timing["decode_tokens_s"]["median"],
                requests=samples, timing=timing, repetitions=repetitions, mtp=False,
                warmup_prompt=warm_ids, warmup_s=warmup, graph_setup_s=graph_seconds,
                prompt_graph_setup_s=prompt_graph_setup,
                prefill_path=("long_prompt_graph" if long_graph and long else "prompt_graph" if prompt_graph
                              else "long_qsa" if long else "backbone"),
                prefill_host_stage_s=timing["prefill_host_stage_s"]["median"] if prompt_graph else None,
                decode_host_stage_s=timing["decode_host_stage_s"]["median"],
                screen_dense_fallbacks=screen_head.fallback_count if screen_head else None,
                **diagnostics,
                mapped_decode_input=run.host_decode is not None, context=capacity, kv_slots=capacity, kv_dtype=str(run.attention[3].keys.dtype),
                kv_cache_dtype=qwen4_kv.name())
