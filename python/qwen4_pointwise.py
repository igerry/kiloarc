"""BF16 single-token operations used by the fixed B70 decode graph."""
import ctypes as c

import torch
from torch.nn import functional as F

import qwen4_kv



class DeltaChunks:
    """Chunked prompt DeltaNet recurrence (64-token chunks), at most `piece` rows per launch."""

    piece = 2048

    def __init__(self, library):
        self.kernel = library.qwen4_delta_chunks
        self.kernel.argtypes = [c.c_void_p]*10 + [c.c_size_t, c.c_char_p, c.c_size_t]
        self.kernel.restype = c.c_int
        library.qwen4_delta_chunks_work.argtypes = [c.c_size_t]
        library.qwen4_delta_chunks_work.restype = c.c_size_t
        self.work = library.qwen4_delta_chunks_work

    def __call__(self, query, key, value, logdecay, beta, out, final, initial=None):
        # Pieces start on chunk boundaries, so splitting does not change the arithmetic.
        n = query.size(0)
        out = out.view(n, -1)
        work = query.new_empty((self.work(min(n, self.piece)),))
        stream = torch.xpu.current_stream(query.device)
        error = c.create_string_buffer(256)
        for start in range(0, n, self.piece):
            end = min(start + self.piece, n)
            first = initial if start == 0 else final
            if self.kernel(stream.sycl_queue, query[start:end].data_ptr(), key[start:end].data_ptr(),
                           value[start:end].data_ptr(), logdecay[start:end].data_ptr(),
                           beta[start:end].data_ptr(), out[start:end].data_ptr(), final.data_ptr(),
                           None if first is None else first.data_ptr(), work.data_ptr(), end - start,
                           error, len(error)):
                raise RuntimeError(error.value.decode())

class DecodeOps:
    def __init__(self, library, qsa_fixed_stride=False, fused_hc_up=False, hc_down_group=None, merged_qkv=False,
                 short_attention=False, fused_route=False, shared_fixed_stride=False, up_g32=False, prompt_fusions=False):
        self.merged_qkv = merged_qkv
        self.library = library
        self.shared_fixed = None
        if shared_fixed_stride:
            from qwen4_bf16 import BlockLinear
            self.shared_fixed = BlockLinear.bind(library, fixed_stride=True)
        self.short_attention = None
        if short_attention:
            self.short_attention = library.qwen4_short_attention_output
            self.short_attention.argtypes = [c.c_void_p]*7 + [c.c_size_t]*2 + [c.c_float,c.c_char_p,c.c_size_t]
            self.short_attention.restype = c.c_int
        self.hc_down = None
        if hc_down_group is not None:
            kernel = library.qwen4_w8_hc_down_staged if hc_down_group == 32 else library.qwen4_w8_hc_down
            self.hc_down = self.bind(kernel, 8)
        self.hc_up = self.bind(library.qwen4_hc_up_mix, 5) if fused_hc_up else None
        self.hc_up_weights = {}
        self.w8_hc_up = None
        if fused_hc_up:
            kernel = library.qwen4_w8_hc_up_mix_g32 if up_g32 else library.qwen4_w8_hc_up_mix
            self.w8_hc_up = self.bind(kernel, 6)
        self.qsa_fixed = None
        if qsa_fixed_stride:
            from qwen4_bf16 import BlockLinear
            self.qsa_fixed = BlockLinear.bind(library, fixed_stride=True)
        self.stage_rows = library.qwen4_stage_rows
        self.stage_rows.argtypes = [c.c_void_p] * 6 + [c.c_size_t] * 4 + [c.c_void_p, c.c_int]
        self.stage_rows.restype = None
        self.inject = self.bind(library.qwen4_inject, 4, count=True)
        self.ple_gate = self.bind(library.qwen4_ple_gate,5)
        self.ple_conv_add = self.bind(library.qwen4_ple_conv_add,7)
        # Verification rows: each row with the single-row arithmetic (absent in older libraries).
        rows = [getattr(library, name, None) for name in
                ("qwen4_ple_gate_rows", "qwen4_ple_conv_add_rows", "qwen4_hc_norm_rows")]
        self.ple_rows = None
        if all(kernel is not None for kernel in rows):
            self.ple_rows = (self.bind(rows[0], 5, count=True), self.bind(rows[1], 7, count=True),
                             self.bind(rows[2], 3, epsilon=True, count=True))
        self.conv = self.bind(library.qwen4_conv_step, 4)
        self.prompt_conv = self.bind(library.qwen4_prompt_conv, 4, count=True)
        resume_conv = getattr(library,"qwen4_prompt_conv_resume",None)
        self.prompt_conv_resume = self.bind(resume_conv,4,count=True) if resume_conv is not None else None
        # Variants reading qkv and z in place in the merged projection output (row stride as last count).
        self.prompt_conv_strided = self.strided(library,"qwen4_prompt_conv_strided",4)
        self.prompt_conv_resume_strided = self.strided(library,"qwen4_prompt_conv_resume_strided",4)
        self.prompt_delta_norm_strided = self.strided(library,"qwen4_prompt_delta_norm_strided",4,epsilon=True)
        self.delta_operands = self.bind(library.qwen4_delta_operands, 5, count=True)
        self.short_delta_mask = None
        zero_pair = getattr(library, "qwen4_delta_zero_pair", None)
        self.delta_zero_pair = self.bind(zero_pair, 7) if zero_pair is not None else None
        if prompt_fusions:
            required = ("qwen4_prompt_route", "qwen4_prompt_delta_inputs", "qwen4_prompt_delta_norm")
            if not all(hasattr(library,name) for name in required):
                raise ValueError("long prompt fusion requires a kernel library built from this source (make kiloarc)")
            self.prompt_delta_inputs = self.bind(library.qwen4_prompt_delta_inputs,11,count=True)
            self.prompt_delta_norm = self.bind(library.qwen4_prompt_delta_norm,4,epsilon=True,count=True)
            self.delta_chunks = None
            if hasattr(library,"qwen4_delta_chunks") and hasattr(library,"qwen4_prompt_delta_inputs_log"):
                self.prompt_delta_inputs_log = self.bind(library.qwen4_prompt_delta_inputs_log,11,count=True)
                self.delta_chunks = DeltaChunks(library)
        self.delta_norm = self.bind(library.qwen4_delta_norm, 4, epsilon=True)
        self.hc_combine = self.bind(library.qwen4_hc_combine, 3, count=True)
        self.hc_project = self.bind(library.qwen4_hc_projection, 6, count=True)
        self.hc_norm = self.bind(library.qwen4_hc_norm, 3, epsilon=True, count=True)
        self.residual_norm = self.bind(library.qwen4_residual_norm, 6, epsilon=True, count=True)
        words = torch.arange(65536, dtype=torch.int32, device="xpu").to(torch.uint16)
        self.silu_quarter = F.silu(words.view(torch.bfloat16) * .25)
        self.sigmoid_lut = words.view(torch.bfloat16).sigmoid()
        self.route_and_activate = None
        if fused_route:
            self.silu_lut = F.silu(words.view(torch.bfloat16))
            self.route_and_activate = library.qwen4_route_and_activate
            self.route_and_activate.argtypes = [c.c_void_p]*8 + [c.c_size_t]*4 + [c.c_int,c.c_char_p,c.c_size_t]
            self.route_and_activate.restype = c.c_int
            self.route_and_activate_fp32 = getattr(library,"qwen4_route_and_activate_fp32",None)
            if self.route_and_activate_fp32 is not None:
                self.route_and_activate_fp32.argtypes = self.route_and_activate.argtypes
                self.route_and_activate_fp32.restype = c.c_int
            self.route_with_gate = library.qwen4_route_with_shared_gate
            self.route_with_gate.argtypes = [c.c_void_p]*3 + self.route_and_activate.argtypes
            self.route_with_gate.restype = c.c_int
        self.shared_w4 = library.qwen4_w4_shared
        self.shared_w4.argtypes = [c.c_void_p] * 15 + [c.c_size_t] * 4 + [c.c_char_p, c.c_size_t]
        self.shared_w4.restype = c.c_int
        self.route = library.qwen4_top8
        self.route.argtypes = [c.c_void_p] * 4 + [c.c_size_t, c.c_int, c.c_char_p, c.c_size_t]
        self.route.restype = c.c_int
        self.prepare = library.qwen4_prepare_attention
        self.prepare.argtypes = [c.c_void_p] * 12 + [c.c_size_t, c.c_size_t, c.c_float, c.c_char_p, c.c_size_t]
        self.prepare.restype = c.c_int
        self.prepare_remember = getattr(library, "qwen4_prepare_attention_remember", None)
        if self.prepare_remember is not None:
            self.prepare_remember.argtypes = [c.c_void_p]*14+[c.c_size_t]*2+[c.c_float,c.c_char_p,c.c_size_t]
            self.prepare_remember.restype = c.c_int
        self.prepare_rows = getattr(library, "qwen4_prepare_attention_rows", None)
        if self.prepare_rows is not None:
            self.prepare_rows.argtypes = [c.c_void_p]*12+[c.c_size_t]*2+[c.c_int,c.c_float,c.c_char_p,c.c_size_t]
            self.prepare_rows.restype = c.c_int
        self.prepare_remember_rows = getattr(library, "qwen4_prepare_attention_remember_rows", None)
        if self.prepare_remember_rows is not None:
            self.prepare_remember_rows.argtypes = [c.c_void_p]*14+[c.c_size_t]*2+[c.c_int,c.c_float,c.c_char_p,c.c_size_t]
            self.prepare_remember_rows.restype = c.c_int
        self.gather_rows = getattr(library, "qwen4_qsa_live_gather_rows", None)
        if self.gather_rows is not None:
            self.gather_rows.argtypes = [c.c_void_p]*7+[c.c_size_t]*3+[c.c_int,c.c_char_p,c.c_size_t]
            self.gather_rows.restype = c.c_int
        self.sparse_prompt_rows = getattr(library, "qwen4_sparse_prompt_attention_rows", None)
        if self.sparse_prompt_rows is not None:
            self.sparse_prompt_rows.argtypes = [c.c_void_p]*11+[c.c_size_t]*5+[c.c_int,c.c_float,c.c_char_p,c.c_size_t]
            self.sparse_prompt_rows.restype = c.c_int
        self.native_dense_qsa = None
        self.invariant_qsa = getattr(library, "qwen4_invariant_qsa", None)
        if self.invariant_qsa is not None:
            self.invariant_qsa.argtypes = [c.c_void_p]*10+[c.c_size_t]*2+[c.c_float,c.c_char_p,c.c_size_t]
            self.invariant_qsa.restype = c.c_int
        # Several verification rows of sparse decode in one submission per stage.
        self.live_index_n = getattr(library, "qwen4_qsa_live_index_n", None)
        if self.live_index_n is not None:
            self.live_index_n.argtypes = [c.c_void_p]*7+[c.c_size_t]*3+[c.c_char_p,c.c_size_t]
            self.live_index_n.restype = c.c_int
        self.live_gather_n = getattr(library, "qwen4_qsa_live_gather_n", None)
        if self.live_gather_n is not None:
            self.live_gather_n.argtypes = [c.c_void_p]*7+[c.c_size_t]*3+[c.c_char_p,c.c_size_t]
            self.live_gather_n.restype = c.c_int
        self.invariant_qsa_n = getattr(library, "qwen4_invariant_qsa_n", None)
        if self.invariant_qsa_n is not None:
            self.invariant_qsa_n.argtypes = [c.c_void_p]*10+[c.c_size_t]*3+[c.c_float,c.c_char_p,c.c_size_t]
            self.invariant_qsa_n.restype = c.c_int
        # Sparse decode with the keys read from the cache through the selection (only the values gathered).
        self.invariant_qsa_cached = getattr(library, "qwen4_invariant_qsa_cached", None)
        if self.invariant_qsa_cached is not None:
            self.invariant_qsa_cached.argtypes = ([c.c_void_p]*11+[c.c_size_t]*4
                                                  +[c.c_int,c.c_float,c.c_char_p,c.c_size_t])
            self.invariant_qsa_cached.restype = c.c_int
        self.invariant_qsa_shared_n = getattr(library, "qwen4_invariant_qsa_shared_n", None)
        if self.invariant_qsa_shared_n is not None:
            self.invariant_qsa_shared_n.argtypes = [c.c_void_p]*10+[c.c_size_t]*3+[c.c_float,c.c_char_p,c.c_size_t]
            self.invariant_qsa_shared_n.restype = c.c_int
        self.index_update = getattr(library, "qwen4_index_update", None)
        if self.index_update is not None:
            self.index_update.argtypes = [c.c_void_p]*10+[c.c_float,c.c_char_p,c.c_size_t]
            self.index_update.restype = c.c_int
        self.index_update_rows = getattr(library, "qwen4_index_update_rows", None)
        if self.index_update_rows is not None:
            self.index_update_rows.argtypes = ([c.c_void_p]*5+[c.c_size_t]*2+[c.c_void_p]*2
                                               +[c.c_float,c.c_char_p,c.c_size_t])
            self.index_update_rows.restype = c.c_int
        self.prepare_draft_kv = getattr(library,"qwen4_prepare_draft_kv",None)
        if self.prepare_draft_kv is not None:
            self.prepare_draft_kv.argtypes = [c.c_void_p]*8+[c.c_size_t]*3+[c.c_float,c.c_char_p,c.c_size_t]
            self.prepare_draft_kv.restype = c.c_int
        self.prompt_dense_av = getattr(library,"qwen4_prompt_dense_av",None)
        if self.prompt_dense_av is not None:
            self.prompt_dense_av.argtypes = [c.c_void_p]*6+[c.c_size_t,c.c_char_p,c.c_size_t]
            self.prompt_dense_av.restype = c.c_int
        softmax = getattr(library,"qwen4_prompt_causal_softmax",None)
        self.prompt_softmax = None
        if softmax is not None:
            softmax.argtypes = [c.c_void_p]*2+[c.c_size_t]*3+[c.c_float,c.c_char_p,c.c_size_t]
            softmax.restype = c.c_int
            self.prompt_softmax = softmax
        self.sample_small = getattr(library,"qwen4_sample_topk",None)
        if self.sample_small is not None:
            self.sample_small.argtypes = [c.c_void_p]*5+[c.c_size_t,c.c_float,c.c_float,c.c_char_p,c.c_size_t]
            self.sample_small.restype = c.c_int

        self.sample_shortlist = getattr(library, "qwen4_sample_shortlist", None)
        if self.sample_shortlist is not None:
            self.sample_shortlist.argtypes = [c.c_void_p]*8 + [c.c_uint]*2 + [c.c_float]*2 + [c.c_char_p,c.c_size_t]
            self.sample_shortlist.restype = c.c_int

    def sample_host_output(self, stream):
        supported = getattr(self.library, "qwen4_host_input_supported", None)
        if supported is None:
            return None
        supported.argtypes, supported.restype = [c.c_void_p, c.c_void_p], c.c_int
        token = torch.empty((), dtype=torch.int64, pin_memory=True)
        return token if supported(stream.sycl_queue, token.data_ptr()) else None

    def sample_vocabulary(self, logits, uniform, k, temperature, top_p, output):
        selected = logits.new_empty((), dtype=torch.int64) if output is None else output
        peaks = logits.new_empty(logits.numel() // 128)
        threshold = logits.new_empty(())
        count = logits.new_empty((), dtype=torch.int32)
        blocks = logits.new_empty(128, dtype=torch.int32)
        queue = torch.xpu.current_stream(logits.device).sycl_queue
        args = (logits, peaks, threshold, count, blocks, uniform, selected)
        error = c.create_string_buffer(256)
        if self.sample_shortlist(queue, *(tensor.data_ptr() for tensor in args), logits.numel(),
                                 k, temperature, top_p, error, len(error)):
            raise RuntimeError(error.value.decode())
        return selected

    def causal_softmax(self, scores, offset, scale):
        """Scale, causal mask and FP32 softmax of contiguous BF16 scores [1,16,rows,keys], in place."""
        rows, keys = scores.shape[-2:]
        error = c.create_string_buffer(256)
        queue = torch.xpu.current_stream(scores.device).sycl_queue
        if self.prompt_softmax(queue,scores.data_ptr(),rows,keys,offset,scale,error,len(error)):
            raise RuntimeError(error.value.decode())
        return scores

    def dense_prompt_values(self,weights,values,gate):
        rows = gate.size(1)
        pitch = (rows+15)//16*16
        if (weights.shape!=(1,16,rows,rows) or values.shape!=(1,2,rows,256)
                or gate.shape!=(1,rows,16,256) or not values.is_contiguous()
                or weights.dtype!=torch.bfloat16 or values.dtype!=weights.dtype or gate.dtype!=weights.dtype
                or gate.stride(1)!=8192 or gate.stride(2)!=512 or gate.stride(3)!=1):
            return None
        weights = F.pad(weights,(0,pitch-rows)) if pitch!=rows else weights.contiguous()
        out = values.new_empty((1,rows,4096))
        queue = torch.xpu.current_stream(weights.device).sycl_queue
        error = c.create_string_buffer(256)
        args = (weights,values,gate,self.sigmoid_lut,out)
        if self.prompt_dense_av(queue,*(t.data_ptr() for t in args),rows,error,len(error)):
            raise RuntimeError(error.value.decode())
        return out

    def sample_topk(self, scores, ids, uniform, temperature, top_p):
        selected = ids.new_empty(())
        error = c.create_string_buffer(256)
        queue = torch.xpu.current_stream(scores.device).sycl_queue
        tensors = (scores,ids,uniform,selected)
        if self.sample_small(queue,*(x.data_ptr() for x in tensors),scores.numel(),temperature,top_p,
                             error,len(error)):
            raise RuntimeError(error.value.decode())
        return selected

    @staticmethod
    def strided(library, name, n, epsilon=False):
        kernel = getattr(library, name, None)
        if kernel is None:
            return None
        kernel.argtypes = [c.c_void_p] * (n + 1) + ([c.c_float] if epsilon else []) + [c.c_size_t] * 2 \
            + [c.c_char_p, c.c_size_t]
        kernel.restype = c.c_int
        def call(*tensors, eps=None, tokens, stride):
            error = c.create_string_buffer(256)
            stream = torch.xpu.current_stream(tensors[0].device)
            extra = ((eps,) if epsilon else ()) + (tokens, stride)
            if kernel(stream.sycl_queue, *(t.data_ptr() for t in tensors), *extra, error, len(error)):
                raise RuntimeError(error.value.decode())
        return call

    @staticmethod
    def bind(kernel, n, epsilon=False, count=False):
        extra = ([c.c_float] if epsilon else []) + ([c.c_size_t] if count else [])
        kernel.argtypes = [c.c_void_p] * (n + 1) + extra + [c.c_char_p, c.c_size_t]
        kernel.restype = c.c_int
        def call(*tensors, eps=None, tokens=None):
            error = c.create_string_buffer(256)
            stream = torch.xpu.current_stream(tensors[0].device)
            args = tuple(t.data_ptr() for t in tensors)
            extra_args = ((eps,) if epsilon else ()) + ((tokens,) if count else ())
            if kernel(stream.sycl_queue, *args, *extra_args, error, len(error)):
                raise RuntimeError(error.value.decode())
        return call

    def residual(self, residual, value, injection):
        out = torch.empty_like(residual)
        self.inject(residual, value, injection, out, tokens=residual.size(1))
        return out

    def combine_norm(self, block, residual, value, injection):
        combined = torch.empty_like(residual)
        norm = torch.empty_like(residual)
        self.residual_norm(residual, block.hc_norm.weight, norm, value, injection, combined,
                           eps=block.hc_norm.eps, tokens=residual.size(1))
        return combined, norm

    def mix(self, block, x, norm=None):
        if norm is None:
            norm = torch.empty_like(x)
            self.hc_norm(x, block.hc_norm.weight, norm, eps=block.hc_norm.eps, tokens=x.size(1))
        projected_inject = x.new_empty((*x.shape[:-1], 4))
        proj = block.input_mix_weight_down
        if proj.out_features != 256:
            raise ValueError("unsupported HC low-rank width")
        if self.hc_down is not None and x.shape == (1, 1, 8192):
            dots = torch.empty_like(proj.scales, dtype=torch.float32)
            low = x.new_empty((1,1,256))
            self.hc_down(norm, proj.data, proj.scales, block.block_inject_weight.weight, self.silu_quarter,
                         dots, low, projected_inject)
        elif hasattr(block.block_inject_weight, "weight"):
            down = proj(norm)
            low = torch.empty_like(down)
            self.hc_project(norm, block.block_inject_weight.weight, projected_inject,
                            down, self.silu_quarter, low, tokens=x.size(1))
        else:
            projected_inject = block.block_inject_weight(norm)
            low = F.silu(proj(norm) * .25)
        out = x.new_empty((*x.shape[:-1], 2048))
        if self.hc_up is not None and x.shape == (1, 1, 8192):
            if block in self.hc_up_weights:
                self.hc_up(low, self.hc_up_weights[block], norm, self.sigmoid_lut, out)
            else:
                proj = block.input_mix_weight_up
                self.w8_hc_up(low, proj.data, proj.scales, norm, self.sigmoid_lut, out)
        else:
            self.hc_combine(norm, block.input_mix_weight_up(low), out, tokens=x.size(1))
        return out, x, projected_inject.contiguous()

    def pack_hc_up(self, block):
        from qwen4_dense_w8 import W8Linear
        if isinstance(block.input_mix_weight_up, W8Linear):
            if (block.input_mix_weight_up.out_features, block.input_mix_weight_up.in_features) != (8192, 256):
                raise ValueError("unexpected W8 four-stream projection shape")
            return
        weight = block.input_mix_weight_up.weight
        if weight.shape != (8192, 256) or weight.dtype != torch.bfloat16:
            raise ValueError("fused four-stream projection requires [8192,256] BF16")
        self.hc_up_weights[block] = (weight.reshape(4,128,16,16,8,2)
                                     .permute(1,0,3,4,2,5).contiguous())

    def top8(self, router, normalize):
        probs = router.softmax(-1, dtype=torch.float32)
        n = probs.size(0)
        ids = torch.empty((n, 8), dtype=torch.int64, device=router.device)
        weights = torch.empty_like(ids, dtype=torch.float32)
        error = c.create_string_buffer(256)
        stream = torch.xpu.current_stream(router.device)
        if self.route(stream.sycl_queue, probs.data_ptr(), ids.data_ptr(), weights.data_ptr(), n,
                      int(normalize), error, len(error)):
            raise RuntimeError(error.value.decode())
        return weights, ids

    def shared_inputs(self, router, gate, up, normalize, scalar=None, *, scalar_launch=None):
        n = router.size(0)
        if (router.shape != (n,256) or gate.shape != (n,512) or up.shape != gate.shape or
                router.dtype not in (torch.bfloat16,torch.float32) or router.stride(-1) != 1 or
                any(t.dtype != torch.bfloat16 or t.stride(-1) != 1 for t in (gate,up))):
            raise ValueError("unexpected shared expert or router projections")
        active = gate.new_empty((n,512))
        ids = gate.new_empty((n,8),dtype=torch.int64)
        weights = gate.new_empty((n,8),dtype=torch.float32)
        tensors = (router,gate,up,self.silu_lut,ids,weights,active)
        error = c.create_string_buffer(256)
        queue = torch.xpu.current_stream(gate.device).sycl_queue
        launch = self.route_and_activate_fp32 if router.dtype == torch.float32 else self.route_and_activate
        if scalar is not None:
            launch = self.route_with_gate if scalar_launch is None else scalar_launch
            tensors += scalar
        if launch(queue, *(t.data_ptr() for t in tensors), n, router.stride(0), gate.stride(0),
                                   up.stride(0), int(normalize), error, len(error)):
            raise RuntimeError(error.value.decode())
        return weights, ids, active

    def attention_inputs(self, block, x, rope, pos, keys, values, q_proj=None, qkv=None, *, remember=None):
        if qkv is None:
            qgate = (block.q_proj if q_proj is None else q_proj)(x)
            k, v = block.k_proj(x), block.v_proj(x)
        else:
            combined = qkv(x)
            qgate, k, v = (part.contiguous() for part in combined.split((8192,512,512), dim=-1))
        return self.append_qkv(block,qgate,k,v,rope,pos,keys,values, hidden=x, remember=remember)

    def seed_attention_cache(self, block, x, rope, keys, values, offset):
        key = block.k_proj(x)
        value = block.v_proj(x)
        args = (key,value,block.k_norm.weight,*rope,keys,values)
        error = c.create_string_buffer(256)
        queue = torch.xpu.current_stream(x.device).sycl_queue
        if self.prepare_draft_kv(queue,*(t.data_ptr() for t in args),x.size(1),keys.size(2),offset,
                                 block.q_norm.eps,error,len(error)):
            raise RuntimeError(error.value.decode())

    def append_qkv(self, block, qgate, k, v, rope, pos, keys, values, *, hidden=None, remember=None):
        n = qgate.size(1)
        query = qgate.new_empty((1,16,n,256))
        tensors = (qgate,k,v,block.q_norm.weight,block.k_norm.weight,*rope,pos,query,keys,values)
        error = c.create_string_buffer(256)
        stream = torch.xpu.current_stream(qgate.device)
        rows = qwen4_kv.is_rows(keys)
        prepare = self.prepare_rows if rows else self.prepare
        if remember is not None:
            prepare = self.prepare_remember_rows if rows else self.prepare_remember
            tensors += (hidden.contiguous(), remember)
        if rows:
            if not keys.is_contiguous() or not values.is_contiguous() or keys.shape != values.shape:
                raise ValueError("quantized K/V caches must be contiguous")
            status = prepare(stream.sycl_queue,*(t.data_ptr() for t in tensors),n,keys.size(2),
                             qwen4_kv.code(keys),block.q_norm.eps,error,len(error))
        else:
            status = prepare(stream.sycl_queue,*(t.data_ptr() for t in tensors),n,keys.size(2),
                             block.q_norm.eps,error,len(error))
        if status:
            raise RuntimeError(error.value.decode())
        return query,qgate.view(1,n,16,512)[...,256:]

    def install_sparse_prompt(self):
        fn = getattr(self.library,"qwen4_sparse_prompt_attention",None)
        if fn is None:
            raise ValueError("the compute library has no sparse prompt QSA kernel")
        fn.argtypes = [c.c_void_p]*11 + [c.c_size_t]*2 + [c.c_float,c.c_char_p,c.c_size_t]
        fn.restype = c.c_int
        self.sparse_prompt = fn
        self.sparse_prompt_strided = getattr(self.library,"qwen4_sparse_prompt_attention_strided",None)
        if self.sparse_prompt_strided is not None:
            self.sparse_prompt_strided.argtypes = [c.c_void_p]*11 + [c.c_size_t]*3 + [c.c_float,c.c_char_p,c.c_size_t]
            self.sparse_prompt_strided.restype = c.c_int
        self.sparse_prompt_packed = getattr(self.library,"qwen4_sparse_prompt_attention_packed",None)
        if self.sparse_prompt_packed is not None:
            self.sparse_prompt_packed.argtypes = [c.c_void_p]*11 + [c.c_size_t]*5 + [c.c_float,c.c_char_p,c.c_size_t]
            self.sparse_prompt_packed.restype = c.c_int

    def install_prompt_index(self, *, torch_scores=False):
        name = "qwen4_qsa_prompt_rank" if torch_scores else "qwen4_qsa_prompt_index"
        fn = getattr(self.library,name,None)
        if fn is None:
            raise ValueError("the compute library has no batched QSA index kernel")
        pointers = 3 if torch_scores else 6
        fn.argtypes = [c.c_void_p]*pointers+[c.c_size_t]*3+[c.c_char_p,c.c_size_t]
        fn.restype = c.c_int
        self.prompt_index,self.torch_index_scores = fn,torch_scores
        self.index_head_reduce = getattr(self.library,"qwen4_qsa_prompt_head_reduce",None)
        if self.index_head_reduce is not None:
            self.index_head_reduce.argtypes = [c.c_void_p]*3+[c.c_size_t]*2+[c.c_char_p,c.c_size_t]
            self.index_head_reduce.restype = c.c_int

    def sparse_prompt_indices(self, query, pools, prefix):
        rows,groups = query.size(1),pools.size(1)
        if (query.shape!=(1,rows,4,128) or pools.shape!=(1,groups,128)
                or query.dtype!=torch.bfloat16 or pools.dtype!=query.dtype):
            raise ValueError("unexpected sparse prompt index layout")
        indices = query.new_empty((1,rows,2051),dtype=torch.int64)
        error = c.create_string_buffer(256)
        queue = torch.xpu.current_stream(query.device).sycl_queue
        if self.torch_index_scores:
            if self.index_head_reduce is None:
                from qwen4_sparse import group_scores
                scores = group_scores(query,pools,128).contiguous()
            else:
                products = (query.float() @ pools.float().transpose(-1,-2).unsqueeze(1)).contiguous()
                scores = products.new_empty((rows,groups))
                if self.index_head_reduce(queue,products.data_ptr(),scores.data_ptr(),groups,rows,error,len(error)):
                    raise RuntimeError(error.value.decode())
            tensors = (scores,indices)
        else:
            query,pools = query.contiguous(),pools.contiguous()
            packed = pools.new_empty(((groups+15)//16)*16*128)
            scores = query.new_empty((rows,groups),dtype=torch.float32)
            tensors = (query,pools,packed,scores,indices)
        if self.prompt_index(queue,*(t.data_ptr() for t in tensors),groups,rows,prefix,error,len(error)):
            raise RuntimeError(error.value.decode())
        return indices

    def sparse_prompt_attention(self, q, keys, values, gate, indices, scale, *, packed=None):
        if qwen4_kv.is_rows(keys):
            return self.sparse_prompt_attention_rows(q, keys, values, gate, indices, scale, packed=packed)
        rows,context = q.size(2),keys.size(2)
        if (q.shape != (1,16,rows,256) or keys.shape != (1,2,context,256)
                or values.shape != keys.shape or indices.shape != (1,rows,2051)
                or indices.dtype != torch.int64 or q.dtype != torch.bfloat16
                or keys.dtype != q.dtype or values.dtype != q.dtype or gate.dtype != q.dtype
                or gate.stride(1) != 8192 or gate.stride(-2) != 512 or gate.stride(-1) != 1
                or keys.stride()[1:]!=values.stride()[1:] or keys.stride()[2:]!=(256,1)
                or keys.stride(1)%256 or not q.is_contiguous() or not indices.is_contiguous()):
            raise ValueError("unexpected sparse prompt QSA layout")
        if packed is None:
            shape = (2,(context+3)//4,16,64)
            packed_keys,packed_values = q.new_empty(shape),q.new_empty(shape)
        else:
            packed_keys,packed_values,begin = packed
        scores = q.new_empty((rows,16,2064))
        out = q.new_empty((1,rows,4096))
        error = c.create_string_buffer(256)
        queue = torch.xpu.current_stream(q.device).sycl_queue
        tensors = (q,keys,values,indices,gate,self.sigmoid_lut,packed_keys,packed_values,scores,out)
        stride = keys.stride(1)//256
        launch,sizes = self.sparse_prompt,(context,rows)
        if packed is not None:
            launch,sizes = self.sparse_prompt_packed,(context,rows,stride,packed_keys.size(1),begin)
        elif stride!=context:
            launch = self.sparse_prompt_strided
            if launch is None:
                raise ValueError("the sparse prompt kernel requires contiguous K/V")
            sizes += (stride,)
        if launch(queue,*(v.data_ptr() for v in tensors),*sizes,scale,error,len(error)):
            raise RuntimeError(error.value.decode())
        return out

    def sparse_prompt_attention_rows(self, q, keys, values, gate, indices, scale, *, packed=None):
        rows,context = q.size(2),keys.size(2)
        if (q.shape != (1,16,rows,256) or keys.shape != (1,2,context,keys.size(-1))
                or values.shape != keys.shape or keys.stride() != values.stride() or indices.shape != (1,rows,2051)
                or indices.dtype != torch.int64 or q.dtype != torch.bfloat16 or gate.dtype != q.dtype
                or gate.stride(1) != 8192 or gate.stride(-2) != 512 or gate.stride(-1) != 1
                or keys.stride(-2) != keys.size(-1) or keys.stride(-1) != 1 or keys.stride(1) % keys.size(-1)
                or not q.is_contiguous() or not indices.is_contiguous()):
            raise ValueError("unexpected quantized sparse prompt QSA layout")
        if self.sparse_prompt_rows is None:
            raise ValueError("the compute library has no quantized sparse prompt QSA kernel")
        if packed is None:
            shape = (2,(context+3)//4,qwen4_kv.packed_width())
            packed_keys,packed_values,begin = q.new_empty(shape),q.new_empty(shape),0
        else:
            packed_keys,packed_values,begin = packed
        scores = q.new_empty((rows,16,2064))
        out = q.new_empty((1,rows,4096))
        error = c.create_string_buffer(256)
        queue = torch.xpu.current_stream(q.device).sycl_queue
        tensors = (q,keys,values,indices,gate,self.sigmoid_lut,packed_keys,packed_values,scores,out)
        sizes = (context,rows,keys.stride(1)//keys.size(-1),packed_keys.size(1),begin)
        if self.sparse_prompt_rows(queue,*(v.data_ptr() for v in tensors),*sizes,qwen4_kv.code(keys),
                                   scale,error,len(error)):
            raise RuntimeError(error.value.decode())
        return out

    def invariant_attention(self, q, keys, values, gate, positions, slots, scale):
        """One-row dense decode QSA that depends on the causal length only."""
        if qwen4_kv.is_rows(keys):
            keys, values = qwen4_kv.dense(keys[:, :, :slots], values[:, :, :slots])
        q = q.contiguous()
        capacity = keys.size(2)
        if (q.numel() != 4096 or gate.stride(-2) != 512 or gate.stride(-1) != 1
                or not keys.is_contiguous() or not values.is_contiguous()):
            raise ValueError("unexpected invariant QSA layout")
        out = q.new_empty((1,1,4096))
        scores = q.new_empty((16,slots))
        probabilities = q.new_empty((16,(slots+15)//16*16))
        error = c.create_string_buffer(256)
        queue = torch.xpu.current_stream(q.device).sycl_queue
        tensors = (q,keys,values,gate,self.sigmoid_lut,positions,scores,out,probabilities)
        if self.invariant_qsa(queue,*(t.data_ptr() for t in tensors),slots,capacity,scale,error,len(error)):
            raise RuntimeError(error.value.decode())
        return out

    def native_attention(self, q, keys, values, gate, positions, slots, scale, mask=None, *, dense=False, sparse=False, compatible=False):
        if qwen4_kv.is_rows(keys):
            keys, values = qwen4_kv.dense(keys[:, :, :slots], values[:, :, :slots])
        q = q.contiguous()
        capacity, rows = keys.size(2), q.size(2)
        if (not 129 <= slots <= min(2051, capacity) or rows not in (1,2) or
                gate.stride(-2) != 512 or gate.stride(-1) != 1 or
                not keys.is_contiguous() or not values.is_contiguous()):
            raise ValueError("unexpected native QSA layout")
        out = q.new_empty((1,rows,4096))
        pitch = (slots+15)//16*16
        error = c.create_string_buffer(256)
        stream = torch.xpu.current_stream(q.device)
        fn = self.native_qsa
        stage = self.native_qsa_stage
        if compatible and stage == "weighted" and self.native_compatible_qsa is not None:
            fn = self.native_compatible_qsa
        elif dense and self.native_dense_qsa is not None:
            fn, stage = self.native_dense_qsa, "av-fused"
        if stage in ("weighted","av","av-fused"):
            grouped = q.transpose(1,2).reshape(rows,2,8,256)
            dots = torch.matmul(grouped, keys[:, :, :slots].transpose(-1,-2)).contiguous()
        if stage in ("av","av-fused"):
            if stage=="av-fused":
                scores = torch.empty_like(dots)
                if self.scale_mask(stream.sycl_queue,dots.data_ptr(),positions.data_ptr(),scores.data_ptr(),
                                   rows,slots,scale,error,len(error)):
                    raise RuntimeError(error.value.decode())
                probabilities = scores.softmax(-1)
            else:
                if mask is None:
                    mask = torch.arange(slots,device=q.device)>positions.reshape(-1,1)
                scores = (dots*scale).masked_fill(mask.reshape(-1,1,1,slots),float("-inf"))
                probabilities = scores.softmax(-1,dtype=torch.float32).to(q.dtype)
            if pitch!=slots:
                probabilities = F.pad(probabilities,(0,pitch-slots))
            tensors = (probabilities,values,gate,self.sigmoid_lut,positions,out)
            sizes = (rows,slots,capacity)
        else:
            probabilities = q.new_empty((rows,16,pitch))
            if stage == "weighted":
                tensors = (dots,values,gate,self.sigmoid_lut,positions,out,probabilities)
            else:
                dots = q.new_empty((rows,16,slots))
                tensors = (q,keys,values,gate,self.sigmoid_lut,positions,dots,out,probabilities)
            sizes = (rows,slots,capacity,scale)
        if sparse and stage == "weighted" and self.native_sparse_weighted is not None:
            fn, sizes = self.native_sparse_weighted, (slots, scale)
        if fn(stream.sycl_queue,*(t.data_ptr() for t in tensors),*sizes,error,len(error)):
            raise RuntimeError(error.value.decode())
        return out

    def update_sparse_index(self, indexer, hidden, rope, position, tail, pools):
        qk = indexer.index_qk_proj(hidden)
        query = qk.new_empty((1, 1, 4, 128))
        queue = torch.xpu.current_stream(hidden.device).sycl_queue
        tensors = (qk, indexer.q_layernorm.weight, indexer.k_layernorm.weight,
                   *rope, position, tail, pools, query)
        error = c.create_string_buffer(256)
        if self.index_update(queue, *(tensor.data_ptr() for tensor in tensors),
                             indexer.q_layernorm.eps, error, len(error)):
            raise RuntimeError(error.value.decode())
        return query

    def update_sparse_index_rows(self, indexer, projected, rope, start, tail, pools):
        """Projected index features of positions ``start..``, as ``update_sparse_index`` of each
        row in order would leave the tail and the compressed keys (no queries)."""
        if projected.dtype != torch.bfloat16 or projected.shape[-1] != 640 or not projected.is_contiguous():
            raise ValueError("the index row update needs contiguous BF16 projected rows")
        rows = projected.numel() // 640
        queue = torch.xpu.current_stream(projected.device).sycl_queue
        error = c.create_string_buffer(256)
        if self.index_update_rows(queue, projected.data_ptr(), indexer.k_layernorm.weight.data_ptr(),
                                  *(part.data_ptr() for part in rope), start, rows,
                                  tail.data_ptr(), pools.data_ptr(), indexer.q_layernorm.eps, error, len(error)):
            raise RuntimeError(error.value.decode())

    def sparse_attention(self, q, keys, values, gate, positions, query, pools, slots, scale):
        query = query.contiguous()
        if query.shape != (1,1,4,128) or query.dtype != torch.bfloat16 or not pools.is_contiguous():
            raise ValueError("unexpected native QSA index layout")
        if pools.dtype != torch.bfloat16 or slots//4 > pools.size(1):
            raise ValueError("native QSA index requires BF16 compressed keys for each group")
        groups, keep, pitch = slots//4, 512, 2051
        scores = query.new_empty(groups,dtype=torch.float32)
        indices = positions.new_empty(pitch)
        last = positions.new_empty(1)
        if qwen4_kv.is_rows(keys) and (not keys.is_contiguous() or not values.is_contiguous()):
            raise ValueError("quantized K/V caches must be contiguous")
        error = c.create_string_buffer(256)
        queue = torch.xpu.current_stream(query.device).sycl_queue
        tensors = (query,pools,positions,scores,indices,last)
        if self.live_index(queue,*(v.data_ptr() for v in tensors),groups,keep,error,len(error)):
            raise RuntimeError(error.value.decode())
        if self.cached_ready(keys):
            return self.cached_attention(q,keys,values,gate,indices,last,1,pitch,scale)
        selected_keys, selected_values = (v.new_empty((1,2,pitch,256)) for v in (keys,values))
        tensors = (keys,values,indices,selected_keys,selected_values,last)
        if qwen4_kv.is_rows(keys):
            status = self.gather_rows(queue,*(v.data_ptr() for v in tensors),1,keys.size(2),pitch,
                                      qwen4_kv.code(keys),error,len(error))
        else:
            gather = self.live_gather_grouped or self.live_gather
            status = gather(queue,*(v.data_ptr() for v in tensors),keys.size(2),pitch,error,len(error))
        if status:
            raise RuntimeError(error.value.decode())
        if self.invariant_qsa is not None:
            # Below the token budget every key is selected in KV order, so
            # this matches dense decode exactly.
            return self.invariant_attention(q,selected_keys,selected_values,gate,last,pitch,scale)
        return self.native_attention(q,selected_keys,selected_values,gate,last,pitch,scale,sparse=True)

    def cached_ready(self, keys):
        return (self.invariant_qsa_cached is not None and getattr(self, "sigmoid_lut", None) is not None
                and (self.gather_rows is not None if qwen4_kv.is_rows(keys)
                     else getattr(self, "live_gather_grouped", None) is not None and self.live_gather_n is not None))

    def cached_attention(self, q, keys, values, gate, indices, last, rows, pitch, scale):
        """Sparse decode of 1-4 rows from their selections: the values are gathered, the scores
        read the keys from the cache; the arithmetic of invariant_attention / invariant_qsa_n."""
        if (keys.shape != values.shape or keys.size(1) != 2 or not keys.is_contiguous() or not values.is_contiguous()
                or gate.stride(-2) != 512 or gate.stride(-1) != 1 or q.numel() != rows*4096):
            raise ValueError("unexpected cached QSA layout")
        context = keys.size(2)
        selected_values = q.new_empty((rows,2,pitch,256))
        error = c.create_string_buffer(256)
        queue = torch.xpu.current_stream(q.device).sycl_queue
        if qwen4_kv.is_rows(keys):
            status = self.gather_rows(queue,keys.data_ptr(),values.data_ptr(),indices.data_ptr(),None,
                                      selected_values.data_ptr(),last.data_ptr(),rows,context,pitch,
                                      qwen4_kv.code(keys),error,len(error))
            code = qwen4_kv.code(keys)
        else:
            if rows == 1:
                status = self.live_gather_grouped(queue,keys.data_ptr(),values.data_ptr(),indices.data_ptr(),None,
                                                  selected_values.data_ptr(),last.data_ptr(),context,pitch,
                                                  error,len(error))
            else:
                status = self.live_gather_n(queue,keys.data_ptr(),values.data_ptr(),indices.data_ptr(),None,
                                            selected_values.data_ptr(),last.data_ptr(),context,pitch,rows,
                                            error,len(error))
            code = -1
        if status:
            raise RuntimeError(error.value.decode())
        # Row-major queries: each row's sixteen heads are one 4096-wide block.
        grouped = q.transpose(1,2).contiguous() if rows > 1 else q.contiguous()
        out = q.new_empty((1,rows,4096))
        scores = q.new_empty((rows,16,pitch))
        probabilities = q.new_empty((rows,16,(pitch+15)//16*16))
        tensors = (grouped,keys,indices,selected_values,gate,self.sigmoid_lut,last,scores,out,probabilities)
        if self.invariant_qsa_cached(queue,*(t.data_ptr() for t in tensors),rows,pitch,pitch,context,code,scale,
                                     error,len(error)):
            raise RuntimeError(error.value.decode())
        return out

    @property
    def dense_rows_ready(self):
        return (self.invariant_qsa_shared_n is not None and self.invariant_qsa is not None
                and getattr(self, "sigmoid_lut", None) is not None)

    def dense_attention_rows(self, q, keys, values, gate, positions, slots, scale):
        """Dense decode of 2-4 consecutive rows over one cache, each row exactly as
        invariant_attention computes it alone. q is (1, 16, rows, 256), gate (1, rows, 16, 256)
        with row stride 8192, positions (rows,) the rows' absolute positions."""
        rows = q.size(2)
        if qwen4_kv.is_rows(keys):
            keys, values = qwen4_kv.dense(keys[:, :, :slots], values[:, :, :slots])
        capacity = keys.size(2)
        if (not 2 <= rows <= 4 or q.shape != (1,16,rows,256) or gate.shape != (1,rows,16,256)
                or gate.stride(1) != 8192 or gate.stride(-2) != 512 or gate.stride(-1) != 1
                or positions.shape != (rows,) or positions.dtype != torch.int64
                or not 0 < slots <= min(2051, capacity)
                or not keys.is_contiguous() or not values.is_contiguous()):
            raise ValueError("unexpected dense QSA rows layout")
        positions = positions.contiguous()
        grouped = q.transpose(1,2).contiguous()
        out = q.new_empty((1,rows,4096))
        scores = q.new_empty((rows,16,slots))
        probabilities = q.new_empty((rows,16,(slots+15)//16*16))
        error = c.create_string_buffer(256)
        queue = torch.xpu.current_stream(q.device).sycl_queue
        tensors = (grouped,keys,values,gate,self.sigmoid_lut,positions,scores,out,probabilities)
        if self.invariant_qsa_shared_n(queue,*(t.data_ptr() for t in tensors),rows,slots,capacity,scale,
                                       error,len(error)):
            raise RuntimeError(error.value.decode())
        return out

    @property
    def sparse_rows_ready(self):
        return (self.live_index_n is not None and self.live_gather_n is not None
                and self.invariant_qsa_n is not None and self.invariant_qsa is not None)

    def sparse_attention_rows(self, q, keys, values, gate, positions, query, pools, slots, scale):
        """Sparse decode of 2-4 consecutive rows, each with the arithmetic of sparse_attention
        on that row alone. q is (1, 16, rows, 256), gate (1, rows, 16, 256) with row stride
        8192, query (1, rows, 4, 128). Returns (1, rows, 4096)."""
        rows = positions.numel()
        groups, keep, pitch = slots//4, 512, 2051
        if (not 2 <= rows <= 4 or query.shape != (1,rows,4,128) or query.dtype != torch.bfloat16
                or pools.dtype != query.dtype or not pools.is_contiguous() or groups > pools.size(1)
                or groups < keep):
            raise ValueError("unexpected QSA row index layout")
        if (keys.shape != values.shape or keys.size(1) != 2 or keys.size(2) != slots
                or not keys.is_contiguous() or not values.is_contiguous()
                or q.shape != (1,16,rows,256) or gate.shape != (1,rows,16,256) or gate.stride(1) != 8192
                or gate.stride(-2) != 512 or gate.stride(-1) != 1
                or positions.shape != (rows,) or not positions.is_contiguous()):
            raise ValueError("unexpected QSA row cache layout")
        scores = query.new_empty((rows,groups),dtype=torch.float32)
        indices = positions.new_empty((rows,pitch))
        last = positions.new_empty(rows)
        error = c.create_string_buffer(256)
        queue = torch.xpu.current_stream(q.device).sycl_queue
        tensors = (query.contiguous(),pools,positions,scores,indices,last)
        if self.live_index_n(queue,*(t.data_ptr() for t in tensors),groups,keep,rows,error,len(error)):
            raise RuntimeError(error.value.decode())
        if self.cached_ready(keys):
            return self.cached_attention(q,keys,values,gate,indices,last,rows,pitch,scale)
        selected_keys,selected_values = (v.new_empty((rows,2,pitch,256)) for v in (keys,values))
        tensors = (keys,values,indices,selected_keys,selected_values,last)
        if qwen4_kv.is_rows(keys):
            status = self.gather_rows(queue,*(t.data_ptr() for t in tensors),rows,keys.size(2),pitch,
                                      qwen4_kv.code(keys),error,len(error))
        else:
            status = self.live_gather_n(queue,*(t.data_ptr() for t in tensors),keys.size(2),pitch,rows,
                                        error,len(error))
        if status:
            raise RuntimeError(error.value.decode())
        # Row-major queries: each row's sixteen heads are one 4096-wide block.
        grouped = q.transpose(1,2).contiguous()
        out = q.new_empty((1,rows,4096))
        logits = q.new_empty((rows,16,pitch))
        probabilities = q.new_empty((rows,16,(pitch+15)//16*16))
        tensors = (grouped,selected_keys,selected_values,gate,self.sigmoid_lut,last,logits,out,probabilities)
        if self.invariant_qsa_n(queue,*(t.data_ptr() for t in tensors),rows,pitch,pitch,scale,error,len(error)):
            raise RuntimeError(error.value.decode())
        return out

    def sparse_attention_pair(self, q, keys, values, gate, positions, query, pools, slots, scale):
        groups, keep, pitch = slots//4, 512, 2051
        if (query.shape!=(1,2,4,128) or query.dtype!=torch.bfloat16 or pools.dtype!=query.dtype
                or not pools.is_contiguous() or groups>pools.size(1)):
            raise ValueError("unexpected QSA pair index layout")
        if (keys.shape!=values.shape or keys.shape!=(1,2,slots,keys.size(-1))
                or not keys.is_contiguous() or not values.is_contiguous()
                or gate.shape!=(1,2,16,256) or gate.stride(1)!=8192 or gate.stride(-2)!=512
                or gate.stride(-1)!=1 or positions.shape!=(2,) or not positions.is_contiguous()):
            raise ValueError("unexpected QSA pair cache layout")
        scores = query.new_empty((2,groups),dtype=torch.float32)
        indices = positions.new_empty((2,pitch))
        last = positions.new_empty(2)
        selected_keys,selected_values = (v.new_empty((2,2,pitch,256)) for v in (keys,values))
        error = c.create_string_buffer(256)
        queue = torch.xpu.current_stream(q.device).sycl_queue
        tensors = (query.contiguous(),pools,positions,scores,indices,last)
        if self.live_index_pair(queue,*(t.data_ptr() for t in tensors),groups,keep,error,len(error)):
            raise RuntimeError(error.value.decode())
        tensors = (keys,values,indices,selected_keys,selected_values,last)
        if qwen4_kv.is_rows(keys):
            status = self.gather_rows(queue,*(t.data_ptr() for t in tensors),2,keys.size(2),pitch,
                                      qwen4_kv.code(keys),error,len(error))
        else:
            status = self.live_gather_pair(queue,*(t.data_ptr() for t in tensors),keys.size(2),pitch,error,len(error))
        if status:
            raise RuntimeError(error.value.decode())
        if self.invariant_qsa is not None:
            # Each row repeats the one-row arithmetic, so speculation does
            # not change the result.
            return torch.cat([self.invariant_attention(q[:,:,j:j+1],selected_keys[j:j+1],selected_values[j:j+1],
                                                       gate[:,j:j+1],last[j:j+1],pitch,scale)
                              for j in range(2)],dim=1)
        grouped = q.transpose(1,2).reshape(2,2,8,256)
        dots = torch.matmul(grouped,selected_keys.transpose(-1,-2)).contiguous()
        out = q.new_empty((1,2,4096))
        probabilities = q.new_empty((2,16,2064))
        tensors = (dots,selected_values,gate,self.sigmoid_lut,last,out,probabilities)
        if self.native_weighted_pair(queue,*(t.data_ptr() for t in tensors),scale,error,len(error)):
            raise RuntimeError(error.value.decode())
        return out

    def install_dense_qsa(self):
        self.native_dense_qsa = self.library.qwen4_av_qsa
        self.native_dense_qsa.argtypes = [c.c_void_p]*7+[c.c_size_t]*3+[c.c_char_p,c.c_size_t]
        self.native_dense_qsa.restype = c.c_int
        self.scale_mask = self.library.qwen4_qsa_scale_mask
        self.scale_mask.argtypes = [c.c_void_p]*4+[c.c_size_t]*2+[c.c_float,c.c_char_p,c.c_size_t]
        self.scale_mask.restype = c.c_int

    def install_native_qsa(self, stage="weighted"):
        name,pointers = {"av":("qwen4_av_qsa",7),"av-fused":("qwen4_av_qsa",7),
                         "weighted":("qwen4_weighted_qsa",8),
                         "full":("qwen4_decode_qsa",10)}[stage]
        fn = getattr(self.library,name,None)
        if fn is None:
            raise ValueError("the compute library has no requested native QSA decoder")
        fn.argtypes = [c.c_void_p]*pointers+[c.c_size_t]*3+([] if stage.startswith("av") else [c.c_float])+[c.c_char_p,c.c_size_t]
        fn.restype = c.c_int
        self.native_qsa, self.native_qsa_stage = fn, stage
        self.native_compatible_qsa = getattr(self.library,"qwen4_weighted_qsa_b70",None)
        if self.native_compatible_qsa is not None:
            self.native_compatible_qsa.argtypes = [c.c_void_p]*8+[c.c_size_t]*3+[c.c_float,c.c_char_p,c.c_size_t]
            self.native_compatible_qsa.restype = c.c_int
        if stage=="av-fused":
            self.install_dense_qsa()
            # An explicit stage change is used by component comparisons.
            self.native_dense_qsa = None
        self.live_index = getattr(self.library,"qwen4_qsa_live_index",None)
        self.live_gather = getattr(self.library,"qwen4_qsa_live_gather",None)
        self.live_gather_grouped = getattr(self.library,"qwen4_live_gather_grouped",None)
        self.native_sparse_weighted = getattr(self.library,"qwen4_weighted_sparse_fast",None)
        if self.native_sparse_weighted is not None:
            self.native_sparse_weighted.argtypes = [c.c_void_p]*8+[c.c_size_t,c.c_float,c.c_char_p,c.c_size_t]
            self.native_sparse_weighted.restype = c.c_int
        self.live_index_pair = getattr(self.library,"qwen4_qsa_live_index_pair",None)
        self.live_gather_pair = getattr(self.library,"qwen4_qsa_live_gather_pair",None)
        for kernel in (self.live_index,self.live_gather,self.live_gather_grouped,self.live_index_pair,self.live_gather_pair):
            if kernel is not None:
                kernel.argtypes = [c.c_void_p]*7+[c.c_size_t]*2+[c.c_char_p,c.c_size_t]
                kernel.restype = c.c_int
        self.native_weighted_pair = getattr(self.library,"qwen4_weighted_qsa_pair",None)
        if self.native_weighted_pair is not None:
            self.native_weighted_pair.argtypes = [c.c_void_p]*8+[c.c_float,c.c_char_p,c.c_size_t]
            self.native_weighted_pair.restype = c.c_int

    def weighted_values(self, dots, values, gate, pos, scale):
        if qwen4_kv.is_rows(values):
            _, values = qwen4_kv.dense(values[:, :, :dots.size(-1)], values[:, :, :dots.size(-1)])
        if gate.stride(-2) != 512 or gate.stride(-1) != 1 or not dots.is_contiguous() or not values.is_contiguous():
            raise ValueError("unexpected cached QSA tensor layout")
        out = dots.new_empty((1,1,4096))
        args = (dots, values, gate, self.sigmoid_lut, pos, out)
        error = c.create_string_buffer(256)
        queue = torch.xpu.current_stream(dots.device).sycl_queue
        if self.short_attention(queue, *(a.data_ptr() for a in args), dots.size(-1), values.size(2),
                                scale, error, len(error)):
            raise RuntimeError(error.value.decode())
        return out


class SharedAndRouted:
    def __init__(self, block, ops):
        self.block = block
        self.ops = ops
        shared = block.shared_expert
        self.weights = self.packed = None
        self.shared_in = self.routing_weights = None
        self.fixed_in = self.fixed_down = None
        self.combined_shared_down = None
        self.trace_route = False
        self.project_fp32 = getattr(block.gate,"project_fp32",None)
        self.fixed_route = None
        if hasattr(block.gate, "weight") and not hasattr(shared.gate_proj, "weight"):
            from qwen4_dense_w8 import W8Linear
            self.routing_weights = torch.cat((block.gate.weight, block.shared_expert_gate.weight))
            self.shared_in = W8Linear.join((shared.gate_proj, shared.up_proj))
            shared.gate_proj = self.shared_in.rows_view(0,512)
            shared.up_proj = self.shared_in.rows_view(512,1024)
        elif hasattr(block.gate, "weight"):
            self.weights = torch.cat((block.gate.weight,shared.gate_proj.weight,shared.up_proj.weight,
                                      block.shared_expert_gate.weight))
            if ops.shared_fixed is not None:
                from qwen4_bf16 import BlockLinear
                padded = F.pad(self.weights, (0,0,0,15))
                self.fixed_in = BlockLinear(padded, ops.shared_fixed, fixed_stride=True)
                self.fixed_down = BlockLinear(shared.down_proj.weight, ops.shared_fixed, fixed_stride=True)
                self.weights = None
                if self.project_fp32 is not None:
                    self.fixed_route = ops.bind(ops.library.qwen4_fidelity_route_shared,5)

        elif not hasattr(shared.gate_proj, "weight") and block.gate.logits.scales.size(1) == shared.gate_proj.scales.size(1):
            from qwen4_dense_w8 import W8Linear
            self.packed = W8Linear.join((block.gate.logits,shared.gate_proj,shared.up_proj))
            block.gate.logits = self.packed.rows_view(0,256)
            shared.gate_proj = self.packed.rows_view(256,768)
            shared.up_proj = self.packed.rows_view(768,1280)

        proj = shared.down_proj
        if (self.packed is not None and getattr(block.experts, "xmx_gate", None) is not None
                and block.experts.bf16_intermediate and isinstance(proj, W8Linear)
                and (proj.in_features, proj.out_features, proj.scales.size(1)) == (512, 2048, 16)):
            self.combined_shared_down = proj

        self.scalar_weight = None
        if self.combined_shared_down is not None and ops.route_and_activate is not None:
            scalar = block.shared_expert_gate
            if (isinstance(scalar, torch.nn.Linear) and scalar.bias is None
                    and scalar.weight.shape == (1,2048) and scalar.weight.dtype == torch.bfloat16
                    and scalar.weight.is_contiguous()):
                self.scalar_weight = scalar.weight

    def __call__(self, x):
        shape = x.shape
        x = x.reshape(-1, 2048)
        gate = scalar = None
        use_fixed = x.size(0) == 1 and self.fixed_in is not None
        use_fixed_route = use_fixed and self.fixed_route is not None
        if use_fixed_route:
            router = x.new_empty((1,256),dtype=torch.float32)
            projected = x.new_empty((1,1040))
            self.fixed_route(self.fixed_in.header,self.fixed_in.data,x,router,projected)
            gate, up, shared_gate = projected[:,:1025].split((512,512,1), -1)
        elif use_fixed or (x.size(0) == 1 and self.weights is not None):
            projected = (self.fixed_in(x.view(1,1,2048)).view(1,1296)[:,:1281] if use_fixed
                         else F.linear(x, self.weights))
            router, gate, up, shared_gate = projected.split((256,512,512,1), -1)
        elif self.packed is not None:
            router, gate, up = self.packed(x).split((256,512,512),-1)
            if self.scalar_weight is not None and x.shape == (1,2048) and x.is_contiguous():
                shared_gate = x.new_empty((1,1))
                scalar = (x,self.scalar_weight,shared_gate)
            else:
                shared_gate = self.block.shared_expert_gate(x)
        elif self.shared_in is not None:
            router, shared_gate = F.linear(x,self.routing_weights).split((256,1),dim=-1)
            gate, up = self.shared_in(x).chunk(2, dim=-1)
        else:
            gate_proj = self.block.gate
            if self.project_fp32 is None:
                router = F.linear(x,gate_proj.weight) if hasattr(gate_proj, "weight") else gate_proj.logits(x)
            shared = self.block.shared_expert(x)
            shared_gate = self.block.shared_expert_gate(x)
        normalize = self.block.gate.norm_topk_prob
        if self.project_fp32 is not None and not use_fixed_route:
            router = self.project_fp32(x)
        if gate is not None and self.ops.route_and_activate is not None:
            weights, ids, active = self.ops.shared_inputs(router,gate,up,normalize,scalar=scalar)
        else:
            if gate is not None:
                active = F.silu(gate)*up
            weights, ids = self.ops.top8(router, normalize)
        fp32 = getattr(self.block.gate, "experimental_fp32_projection", None)
        if fp32 is not None:
            # Keep the native shared SwiGLU and scalar gate. Only routing is replaced.
            weights, ids = self.ops.top8(fp32(x), normalize)
        if x.size(0) == 1 and self.combined_shared_down is not None:
            if self.trace_route:
                self.route_inputs = x, ids
            shared = torch.empty_like(x)
            extras = (shared, shared_gate.contiguous(), self.ops.sigmoid_lut)
            return self.block.experts(x, ids, weights, shared=extras,
                                      shared_projection=(active,self.combined_shared_down)).view(shape)
        if gate is not None:
            shared = (self.fixed_down(active.view(1,1,512)).view(1,2048) if use_fixed
                      else self.block.shared_expert.down_proj(active))
        if self.trace_route:
            self.route_inputs = x, ids
        if not self.block.experts.tiled and x.dtype == torch.bfloat16:
            extras = (shared.contiguous(), shared_gate.contiguous(), self.ops.sigmoid_lut)
            return self.block.experts(x, ids, weights, shared=extras, combined_launch=self.ops.shared_w4).view(shape)
        routed = self.block.experts(x, ids, weights)
        return (routed + shared_gate.sigmoid() * shared).view(shape)
