"""Measure the experimental P1 recurrence alone, or in the fixed-prompt XPU runner."""
import argparse
import ctypes as c
from contextlib import ExitStack
import json
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf


def difference(a, b):
    a, b = a.float(), b.float()
    delta = a - b
    if not torch.isfinite(delta).all():
        raise ValueError("nonfinite recurrence output")
    return dict(max_abs=float(delta.abs().max()), relative_l2=float(delta.norm() / b.norm()))


class RowKernel:
    def __init__(self, path):
        self.library = c.CDLL(str(path.resolve()))
        self.op = self.library.delta_rows
        self.op.argtypes = [c.c_void_p]*8 + [c.c_size_t, c.c_char_p, c.c_size_t]
        self.op.restype = c.c_int
        self.error = c.create_string_buffer(256)

    def prepare(self, q, k, v, g, beta):
        n = q.size(1)
        if (q.shape != (1,n,16,128) or k.shape != q.shape or v.shape != (1,n,32,128)
                or beta.shape != (1,n,32) or g.shape != beta.shape or q.device.type != "xpu"
                or any(x.device != q.device for x in (k,v,g,beta))
                or any(x.dtype != torch.bfloat16 for x in (q,k,v,beta)) or g.dtype != torch.float32):
            raise ValueError("expected single-request B70 BF16/GQA operands with FP32 log decay")
        inputs = [hf.l2norm(q.float())*(128**-.5), hf.l2norm(k.float()), v, g.exp(), beta]
        out = torch.empty(v.shape, device=v.device, dtype=v.dtype)
        cache = torch.empty((1,32,128,128), device=v.device, dtype=torch.float32)
        return [x.contiguous() for x in inputs], out, cache

    def launch(self, inputs, out, cache):
        stream = torch.xpu.current_stream(out.device)
        if self.op(stream.sycl_queue, *(t.data_ptr() for t in [*inputs,out,cache]),
                   out.size(1), self.error, len(self.error)):
            raise RuntimeError(self.error.value.decode())


@torch.inference_mode()
def synthetic(kernel):
    torch.manual_seed(12345)
    n = 512
    def rand(heads):
        return torch.randn(1,n,heads,128,device="xpu",dtype=torch.bfloat16)
    q, k, v = rand(16), rand(16), rand(32)
    g = -torch.rand(1,n,32,device="xpu")
    beta = torch.rand_like(g).bfloat16()
    ref, state = hf.torch_chunk_gated_delta_rule(q,k,v,g,beta,output_final_state=True,use_qk_l2norm_in_kernel=True)
    inputs, out, cache = kernel.prepare(q,k,v,g,beta)
    kernel.launch(inputs,out,cache)
    torch.xpu.synchronize()
    timings = []
    for _ in range(5):
        start, end = (torch.xpu.Event(enable_timing=True) for _ in range(2))
        start.record()
        kernel.launch(inputs,out,cache)
        end.record()
        end.synchronize()
        timings.append(start.elapsed_time(end))
    print(json.dumps(dict(source="seeded synthetic BF16 operands", seed=12345, tokens=n,
                          device=torch.xpu.get_device_name(), output=difference(out,ref),
                          final_state=difference(cache,state), samples_ms=timings, median_ms=median(timings),
                          includes="recurrence and final cache write, precomputed normalized q/k and exp(g)")))


def project_convolution(path, diagnostic):
    from qwen4_pointwise import DecodeOps
    library = c.CDLL(str(path.resolve()))
    launch = DecodeOps.bind(library.qwen4_prompt_conv, 4, count=True)
    original = hf.causal_conv1d_forward

    def conv(block, x, cache, layer_idx, activation=None, state_idx=0, **kwargs):
        if (x.ndim != 3 or x.shape[:2] != (1,8192) or x.size(-1) < 64 or x.dtype != torch.bfloat16
                or x.device.type != "xpu" or cache is None or state_idx != 0 or activation != "silu"
                or block.bias is not None or block.weight.shape != (8192,1,4)
                or block.weight.dtype != x.dtype or block.weight.device != x.device
                or not block.weight.is_contiguous() or cache.get_conv_state(layer_idx) is not None
                or cache.is_recording_past(layer_idx) or any(v is not None for v in kwargs.values())):
            return original(block,x,cache,layer_idx,activation=activation,state_idx=state_idx,**kwargs)
        full = cache.update_conv_state(x,layer_idx,state_idx=0,conv_kernel_size=4)
        state = cache.get_conv_state(layer_idx)
        if (state.shape != (1,8192,4) or not state.is_contiguous()
                or state.dtype != x.dtype or state.device != x.device):
            return hf.causal_conv1d_fn(full,block.weight.squeeze(1),None,
                                      activation=activation)[:,:,-x.size(-1):]
        inputs = x.transpose(1,2).contiguous()
        out = torch.empty_like(inputs)
        launch(inputs,state,block.weight,out,tokens=x.size(-1))
        result = torch.nn.functional.silu(out).transpose(1,2)
        if not diagnostic["calls"]:
            ref = hf.causal_conv1d_fn(x,block.weight.squeeze(1),None,activation=activation)
            diagnostic.update(output=difference(result,ref), state_equal=torch.equal(state,x[:,:,-4:]))
            if not diagnostic["state_equal"]:
                raise ValueError("fresh convolution cache differs")
        diagnostic["calls"] += 1
        return result
    return conv


def sample_projections(load, samples):
    from qwen4_dense_w8 import W8Linear
    from qwen4_xpu import PackedRoutedExperts
    def load_profiled(*args, **kwargs):
        model = load(*args,**kwargs)
        forward = model.forward
        calls = 0
        def profile(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                return forward(*args,**kwargs)
            phase = (calls-2)%5
            events = []
            def start(module, inputs):
                e = torch.xpu.Event(enable_timing=True)
                e.record()
                events.append([module,e,None])
            def end(module, inputs, output):
                if module is not events[-1][0]:
                    raise RuntimeError("nested or unpaired sampled module")
                e = torch.xpu.Event(enable_timing=True)
                e.record()
                events[-1][2] = e
            with ExitStack() as hooks:
                for layer in model.layers[phase::5]:
                    for part in layer.modules():
                        if isinstance(part,(W8Linear,PackedRoutedExperts)):
                            hooks.enter_context(part.register_forward_pre_hook(start))
                            hooks.enter_context(part.register_forward_hook(end))
                result = forward(*args,**kwargs)
            torch.xpu.synchronize()
            row = {"phase":phase}
            for name, kind in [("dense",W8Linear),("routed",PackedRoutedExperts)]:
                times = [a.elapsed_time(b) for part,a,b in events if isinstance(part,kind)]
                row[name] = dict(calls=len(times),ms=sum(times))
            samples.append(row)
            return result
        model.forward = profile
        return model
    return load_profiled


def model_run(kernel, report, argv, *, evaluate_quality=None, conv_library=None, sample=False):
    import qwen4_w4_decode
    reference = hf.torch_chunk_gated_delta_rule
    diagnostic = {}
    calls = 0
    def rows(q,k,v, *, g,beta,initial_state,output_final_state,use_qk_l2norm_in_kernel,**kwargs):
        nonlocal calls
        if (q.size(1) < 64 or initial_state is not None or not output_final_state
                or not use_qk_l2norm_in_kernel or any(x is not None for x in kwargs.values())):
            return reference(q,k,v,g=g,beta=beta,initial_state=initial_state,output_final_state=output_final_state,
                             use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,**kwargs)
        inputs, out, cache = kernel.prepare(q,k,v,g,beta)
        kernel.launch(inputs,out,cache)
        if not calls:
            ref, state = reference(q,k,v,g=g,beta=beta,initial_state=None,output_final_state=True,
                                   use_qk_l2norm_in_kernel=True)
            diagnostic.update(output=difference(out,ref), final_state=difference(cache,state))
        calls += 1
        return out, cache

    counters = dict(calls=0)
    samples = []
    with ExitStack() as stack:
        stack.enter_context(patch.object(hf,"torch_chunk_gated_delta_rule",rows))
        if conv_library:
            stack.enter_context(patch.object(hf,"causal_conv1d_forward",project_convolution(conv_library,counters)))
        if sample:
            stack.enter_context(patch.object(qwen4_w4_decode,"load_backbone",
                                            sample_projections(qwen4_w4_decode.load_backbone,samples)))
        qwen4_w4_decode.main(argv,evaluate_quality=evaluate_quality)
    if not calls:
        raise RuntimeError("P1 kernel was never called")
    if conv_library and not counters["calls"]:
        raise RuntimeError("project convolution was never called")
    report.write_text(json.dumps(dict(calls=calls, first_warm_layer=diagnostic,
                                      convolution=counters,projection_samples=samples),indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--model-report", type=Path, help="run the remaining qwen4_w4_decode arguments")
    parser.add_argument("--conv-library", type=Path, help="use existing fresh-prompt depthwise convolution")
    parser.add_argument("--sample-projections", action="store_true", help="time one fifth of layers per request")
    opts, args = parser.parse_known_args()
    kernel = RowKernel(opts.library)
    if opts.model_report:
        model_run(kernel,opts.model_report,args,conv_library=opts.conv_library,sample=opts.sample_projections)
    elif args:
        parser.error("unexpected arguments without --model-report")
    else:
        synthetic(kernel)
