"""Replay groups of GPU operations with the inputs of one real cached step."""
from collections import Counter, defaultdict
from contextlib import ExitStack
import ctypes
from functools import partial
from pathlib import Path
import re
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import torch
from torch.utils._python_dispatch import TorchDispatchMode


class CountOperations(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.calls = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.calls[str(func)] += 1
        return func(*args, **(kwargs or {}))


class GraphSpans:
    def __init__(self):
        self.events = []

    def wrap(self, family, operation):
        def measure(*args, **kwargs):
            start, end = (torch.xpu.Event(enable_timing=True) for _ in range(2))
            self.events.append((family, start, end))
            start.record()
            result = operation(*args, **kwargs)
            end.record()
            return result
        return measure


def command_graph_profile(work, prepare, samples=3, *, instrument=None):
    """Measure device replay and count the Level Zero graph command nodes."""
    prepare()
    work()
    prepare()
    spans = GraphSpans()
    graph = torch.xpu.XPUGraph()
    graph.enable_debug_mode()
    with torch.xpu.graph(graph, stream=torch.xpu.Stream()):
        output = work() if instrument is None else instrument(spans)
    with TemporaryDirectory() as directory:
        path = Path(directory, "graph.dot")
        graph.debug_dump(str(path))
        commands = re.findall(r"<B>(zeCommandListAppend\w+)</B>", path.read_text())
    kernels = sum("LaunchKernel" in name for name in commands)
    if not kernels:
        raise RuntimeError("graph dump has no Level Zero kernel nodes")
    by_family = Counter()
    if spans.events:
        slot = 0
        for name in commands:
            if name == "zeCommandListAppendWriteGlobalTimestamp":
                slot += 1
            elif slot % 2 == 1 and "LaunchKernel" in name:
                by_family[spans.events[slot//2][0]] += 1
        if slot != len(spans.events)*2:
            raise ValueError(f"expected {len(spans.events)*2} timestamp nodes, found {slot}")
    repeats = []
    family_repeats = defaultdict(list)
    for _ in range(samples+1):
        prepare()
        start, end = (torch.xpu.Event(enable_timing=True) for _ in range(2))
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        repeats.append(start.elapsed_time(end))
        family_ms = Counter()
        for family, first, last in spans.events:
            family_ms[family] += first.elapsed_time(last)
        for family, ms in family_ms.items():
            family_repeats[family].append(ms)
    del output
    report = dict(kernels=kernels, commands=dict(Counter(commands)),
                  median_ms=median(repeats[1:]), samples_ms=repeats[1:])
    if spans.events:
        calls = Counter(family for family, _, _ in spans.events)
        report["families"] = {family: dict(median_ms=median(times[1:]), samples_ms=times[1:],
                                          calls=calls[family], kernels=by_family[family])
                              for family, times in family_repeats.items()}
        report["other_kernels"] = kernels-sum(by_family.values())
    return report


def launch_probe(library, device):
    submit = library.qwen4_launch_probe
    submit.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
    submit.restype = ctypes.c_int
    samples = {}
    for count in (1, 500):
        words = torch.zeros(count, dtype=torch.int32, device=device)
        graph = torch.xpu.XPUGraph()
        error = ctypes.create_string_buffer(256)
        with torch.xpu.graph(graph):
            stream = torch.xpu.current_stream(device)
            if submit(stream.sycl_queue, words.data_ptr(), count, error, len(error)):
                raise RuntimeError(error.value.decode())
        words.zero_()
        graph.replay()
        if words.tolist() != list(range(1, count + 1)):
            raise ValueError("incomplete single-word graph replay")
        times = []
        for _ in range(5):
            start, end = (torch.xpu.Event(enable_timing=True) for _ in range(2))
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            times.append(1000 * start.elapsed_time(end))
        samples[count] = times
    return dict(graph_us=samples, incremental_us=(median(samples[500])-median(samples[1]))/499)


def input_profile(run, history, result):
    inputs = run.inputs
    times = defaultdict(list)
    if run.host_decode is not None:
        inputs.fill_host(history)
        for _ in range(5):
            start = perf_counter_ns()
            run.host_decode.stage(history)
            times["hash_and_host_rows"].append((perf_counter_ns()-start)/1000)
            start = perf_counter_ns()
            run.resolve(result)
            times["ready_id_to_host"].append((perf_counter_ns()-start)/1000)
        data = run.host_decode.buffer
        equal = torch.equal(data[:4096],inputs.host) and int(data[4096:].view(torch.int64))==len(history)-1
        if not equal:
            raise ValueError("native host input differs from separate embedding and position staging")
        return dict(bytes=data.nbytes, direct_graph_read=True, input_equal=equal,
                    samples_us=times, median_us={k:median(v) for k,v in times.items()})
    for _ in range(5):
        torch.xpu.synchronize()
        start = perf_counter_ns()
        inputs.fill_host(history)
        times["hash_and_host_rows"].append((perf_counter_ns()-start)/1000)
        begin, end = (torch.xpu.Event(enable_timing=True) for _ in range(2))
        begin.record()
        inputs.device.copy_(inputs.host, non_blocking=True)
        end.record()
        end.synchronize()
        times["h2d_event_span"].append(1000*begin.elapsed_time(end))
        start = perf_counter_ns()
        run.resolve(result)
        times["ready_id_to_host"].append((perf_counter_ns()-start)/1000)
    return dict(bytes=inputs.host.nbytes, samples_us=times, median_us={k:median(v) for k,v in times.items()})


def profile_step(run, history):
    calls = defaultdict(list)

    def wrap(name, function):
        def observe(*args, **kwargs):
            calls[name].append(partial(function, *args, **kwargs))
            return function(*args, **kwargs)
        return observe

    def hook(stack, name, module):
        def observe(mod, args, kwargs):
            calls[name].append(partial(mod, *args, **kwargs))
        stack.callback(module.register_forward_pre_hook(observe, with_kwargs=True).remove)

    final_outputs = []
    ple_inputs = []
    saved_ple = {i:run.cache.get_conv_state(i,state_idx=1).clone() for i in run.cached_ple_layers}
    with ExitStack() as stack:
        if run.cached_final_mix:
            original_final = run.final_mix
            def capture_final(x, norm):
                out = original_final(x,norm)
                final_outputs.append((x,out))
                return out
            stack.callback(setattr,run,"final_mix",original_final)
            run.final_mix = capture_final
        if saved_ple:
            original_ple = run.ple_cached
            def capture_ple(ple, x, ple_value):
                result = original_ple(ple,x,ple_value)
                ple_inputs.append((ple,x,ple_value,result))
                return result
            stack.callback(setattr,run,"ple_cached",original_ple)
            run.ple_cached = capture_ple
        for attr, name in (("mix", "residual_mix"), ("hc_down", "residual_down"),
                           ("hc_up", "residual_up"), ("w8_hc_up", "residual_up"),
                           ("residual_norm", "residual_add_norm"), ("conv", "delta_conv"),
                           ("delta_norm", "delta_output_norm"), ("shared_inputs", "router_select_activate")):
            original = getattr(run.ops, attr)
            if original is not None:
                stack.callback(setattr, run.ops, attr, original)
                setattr(run.ops, attr, wrap(name, original))
        for table, name in ((run.mlp, "moe_including_routed"), (run.attention, "qsa")):
            for index, function in table.items():
                if table is run.mlp and function.packed is not None:
                    hook(stack, "router_shared_projection", function.packed)
                    hook(stack, "shared_down", function.block.shared_expert.down_proj)
                    hook(stack, "shared_gate", function.block.shared_expert_gate)
                stack.callback(table.__setitem__, index, function)
                table[index] = wrap(name, function)
        for layer in run.model.layers:
            hook(stack, "routed_experts", layer.mlp.experts)
            if hasattr(layer, "linear_attn"):
                delta = layer.linear_attn
                hook(stack, "delta_projections", delta.packed_in)
                hook(stack, "delta_projections", delta.packed_out)
                if delta.fused_conv is not None:
                    fused = delta.fused_conv
                    stack.callback(setattr, delta, "fused_conv", fused)
                    delta.fused_conv = wrap("delta_projection_with_conv", fused)
                update = delta.update_state
                stack.callback(setattr, delta, "update_state", update)
                delta.update_state = wrap("delta_state", update)
        hook(stack, "output_head", run.output_head)
        run.stage(history)
        with CountOperations() as aten:
            result = run.step()
        token = run.resolve(result)

    mixer_check = None
    if final_outputs:
        x, mixed = final_outputs[0]
        reference = run.model.hyper_connection_mixer(x)
        mixer_check = dict(outputs=mixed.numel(), different=int((mixed!=reference).sum()))
    ple_checks = []
    for ple, x, ple_value, output in ple_inputs:
        state = run.cache.get_conv_state(ple.layer_idx,state_idx=1)
        after = state.clone()
        state.copy_(saved_ple[ple.layer_idx])
        try:
            reference = run.ple_reference(ple,x,ple_value)
            ple_checks.append(dict(layer=ple.layer_idx, outputs=output.numel(), state=state.numel(),
                                   output_differences=int((reference!=output).sum()),
                                   state_differences=int((state!=after).sum())))
        finally:
            state.copy_(after)
    scalar_pairs = []
    for operation in calls.get("router_select_activate", ()):
        scalar = operation.keywords.get("scalar")
        if scalar is not None:
            x, weight, out = scalar
            scalar_pairs.append(torch.stack((out.flatten()[0],torch.nn.functional.linear(x,weight).flatten()[0])))
    scalar_check = None
    if scalar_pairs:
        actual, reference = torch.stack(scalar_pairs).float().cpu().unbind(1)
        scalar_check = dict(values=len(actual), different=int((actual!=reference).sum()),
                            max_abs=float((actual-reference).abs().max()))
    head_check = run.screen_head.inspect(result[1]) if hasattr(run.screen_head, "inspect") else None
    io = input_profile(run, history, result)

    graphs = {}
    for name, operations in calls.items():
        graph = torch.xpu.XPUGraph()
        with torch.xpu.graph(graph):
            for operation in operations:
                operation()
        graph.replay()
        graphs[name] = graph
    torch.xpu.synchronize()
    samples = defaultdict(list)
    for i in range(3):
        order = list(graphs)
        for name in order[i:] + order[:i]:
            start, end = (torch.xpu.Event(enable_timing=True) for _ in range(2))
            start.record()
            graphs[name].replay()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end))
    return dict(history=history, next_id=token, shared_gate_check=scalar_check, w8_head_check=head_check, ple_checks=ple_checks, final_mixer_check=mixer_check, calls={k: len(v) for k,v in calls.items()},
                launch=launch_probe(run.ops.library, run.head.device), input=io, aten_calls=dict(aten.calls),
                samples_ms=samples, median_ms={k: median(v) for k,v in samples.items()})
