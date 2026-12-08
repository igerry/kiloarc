"""Compare fused two-token MoE with the native single-token decode experts."""
import ctypes
from contextlib import ExitStack
from functools import partial
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import torch

from qwen4_mtp_delta import NativeDeltaPair
from qwen4_mtp_graph import TargetPairGraph
from qwen4_mtp_hc import NativeHCMix, alternate, capture
from qwen4_mtp_trace import bit_difference


def signature(symbol, reference):
    symbol.argtypes, symbol.restype = reference.argtypes, reference.restype
    return symbol


class NativeMoEPair:
    def __init__(self, run, kernel):
        self.ops, self.layers = run.ops, run.mlp
        self.library = ctypes.CDLL(str(kernel.resolve()))
        self.route = signature(self.library.qwen4_route_with_shared_gate_pair, self.ops.route_with_gate)
        experts = next(iter(self.layers.values())).block.experts
        self.gate = self.ops.bind(experts.kernel(self.library, "qwen4_gate_xmx_shared_down_pair"), 8)
        self.finish = self.ops.bind(experts.kernel(self.library, "qwen4_down_xmx_bf16"), 8, count=True)

    def evaluate(self, index, x):
        if x.shape != (1, 2, 2048) or x.dtype != torch.bfloat16:
            raise ValueError("paired MoE requires two BF16 input rows")
        control = self.layers[index]
        if control.packed is None or control.scalar_weight is None or control.combined_shared_down is None:
            raise ValueError("paired MoE requires the fused W8 speed preset")
        x = x.reshape(2, 2048).contiguous()
        router, gate, up = control.packed(x).split((256, 512, 512), dim=-1)
        scalar = x.new_empty((2, 1))
        weights, ids, active = self.ops.shared_inputs(router, gate, up, control.block.gate.norm_topk_prob,
                     scalar=(x, control.scalar_weight, scalar), scalar_launch=self.route)
        expert = control.block.experts
        down = control.combined_shared_down
        act, shared, out = x.new_empty((2, 8, 512)), torch.empty_like(x), torch.empty_like(x)
        self.gate(x, ids, expert.gate_packets, act, active, down.data, down.scales, shared)
        self.finish(ids, weights, expert.down_packets, act, out, shared, scalar, self.ops.sigmoid_lut, tokens=2)
        return out.view(1, 2, 2048), ids, weights

    def __call__(self, index, x):
        return self.evaluate(index, x)[0]


def moe_steps(run, seed, ids):
    run.reset(seed.cache)
    steps, logits = [], []
    shared_inputs = run.ops.shared_inputs
    for history in (ids[:-1], ids):
        records = {}
        def observe(index, work, x):
            route = []
            def record(*args, **kwargs):
                weights, experts, active = shared_inputs(*args, **kwargs)
                route.append((experts, weights))
                return weights, experts, active
            with patch.object(run.ops, "shared_inputs", record):
                out = work(x)
            experts, weights = route[0]
            records[index] = x, out, experts, weights
            return out
        run.stage(history)
        with ExitStack() as stack:
            for i, exp in run.mlp.items():
                stack.callback(run.mlp.__setitem__, i, exp)
                run.mlp[i] = partial(observe, i, exp)
            logits.append(run.step(return_logits=True).unsqueeze(1))
        steps.append(records)
    return steps, torch.cat(logits, dim=1)


def verify_replays(run, graph, seed, ids, following, known_first):
    history = ids[:-2]
    first, draft = ids[-2:]
    def native_sequence(tokens):
        run.reset(seed.cache)
        prefix = history.copy()
        outputs = []
        for token in tokens:
            prefix.append(token)
            run.stage(prefix)
            outputs.append(run.step(return_logits=True))
        return torch.stack(outputs, dim=1)

    def check(sequence, accept):
        reference = native_sequence(sequence)
        graph.reset(seed, history)
        step = graph.step(history+sequence[:2], force_reject=not accept)
        accepted = 2 if accept else 1
        first_diff = bit_difference(reference[:, :2], graph.logits)
        resume = graph.step(history+sequence[:accepted+2], force_reject=True)
        next_diff = bit_difference(reference[:, accepted:accepted+2], graph.logits)
        return dict(accept=step.accepted, accept_expected=accept, retained=graph.length-seed.position,
                    first_id=step.next_token, first_id_ref=int(reference[:, accepted-1].argmax(-1)),
                    next_id=resume.next_token, next_id_ref=int(reference[:, accepted].argmax(-1)),
                    first_logits=first_diff, next_logits=next_diff)

    return dict(reject=check([first,draft,following[0]], False),
                accept=check([first,known_first,*following], True))


def compare_moe(run, seed, ids, following, hc_kernel, delta_kernel, moe_kernel):
    native, reference_logits = moe_steps(run, seed, ids)
    pair = NativeMoEPair(run, moe_kernel)
    delta = NativeDeltaPair(run.ops, delta_kernel)
    hc = NativeHCMix(run.ops, ctypes.CDLL(str(hc_kernel.resolve())), 2)

    checks, calls = [], []
    for i, a in native[0].items():
        rows = (a, native[1][i])
        x = torch.cat([row[0] for row in rows], dim=1)
        out, route_ids, weights = pair.evaluate(i, x)
        calls.append((i, x))
        for j, (_, expect, id_ref, weight_ref) in enumerate(rows):
            checks.append(dict(layer=i, row=j, output=bit_difference(expect, out[:, j:j+1]),
                               route_ids=bit_difference(id_ref, route_ids[j:j+1]),
                               route_weights=bit_difference(weight_ref, weights[j:j+1])))

    def serial():
        return [run.mlp[i](x[:, j:j+1]) for i, x in calls for j in range(2)]

    def dual():
        return [pair(i, x) for i, x in calls]

    def noop():
        pass

    a, a_out = capture(serial, noop)
    b, b_out = capture(dual, noop)
    isolated = alternate(a, b, noop)
    del a, b, a_out, b_out

    def prepare_single():
        run.reset(seed.cache)
        run.stage(ids[:-1])

    a, a_out = capture(run.step, prepare_single)
    with ExitStack() as stack:
        one_gate = signature(pair.library.qwen4_route_with_shared_gate, run.ops.route_with_gate)
        stack.enter_context(patch.object(run.ops, "route_with_gate", one_gate))
        for exp in run.mlp.values():
            expert = exp.block.experts
            one_down = signature(expert.kernel(pair.library, "qwen4_gate_xmx_shared_down"), expert.gate_shared_down)
            stack.enter_context(patch.object(expert, "gate_shared_down", one_down))
        b, b_out = capture(run.step, prepare_single)
    single = alternate(a, b, prepare_single)
    single["next_ids"] = [run.resolve(out) for out in (a_out, b_out)]
    single["hidden"] = bit_difference(a_out[1], b_out[1])
    del a, b, a_out, b_out

    history = ids[:-2]
    base = TargetPairGraph(seed, run.output_head, history, hc_mix=hc, delta_pair=delta)
    candidate = TargetPairGraph(seed, run.output_head, history, hc_mix=hc, delta_pair=delta, moe_pair=pair)
    def prepare_graph(graph):
        graph.cache.reset(seed)
        graph._stage(ids, True)
    whole = alternate(base.graph, candidate.graph, lambda: prepare_graph(base), lambda: prepare_graph(candidate))
    whole["base_vs_single"] = bit_difference(reference_logits, base.logits)
    whole["candidate_vs_single"] = bit_difference(reference_logits, candidate.logits)
    whole["winners"] = [logits.argmax(-1).flatten().tolist()
                        for logits in (reference_logits, base.logits, candidate.logits)]
    wall = []
    for _ in range(4):
        candidate.reset(seed, history)
        start = perf_counter_ns()
        candidate.step(ids, force_reject=True)
        wall.append((perf_counter_ns()-start)/1e6)
    whole["wall_ms"] = dict(samples_ms=wall[1:], median_ms=median(wall[1:]))
    first_winner = int(reference_logits[:, 0].argmax(-1))
    replays = verify_replays(run, candidate, seed, ids, following, first_winner)
    return dict(layers=len(calls), checks=checks, isolated=isolated, single_graph=single,
                pair_graph=whole, replays=replays)


def compare_qsa_reference(run, seed, ids, following, hc_kernel, delta_kernel, moe_kernel):
    """Check the long accepted branch with the exact single-row QSA arithmetic."""
    history = ids[:-2]
    run.reset(seed.cache)
    run.stage(ids[:-1])
    first_winner = int(run.step(return_logits=True).argmax(-1))
    hc = NativeHCMix(run.ops, ctypes.CDLL(str(hc_kernel.resolve())), 2)
    delta, moe = NativeDeltaPair(run.ops, delta_kernel), NativeMoEPair(run, moe_kernel)
    modes = dict(hc_mix=hc, delta_pair=delta, moe_pair=moe)
    base = TargetPairGraph(seed, run.output_head, history, **modes)
    candidate = TargetPairGraph(seed, run.output_head, history, qsa_decode=run.attention, **modes)
    pair = ids[:-1]+[first_winner]
    def prepare(graph):
        graph.cache.reset(seed)
        graph._stage(pair, False)
    timings = alternate(base.graph, candidate.graph, lambda: prepare(base), lambda: prepare(candidate))
    wall = []
    for _ in range(4):
        candidate.reset(seed, history)
        start = perf_counter_ns()
        candidate.step(pair)
        wall.append((perf_counter_ns()-start)/1e6)
    timings["wall_ms"] = dict(samples_ms=wall[1:], median_ms=median(wall[1:]))
    return dict(input_ids=pair[-2:], timing=timings,
                base=verify_replays(run, base, seed, ids, following, first_winner),
                serial_qsa=verify_replays(run, candidate, seed, ids, following, first_winner))
