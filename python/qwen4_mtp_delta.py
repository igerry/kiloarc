"""Verify and time the native two-position DeltaNet state transition."""
import ctypes
from contextlib import ExitStack
from functools import partial
from unittest.mock import patch

import torch

from qwen4_mtp_graph import PairCache, TargetPairGraph
from qwen4_mtp_hc import NativeHCMix, alternate, capture
from qwen4_mtp_trace import bit_difference


class NativeDeltaPair:
    def __init__(self, ops, kernel):
        self.ops = ops
        self.library = ctypes.CDLL(str(kernel.resolve()))
        self.project = ops.bind(self.library.qwen4_w8_project_conv_pair, 8)
        self.update = ops.bind(self.library.qwen4_delta_step_pair, 7)

    def __call__(self, delta, x, cache):
        if x.shape != (1, 2, 2048) or x.dtype != torch.bfloat16 or delta.fused_conv is None:
            raise ValueError("paired DeltaNet requires the W8 g32 two-row decode shape")
        block = delta.original
        idx = block.layer_idx
        proj = delta.packed_in
        journal = cache.conv[idx, 0]
        first, last = cache.recurrent[idx]
        packed = x.new_empty((1, 2, proj.out_features))
        result = x.new_empty((1, 2, 4096))
        norm = torch.empty_like(result)
        self.project(proj.data, proj.scales, x.contiguous(), journal, block.conv1d.weight,
                     self.ops.conv_silu, cache.accepted, packed)
        self.update(packed, block.A_log, block.dt_bias, cache.accepted, first, last, result)
        gate = packed[:, :, 8192:12288].contiguous()
        self.ops.prompt_delta_norm(result, gate, block.norm.weight, norm,
                                   eps=block.norm.variance_epsilon, tokens=2)
        return delta.packed_out(norm)


def delta_steps(run, seed, ids):
    run.reset(seed.cache)
    steps, logits = [], []
    for history in (ids[:-1], ids):
        records = {}
        def observe(delta, forward, x, cache, **kwargs):
            idx = delta.original.layer_idx
            out = forward(x, cache, **kwargs)
            records[idx] = (delta, x, out, cache.get_conv_state(idx).clone(),
                            cache.get_recurrent_state(idx).clone())
            return out
        run.stage(history)
        with ExitStack() as stack:
            for layer in run.model.layers:
                if hasattr(layer, "linear_attn"):
                    delta = layer.linear_attn
                    stack.enter_context(patch.object(delta, "forward", partial(observe, delta, delta.forward)))
            logits.append(run.step(return_logits=True).unsqueeze(1))
        steps.append(records)
    return steps, torch.cat(logits, dim=1)


def compare_delta(run, seed, ids, hc_kernel, delta_kernel):
    pair = NativeDeltaPair(run.ops, delta_kernel)
    native, single_logits = delta_steps(run, seed, ids)
    hc = NativeHCMix(run.ops, ctypes.CDLL(str(hc_kernel.resolve())), 2)
    group_size = seed.attention_blocks[0].indexer.compress_ratio
    cache = PairCache(seed, seed.cache.layers[0].cumulative_length_linear.new_zeros(1), seed.capacity, group_size)
    calls = [(idx, rows[0][0], torch.cat((rows[0][1], rows[1][1]), dim=1), rows)
             for idx, rows in ((i, (a, native[1][i])) for i, a in native[0].items())]

    def prepare_pair():
        cache.reset(seed)

    def prepare_rejected():
        cache.reset(seed)
        cache.accepted.fill_(False)
        for idx, *_ in calls:
            layer = seed.cache.layers[idx]
            cache.conv[idx, 0][..., :-1].copy_(layer.conv_states[0])
            cache.recurrent[idx][0].copy_(layer.recurrent_states[0])

    checks = {}
    for label, prepare in (("after_accept", prepare_pair), ("after_reject", prepare_rejected)):
        prepare()
        checks[label] = []
        for idx, block, x, rows in calls:
            actual = pair(block, x, cache)
            conv = cache.conv[idx, 0]
            for j, (_, _, y, conv_ref, state_ref) in enumerate(rows):
                checks[label].append(dict(layer=idx, row=j,
                    output=bit_difference(y, actual[:, j:j+1]),
                    conv=bit_difference(conv_ref, conv[..., j:j+4]),
                    recurrence=bit_difference(state_ref, cache.recurrent[idx][j])))

    def serial():
        return [block(x[:, j:j+1], run.cache) for _, block, x, _ in calls for j in range(2)]

    def dual():
        return [pair(block, x, cache) for _, block, x, _ in calls]

    def prepare_serial():
        run.reset(seed.cache)

    a, a_out = capture(serial, prepare_serial)
    b, b_out = capture(dual, prepare_pair)
    isolated = alternate(a, b, prepare_serial, prepare_pair)
    del a, b, a_out, b_out

    def prepare_single():
        run.reset(seed.cache)
        run.stage(ids[:-1])

    a, a_out = capture(run.step, prepare_single)
    one_update = pair.library.qwen4_delta_step
    one_update.argtypes, one_update.restype = calls[0][1].launch.argtypes, calls[0][1].launch.restype
    one_conv = run.ops.bind(pair.library.qwen4_w8_project_conv, 8)
    with ExitStack() as stack:
        for _, block, _, _ in calls:
            stack.enter_context(patch.object(block, "launch", one_update))
            stack.enter_context(patch.object(block, "fused_conv", one_conv))
        b, b_out = capture(run.step, prepare_single)
    single = alternate(a, b, prepare_single)
    single["next_ids"] = [run.resolve(output) for output in (a_out, b_out)]
    single["hidden"] = bit_difference(a_out[1], b_out[1])
    del a,b,a_out,b_out

    base = TargetPairGraph(seed, run.output_head, ids[:-2], hc_mix=hc)
    candidate = TargetPairGraph(seed, run.output_head, ids[:-2], hc_mix=hc, delta_pair=pair)
    def prepare_graph(graph):
        graph.cache.reset(seed)
        graph._stage(ids, True)
    whole = alternate(base.graph, candidate.graph, lambda: prepare_graph(base), lambda: prepare_graph(candidate))
    whole["base_vs_single"] = bit_difference(single_logits, base.logits)
    whole["candidate_vs_single"] = bit_difference(single_logits, candidate.logits)
    whole["winners"] = [logits.argmax(-1).flatten().tolist() for logits in (single_logits, base.logits, candidate.logits)]
    return dict(blocks=len(calls), checks=checks, isolated=isolated, single_graph=single, pair_graph=whole)
