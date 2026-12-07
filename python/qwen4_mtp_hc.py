"""Check the specialized HC worktile against single-row decode on real activations."""
import ctypes
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

from qwen4_chunk_check import difference
from qwen4_mtp_graph import TargetPairGraph
from qwen4_static import project_head


class NativeHCMix:
    def __init__(self, ops, library, rows):
        self.ops, self.rows = ops, rows
        suffix = "" if rows == 1 else "_pair"
        self.down = ops.bind(getattr(library, "qwen4_w8_hc_down_staged"+suffix), 8)
        self.up = ops.bind(getattr(library, "qwen4_w8_hc_up_mix_g32"+suffix), 6)
        self.norm = ops.bind(library.qwen4_hc_norm_pair, 3, epsilon=True) if rows == 2 else None

    def __call__(self, block, x, norm=None):
        if x.shape != (1, self.rows, 8192):
            raise ValueError("HC input does not match the compiled worktile")
        if norm is None:
            norm = torch.empty_like(x)
            weight, eps = block.hc_norm.weight, block.hc_norm.eps
            if self.norm is None:
                self.ops.hc_norm(x, weight, norm, eps=eps, tokens=1)
            else:
                self.norm(x, weight, norm, eps=eps)
        low = x.new_empty((1, self.rows, 256))
        inject = x.new_empty((1, self.rows, 4))
        mixed = x.new_empty((1, self.rows, 2048))
        dots = x.new_empty((self.rows, 65536), dtype=torch.float32)
        down, up = block.input_mix_weight_down, block.input_mix_weight_up
        self.down(norm, down.data, down.scales, block.block_inject_weight.weight,
                  self.ops.silu_quarter, dots, low, inject)
        self.up(low, up.data, up.scales, norm, self.ops.sigmoid_lut, mixed)
        return mixed, x, inject


def capture(work, prepare):
    prepare()
    work()
    prepare()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        result = work()
    return graph, result


def alternate(left, right, prepare, prepare_right=None):
    inputs = {"left": prepare, "right": prepare if prepare_right is None else prepare_right}
    timings = {"left": [], "right": []}
    for order in (("left", "right"), ("right", "left"), ("left", "right")):
        for name in order:
            inputs[name]()
            start, end = (torch.xpu.Event(enable_timing=True) for _ in range(2))
            start.record()
            (left if name == "left" else right).replay()
            end.record()
            end.synchronize()
            timings[name].append(start.elapsed_time(end))
    return dict(samples_ms=timings, median_ms={k: median(v) for k, v in timings.items()})


def compare_hc(run, seed, ids, kernel: Path):
    library = ctypes.CDLL(str(kernel.resolve()))
    original = run.ops.mix
    single = NativeHCMix(run.ops, library, 1)
    pair = NativeHCMix(run.ops, library, 2)

    def prepare():
        run.reset(seed.cache)
        run.stage(ids[:-1])

    per_row, native_hidden = [], []
    prepare()
    for current in (ids[:-1], ids):
        run.stage(current)
        cache = []
        def observe(block, value, norm=None):
            out = original(block, value, norm)
            cache.append((block, value, norm, out))
            return out
        with patch.object(run.ops, "mix", observe):
            native_hidden.append(run.step()[1].unsqueeze(1))
        torch.xpu.synchronize()
        per_row.append(cache)

    row_diffs = {label: {} for label in ("first", "second", "single_candidate",
                                         "fresh_norm_first", "fresh_norm_second")}
    calls = []
    names = ("mixed", "residual", "inject")
    for left, right in zip(*per_row, strict=True):
        block, x0, norm0, correct0 = left
        other, x1, norm1, correct1 = right
        if other is not block or (norm0 is None) != (norm1 is None):
            raise RuntimeError("the two native decode steps have different HC schedules")
        x = torch.cat((x0,x1), dim=1)
        norm = None if norm0 is None else torch.cat((norm0,norm1), dim=1)
        actual = pair(block, x, norm)
        new_single = single(block, x0, norm0)
        fresh = pair(block, x)
        fresh0, fresh1 = original(block, x0), original(block, x1)
        for row, found, expected in (("first", (v[:,0:1] for v in actual), correct0),
                                     ("second", (v[:,1:2] for v in actual), correct1),
                                     ("single_candidate", new_single, correct0),
                                     ("fresh_norm_first", (v[:,0:1] for v in fresh), fresh0),
                                     ("fresh_norm_second", (v[:,1:2] for v in fresh), fresh1)):
            for name, a, b in zip(names, found, expected, strict=True):
                row_diffs[row].setdefault(name, []).append(difference(a.view(torch.int16), b.view(torch.int16)))
        calls.append((block, x, norm, x0, x1, norm0, norm1))

    checks = {row: {name: dict(values=sum(d["values"] for d in records),
                              different=sum(d["different"] for d in records))
                    for name, records in parts.items()} for row, parts in row_diffs.items()}
    if any(part["different"] for row in checks.values() for part in row.values()):
        raise ValueError(f"specialized HC differs bitwise from single-row decode: {checks}")

    def serial_hc():
        return [(original(block, x0, n0), original(block, x1, n1))
                for block, _, _, x0, x1, n0, n1 in calls]

    def paired_hc():
        return [pair(block, x, norm) for block, x, norm, *_ in calls]

    def noop():
        pass

    left, left_result = capture(serial_hc, noop)
    right, right_result = capture(paired_hc, noop)
    isolated = alternate(left, right, noop)
    del left, right, left_result, right_result

    old, old_result = capture(run.step, prepare)
    with patch.object(run.ops, "mix", single):
        new, new_result = capture(run.step, prepare)
    regression = alternate(old, new, prepare)
    tokens = [run.resolve(result) for result in (old_result, new_result)]
    if tokens[0] != tokens[1]:
        raise RuntimeError(f"the single-row candidate changed the greedy token: {tokens}")
    del old, new, old_result, new_result
    base = TargetPairGraph(seed, run.output_head, ids[:-2])
    candidate = TargetPairGraph(seed, run.output_head, ids[:-2], hc_mix=pair)
    def prepare_pair(graph):
        graph.cache.reset(seed)
        graph._stage(ids, True)
    whole = alternate(base.graph, candidate.graph, lambda: prepare_pair(base), lambda: prepare_pair(candidate))
    whole["next_ids"] = [graph.results.tolist()[1] for graph in (base, candidate)]
    whole["hidden"] = difference(base.hidden, candidate.hidden)
    whole["logits"] = difference(base.logits, candidate.logits)
    single_hidden = torch.cat(native_hidden, dim=1)
    single_logits = project_head(single_hidden, run.output_head)
    whole["vs_native_single"] = dict(hidden=difference(single_hidden, candidate.hidden),
                                     logits=difference(single_logits, candidate.logits),
                                     single_winners=single_logits.argmax(-1).flatten().tolist(),
                                     pair_winners=candidate.logits.argmax(-1).flatten().tolist())
    return dict(blocks=len(calls), bitwise=checks, isolated=isolated,
                single_graph=regression, single_next_ids=tokens, experimental_pair_graph=whole)
