"""Find the first differing activation between a pair graph and native single steps."""
import ctypes
from contextlib import ExitStack
from functools import partial
from unittest.mock import patch

import torch

from qwen4_chunk_check import difference
from qwen4_mtp_graph import TargetPairGraph
from qwen4_mtp_hc import NativeHCMix


def bit_difference(a, b):
    # Compare BF16 encodings, including the sign of zero.
    result = difference(a, b)
    if a.dtype == torch.bfloat16:
        result["different_bits"] = int((a.view(torch.int16) != b.view(torch.int16)).count_nonzero())
    elif a.dtype == torch.float32:
        result["different_bits"] = int((a.view(torch.int32) != b.view(torch.int32)).count_nonzero())
    return result


def observe(records, name, work, x, *args, **kwargs):
    output = work(x, *args, **kwargs)
    records[name] = x, output[0] if isinstance(output, tuple) else output
    return output


def module(stack, records, name, block):
    stack.enter_context(patch.object(block, "forward", partial(observe, records, name, block.forward)))


def single_steps(run, seed, ids):
    run.reset(seed.cache)
    layers = run.model.layers
    names = {block: f"{i}.{part}_mix" for i, layer in enumerate(layers)
             for part, block in (("attn", layer.attn_hyper_connection), ("mlp", layer.mlp_hyper_connection))}
    steps = []
    for history in (ids[:-1], ids):
        records = {}
        original = run.ops.mix
        def mix(block, x, norm=None):
            return observe(records, names[block], partial(original, block), x, norm)
        run.stage(history)
        with ExitStack() as stack:
            stack.enter_context(patch.object(run.ops, "mix", mix))
            for i, layer in enumerate(layers):
                if hasattr(layer, "linear_attn"):
                    module(stack, records, f"{i}.delta", layer.linear_attn)
                else:
                    original_attention = run.attention[i]
                    stack.callback(run.attention.__setitem__, i, original_attention)
                    run.attention[i] = partial(observe, records, f"{i}.qsa", original_attention)
                original_mlp = run.mlp[i]
                stack.callback(run.mlp.__setitem__, i, original_mlp)
                run.mlp[i] = partial(observe, records, f"{i}.moe", original_mlp)
            run.step()
        steps.append(records)
    return steps


def pair_step(pair, seed, ids):
    layers = pair.model.layers
    names = {block: f"{i}.{part}_mix" for i, layer in enumerate(layers)
             for part, block in (("attn", layer.attn_hyper_connection), ("mlp", layer.mlp_hyper_connection))}
    records = {}
    hc, delta, attention, moe = pair._hc_mix, pair._delta, pair._attention, pair._moe
    def mix(block, x):
        return observe(records, names[block], partial(hc, block), x)
    def record_delta(block, hidden_states, *args, **kwargs):
        return observe(records, f"{block.original.layer_idx}.delta", partial(delta, block),
                       hidden_states, *args, **kwargs)
    def record_attention(block, positions, future, group, group_positions, hidden_states, *args, **kwargs):
        return observe(records, f"{block.layer_idx}.qsa", partial(attention, block, positions, future,
                                                                    group, group_positions),
                       hidden_states, *args, **kwargs)
    def record_moe(index, x):
        return observe(records, f"{index}.moe", partial(moe, index), x)
    pair.cache.reset(seed)
    pair._stage(ids, True)
    with ExitStack() as stack:
        for name, work in (("_hc_mix", mix), ("_delta", record_delta), ("_attention", record_attention)):
            stack.enter_context(patch.object(pair, name, work))
        if pair.moe_pair is None:
            for i, layer in enumerate(layers):
                module(stack, records, f"{i}.moe", layer.mlp)
        else:
            stack.enter_context(patch.object(pair, "_moe", record_moe))
        pair._forward()
    return records


def compare_steps(run, seed, ids, kernel, delta_pair=None, moe_pair=None, accept=False):
    library = ctypes.CDLL(str(kernel.resolve()))
    if accept:
        run.reset(seed.cache)
        run.stage(ids[:-1])
        ids = ids[:-1]+[int(run.step(return_logits=True).argmax(-1))]
    single = single_steps(run, seed, ids)
    paired = TargetPairGraph(seed, run.output_head, ids[:-2],
                             hc_mix=NativeHCMix(run.ops, library, 2), delta_pair=delta_pair, moe_pair=moe_pair)
    both = pair_step(paired, seed, ids)
    rows = []
    for j, reference in enumerate(single):
        if list(reference) != list(both):
            raise ValueError("single- and two-position traces have different stage boundaries")
        row = []
        for stage, (x, out) in reference.items():
            px, pout = both[stage]
            inp = bit_difference(x, px[:, j:j+1])
            output = bit_difference(out, pout[:, j:j+1])
            row.append(dict(stage=stage, input=inp, output=output))
            if inp["different_bits"] or output["different_bits"]:
                break
        rows.append(dict(position=j+seed.position, stages=row))
    return dict(input_ids=ids[-2:], accepted_draft=accept, rows=rows)
