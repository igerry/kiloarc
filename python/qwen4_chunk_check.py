"""Measure N1 on the real checkpoint, including retained model state and logits."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time

import torch

from qwen4_chunk_prefill import ChunkPrefill
from qwen4_corpus_fp32 import dump, sha
from qwen4_static import project_head
from qwen4_w4_decode import main


def difference(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError(f"incompatible tensors {a.shape}/{a.dtype} and {b.shape}/{b.dtype}")
    different = int((a != b).count_nonzero())
    maximum = float((a.float() - b.float()).abs().max()) if different else 0.0
    return dict(values=a.numel(), different=different, max_abs=maximum)


def states(reference, candidate):
    records = []
    for index, (a, b) in enumerate(zip(reference.layers, candidate.layers, strict=True)):
        row = dict(layer=index)
        if hasattr(a, "compressed_states"):
            row["kv"] = {k:difference(getattr(a,k),getattr(b,k)) for k in ("keys", "values")}
            row["qsa"] = {
                k: {key:difference(t, getattr(b,k)[key]) for key,t in getattr(a,k).items()}
                for k in ("compressed_states", "compression_tails")
            }
        else:
            row["delta_tokens"] = int(b.cumulative_length_linear)
            if int(a.cumulative_length_linear) != row["delta_tokens"]:
                raise ValueError(f"Delta length mismatch at layer {index}")
            row["conv"] = {k:difference(t,b.conv_states[k]) for k,t in a.conv_states.items() if t is not None}
            row["recurrence"] = {k:difference(t,b.recurrent_states[k]) for k,t in a.recurrent_states.items() if t is not None}
        records.append(row)
    return records


def quality(reference, candidate, head, targets):
    losses, kl, matches, max_abs = [], [], [], []
    first = None
    for pos, target in enumerate(targets):
        a = project_head(reference[:,pos],head).reshape(-1).float()
        b = project_head(candidate[:,pos],head).reshape(-1).float()
        p, q = a.log_softmax(-1), b.log_softmax(-1)
        losses.append(p[target]-q[target])
        kl.append((p.exp()*(p-q)).sum())
        matches.append(a.argmax() == b.argmax())
        max_abs.append((a-b).abs().max())
    n = len(targets)
    match = torch.stack(matches).cpu()
    if not match.all():
        first = int((~match).nonzero()[0])
    return dict(positions=n, top1_matches=int(match.sum()), first_top1_difference=first,
                delta_nll=float(torch.stack(losses).mean()), mean_kl=float(torch.stack(kl).mean()),
                max_logit_abs=float(torch.stack(max_abs).max()))


def compare(model, head, ops, ids, boundary):
    total = len(ids)-1
    reference = ChunkPrefill(model, ops, capacity=total)
    candidate = ChunkPrefill(model, ops, capacity=total)
    layer_ref, rows = {}, []
    first_ple = {}

    def capture_reference(i):
        def hook(module, _args, output):
            layer_ref[i] = output[:,boundary:].cpu()
        return hook

    def compare_layer(i):
        def hook(module, _args, output):
            rows.append(dict(layer=i, **difference(layer_ref.pop(i),output.cpu())))
        return hook

    def capture_ple(name):
        def hook(module, _args, output):
            first_ple[name] = (output[:,boundary:] if name == "full" else output).cpu()
        return hook

    ple = next(layer.ple for layer in model.layers if layer.ple is not None)
    torch.xpu.synchronize()
    started = time.perf_counter()
    with ExitStack() as hooks:
        for i, layer in enumerate(model.layers):
            hooks.callback(layer.register_forward_hook(capture_reference(i)).remove)
        hooks.callback(ple.ple_embedding.register_forward_hook(capture_ple("full")).remove)
        full = reference.append(ids[:-1])
    torch.xpu.synchronize()
    full_ms = 1e3*(time.perf_counter()-started)

    started = time.perf_counter()
    first = candidate.append(ids[:boundary])
    torch.xpu.synchronize()
    first_ms = 1e3*(time.perf_counter()-started)
    started = time.perf_counter()
    with ExitStack() as hooks:
        for i, layer in enumerate(model.layers):
            hooks.callback(layer.register_forward_hook(compare_layer(i)).remove)
        hooks.callback(ple.ple_embedding.register_forward_hook(capture_ple("suffix")).remove)
        last = candidate.append(ids[boundary:-1])
    torch.xpu.synchronize()
    suffix_ms = 1e3*(time.perf_counter()-started)

    # One uninstrumented pair supplies comparable request timings.
    warm = ChunkPrefill(model,ops,capacity=total)
    elapsed = []
    for part in (ids[:boundary], ids[boundary:-1]):
        started = time.perf_counter()
        warm.append(part)
        torch.xpu.synchronize()
        elapsed.append(1e3*(time.perf_counter()-started))

    return dict(split=[boundary,len(ids)-1-boundary], retained_tokens=candidate.position,
                conformance=dict(prefix_hidden=difference(full[:,:boundary],first),
                                 appended_hidden=difference(full[:,boundary:],last),
                                 ple_embedding=difference(first_ple["full"],first_ple["suffix"]),
                                 layers=rows, caches=states(reference.cache,candidate.cache),
                                 quality=quality(full[:,boundary:],last,head,ids[boundary+1:])),
                observed_ms=dict(instrumented_one_shot=full_ms, instrumented_first=first_ms,
                                 instrumented_suffix=suffix_ms, first=elapsed[0], suffix=elapsed[1]))


def evaluate(args,model,head,ops):
    docs = json.loads(args.fixture.read_text())["sequences"]
    cases = []
    for document,boundary in zip(docs,(512,511)):
        print(f"{args.preset} {document['name']} split {boundary}",flush=True)
        cases.append(dict(name=document["name"], **compare(model,head,ops,document["ids"],boundary)))
        dump(args.output,dict(preset=args.preset, library=sha(args.kernel), fixture=sha(args.fixture), cases=cases))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint","kernel","cache","fixture","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--preset",choices=("speed","fidelity"),default="speed")
    args=p.parse_args()
    torch.set_num_threads(4)
    main([str(args.checkpoint),str(args.kernel),"--dense-w8-dir",str(args.cache),"--preset",args.preset,
          "--long-qsa","--deterministic-onednn"],evaluate_quality=lambda *parts:evaluate(args,*parts))
