"""Compare first-token distributions on the two fixed prefixes with FP32 CPU activations."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from qwen4_dense_w8 import DenseLoader
from qwen4_slice import Checkpoint, PackedExperts, load_backbone
from qwen4_static import project_head
from qwen4_timing import pp512_prompts


class FP32DenseLoader(DenseLoader):
    def __call__(self, name):
        if not (self.directory / (name + ".g32.safetensors")).is_file():
            raise ValueError(f"missing reference cache for {name}")
        packed = super().__call__(name)
        rows, cols = packed.data.shape
        groups = cols // 32
        codes, scales = packed.data, packed.scales
        if rows % 16 == 0:
            codes = codes.reshape(-1,groups,2,8,16,2).permute(0,4,1,2,3,5)
            scales = scales.reshape(-1,groups,16).transpose(1,2)
        weight = codes.reshape(rows,groups,32).float() * scales.reshape(rows,groups,1).float()
        linear = nn.Linear(cols, rows, bias=False, device="meta")
        linear.weight = nn.Parameter(weight.reshape(rows,cols), requires_grad=False)
        return linear


@torch.inference_mode()
def measure(directory, label, model, head, device):
    for n in (64,1024):
        ids, _ = pp512_prompts(n)
        out = model(input_ids=torch.tensor([ids], device=device), use_cache=True)
        scores = project_head(out.last_hidden_state[:, -1],head).flatten().cpu().float()
        if scores.numel() != 248320 or not torch.isfinite(scores).all():
            raise ValueError("invalid full-vocabulary logits")
        np.save(directory/f"{label}-{n}.npy",scores.numpy(),allow_pickle=False)
        print(label,n,int(scores.argmax()),flush=True)


def summarize(directory):
    report = {}
    for n, candidates in [(64,{24178,96742}), (1024,{11,13})]:
        refs = {}
        for label in ("cpu-bf16","cpu-w8","xpu","p1"):
            refs[label] = torch.from_numpy(np.load(directory/f"{label}-{n}.npy")).double()
        candidates.update(int(v.argmax()) for v in refs.values())
        row = {}
        for label, v in refs.items():
            order = v.argsort(descending=True,stable=True)[:4]
            metrics = {}
            for base in ("cpu-bf16","cpu-w8"):
                r = refs[base]
                logp = r.log_softmax(0)
                metrics[base] = dict(kl=float(logp.exp() @ (logp-v.log_softmax(0))),
                                     max_abs=float((v-r).abs().max()))
            row[label] = dict(top4=[(int(i),float(v[i])) for i in order],gap=float(v[order[0]]-v[order[1]]),
                              candidates={i:float(v[i]) for i in sorted(candidates)},against=metrics,
                              logits_sha256=hashlib.sha256(v.float().numpy().tobytes()).hexdigest())
        report[n] = row
    (directory/"first-logits.json").write_text(json.dumps(report,indent=2)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("cpu-bf16","cpu-w8","xpu","p1","summarize"))
    parser.add_argument("directory",type=Path)
    parser.add_argument("--checkpoint",type=Path)
    parser.add_argument("--cache",type=Path)
    parser.add_argument("--row-library",type=Path)
    opts, rest = parser.parse_known_args()
    opts.directory.mkdir(parents=True,exist_ok=True)
    if opts.mode == "summarize":
        summarize(opts.directory)
    elif opts.mode.startswith("cpu-"):
        if not opts.checkpoint or (opts.mode == "cpu-w8" and not opts.cache):
            parser.error("CPU reference requires --checkpoint and cpu-w8 requires --cache")
        torch.set_num_threads(8)
        torch.set_float32_matmul_precision("highest")
        with torch.inference_mode(), ExitStack() as stack:
            src = Checkpoint(opts.checkpoint,stack)
            loader = None
            if opts.mode == "cpu-w8":
                loader = FP32DenseLoader(src,"cpu",None,opts.cache,"hc-both-head",hc_g32=True,
                                         delta_g32=True,delta_scope="all",qsa_g32=True,
                                         shared_g32=True,router_g32=True,up_head_g32=True)
            model = load_backbone(src,40,"cpu",torch.float32,PackedExperts,loader)
            head = loader("lm_head.weight") if loader else src.tensor("lm_head.weight").float()
            if loader and loader.matrices != 511:
                raise ValueError(f"expected 511 W8 matrices, got {loader.matrices}")
            measure(opts.directory,opts.mode,model,head,"cpu")
    else:
        import qwen4_w4_decode as entry
        def probe(model,head,ops):
            measure(opts.directory,opts.mode,model,head,"xpu")
        if opts.mode == "p1":
            from qwen4_delta_row_bench import RowKernel, model_run
            model_run(RowKernel(opts.row_library),opts.directory/"p1-calls.json",rest,evaluate_quality=probe)
        else:
            entry.main(rest,evaluate_quality=probe)


if __name__ == "__main__":
    main()
