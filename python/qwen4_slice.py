"""Generate a four-layer replay with real 35B hidden states and expert choices.

Checkpoint access for every supported Qwen4-35B-A3B checkpoint (see qwen4_checkpoint).
The four-layer replay itself needs INT4 group-32 experts, such as those of
Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE. Only the first four decoder layers run.
Experts and PLE rows are read on demand.
"""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F
from transformers import Qwen4MoeConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextModel, Qwen4MoeTextRotaryEmbedding

PREFIX = "model.language_model."
PROMPT = [9707, 11, 1879, 30]


class Checkpoint:
    def __init__(self, root, stack):
        self.root, self.stack = root, stack
        self.index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        self.handles = {}

    def handle(self, name):
        shard = self.index[name]
        if shard not in self.handles:
            self.handles[shard] = self.stack.enter_context(safe_open(self.root / shard, framework="pt"))
        return self.handles[shard]

    def tensor(self, name):
        return self.handle(name).get_tensor(name)

    def rows(self, name, start, end):
        return self.handle(name).get_slice(name)[start:end]

    def quantization_config(self):
        config = json.loads((self.root / "config.json").read_text())
        return config.get("quantization_config") or {}


class Rows(nn.Module):
    """Small gathers from the original, possibly sharded embedding.

    Sharded n-gram tables are FP8 with one scale, MXFP8 or BF16 (qwen4_checkpoint).
    """
    def __init__(self, src, base, parts, dtype):
        super().__init__()
        from qwen4_checkpoint import PLE_FP8, PLE_MXFP8, ple_layout
        self.src, self.base, self.parts, self.dtype = src, base, parts, dtype
        self.register_buffer("weight", torch.empty(0), persistent=False)  # HF chooses lookup device here
        first = self.name(0)
        self.height = src.handle(first).get_slice(first).get_shape()[0]
        self.format = ple_layout(src, base, parts) if parts > 1 else None
        self.scale = (src.tensor(base + ".weight_scale").float() if self.format == PLE_FP8
                      else torch.ones(1) if parts > 1 else 1.0)
        self.mxfp8 = self.format == PLE_MXFP8
        self.tables = {}
        self.block_scales = {}

    def name(self, shard):
        return f"{self.base}.shard_{shard}.weight" if self.parts > 1 else self.base + ".weight"

    def block_scale(self, shard):
        """MXFP8 exponents of one shard, one per 32 values of a row."""
        if shard not in self.block_scales:
            self.block_scales[shard] = self.src.tensor(f"{self.base}.shard_{shard}.weight_scale")
        return self.block_scales[shard]

    def lut(self):
        """BF16 value of each FP8 code, scaled for FP8 tables and unscaled for MXFP8 ones."""
        codes = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
        return (codes * self.scale).bfloat16()

    def forward(self, ids):
        indices = ids.flatten().to(device="cpu", dtype=torch.long)
        shards = indices // self.height
        gathered = None
        for shard in shards.unique().tolist():
            if not 0 <= shard < self.parts:
                raise ValueError("embedding row outside checkpoint")
            if shard not in self.tables:
                self.tables[shard] = self.src.tensor(self.name(shard))
            table = self.tables[shard]
            if self.parts == 1:
                gathered = table.index_select(0, indices).float()
                break
            positions = (shards == shard).nonzero().flatten()
            rows = indices[positions] - shard * self.height
            # Read original FP8 bytes. Only selected rows expand to FP32.
            if table.dtype == torch.float8_e4m3fn:
                selected = table.view(torch.uint8).index_select(0, rows).view(table.dtype)
            else:
                selected = table.index_select(0, rows)
            selected = selected.float()
            if self.mxfp8:
                # MXFP8: one power-of-two scale per 32 values of a row.
                exponents = self.block_scale(shard).index_select(0, rows).int() - 127
                factor = torch.ldexp(torch.ones(exponents.shape), exponents)
                selected = (selected.view(len(rows), -1, 32) * factor.unsqueeze(-1)).view(len(rows), -1)
            if gathered is None:
                gathered = torch.empty((indices.numel(), table.size(1)), dtype=torch.float32, device="cpu")
            gathered.index_copy_(0, positions, selected)
        if gathered is None:
            width = self.src.handle(self.name(0)).get_slice(self.name(0)).get_shape()[1]
            return torch.empty((*ids.shape, width), dtype=self.dtype, device=ids.device)
        return (gathered * self.scale).reshape(*ids.shape, -1).to(device=ids.device, dtype=self.dtype)


class PackedExperts(nn.Module):
    def __init__(self, src, prefix):
        super().__init__()
        self.src, self.prefix = src, prefix

    def matrix(self, expert, proj):
        name = f"{self.prefix}.{expert}.{proj}."
        packed = self.src.tensor(name + "weight_packed")
        scales = self.src.tensor(name + "weight_scale").float()
        rows, cols = self.src.tensor(name + "weight_shape").tolist()
        if packed.shape != (rows, cols // 8) or scales.shape != (rows, cols // 32):
            raise ValueError(f"unexpected int4 layout: {name}")
        shifts = torch.arange(0, 32, 4, dtype=torch.int32)
        quant = ((packed.unsqueeze(-1) >> shifts) & 15) - 8
        return (quant.reshape(rows, -1, 32) * scales.unsqueeze(-1)).reshape(rows, cols)

    def forward(self, x, ids, prob):
        out = torch.zeros_like(x, dtype=torch.float32)
        for expert in torch.unique(ids).tolist():
            token, slot = torch.where(ids == expert)
            inp = x[token].float()
            gate = F.linear(inp, self.matrix(expert, "gate_proj"))
            up = F.linear(inp, self.matrix(expert, "up_proj"))
            value = F.linear(F.silu(gate) * up, self.matrix(expert, "down_proj"))
            out.index_add_(0, token, value * prob[token, slot, None].float())
        return out.to(x.dtype)


def load_backbone(src, num_layers, device, dtype, make_experts, dense_loader=None):
    cfg = Qwen4MoeConfig.from_pretrained(src.root, local_files_only=True).text_config
    if cfg.hidden_size != 2048 or cfg.num_experts != 256 or cfg.num_experts_per_tok != 8:
        raise ValueError("expected Qwen4-35B-A3B layout")
    if num_layers not in (4, cfg.num_hidden_layers):
        raise ValueError("select the four-layer slice or the complete backbone")
    complete = num_layers == cfg.num_hidden_layers
    cfg.num_hidden_layers = num_layers
    cfg.layer_types = cfg.layer_types[:num_layers]
    cfg._attn_implementation = "eager"
    cfg._experts_implementation = "eager"
    with torch.device("meta"):
        model = Qwen4MoeTextModel(cfg)
    model.rotary_emb = Qwen4MoeTextRotaryEmbedding(cfg).to(device)
    if not complete:
        model.hyper_connection_mixer = nn.Identity()  # preserve all four streams at the boundary
    model.embed_tokens = Rows(src, PREFIX + "embed_tokens", 1, dtype)
    for index, layer in enumerate(model.layers):
        base = f"{PREFIX}layers.{index}."
        layer.mlp.experts = make_experts(src, base + "mlp.experts")
        if layer.ple is not None:
            layer.ple.ple_embedding.ngram_embedding = Rows(
                src, base + "ple.ple_embedding.ngram_embedding", cfg.split_ngram_parts, dtype)
    if dense_loader is not None:
        from qwen4_dense_w8 import install_w8
        install_w8(model,dense_loader,PREFIX)
    for key, tensor in list(model.named_parameters()) + list(model.named_buffers()):
        if tensor.device.type != "meta":
            continue
        val = src.tensor(PREFIX + key)
        if val.shape != tensor.shape:
            raise ValueError(f"checkpoint shape mismatch for {key}")
        parent, name = key.rsplit(".", 1)
        owner = model.get_submodule(parent)
        if isinstance(tensor, nn.Parameter):
            setattr(owner, name, nn.Parameter(val.to(device=device, dtype=dtype), requires_grad=False))
        else:
            setattr(owner, name, val.to(device))
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    with ExitStack() as stack, torch.inference_mode():
        model = load_backbone(Checkpoint(args.checkpoint, stack), 4, "cpu", torch.float32, PackedExperts)
        trace = {}
        stage = 0
        def capture(layer):
            def hook(module, inputs, result):
                prefix = f"s{stage}_l{layer}_"
                for k, t in zip(("x", "ids", "weights", "routed"), (*inputs, result)):
                    trace[prefix + k] = t.numpy().copy()
            return hook
        for i, layer in enumerate(model.layers):
            stack.callback(layer.mlp.experts.register_forward_hook(capture(i)).remove)
        cache = None
        # Consume a known next token. A partial model has no output head for greedy sampling.
        for stage, ids in enumerate((PROMPT, [315])):
            result = model(input_ids=torch.tensor([ids]), cache=cache, use_cache=True)
            cache = result.cache
            boundary = result.last_hidden_state
            if not torch.isfinite(boundary).all():
                raise ValueError(f"non-finite layer 3 boundary at stage {stage}")
            trace[f"s{stage}_boundary"] = boundary.numpy().copy()
        trace["metadata"] = np.array(json.dumps(dict(checkpoint=args.checkpoint.name, layers=[0, 1, 2, 3],
                                      prompt=PROMPT, decode_input=315, dtype="float32", mtp=False)))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.output, **trace)
        print(f"four-layer trace: {args.output}; layer 3 decode boundary {tuple(boundary.shape)}")


if __name__ == "__main__":
    main()
