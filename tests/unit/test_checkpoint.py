"""Weight formats: detection and decoding of routed experts and n-gram tables, on the CPU."""
import pytest
import torch

from fakes import FakeCheckpoint, e2m1_codes, e2m1_value, pack_nibbles, unpack_nibbles
from qwen4_checkpoint import (PLE_BF16, PLE_FP8, PLE_MXFP8, ExpertReader, expert_layout, ple_layout,
                              quantize_int4)

PREFIX = "layer.experts"
E, ROWS, COLS = 3, 16, 128
GPTQ_CONFIG = {"desc_act": False, "sym": True, "group_size": 32, "bits": 4, "checkpoint_format": "gptq"}


def build(fmt, gen):
    """Gate projections of E experts in one stored format, and their FP64 values."""
    tensors, values = {}, []
    for e in range(E):
        name = f"{PREFIX}.{e}.gate_proj."
        if fmt == "int4":
            codes = torch.randint(-8, 8, (ROWS, COLS), generator=gen)
            scales = (torch.rand(ROWS, COLS // 32, generator=gen) * 0.02 + 0.001).bfloat16()
            tensors[name + "weight_packed"] = pack_nibbles(codes + 8)
            tensors[name + "weight_scale"] = scales
            value = codes.double() * scales.double().repeat_interleave(32, 1)
        elif fmt == "gptq":
            codes = torch.randint(0, 16, (ROWS, COLS), generator=gen)
            scales = (torch.rand(ROWS, COLS // 32, generator=gen) * 0.02 + 0.001).half()
            tensors[name + "qweight"] = pack_nibbles(codes).t().contiguous()
            tensors[name + "qzeros"] = torch.full((COLS // 32, ROWS // 8), 0x77777777, dtype=torch.int32)
            tensors[name + "scales"] = scales.t().contiguous()
            tensors[name + "g_idx"] = torch.arange(COLS, dtype=torch.int32) // 32
            value = (codes - 8).double() * scales.double().repeat_interleave(32, 1)
        elif fmt == "mxfp4":
            codes = e2m1_codes(gen, (ROWS, COLS))
            exponents = torch.randint(118, 126, (ROWS, COLS // 32), generator=gen).to(torch.uint8)
            tensors[name + "weight_packed"] = pack_nibbles(codes).view(torch.uint8).reshape(ROWS, COLS // 2)
            tensors[name + "weight_scale"] = exponents
            value = e2m1_value(codes) * torch.ldexp(torch.ones(ROWS, COLS // 32, dtype=torch.float64),
                                                    exponents.long() - 127).repeat_interleave(32, 1)
        elif fmt == "nvfp4":
            codes = e2m1_codes(gen, (ROWS, COLS))
            block = (torch.rand(ROWS, COLS // 16, generator=gen) * 400 + 1).to(torch.float8_e4m3fn)
            glob = torch.rand((), generator=gen) * 1e-4 + 1e-5
            tensors[name + "weight"] = pack_nibbles(codes).view(torch.uint8).reshape(ROWS, COLS // 2)
            tensors[name + "weight_scale"] = block
            tensors[name + "weight_scale_2"] = glob.float()
            value = e2m1_value(codes) * block.double().repeat_interleave(16, 1) * float(glob.float())
        elif fmt == "bf16":
            weight = (torch.randn(ROWS, COLS, generator=gen) * 0.02).bfloat16()
            tensors[name + "weight"] = weight
            value = weight.double()
        values.append(value)
    return FakeCheckpoint(tensors, GPTQ_CONFIG), torch.stack(values)


def decode(fmt, words, scales, glob):
    """FP64 weights from the engine's packet format (see ExpertReader.read)."""
    codes = unpack_nibbles(words)
    group = codes.shape[-1] // scales.shape[-1]
    scale = scales.double().repeat_interleave(group, -1)
    if fmt in ("mxfp4", "nvfp4"):
        value = 2 * e2m1_value(codes) * scale
        return value * glob.double().view(-1, 1, 1) if glob is not None else value
    return torch.where(codes >= 8, codes - 16, codes).double() * scale


@pytest.mark.parametrize("fmt", ["int4", "gptq", "mxfp4", "nvfp4", "bf16"])
def test_experts_decode_to_their_stored_values(fmt):
    src, values = build(fmt, torch.Generator().manual_seed(1))
    reader = ExpertReader(src, PREFIX, torch.device("cpu"))
    assert reader.layout == fmt
    words, scales, glob = reader.read("gate", 0, E, ROWS, COLS)
    got = decode(reader.format.name, words, scales, glob)
    if fmt == "bf16":
        # Quantized to INT4 while loading, by the recipe tested below.
        assert torch.equal(got, decode("int4", *quantize_int4(values.float()), None))
        assert ((got - values).square().sum() / values.square().sum()).sqrt() < 0.15
    else:
        assert torch.equal(got, values)


def test_fp8_experts_are_dequantized_by_block_and_quantized_to_int4():
    gen = torch.Generator().manual_seed(2)
    rows, cols = 256, 256
    weight = (torch.randn(1, rows, cols, generator=gen) * 4).to(torch.float8_e4m3fn)[0]
    scale = torch.tensor([[0.01, 0.02], [0.03, 0.04]])
    src = FakeCheckpoint({f"{PREFIX}.0.gate_proj.weight": weight, f"{PREFIX}.0.gate_proj.weight_scale_inv": scale})
    reader = ExpertReader(src, PREFIX, torch.device("cpu"))
    assert reader.layout == "fp8" and reader.format.name == "int4"
    words, scales, glob = reader.read("gate", 0, 1, rows, cols)
    expected = weight.double() * scale.double().repeat_interleave(128, 0).repeat_interleave(128, 1)
    assert glob is None
    assert torch.equal(decode("int4", words, scales, None)[0],
                       decode("int4", *quantize_int4(expected.float()[None]), None)[0])


def test_fused_bf16_experts_are_split_into_gate_and_up():
    gen = torch.Generator().manual_seed(3)
    fused = (torch.randn(E, 2 * ROWS, COLS, generator=gen) * 0.02).bfloat16()
    src = FakeCheckpoint({f"{PREFIX}.gate_up_proj": fused})
    reader = ExpertReader(src, PREFIX, torch.device("cpu"))
    assert reader.layout == "fused"
    for projection, part in (("gate", fused[:, :ROWS]), ("up", fused[:, ROWS:])):
        words, scales, _ = reader.read(projection, 0, E, ROWS, COLS)
        assert torch.equal(words, quantize_int4(part)[0]) and torch.equal(scales, quantize_int4(part)[1])


def test_unknown_layouts_are_rejected():
    with pytest.raises(ValueError, match="unsupported routed expert layout"):
        expert_layout(FakeCheckpoint({f"{PREFIX}.0.gate_proj.weight": torch.zeros(2, 2)}), PREFIX)


@pytest.mark.parametrize("change", [{"desc_act": True}, {"sym": False}, {"group_size": 128}, {"bits": 8}])
def test_gptq_variants_that_do_not_run_as_stored_are_rejected(change):
    src, _ = build("gptq", torch.Generator().manual_seed(4))
    src.config = {**GPTQ_CONFIG, **change}
    with pytest.raises(ValueError, match="GPTQ experts must be"):
        ExpertReader(src, PREFIX, torch.device("cpu"))


def test_gptq_zero_points_other_than_eight_are_rejected():
    src, _ = build("gptq", torch.Generator().manual_seed(5))
    src.tensors[f"{PREFIX}.1.gate_proj.qzeros"][0, 0] = 0x77777776
    with pytest.raises(ValueError, match="zero points"):
        ExpertReader(src, PREFIX, torch.device("cpu")).read("gate", 0, E, ROWS, COLS)


def test_nan_scales_are_rejected():
    src, _ = build("mxfp4", torch.Generator().manual_seed(6))
    src.tensors[f"{PREFIX}.2.gate_proj.weight_scale"][3, 1] = 255
    with pytest.raises(ValueError, match="NaN"):
        ExpertReader(src, PREFIX, torch.device("cpu")).read("gate", 0, E, ROWS, COLS)
    src, _ = build("nvfp4", torch.Generator().manual_seed(7))
    src.tensors[f"{PREFIX}.0.gate_proj.weight_scale"].view(torch.uint8)[0, 0] = 0x7f
    with pytest.raises(ValueError, match="NaN"):
        ExpertReader(src, PREFIX, torch.device("cpu")).read("gate", 0, E, ROWS, COLS)


def test_load_time_quantization_follows_the_recipe_group_by_group():
    gen = torch.Generator().manual_seed(8)
    weights = (torch.randn(2, 8, 128, generator=gen) * 0.02).bfloat16().float()
    weights[0, 0, :32] = 0
    words, scales = quantize_int4(weights)
    codes = unpack_nibbles(words)
    codes = torch.where(codes >= 8, codes - 16, codes)
    for e in range(2):
        for r in range(8):
            for g in range(4):
                w = weights[e, r, g * 32:(g + 1) * 32]
                best = None
                for ratio in torch.linspace(1.0, 0.75, 11).tolist():
                    s = (w.abs().max() * ratio / 7.5).bfloat16().float().clamp_min(torch.finfo(torch.bfloat16).tiny)
                    q = (w / s).round().clamp(-8, 7)
                    error = float((q * s - w).square().sum())
                    if best is None or error < best[0]:
                        best = (error, float(s), q)
                assert float(scales[e, r, g]) == best[1]
                assert torch.equal(codes[e, r, g * 32:(g + 1) * 32].float(), best[2])
    assert not codes[0, 0, :32].any()


def test_ngram_table_formats():
    fp8 = torch.zeros(4, 64, dtype=torch.float8_e4m3fn)
    assert ple_layout(FakeCheckpoint({"t.weight": fp8}), "t", 1) == PLE_FP8
    assert ple_layout(FakeCheckpoint({"t.shard_0.weight": fp8}), "t", 2) == PLE_FP8
    assert ple_layout(FakeCheckpoint({"t.shard_0.weight": fp8,
                                      "t.shard_0.weight_scale": torch.zeros(4, 2, dtype=torch.uint8)}), "t", 2) \
        == PLE_MXFP8
    assert ple_layout(FakeCheckpoint({"t.weight": fp8.bfloat16()}), "t", 1) == PLE_BF16
    with pytest.raises(ValueError, match="unsupported n-gram table type"):
        ple_layout(FakeCheckpoint({"t.weight": torch.zeros(4, 64)}), "t", 1)
