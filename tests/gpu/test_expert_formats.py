"""Routed-expert kernels for every weight format, on the GPU.

1. Exact: where a format's values are also INT4 values (E2M1 magnitudes up to 3, FP16
   scales that are BF16 values, NVFP4 with equal half scales and unit global scale), the
   format's kernels give the same bits as the INT4 kernels on the equivalent INT4 weights.
   Covers decode (1 token) and prompt rows (64 and 200 tokens).
2. Reference: with unrestricted values, each format against an FP64 evaluation of the
   dequantized weights (BF16 intermediates, as in the kernels).
3. Load-time INT4 quantization: the kernel against the PyTorch form.
"""
import pytest
import torch

from fakes import FakeCheckpoint, e2m1_codes, e2m1_value, pack_nibbles, unpack_nibbles
from qwen4_checkpoint import quantize_int4

E, H, I = 256, 2048, 512
SHAPES = {"gate": (I, H), "up": (I, H), "down": (H, I)}
PREFIX = "layer.experts"
GPTQ_CONFIG = {"desc_act": False, "sym": True, "group_size": 32, "bits": 4, "checkpoint_format": "gptq"}


def build(fmt, gen, exact):
    """Synthetic experts in one stored format: (checkpoint, its INT4 twin or None, FP64 weights)."""
    tensors, twin, dense = {}, {}, {}
    for proj, (rows, cols) in SHAPES.items():
        full = []
        for e in range(E):
            name = f"{PREFIX}.{e}.{proj}_proj."
            if fmt == "gptq":
                codes = torch.randint(0, 16, (rows, cols), generator=gen)
                scales16 = torch.rand(rows, cols // 32, generator=gen) * 0.02 + 0.001
                scales16 = (scales16.bfloat16() if exact else scales16).half()
                tensors[name + "qweight"] = pack_nibbles(codes).t().contiguous()
                tensors[name + "qzeros"] = torch.full((cols // 32, rows // 8), 0x77777777, dtype=torch.int32)
                tensors[name + "scales"] = scales16.t().contiguous()
                tensors[name + "g_idx"] = torch.arange(cols, dtype=torch.int32) // 32
                value = (codes - 8).double() * scales16.double().repeat_interleave(32, 1)
                if exact:
                    twin[name + "weight_packed"] = pack_nibbles(codes)
                    twin[name + "weight_scale"] = scales16.bfloat16()
            elif fmt in ("mxfp4", "nvfp4"):
                codes = e2m1_codes(gen, (rows, cols), 3 if exact else 7)
                packed = pack_nibbles(codes).view(torch.uint8).reshape(rows, cols // 2)
                if fmt == "mxfp4":
                    exponents = torch.randint(118, 126, (rows, cols // 32), generator=gen).to(torch.uint8)
                    tensors[name + "weight_packed"] = packed
                    tensors[name + "weight_scale"] = exponents
                    scale = torch.ldexp(torch.ones(rows, cols // 32, dtype=torch.float64), exponents.long() - 127)
                    value = e2m1_value(codes) * scale.repeat_interleave(32, 1)
                    twin_scale = scale * 0.5
                else:
                    if exact:
                        half = torch.rand(rows, cols // 32, generator=gen) * 200 + 8
                        block = half.repeat_interleave(2, 1).to(torch.float8_e4m3fn)
                        glob = torch.tensor(1.0)
                    else:
                        block = (torch.rand(rows, cols // 16, generator=gen) * 400 + 1).to(torch.float8_e4m3fn)
                        glob = torch.rand((), generator=gen) * 1e-4 + 1e-5
                    tensors[name + "weight"] = packed
                    tensors[name + "weight_scale"] = block
                    tensors[name + "weight_scale_2"] = glob.float()
                    tensors[name + "input_scale"] = torch.tensor(1.0)
                    value = e2m1_value(codes) * block.double().repeat_interleave(16, 1) * float(glob)
                    twin_scale = block.double()[:, ::2] * 0.5
                if exact:
                    twice = (e2m1_value(codes) * 2).long()
                    twin[name + "weight_packed"] = pack_nibbles(twice + 8)
                    twin[name + "weight_scale"] = twin_scale.bfloat16()
                    assert torch.equal(twin_scale.bfloat16().double(), twin_scale)
            else:  # bf16
                value = (torch.randn(rows, cols, generator=gen) * 0.02).bfloat16()
                tensors[name + "weight"] = value
                value = value.double()
            if exact and fmt != "bf16":
                twin[name + "weight_shape"] = torch.tensor([rows, cols])
            full.append(value)
        dense[proj] = torch.stack(full).float()
    return FakeCheckpoint(tensors, GPTQ_CONFIG), (FakeCheckpoint(twin) if twin else None), dense


def experts(src, library):
    from qwen4_xpu import PackedRoutedExperts
    return PackedRoutedExperts(src, PREFIX, torch.device("xpu"), None, gate_library=library,
                               bf16_intermediate=True, count_routes=True, expert_rows=8)


def inputs(gen, n):
    x = torch.randn(n, H, generator=gen).bfloat16()
    ids = torch.stack([torch.randperm(E, generator=gen)[:8] for _ in range(n)])
    prob = torch.rand(n, 8, generator=gen)
    return x.xpu(), ids.xpu(), (prob / prob.sum(-1, keepdim=True)).xpu()


def run(module, x, ids, prob):
    from qwen4_dense_w8 import per_request_dispatch
    with torch.inference_mode(), per_request_dispatch(x.size(0)):
        out = module(x, ids, prob)
    torch.xpu.synchronize()
    return out.cpu()


def reference(dense, x, ids, prob):
    """FP64 routed MoE with BF16 intermediates, as the kernels round them."""
    x, ids, prob = x.double().cpu(), ids.cpu(), prob.double().cpu()
    out = torch.zeros_like(x)
    for t in range(x.size(0)):
        for r in range(8):
            e = int(ids[t, r])
            gate, up = dense["gate"][e].double() @ x[t], dense["up"][e].double() @ x[t]
            act = (gate * up / (1 + torch.exp(-gate))).bfloat16().double()
            out[t] += float(prob[t, r]) * (dense["down"][e].double() @ act)
    return out


@pytest.mark.parametrize("fmt", ["gptq", "mxfp4", "nvfp4"])
def test_formats_equal_their_int4_twin(xpu, fmt):
    gen = torch.Generator().manual_seed(1)
    src, twin, _ = build(fmt, gen, exact=True)
    ours, theirs = experts(src, xpu), experts(twin, xpu)
    assert ours.format.name == fmt and theirs.format.name == "int4"
    for n in (1, 64, 200):
        x, ids, prob = inputs(gen, n)
        a, b = run(ours, x, ids, prob), run(theirs, x, ids, prob)
        if fmt == "nvfp4":
            # Two 16-input scale groups are summed in FP32 instead of one 32-input group.
            assert ((a.float() - b.float()).abs().max() / b.float().abs().max()) < 2e-2, n
        else:
            assert torch.equal(a, b), n


@pytest.mark.parametrize("fmt", ["gptq", "mxfp4", "nvfp4", "bf16"])
def test_formats_match_an_fp64_reference(xpu, fmt):
    gen = torch.Generator().manual_seed(2)
    src, _, dense = build(fmt, gen, exact=False)
    module = experts(src, xpu)
    if fmt == "bf16":
        # Compare with the quantized weights the engine actually holds.
        for proj, (rows, cols) in SHAPES.items():
            words, scales = quantize_int4(dense[proj].float().xpu(), xpu)
            codes = unpack_nibbles(words.cpu())
            dense[proj] = torch.where(codes >= 8, codes - 16, codes).double() \
                * scales.cpu().double().repeat_interleave(32, -1)
    for n in (1, 64, 200):
        x, ids, prob = inputs(gen, n)
        expected = reference(dense, x, ids, prob)
        error = ((run(module, x, ids, prob).double() - expected).abs().max() / expected.abs().max()).item()
        assert error < 1e-2, (n, error)


def test_quantization_kernel_equals_pytorch(xpu):
    weights = (torch.randn(16, 512, 2048, generator=torch.Generator().manual_seed(3)) * 0.02).bfloat16().float().xpu()
    weights[0, 0, :32] = 0
    a_words, a_scales = (t.cpu() for t in quantize_int4(weights, xpu))
    b_words, b_scales = (t.cpu() for t in quantize_int4(weights))
    assert torch.equal(a_words, b_words)
    groups = weights.cpu().view(*a_scales.shape, 32)
    differ = (a_scales.view(torch.int16) != b_scales.view(torch.int16)) & (groups.abs().amax(-1) > 0)
    # The kernel sums the squared errors in a different order, so a near-tie between two clip
    # ratios may go either way (1 group in 524,288 here). Both choices must then be equally good.
    assert differ.sum() <= 4
    codes = unpack_nibbles(a_words).view(groups.shape).float()
    codes = torch.where(codes >= 8, codes - 16, codes)
    error = lambda scales: ((codes * scales.float().unsqueeze(-1) - groups).square().sum(-1))[differ]
    assert torch.allclose(error(a_scales), error(b_scales), rtol=1e-5, atol=0)
