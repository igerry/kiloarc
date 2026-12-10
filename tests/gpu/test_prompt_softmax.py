"""Fused causal softmax of dense prompt attention (qwen4_prompt_causal_softmax) against the reference sequence:
scores * scale (BF16), masked_fill of the future with -inf, softmax(dtype=float32), BF16 weights.

The kernel sums in another order and has its own exp, so a weight may differ in the last BF16 place; masked
positions must be exactly zero.
"""
import pytest
import torch

DEVICE = "xpu"


@pytest.fixture(scope="module")
def ops(xpu):
    if not hasattr(xpu, "qwen4_prompt_causal_softmax"):
        pytest.skip("the kernel library has no fused causal softmax")
    from qwen4_pointwise import DecodeOps
    made = DecodeOps.__new__(DecodeOps)
    made.prompt_softmax = xpu.qwen4_prompt_causal_softmax
    import ctypes as c
    made.prompt_softmax.argtypes = [c.c_void_p]*2+[c.c_size_t]*3+[c.c_float,c.c_char_p,c.c_size_t]
    made.prompt_softmax.restype = c.c_int
    return made


@pytest.mark.parametrize("rows,keys", [(64, 64), (65, 65), (1536, 1536), (100, 2048), (2048, 2048)])
def test_matches_reference(ops, rows, keys):
    g = torch.Generator().manual_seed(rows + keys)
    scale = 256 ** -0.5
    scores = (torch.randn((1, 16, rows, keys), generator=g) * 40).bfloat16().to(DEVICE)
    offset = keys - rows
    positions = torch.arange(keys, device=DEVICE)
    future = positions[None, :] > positions[offset:, None]
    reference = (scores * scale).masked_fill(future, float("-inf")).softmax(dim=-1, dtype=torch.float32)
    reference = reference.bfloat16()
    fused = ops.causal_softmax(scores.clone(), offset, scale)
    assert torch.equal(fused.masked_select(future), torch.zeros_like(fused.masked_select(future)))
    a, b = fused.float(), reference.float()
    ulp = (b.abs().clamp_min(2 ** -126) * 2 ** -7)
    assert ((a - b).abs() <= ulp).all()
    assert (a == b).float().mean() > 0.99
