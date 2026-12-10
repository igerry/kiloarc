"""DeltaNet prompt kernels reading qkv and z in place in the merged projection output.

The strided convolution (fresh and resumed) and gated norm must give exactly what the contiguous kernels give on
contiguous copies of the same columns.
"""
import pytest
import torch

DEVICE = "xpu"
WIDTH = 8192 + 4096 + 32 + 32


@pytest.fixture(scope="module")
def ops(xpu):
    from qwen4_pointwise import DecodeOps
    made = DecodeOps.__new__(DecodeOps)
    made.prompt_conv_strided = DecodeOps.strided(xpu, "qwen4_prompt_conv_strided", 4)
    made.prompt_conv_resume_strided = DecodeOps.strided(xpu, "qwen4_prompt_conv_resume_strided", 4)
    made.prompt_delta_norm_strided = DecodeOps.strided(xpu, "qwen4_prompt_delta_norm_strided", 4, epsilon=True)
    if made.prompt_conv_strided is None:
        pytest.skip("the kernel library has no strided prompt kernels")
    made.prompt_conv = DecodeOps.bind(xpu.qwen4_prompt_conv, 4, count=True)
    made.prompt_conv_resume = DecodeOps.bind(xpu.qwen4_prompt_conv_resume, 4, count=True)
    made.prompt_delta_norm = DecodeOps.bind(xpu.qwen4_prompt_delta_norm, 4, epsilon=True, count=True)
    return made


def projection(tokens, seed):
    g = torch.Generator().manual_seed(seed)
    merged = torch.randn((1, tokens, WIDTH), generator=g).bfloat16().to(DEVICE)
    qkv, z, _, _ = merged.split((8192, 4096, 32, 32), dim=-1)
    return qkv, z


@pytest.mark.parametrize("tokens", [3, 64, 1000])
def test_conv(ops, tokens):
    qkv, _ = projection(tokens, tokens)
    weight = (torch.randn((8192, 1, 4)) * 0.3).bfloat16().to(DEVICE)
    history = torch.randn((1, 8192, 4)).bfloat16().to(DEVICE)
    results = []
    for strided in (False, True):
        out = torch.empty((1, tokens, 8192), dtype=torch.bfloat16, device=DEVICE)
        state = torch.empty((1, 8192, 4), dtype=torch.bfloat16, device=DEVICE)
        resumed = torch.empty_like(out)
        if strided:
            ops.prompt_conv_strided(qkv, state, weight, out, tokens=tokens, stride=qkv.stride(1))
            ops.prompt_conv_resume_strided(qkv, history, weight, resumed, tokens=tokens, stride=qkv.stride(1))
        else:
            dense = qkv.contiguous()
            ops.prompt_conv(dense, state, weight, out, tokens=tokens)
            ops.prompt_conv_resume(dense, history, weight, resumed, tokens=tokens)
        results.append((out, state, resumed))
    for a, b in zip(*results):
        assert torch.equal(a, b)


@pytest.mark.parametrize("tokens", [1, 64, 1000])
def test_norm(ops, tokens):
    _, z = projection(tokens, 7 + tokens)
    value = torch.randn((1, tokens, 4096)).bfloat16().to(DEVICE)
    weight = torch.randn(128).bfloat16().to(DEVICE)
    plain, strided = torch.empty_like(value), torch.empty_like(value)
    ops.prompt_delta_norm(value, z.contiguous(), weight, plain, eps=1e-6, tokens=tokens)
    ops.prompt_delta_norm_strided(value, z, weight, strided, eps=1e-6, tokens=tokens, stride=z.stride(1))
    assert torch.equal(plain, strided)
