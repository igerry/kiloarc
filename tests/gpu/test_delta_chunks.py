"""Chunked DeltaNet prompt recurrence (qwen4_delta_chunks) against the token-serial kernel.

Prompt pieces of at least 64 rows run the recurrence in 64-token chunks. The arithmetic differs from the
token-serial kernel only in FP32 rounding; resuming in place (initial state and final state in one buffer) and
splitting a prompt into pieces on chunk boundaries must not change a bit.
"""
import ctypes

import pytest
import torch

DEVICE = "xpu"


@pytest.fixture(scope="module")
def kernels(xpu):
    if not hasattr(xpu, "qwen4_delta_chunks"):
        pytest.skip("the kernel library has no chunked DeltaNet recurrence")
    from qwen4_pointwise import DeltaChunks
    fresh, resume = xpu.delta_rows, xpu.delta_rows_resume
    fresh.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
    resume.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
    return DeltaChunks(xpu), fresh, resume


def operands(tokens, seed):
    g = torch.Generator().manual_seed(seed)
    def unit(shape):
        return torch.nn.functional.normalize(torch.randn(shape, generator=g), dim=-1)
    key = unit((tokens, 16, 128))
    query = unit((tokens, 16, 128)) / 128 ** 0.5
    value = torch.randn((tokens, 32, 128), generator=g).bfloat16()
    logdecay = torch.log(0.5 + 0.5 * torch.rand((tokens, 32), generator=g))
    logdecay[::16] = -4.0
    beta = torch.randn((tokens, 32), generator=g).sigmoid().bfloat16()
    return [t.to(DEVICE).contiguous() for t in (query, key, value, logdecay, beta)]


def serial(kernel, ops, initial=None):
    query, key, value, logdecay, beta = ops
    tokens = query.size(0)
    out = torch.empty((tokens, 32, 128), dtype=torch.bfloat16, device=DEVICE)
    state = torch.empty((1, 32, 128, 128), device=DEVICE)
    err = ctypes.create_string_buffer(256)
    args = [t.data_ptr() for t in (query, key, value, logdecay.exp(), beta, out, state)]
    if initial is not None:
        args.append(initial.data_ptr())
    assert not kernel(torch.xpu.current_stream().sycl_queue, *args, tokens, err, len(err)), err.value.decode()
    return out, state


def chunked(chunks, ops, initial=None, final=None):
    out = torch.empty((ops[0].size(0), 32, 128), dtype=torch.bfloat16, device=DEVICE)
    final = torch.empty((1, 32, 128, 128), device=DEVICE) if final is None else final
    chunks(*ops, out, final, initial)
    return out, final


def relative(value, reference):
    return float((value.float() - reference.float()).norm() / reference.float().norm())


@pytest.mark.parametrize("tokens", [64, 65, 406, 2100])
def test_fresh_matches_serial(kernels, tokens):
    chunks, fresh, _ = kernels
    ops = operands(tokens, tokens)
    out, state = chunked(chunks, ops)
    ref_out, ref_state = serial(fresh, ops)
    assert relative(out, ref_out) < 2e-4
    assert relative(state, ref_state) < 2e-5


@pytest.mark.parametrize("tokens", [64, 1000])
def test_resume_matches_serial_and_in_place(kernels, tokens):
    chunks, _, resume = kernels
    ops = operands(tokens, 7 + tokens)
    initial = torch.randn((1, 32, 128, 128), generator=torch.Generator().manual_seed(3)).to(DEVICE) * 0.1
    out, state = chunked(chunks, ops, initial.clone())
    ref_out, ref_state = serial(resume, ops, initial.clone())
    assert relative(out, ref_out) < 2e-4
    assert relative(state, ref_state) < 2e-5
    shared = initial.clone()
    out_in_place, state_in_place = chunked(chunks, ops, shared, shared)
    assert torch.equal(out_in_place, out) and torch.equal(state_in_place, state)


def test_pieces_do_not_change_bits(kernels):
    chunks, _, _ = kernels
    ops = operands(2100, 11)
    out, state = chunked(chunks, ops)
    whole = type(chunks).__new__(type(chunks))
    whole.__dict__.update(chunks.__dict__, piece=4096)
    out_whole, state_whole = chunked(whole, ops)
    assert torch.equal(out, out_whole) and torch.equal(state, state_whole)


def test_log_inputs(xpu):
    if not hasattr(xpu, "qwen4_prompt_delta_inputs_log"):
        pytest.skip("the kernel library has no log-decay DeltaNet inputs")
    from qwen4_pointwise import DecodeOps
    tokens = 100
    g = torch.Generator().manual_seed(5)
    filtered = (torch.randn((1, tokens, 8192), generator=g)).bfloat16().to(DEVICE)
    alpha = torch.randn((1, tokens, 32), generator=g).bfloat16().to(DEVICE)
    beta_logits = torch.randn((1, tokens, 32), generator=g).bfloat16().to(DEVICE)
    a_log = torch.randn(32, generator=g).bfloat16().to(DEVICE)
    dt_bias = torch.randn(32, generator=g).bfloat16().to(DEVICE)
    silu = torch.nn.functional.silu(torch.arange(65536, dtype=torch.int32).to(torch.uint16)
                                    .view(torch.bfloat16).float()).bfloat16().to(DEVICE)
    bind = DecodeOps.bind
    results = []
    for name in ("qwen4_prompt_delta_inputs", "qwen4_prompt_delta_inputs_log"):
        q = torch.empty((tokens, 16, 128), device=DEVICE)
        k, v = torch.empty_like(q), torch.empty((tokens, 32, 128), dtype=torch.bfloat16, device=DEVICE)
        decay = torch.empty((tokens, 32), device=DEVICE)
        beta = torch.empty((tokens, 32), dtype=torch.bfloat16, device=DEVICE)
        bind(getattr(xpu, name), 11, count=True)(filtered, silu, alpha, beta_logits, a_log, dt_bias,
                                                q, k, v, decay, beta, tokens=tokens)
        results.append((q, k, v, decay, beta))
    plain, log = results
    for a, b in zip(plain[:3] + plain[4:], log[:3] + log[4:]):
        assert torch.equal(a, b)
    assert (log[3] < 0).all()
    torch.testing.assert_close(log[3].exp(), plain[3], rtol=2e-6, atol=0)
