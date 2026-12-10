"""Quantized KV cache kernels (fp8, nvfp4), bit for bit, on the GPU.

1. quantize: codes and scales against a PyTorch reference (fp8: one FP32 scale per vector;
   nvfp4: vLLM's store rule for Qwen4), and dequantize against bf16(decoded code * scale).
2. fp8: requantizing dequantized values gives the same bytes.
3. The attention preparation kernel writing quantized rows equals the BF16 kernel followed
   by quantize (plain and remember variants); queries and remembered states are identical.
4. The sparse-decode gather of quantized rows equals gathering the dequantized cache.
5. The sparse prompt kernel on quantized rows equals the BF16 kernel on the dequantized
   cache, unchunked and chunked.
"""
import ctypes
from types import SimpleNamespace

import pytest
import torch

import qwen4_kv

DEVICE = "xpu"
FP4 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])


def sample(heads, tokens, seed):
    """BF16 vectors with varied magnitudes, ties, zeros and clamp cases."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(1, heads, tokens, 256, generator=g)
    x *= torch.pow(10., torch.empty(1, heads, tokens, 1).uniform_(-4, 3, generator=g))
    x[0, 0, 0] = 0                                        # all-zero vector
    if tokens > 3:
        x[0, 0, 1] = torch.randn(256, generator=g) * 1e-6   # nvfp4 scale clamps at 2^-9
        x[0, 0, 2] = torch.randn(256, generator=g) * 1e4    # nvfp4 scale saturates at 448
        # exact E2M1 ties: amax 6 gives scale 1, values at k/4
        x[0, 0, 3] = (torch.randint(-24, 25, (256,), generator=g) / 4.).clamp(-6, 6)
        x[0, 0, 3, ::16] = 6
    return x.bfloat16().to(DEVICE)


def fp8_reference(x):
    xf = x.float()
    amax = xf.abs().amax(-1, keepdim=True)
    # torch evaluates `448. / tensor` as reciprocal() * 448, which rounds twice
    inverse = torch.where(amax > 0, torch.full_like(amax, 448.) / amax, torch.zeros_like(amax))
    codes = (xf * inverse).clamp(-448, 448).to(torch.float8_e4m3fn)
    scale = amax / 448.
    dense = (codes.float() * scale).bfloat16()
    data = torch.where(xf == 0, 0, codes.view(torch.uint8).int()).to(torch.uint8)  # the kernel writes +0 for -0
    return torch.cat([data, scale.view(torch.uint8)], -1), dense


def nvfp4_reference(x):
    xf = x.float()
    blocks = xf.unflatten(-1, (16, 16))
    a = blocks.abs()
    amax = a.amax(-1, keepdim=True)
    scale = (amax * (1. / 6.)).clamp(2. ** -9, 448.).to(torch.float8_e4m3fn)
    s = scale.float()
    code = ((a > .25 * s).int() + (a >= .75 * s).int() + (a > 1.25 * s).int() + (a >= 1.75 * s).int()
            + (a > 2.5 * s).int() + (a >= 3.5 * s).int() + (a > 5. * s).int())
    code |= ((blocks.view(torch.int32) >> 31) & 1) << 3
    code = code.flatten(-2)
    packed = (code[..., 0::2] | (code[..., 1::2] << 4)).to(torch.uint8)
    row = torch.cat([packed, scale.squeeze(-1).view(torch.uint8)], -1)
    dense = (FP4.to(x.device)[code.long()].unflatten(-1, (16, 16)) * s).flatten(-2).bfloat16()
    return row, dense


def as_bytes(rows):
    """The meaningful bytes of rows (the fp8 row's last 12 bytes are padding)."""
    data = rows.contiguous().view(torch.uint8)
    return data[..., :260] if data.size(-1) == 272 else data


def same(name, got, want):
    if got.dtype.is_floating_point:
        got, want = got.contiguous().view(torch.int16), want.contiguous().view(torch.int16)
    if not torch.equal(got, want):
        bad = (got != want).nonzero()
        raise AssertionError(f"{name}: {bad.size(0)} mismatches, first at {bad[0].tolist()}")


def check_store(fmt):
    x = sample(2, 300, 1)
    rows = qwen4_kv.quantize(x)
    want_rows, want_dense = (fp8_reference if fmt == "fp8" else nvfp4_reference)(x.cpu())
    want_rows, want_dense = want_rows.to(DEVICE), want_dense.to(DEVICE)
    same(f"{fmt} quantize bytes", as_bytes(rows), want_rows)
    keys, values = qwen4_kv.dense(rows, rows)
    same(f"{fmt} dequantize", keys, want_dense)
    same(f"{fmt} dequantize values", values, want_dense)
    if fmt == "fp8":
        same(f"{fmt} requantize is idempotent", as_bytes(qwen4_kv.quantize(keys)), as_bytes(rows))
    # strided heads: a cache with more slots than used positions
    cache = qwen4_kv.allocate_like(x, 512)
    qwen4_kv.copy_(cache[:, :, :300], x)
    same(f"{fmt} strided quantize", as_bytes(cache[:, :, :300]), want_rows)
    same(f"{fmt} strided quantize leaves the rest", as_bytes(cache[:, :, 300:]),
         torch.zeros_like(as_bytes(cache[:, :, 300:])))
    keys, _ = qwen4_kv.dense(cache[:, :, :300], cache[:, :, :300])
    same(f"{fmt} strided dequantize", keys, want_dense)
    # K/V as the model's attention passes them: (1, n, heads, 256) transposed;
    # with n = 1 the row stride of the size-1 position dimension is 512.
    for n in (1, 5):
        projected = x[:, :, :n].transpose(1, 2).contiguous().transpose(1, 2)
        packed = torch.empty(projected.shape, dtype=projected.dtype, device=DEVICE).copy_(projected)
        same(f"{fmt} quantize transposed {n}-token K/V", as_bytes(qwen4_kv.quantize(projected)),
             as_bytes(qwen4_kv.quantize(packed)))


def check_prepare(ops, fmt):
    g = torch.Generator().manual_seed(2)
    n, capacity = 7, 64

    def r(*shape, scale=1.):
        return (torch.randn(*shape, generator=g) * scale).bfloat16().to(DEVICE)

    block = SimpleNamespace(q_norm=SimpleNamespace(weight=r(256, scale=.1) + 1, eps=1e-6),
                            k_norm=SimpleNamespace(weight=r(256, scale=.1) + 1))
    angles = torch.arange(capacity)[:, None] * torch.pow(1e4, -torch.arange(64) / 64)[None]
    rope = (angles.cos().bfloat16().to(DEVICE), angles.sin().bfloat16().to(DEVICE))
    qgate, k, v = r(1, n, 8192, scale=3), r(1, n, 512, scale=3), r(1, n, 512, scale=3)
    pos = torch.tensor([5, 6, 7, 20, 21, 40, 63], device=DEVICE)
    hidden = r(1, n, 2048)
    for remember in (False, True):
        caches = {}
        for kind in ("bf16", fmt):
            if kind == "bf16":
                keys = torch.zeros(1, 2, capacity, 256, dtype=torch.bfloat16, device=DEVICE)
            else:
                keys = torch.zeros(1, 2, capacity, qwen4_kv.width(), dtype=torch.bfloat16, device=DEVICE)
            values = torch.zeros_like(keys)
            memory = torch.zeros(capacity, 2048, dtype=torch.bfloat16, device=DEVICE)
            kwargs = dict(hidden=hidden, remember=memory) if remember else {}
            query, _ = ops.append_qkv(block, qgate, k, v, rope, pos, keys, values, **kwargs)
            caches[kind] = (keys, values, query, memory)
        keys, values, query, memory = caches["bf16"]
        rkeys, rvalues, rquery, rmemory = caches[fmt]
        tag = f"{fmt} prepare{' remember' if remember else ''}"
        same(f"{tag} query", rquery, query)
        same(f"{tag} remembered hidden", rmemory, memory)
        want_k, want_v = qwen4_kv.quantize(keys), qwen4_kv.quantize(values)
        written = torch.zeros(capacity, dtype=torch.bool, device=DEVICE)
        written[pos] = True
        same(f"{tag} keys", as_bytes(rkeys)[:, :, written], as_bytes(want_k)[:, :, written])
        same(f"{tag} values", as_bytes(rvalues)[:, :, written], as_bytes(want_v)[:, :, written])
        same(f"{tag} untouched slots", as_bytes(rkeys)[:, :, ~written],
             torch.zeros_like(as_bytes(rkeys)[:, :, ~written]))


def check_gather(fmt):
    context, pitch = 3000, 2051
    rows = qwen4_kv.quantize(sample(2, context, 3))
    dk, dv = qwen4_kv.dense(rows, rows)
    g = torch.Generator().manual_seed(4)
    for count in (1, 2, 4):
        indices = torch.randint(0, context, (count, pitch), generator=g).to(DEVICE)
        last = torch.tensor([pitch - 1, 1000, 2047, 3][:count], device=DEVICE)
        sel_k = torch.full((count, 2, pitch, 256), 7., dtype=torch.bfloat16, device=DEVICE)
        sel_v = torch.full_like(sel_k, 7.)
        error = ctypes.create_string_buffer(256)
        queue = torch.xpu.current_stream().sycl_queue
        lib = qwen4_kv._state.library
        lib.qwen4_qsa_live_gather_rows.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_size_t] * 3 + [
            ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t]
        if lib.qwen4_qsa_live_gather_rows(queue, rows.data_ptr(), rows.data_ptr(), indices.data_ptr(),
                                          sel_k.data_ptr(), sel_v.data_ptr(), last.data_ptr(), count,
                                          context, pitch, qwen4_kv.code(rows), error, len(error)):
            raise AssertionError(error.value.decode())
        want = dk[0][:, indices].permute(1, 0, 2, 3).clone()
        for row in range(count):
            want[row, :, int(last[row]) + 1:] = 0
        same(f"{fmt} gather keys ({count} row{'s' if count > 1 else ''})", sel_k, want)
        same(f"{fmt} gather values ({count} row{'s' if count > 1 else ''})", sel_v, want)


def check_sparse_prompt(ops, fmt):
    g = torch.Generator().manual_seed(5)
    context, rows = 2600, 300
    stride = 2700

    def r(*shape, scale=1.):
        return (torch.randn(*shape, generator=g) * scale).bfloat16().to(DEVICE)

    bf_keys = torch.zeros(1, 2, stride, 256, dtype=torch.bfloat16, device=DEVICE)
    bf_keys[:, :, :context] = r(1, 2, context, 256, scale=2)
    bf_values = torch.zeros_like(bf_keys)
    bf_values[:, :, :context] = r(1, 2, context, 256)
    q_keys = qwen4_kv.allocate_like(bf_keys, stride)
    q_values = qwen4_kv.allocate_like(bf_values, stride)
    qwen4_kv.copy_(q_keys[:, :, :context], bf_keys[:, :, :context])
    qwen4_kv.copy_(q_values[:, :, :context], bf_values[:, :, :context])
    dk, dv = qwen4_kv.dense(q_keys, q_values)          # BF16 copy of the rounded cache
    gate_storage = r(1, rows, 16, 512)
    scale = 256 ** -.5

    def indices_for(prefix, count):
        query, pools = r(1, count, 4, 128), r(1, (prefix + count + 3) // 4, 128)
        return ops.sparse_prompt_indices(query, pools, prefix)

    # unchunked: the last `rows` positions of `context`
    prefix = context - rows
    q = r(1, 16, rows, 256)
    gate = gate_storage[..., 256:]
    indices = indices_for(prefix, rows)
    got = ops.sparse_prompt_attention(q, q_keys[:, :, :context], q_values[:, :, :context], gate, indices, scale)
    want = ops.sparse_prompt_attention(q, dk[:, :, :context], dv[:, :, :context], gate, indices, scale)
    same(f"{fmt} sparse prompt", got, want)

    # chunked: a persistent packed workspace filled in two steps
    groups = (stride + 3) // 4
    packed_rows = tuple(q.new_empty((2, groups, qwen4_kv.packed_width())) for _ in range(2))
    packed_bf = tuple(q.new_empty((2, groups, 16, 64)) for _ in range(2))
    for end, count in ((2400, 200), (2600, 200)):
        prefix = end - count
        q = r(1, 16, count, 256)
        gate = r(1, count, 16, 512)[..., 256:]
        indices = indices_for(prefix, count)
        begin = 0 if end == 2400 else 2400 // 4
        got = ops.sparse_prompt_attention(q, q_keys[:, :, :end], q_values[:, :, :end], gate, indices, scale,
                                          packed=(*packed_rows, begin))
        want = ops.sparse_prompt_attention(q, dk[:, :, :end], dv[:, :, :end], gate, indices, scale,
                                           packed=(*packed_bf, begin))
        same(f"{fmt} sparse prompt chunk to {end} (begin {begin})", got, want)


@pytest.fixture(scope="module")
def ops(xpu):
    from qwen4_pointwise import DecodeOps
    decode = DecodeOps(xpu)
    decode.install_sparse_prompt()
    decode.install_prompt_index()
    yield decode
    qwen4_kv.configure(xpu, "bfloat16")


CHECKS = {
    "store": lambda ops, fmt: check_store(fmt),
    "prepare": check_prepare,
    "gather": lambda ops, fmt: check_gather(fmt),
    "sparse_prompt": check_sparse_prompt,
}


@pytest.mark.parametrize("check", list(CHECKS))
@pytest.mark.parametrize("fmt", ["fp8", "nvfp4"])
def test_kv_format(xpu, ops, fmt, check):
    qwen4_kv.configure(xpu, fmt)
    with torch.inference_mode():
        CHECKS[check](ops, fmt)
