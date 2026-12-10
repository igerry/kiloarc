"""Decode of several consecutive rows at once (verification of MTP drafts).

DecodeOps.sparse_attention_rows must give, for every row, the bits that
DecodeOps.sparse_attention gives for that row alone: the same selected groups, the
same gathered keys and the same attention arithmetic. Checked for BF16, fp8 and
nvfp4 caches, for rows below, across and above the selection budget. Likewise
DecodeOps.dense_attention_rows against DecodeOps.invariant_attention below the budget.
"""
import pytest
import torch

import qwen4_kv

DEVICE = "xpu"
SLOTS = 9216
SCALE = 256 ** -0.5


@pytest.fixture(scope="module")
def ops(xpu):
    from qwen4_pointwise import DecodeOps
    decode = DecodeOps(xpu)
    decode.install_native_qsa()
    if not decode.sparse_rows_ready:
        pytest.skip("the kernel library has no row-batched sparse decode")
    yield decode
    qwen4_kv.configure(xpu, "bfloat16")


def inputs(rows, first, seed):
    g = torch.Generator().manual_seed(seed)
    keys = torch.randn(1, 2, SLOTS, 256, generator=g).bfloat16()
    values = torch.randn(1, 2, SLOTS, 256, generator=g).bfloat16()
    pools = torch.randn(1, SLOTS // 4, 128, generator=g).bfloat16()
    # Repeated pooled keys give tied scores; the smaller group must win in both paths.
    pools[0, 100:140] = pools[0, 99]
    query = torch.randn(1, rows, 4, 128, generator=g).bfloat16()
    # Query and gate interleaved per head, as the attention inputs kernel writes them.
    qgate = torch.randn(1, rows, 16, 512, generator=g).bfloat16()
    positions = torch.arange(first, first + rows)
    return [t.to(DEVICE) for t in (keys, values, pools, query, qgate, positions)]


def same(name, got, want):
    got, want = got.contiguous().view(torch.int16), want.contiguous().view(torch.int16)
    if not torch.equal(got, want):
        bad = (got != want).nonzero()
        raise AssertionError(f"{name}: {bad.size(0)} mismatches, first at {bad[0].tolist()}")


@pytest.mark.parametrize("fmt", ["bfloat16", "fp8", "nvfp4"])
@pytest.mark.parametrize("rows", [2, 3, 4])
@pytest.mark.parametrize("first", [2040, 2046, 2050, 5003, 9212])
def test_rows_match_single(ops, xpu, fmt, rows, first):
    if first + rows > SLOTS:
        first = SLOTS - rows
    qwen4_kv.configure(xpu, fmt)
    keys, values, pools, query, qgate, positions = inputs(rows, first, seed=first * 10 + rows)
    if fmt != "bfloat16":
        keys, values = qwen4_kv.quantize(keys), qwen4_kv.quantize(values)
    q, gate = qgate[..., :256].transpose(1, 2), qgate[..., 256:]
    with torch.inference_mode():
        got = ops.sparse_attention_rows(q, keys, values, gate, positions, query, pools, SLOTS, SCALE)
        for j in range(rows):
            want = ops.sparse_attention(q[:, :, j:j + 1], keys, values, gate[:, j:j + 1], positions[j:j + 1],
                                        query[:, j:j + 1], pools, SLOTS, SCALE)
            same(f"{fmt} row {j} of {rows} at {int(positions[j])}", got[:, j:j + 1], want)


@pytest.mark.parametrize("fmt", ["bfloat16", "fp8", "nvfp4"])
@pytest.mark.parametrize("rows", [2, 3, 4])
@pytest.mark.parametrize("slots,first", [(1024, 0), (1024, 700), (1024, 1020), (2048, 15), (2048, 2044)])
def test_dense_rows_match_single(ops, xpu, fmt, rows, slots, first):
    if not ops.dense_rows_ready:
        pytest.skip("the kernel library has no row-batched dense decode")
    first = min(first, slots - rows)
    qwen4_kv.configure(xpu, fmt)
    keys, values, _, _, qgate, positions = inputs(rows, first, seed=slots + first * 10 + rows)
    keys, values = keys[:, :, :slots].contiguous(), values[:, :, :slots].contiguous()
    if fmt != "bfloat16":
        keys, values = qwen4_kv.quantize(keys), qwen4_kv.quantize(values)
    q, gate = qgate[..., :256].transpose(1, 2), qgate[..., 256:]
    with torch.inference_mode():
        got = ops.dense_attention_rows(q, keys, values, gate, positions, slots, SCALE)
        for j in range(rows):
            want = ops.invariant_attention(q[:, :, j:j + 1], keys, values, gate[:, j:j + 1], positions[j:j + 1],
                                           slots, SCALE)
            same(f"{fmt} dense row {j} of {rows} at {int(positions[j])}", got[:, j:j + 1], want)
