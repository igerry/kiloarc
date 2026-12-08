"""Deferred QSA index rows (qwen4_index_update_rows) against the one-row decode update.

When generation passes the dense budget, the rows deferred so far are indexed at once. Each
compressed key must equal what single-step decoding (qwen4_index_update, one row at a time)
leaves, including ranges that start inside a group, and the row projection must give each row
as a one-row projection does.
"""
from types import SimpleNamespace

import pytest
import torch

DEVICE = "xpu"


def indexer(seed):
    g = torch.Generator().manual_seed(seed)
    projection = torch.nn.Linear(2048, 640, bias=False)
    with torch.no_grad():
        projection.weight.copy_(torch.randn(640, 2048, generator=g) * 0.02)
    norm = lambda: SimpleNamespace(weight=(torch.randn(128, generator=g) * 0.1).bfloat16().to(DEVICE), eps=1e-6)
    return SimpleNamespace(index_qk_proj=projection.bfloat16().to(DEVICE), q_layernorm=norm(), k_layernorm=norm())


@pytest.mark.parametrize("start,count", [(0, 2048), (6, 1000), (1, 3), (5, 2)])
def test_rows_match_single_steps(xpu, start, count):
    from qwen4_pointwise import DecodeOps
    from qwen4_sparse import index_projection_rows
    ops = DecodeOps(xpu)
    if ops.index_update is None or ops.index_update_rows is None:
        pytest.skip("the library has no QSA index update kernels")
    index = indexer(start)
    g = torch.Generator().manual_seed(100 + start)
    hidden = (torch.randn(1, count, 2048, generator=g) * 1.5).bfloat16().to(DEVICE)
    rope = tuple(torch.randn(1, 2048, 64, generator=g).bfloat16().to(DEVICE) for _ in range(2))
    tail = torch.randn(1, 4, 256, generator=g).bfloat16().to(DEVICE)
    pools = torch.zeros(1, 512, 128, dtype=torch.bfloat16, device=DEVICE)
    tail_ref, pools_ref = tail.clone(), pools.clone()
    positions = torch.arange(start, start + count, device=DEVICE)
    for j in range(count):
        ops.update_sparse_index(index, hidden[:, j:j+1], rope, positions[j:j+1], tail_ref, pools_ref)
    projected = index_projection_rows(index.index_qk_proj, hidden)
    single = torch.cat([index.index_qk_proj(hidden[:, j:j+1]) for j in range(count)], dim=1)
    assert torch.equal(projected, single)
    ops.update_sparse_index_rows(index, projected, rope, start, tail, pools)
    torch.xpu.synchronize()
    assert torch.equal(tail, tail_ref)
    assert torch.equal(pools, pools_ref)
