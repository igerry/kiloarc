"""The QSA group selector against a stable top-k, below and above the 4,096-group switch to
the wide work-group and the 8,192-group switch to the memory-resident variant."""
import ctypes

import pytest
import torch


@pytest.mark.parametrize("groups", [600, 4096, 4097, 8192, 8193, 12000, 32768, 65536, 131072])
@pytest.mark.parametrize("trial", [0, 1, 2])
def test_selected_groups(xpu, groups, trial):
    select = xpu.qwen4_qsa_radix
    select.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_size_t] * 3 + [ctypes.c_char_p, ctypes.c_size_t]
    select.restype = ctypes.c_int
    gen = torch.Generator().manual_seed(groups * 3 + trial)
    keep, tail = 512, trial
    if trial == 2:   # many ties: the lower group index wins
        scores = torch.randint(0, 50, (groups,), generator=gen).float()
    else:
        scores = torch.rand(groups, generator=gen) * 10 ** trial
    out = torch.full((keep * 4 + tail,), -7, dtype=torch.int64, device="xpu")
    error = ctypes.create_string_buffer(256)
    status = select(torch.xpu.current_stream().sycl_queue, scores.xpu().data_ptr(), out.data_ptr(),
                    groups, keep, tail, error, len(error))
    torch.xpu.synchronize()
    assert status == 0, error.value.decode()
    # Stable order: higher score first, then lower index.
    order = torch.sort(-scores, stable=True).indices[:keep].sort().values
    expected = (order[:, None] * 4 + torch.arange(4)).flatten().tolist() + [groups * 4 + t for t in range(tail)]
    assert out.cpu().tolist() == expected
