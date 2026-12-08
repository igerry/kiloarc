"""One-row decode QSA (qwen4_invariant_qsa): the output depends on the causal length only.

1. The same request gives bit-identical output for every slot count from length to 2051,
   and for different cache capacities.
2. Keys gathered into the sparse layout (pitch 2051) give the same output as the dense cache.
3. The output is close to an FP32 reference of the same attention.
"""
import ctypes

import pytest
import torch

DEVICE = "xpu"
HEADS, KV_HEADS, DIM = 16, 2, 256
SCALE = DIM ** -0.5


def bind(library):
    fn = library.qwen4_invariant_qsa
    fn.argtypes = [ctypes.c_void_p] * 10 + [ctypes.c_size_t] * 2 + [ctypes.c_float, ctypes.c_char_p, ctypes.c_size_t]
    fn.restype = ctypes.c_int
    return fn


def lut():
    words = torch.arange(65536, dtype=torch.int32, device=DEVICE).to(torch.uint16)
    return words.view(torch.bfloat16).sigmoid()


def request(length, capacity, seed):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(1, HEADS, 1, DIM, generator=g).bfloat16()
    keys = torch.randn(1, KV_HEADS, capacity, DIM, generator=g).bfloat16()
    values = torch.randn(1, KV_HEADS, capacity, DIM, generator=g).bfloat16()
    # q and gate interleaved per head, as the attention inputs kernel writes them.
    qgate = torch.randn(1, 1, HEADS, 2 * DIM, generator=g).bfloat16()
    return q, keys, values, qgate, length - 1


def run(fn, sigmoid, q, keys, values, qgate, last, slots):
    q, keys, values, qgate = (t.to(DEVICE).contiguous() for t in (q, keys, values, qgate))
    gate = qgate[..., DIM:]
    position = torch.tensor([last], dtype=torch.int64, device=DEVICE)
    scores = torch.empty(HEADS, slots, dtype=torch.bfloat16, device=DEVICE)
    probabilities = torch.empty(HEADS, (slots + 15) // 16 * 16, dtype=torch.bfloat16, device=DEVICE)
    out = torch.empty(1, 1, HEADS * DIM, dtype=torch.bfloat16, device=DEVICE)
    error = ctypes.create_string_buffer(256)
    tensors = (q, keys, values, gate, sigmoid, position, scores, out, probabilities)
    status = fn(torch.xpu.current_stream().sycl_queue, *(t.data_ptr() for t in tensors),
                slots, keys.size(2), SCALE, error, len(error))
    torch.xpu.synchronize()
    assert status == 0, error.value.decode()
    return out.cpu()


def reference(q, keys, values, qgate, last):
    k, v = (t[:, :, :last + 1].float().repeat_interleave(HEADS // KV_HEADS, dim=1) for t in (keys, values))
    weights = torch.softmax(q.float() @ k.transpose(-1, -2) * SCALE, dim=-1)
    out = (weights @ v).reshape(1, 1, -1)
    return out * torch.sigmoid(qgate[..., DIM:].float().reshape(1, 1, -1))


@pytest.mark.parametrize("length", [1, 5, 64, 127, 128, 129, 300, 1000, 2048])
def test_slot_count_does_not_change_output(xpu, length):
    fn, sigmoid = bind(xpu), lut()
    q, keys, values, qgate, last = request(length, 2051, length)
    first = None
    for slots in sorted({length, (length + 63) // 64 * 64, 128 if length <= 128 else length,
                         min(2048, length + 500), 2048, 2051}):
        if slots < length:
            continue
        out = run(fn, sigmoid, q, keys, values, qgate, last, slots)
        if first is None:
            first = out
        assert torch.equal(out, first), f"slots {slots}"
    # A different cache capacity (row stride) does not matter either.
    small = run(fn, sigmoid, q, keys[:, :, :length].clone(), values[:, :, :length].clone(), qgate, last, length)
    assert torch.equal(small, first)
    expected = reference(q, keys, values, qgate, last)
    assert torch.allclose(first.float(), expected, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("length", [130, 1500, 2048])
def test_sparse_layout_matches_dense(xpu, length):
    fn, sigmoid = bind(xpu), lut()
    q, keys, values, qgate, last = request(length, 4096, length + 7)
    dense = run(fn, sigmoid, q, keys, values, qgate, last, min(2048, (length + 63) // 64 * 64))
    gathered = [torch.zeros(1, KV_HEADS, 2051, DIM, dtype=torch.bfloat16) for _ in range(2)]
    gathered[0][:, :, :length] = keys[:, :, :length]
    gathered[1][:, :, :length] = values[:, :, :length]
    sparse = run(fn, sigmoid, q, *gathered, qgate, last, 2051)
    assert torch.equal(sparse, dense)
