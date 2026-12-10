"""Long-prompt W8 projections as a BF16 matmul on the dequantized weight.

qwen4_w8_dequant_g32 must give exactly bf16(code * scale) in row-major order for the tiled group-32 layout
W8Linear.pack writes. W8Linear takes the BF16 matmul from BF16_MATMUL_ROWS rows (from BF16_MATMUL_LARGE_ROWS for
weights of BF16_MATMUL_LARGE entries and more), and never inside batched prefill, where the row count of the
combined requests would change the rounding.
"""
import pytest
import torch

DEVICE = "xpu"


def unpacked(module):
    """The row-major BF16 weight of a tiled group-32 W8Linear, computed with torch."""
    rows, cols = module.out_features, module.in_features
    groups = cols // 32
    codes = module.data.reshape(-1, groups, 2, 8, 16, 2).permute(0, 4, 1, 2, 3, 5).reshape(rows, groups, 32)
    scales = module.scales.reshape(-1, groups, 16).transpose(1, 2).reshape(rows, groups, 1)
    return (codes.float() * scales.float()).bfloat16().reshape(rows, cols)


@pytest.fixture(scope="module")
def projections(xpu):
    from qwen4_dense_w8 import W8Linear
    launch = W8Linear.bind(xpu, hc_g32=True, prefill_rows=16)
    if not hasattr(launch, "dequant"):
        pytest.skip("the kernel library has no W8 dequantization")
    g = torch.Generator().manual_seed(83)
    made = {}
    for rows, cols in ((512, 2048), (2048, 512), (4096, 4096)):
        weight = (torch.randn(rows, cols, generator=g) * 0.02).bfloat16().to(DEVICE)
        made[rows, cols] = W8Linear.pack(weight, launch, group=32)
    return made


@pytest.mark.parametrize("shape", [(512, 2048), (2048, 512), (4096, 4096)])
def test_dequant_is_exact(projections, shape):
    import ctypes
    module = projections[shape]
    out = torch.empty(shape, dtype=torch.bfloat16, device=DEVICE)
    err = ctypes.create_string_buffer(256)
    queue = torch.xpu.current_stream().sycl_queue
    assert not module.launch.dequant(queue, module.data.data_ptr(), module.scales.data_ptr(), out.data_ptr(),
                                     *shape, err, len(err)), err.value.decode()
    assert torch.equal(out, unpacked(module))


@pytest.mark.parametrize("shape,tokens,matmul", [
    ((512, 2048), 512, True), ((512, 2048), 511, False), ((512, 2048), 256, False),
    ((4096, 4096), 256, True), ((4096, 4096), 255, False), ((4096, 4096), 64, False)])
def test_dispatch(projections, shape, tokens, matmul):
    module = projections[shape]
    assert module.bf16_matmul(tokens) == matmul
    g = torch.Generator().manual_seed(tokens)
    x = torch.randn(1, tokens, shape[1], generator=g).bfloat16().to(DEVICE)
    out = module(x)
    reference = torch.nn.functional.linear(x, unpacked(module))
    assert out.shape == (1, tokens, shape[0])
    if matmul:
        assert torch.equal(out, reference)
    else:
        # The W8 kernels: same values up to output rounding, but not the BF16 matmul's bits.
        assert torch.allclose(out.float(), reference.float(), rtol=0.02, atol=0.02)


def test_batched_prefill_keeps_w8_kernels(projections):
    from qwen4_dense_w8 import per_request_dispatch
    module = projections[512, 2048]
    assert module.bf16_matmul(2048)
    with per_request_dispatch(2048):
        assert not module.bf16_matmul(2048)
