"""Signed INT4 weights and dynamic group-32 INT8 activations for B70 routed experts."""
import ctypes as c

import torch


def _read_projection(src, prefix, ids, projection, rows, cols):
    names = [f"{prefix}.{expert}.{projection}_proj." for expert in ids]
    words = torch.stack([src.tensor(name+"weight_packed") for name in names])
    scales = torch.stack([src.tensor(name+"weight_scale") for name in names])
    size = len(ids)
    if (words.dtype != torch.int32 or words.shape != (size, rows, cols//8)
            or scales.dtype != torch.bfloat16 or scales.shape != (size, rows, cols//32)):
        raise ValueError(f"unexpected W4A8 source layout for {projection}")
    # Eight K nibbles of one output occupy a complete DPAS source dword.
    # XOR flips each checkpoint nibble from offset-binary to two's complement.
    sign_mask = 0x77777777 ^ -1
    words = words ^ sign_mask
    weights = words.reshape(size, rows//16, 16, cols//32, 4).permute(0, 1, 3, 4, 2)
    scales = scales.view(torch.int16).reshape(size, rows//16, 16, cols//32).transpose(2, 3)
    return weights.contiguous().flatten(-2).view(torch.int16), scales


class W4A8Experts(torch.nn.Module):
    tiled = False

    def __init__(self, src, prefix, device, library):
        super().__init__()
        self.launch = library.qwen4_w4a8
        self.launch.argtypes = [c.c_void_p]*15 + [c.c_size_t, c.c_char_p, c.c_size_t]
        self.launch.restype = c.c_int
        self.register_buffer("gate_up", torch.empty((256,32,64,288), device=device, dtype=torch.int16),
                             persistent=False)
        self.register_buffer("down", torch.empty((256,128,16,144), device=device, dtype=torch.int16),
                             persistent=False)
        for first in range(0, 256, 8):
            ids = range(first, first+8)
            g, gs = _read_projection(src, prefix, ids, "gate", 512, 2048)
            u, us = _read_projection(src, prefix, ids, "up", 512, 2048)
            self.gate_up[first:first+8].copy_(torch.cat((g,u,gs,us),dim=-1))
            d, ds = _read_projection(src, prefix, ids, "down", 2048, 512)
            self.down[first:first+8].copy_(torch.cat((d,ds),dim=-1))

    def forward(self, x, ids, prob, *, shared=None, combined_launch=None):
        n = x.size(0)
        if (x.ndim != 2 or x.shape[1] != 2048 or x.dtype != torch.bfloat16
                or ids.shape != (n,8) or prob.shape != ids.shape or ids.dtype != torch.int64):
            raise ValueError("W4A8 requires BF16 hidden vectors and eight expert IDs per token")
        qx = x.new_empty((n,2048), dtype=torch.int8)
        sx = x.new_empty((n,64), dtype=torch.float32)
        act = x.new_empty((n,8,512), dtype=torch.float32)
        qa = x.new_empty(act.shape, dtype=torch.int8)
        sa = x.new_empty((n,8,16), dtype=torch.float32)
        out = torch.empty_like(x, memory_format=torch.contiguous_format)
        tensors = (x.contiguous(), ids.contiguous(), prob.float().contiguous(),
                   self.gate_up, self.down, qx, sx, act, qa, sa, out)
        ptrs = [t.data_ptr() for t in tensors]
        ptrs.extend([t.data_ptr() for t in shared] if shared is not None else [None]*3)
        err = c.create_string_buffer(256)
        queue = torch.xpu.current_stream(x.device).sycl_queue
        if self.launch(queue, *ptrs, n, err, len(err)):
            raise RuntimeError(err.value.decode())
        return out
