"""Native BF16 router projection with FP32 logits and stable expert selection."""
import ctypes as c

import torch
from torch import nn


class FP32Router(nn.Module):
    def __init__(self, original, projection, select):
        super().__init__()
        if original.weight.shape != (256,2048) or original.weight.dtype != torch.bfloat16 or original.top_k != 8:
            raise ValueError("expected a BF16 Qwen4 router with 256 experts")
        self.register_buffer("weight",original.weight,persistent=False)
        packed = self.weight.reshape(16,16,128,8,2).permute(0,2,3,1,4).contiguous()
        self.register_buffer("packed",packed,persistent=False)
        self.top_k = original.top_k
        self.norm_topk_prob = original.norm_topk_prob
        self.projection = projection
        self.select = select

    def project_fp32(self, x):
        n = x.size(0)
        logits = x.new_empty((n,256),dtype=torch.float32)
        self.projection(self.packed,x.contiguous(),logits,tokens=n)
        return logits

    def forward(self, x):
        x = x.reshape(-1,2048)
        logits = self.project_fp32(x)
        ids = x.new_empty((x.size(0),8),dtype=torch.int64)
        weights = x.new_empty(ids.shape)
        err = c.create_string_buffer(256)
        queue = torch.xpu.current_stream(x.device).sycl_queue
        if self.select(queue,logits.data_ptr(),ids.data_ptr(),weights.data_ptr(),x.size(0),
                       self.norm_topk_prob,err,len(err)):
            raise RuntimeError(err.value.decode())
        return logits, weights, ids


def install_fp32_router(model, ops):
    project = ops.bind(ops.library.qwen4_bf16_router_fp32,3,count=True)
    select = ops.library.qwen4_prompt_route_fp32
    select.argtypes = [c.c_void_p]*4 + [c.c_size_t,c.c_int,c.c_char_p,c.c_size_t]
    select.restype = c.c_int
    for layer in model.layers:
        layer.mlp.gate = FP32Router(layer.mlp.gate, project, select)
