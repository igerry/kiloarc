"""Weight-only W8A16 projections. Quantize once and retain the INT8 payload on XPU."""
import ctypes as c
from contextlib import contextmanager
import hashlib
import os
import tempfile

from safetensors import safe_open
from safetensors.torch import save_file

import torch
from torch import nn


_request_rows = None


@contextmanager
def per_request_dispatch(rows):
    """Choose row-count dependent kernels as for one request of ``rows`` tokens.

    Batched prefill runs several prompts as one sequence. Every kernel that
    depends on the row count is chosen for the longest request instead of the
    combined rows, so each row is computed exactly as when its request runs alone.
    """
    global _request_rows
    previous, _request_rows = _request_rows, rows
    try:
        yield
    finally:
        _request_rows = previous


def dispatch_rows(rows):
    """Rows that select a kernel: the request's own length inside batched prefill."""
    return rows if _request_rows is None else _request_rows


# Long prompts: a BF16 matmul on the dequantized weight is several times faster than the W8 kernels once there are
# enough rows (measured on the B70: 512 rows for every shape, 256 rows for weights of 16M entries and more; from 256
# rows for every shape a 406-token prompt is 8% slower).
# Its rounding depends on the row count, so batched prefill never takes it.
BF16_MATMUL_ROWS = 512
BF16_MATMUL_LARGE_ROWS = 256
BF16_MATMUL_LARGE = 1 << 24


def quantize_groups(values, search=False):
    maximum = values.abs().amax(-1)
    scale = (maximum / 127).bfloat16()
    scale = torch.where(scale == 0, 1., scale)

    def encode(s):
        return (values / s.float().unsqueeze(-1)).round().clamp(-127, 127)

    best = encode(scale)
    if search:
        def squared_error(q, s):
            return (values - q * s.float().unsqueeze(-1)).square().sum(-1)

        best_error = squared_error(best, scale)
        base = scale.float()
        # BF16 source weights lie on power-of-two grids. Try aligned scales as
        # well as nearby clipping thresholds, with independent choices per group.
        aligned = torch.exp2(base.log2().floor())
        for proposal in (aligned, 2 * aligned, base * .98, base * .99, base * 1.01, base * 1.02):
            candidate = proposal.bfloat16()
            candidate = torch.where(candidate == 0, scale, candidate)
            codes = encode(candidate)
            error = squared_error(codes, candidate)
            use = error < best_error
            best = torch.where(use.unsqueeze(-1), codes, best)
            scale = torch.where(use, candidate, scale)
            best_error = torch.minimum(error, best_error)
    return best.to(torch.int8), scale


class W8Linear(nn.Module):
    bias = None
    @staticmethod
    def bind(library, hc_g32=False, *, logits=False, prefill_rows=8):
        if logits:
            fn = library.qwen4_w8_logits_g32 if hc_g32 else library.qwen4_w8_logits
        elif hc_g32 and prefill_rows == 16:
            fn = library.qwen4_dense_w8_rows16
        else:
            fn = library.qwen4_dense_w8_g32 if hc_g32 else library.qwen4_dense_w8
        fn.argtypes = [c.c_void_p]*5 + [c.c_size_t]*3 + [c.c_char_p,c.c_size_t]
        fn.restype = c.c_int
        if hc_g32 and prefill_rows == 16 and not logits and hasattr(library, "qwen4_pack_prompt_g32"):
            pack = library.qwen4_pack_prompt_g32
            pack.argtypes = [c.c_void_p]*3 + [c.c_size_t]*2 + [c.c_char_p,c.c_size_t]
            pack.restype = c.c_int
            parallel, serial = library.qwen4_row_loop_packed_x, library.qwen4_packed_x_serial_groups
            for projection in (parallel, serial):
                projection.argtypes, projection.restype = fn.argtypes, fn.restype
            fn.packed_prompt = (pack, parallel, serial)
            if hasattr(library, "qwen4_w8_dequant_g32"):
                dequant = library.qwen4_w8_dequant_g32
                dequant.argtypes = [c.c_void_p]*4 + [c.c_size_t]*2 + [c.c_char_p,c.c_size_t]
                dequant.restype = c.c_int
                fn.dequant = dequant
        return fn

    def __init__(self, data, scales, rows, cols, launch, output_dtype=torch.bfloat16):
        super().__init__()
        self.out_features, self.in_features = rows, cols
        self.register_buffer("data", data, persistent=False)
        self.register_buffer("scales", scales, persistent=False)
        self.launch = launch
        self.output_dtype = output_dtype

    def fp32_head(self, library):
        group = self.in_features // self.scales.size(1)
        if self.out_features % 16 or group not in (32, 128):
            raise ValueError("FP32 logits require a tiled group-32 or group-128 output head")
        return W8Linear(self.data, self.scales, self.out_features, self.in_features,
                        self.bind(library, hc_g32=(group == 32), logits=True), torch.float32)

    @classmethod
    def pack(cls, weight, launch, search=False, group=128):
        rows, cols = weight.shape
        if weight.dtype != torch.bfloat16 or group not in (32, 128) or cols%group:
            raise ValueError(f"unsupported W8A16 dense weight {weight.dtype} {weight.shape}")
        tiled = rows%16 == 0
        data = weight.new_empty((rows,cols),dtype=torch.int8)
        scales = weight.new_empty((rows,cols//group))
        for start in range(0,rows,1024):
            x = weight[start:start+1024].float().reshape(-1,cols//group,group)
            integers, scale = quantize_groups(x, search)
            if tiled:
                integers = integers.reshape(-1,16,cols//group,group//16,8,2).permute(0,2,3,4,1,5)
                scale = scale.reshape(-1,16,cols//group).transpose(1,2)
            data[start:start+1024].copy_(integers.reshape(-1,cols))
            scales[start:start+1024].copy_(scale.reshape(-1,cols//group))
        return cls(data,scales,rows,cols,launch)

    @classmethod
    def join(cls, projections):
        first = projections[0]
        if any(p.in_features != first.in_features or p.out_features%16 or
               p.scales.size(1) != first.scales.size(1) for p in projections):
            raise ValueError("W8 merge requires compatible complete output tiles")
        data = torch.cat([p.data for p in projections])
        scales = torch.cat([p.scales for p in projections])
        return cls(data,scales,data.size(0),first.in_features,first.launch)

    def rows_view(self, start, end):
        if start%16 or end%16 or self.out_features%16:
            raise ValueError("row slice must preserve complete XMX tiles")
        return W8Linear(self.data[start:end],self.scales[start:end],end-start,self.in_features,self.launch)

    def bf16_matmul(self, tokens):
        if (_request_rows is not None or self.output_dtype != torch.bfloat16 or not hasattr(self.launch, "dequant")
                or self.out_features % 16 or self.scales.size(1) * 32 != self.in_features):
            return False
        return tokens >= BF16_MATMUL_ROWS or (tokens >= BF16_MATMUL_LARGE_ROWS
                                              and self.out_features * self.in_features >= BF16_MATMUL_LARGE)

    def forward(self, x):
        if x.size(-1)!=self.in_features or x.dtype!=torch.bfloat16:
            raise ValueError("W8A16 requires BF16 activation vectors")
        vec = x.contiguous()
        out = x.new_empty((*x.shape[:-1],self.out_features), dtype=self.output_dtype)
        if out.numel():
            err = c.create_string_buffer(256)
            queue = torch.xpu.current_stream(x.device).sycl_queue
            launch = self.launch
            tokens = vec.numel() // self.in_features
            if self.bf16_matmul(tokens):
                weight = x.new_empty((self.out_features,self.in_features))
                if launch.dequant(queue,self.data.data_ptr(),self.scales.data_ptr(),weight.data_ptr(),
                                  self.out_features,self.in_features,err,len(err)):
                    raise RuntimeError(err.value.decode())
                return nn.functional.linear(vec,weight)
            if dispatch_rows(tokens) >= 64 and self.in_features % 256 == 0 and hasattr(launch, "packed_prompt"):
                # A separate layout pass pays off for wide outputs. The narrow HC
                # down projection benefits from parallel group reduction on long prompts.
                wide = self.out_features >= 512
                hc_down = (self.out_features, self.in_features) == (256, 8192)
                if wide or (hc_down and tokens >= 256):
                    pack, parallel, serial = launch.packed_prompt
                    scratch = x.new_empty((((tokens+15)//16)*16, self.in_features))
                    if pack(queue,vec.data_ptr(),scratch.data_ptr(),tokens,self.in_features,err,len(err)):
                        raise RuntimeError(err.value.decode())
                    vec = scratch
                    launch = serial if wide and (tokens >= 256 or self.in_features == 256) else parallel
            if launch(queue,self.data.data_ptr(),self.scales.data_ptr(),vec.data_ptr(),out.data_ptr(),
                      tokens,self.out_features,self.in_features,err,len(err)):
                raise RuntimeError(err.value.decode())
        return out


class W8Router(nn.Module):
    def __init__(self, old, logits):
        super().__init__()
        self.logits = logits
        self.top_k, self.norm_topk_prob = old.top_k, old.norm_topk_prob

    def forward(self, x):
        logits = self.logits(x.reshape(-1,self.logits.in_features))
        probs, ids = torch.topk(logits.softmax(-1,dtype=torch.float32),self.top_k,dim=-1)
        if self.norm_topk_prob:
            probs = probs / probs.sum(-1,keepdim=True)
        return logits,probs.to(logits.dtype),ids


def install_prompt_router(model, library, min_tokens=64):
    """Use the decode tie order on batched logits, including the BF16 backbone."""
    launch = library.qwen4_prompt_route
    launch.argtypes = [c.c_void_p]*4 + [c.c_size_t,c.c_int,c.c_char_p,c.c_size_t]
    launch.restype = c.c_int
    def bind(gate):
        original = gate.forward
        def forward(x):
            n = x.numel() // x.size(-1)
            if dispatch_rows(n) < min_tokens or x.dtype != torch.bfloat16 or x.device.type != 'xpu':
                return original(x)
            x = x.reshape(n,-1)
            logits = gate.logits(x) if isinstance(gate,W8Router) else nn.functional.linear(x,gate.weight)
            ids = x.new_empty((n,8),dtype=torch.int64)
            weights = x.new_empty((n,8))
            err = c.create_string_buffer(256)
            if launch(torch.xpu.current_stream(x.device).sycl_queue,logits.data_ptr(),ids.data_ptr(),
                      weights.data_ptr(),n,gate.norm_topk_prob,err,len(err)):
                raise RuntimeError(err.value.decode())
            return logits,weights,ids
        if gate.top_k == 8 and (gate.logits.out_features if isinstance(gate,W8Router) else gate.weight.size(0)) == 256:
            gate.forward = forward
    for layer in model.layers:
        bind(layer.mlp.gate)


class DenseLoader:
    def __init__(self, checkpoint, device, launch, directory=None, scope="all", search=False, hc_g32=None,
                 delta_g32=None, delta_scope=None, qsa_g32=None, shared_g32=None, qsa_output_only=False,
                 router_g32=None, up_head_g32=None):
        self.src, self.device, self.launch = checkpoint, device, launch
        self.directory = directory
        self.scope = scope
        self.search = search
        self.hc_g32 = hc_g32
        self.delta_g32, self.delta_scope = delta_g32, delta_scope
        self.qsa_g32 = qsa_g32
        self.qsa_projections = ("o_proj",) if qsa_output_only else ("q_proj", "k_proj", "v_proj", "o_proj")
        self.shared_g32 = shared_g32
        self.router_g32 = router_g32
        self.up_head_g32 = up_head_g32
        self.matrices = self.payload_bytes = self.scale_bytes = 0
        if directory is not None:
            directory.mkdir(parents=True,exist_ok=True)

    @staticmethod
    def _matches(path, meta):
        with safe_open(path, framework="pt") as file:
            return file.metadata() == meta

    def _source_key(self):
        root = self.src.root.resolve()
        digest = hashlib.sha256(str(root).encode()).hexdigest()[:12]
        return f"{root.name}-{digest}"

    def __call__(self, name):
        group32 = None
        if name.endswith(".input_mix_weight_down.weight"):
            group32 = self.hc_g32
        elif name.endswith(".input_mix_weight_up.weight") or name == "lm_head.weight":
            group32 = self.up_head_g32
        elif name.endswith(".mlp.gate.weight"):
            group32 = self.router_g32
        elif ".linear_attn." in name:
            group32 = self.delta_g32
        elif ".self_attn." in name:
            group32 = self.qsa_g32
        elif ".mlp.shared_expert." in name:
            group32 = self.shared_g32
        group = 32 if group32 is not None else 128
        launch = group32 if group32 is not None else self.launch
        suffix = ".g32.safetensors" if group == 32 else ".safetensors"
        path = self.directory / (name+suffix) if self.directory is not None else None
        shard = self.src.root / self.src.index[name]
        stat = shard.stat()
        meta = {"format":f"gllm-w8a16-g{group}-v1", "source_weight":name, "source_shard":str(shard.resolve()),
                "source_size":str(stat.st_size), "source_mtime_ns":str(stat.st_mtime_ns)}
        if self.search:
            meta["quantizer"] = "min-weight-sse-v1"
        if path is not None and path.exists() and not self._matches(path, meta):
            # Another checkpoint owns this entry: keep a separate set for this one.
            path = self.directory / self._source_key() / path.name
            path.parent.mkdir(exist_ok=True)
            if path.exists() and not self._matches(path, meta):
                path.unlink()
        if path is not None and path.exists():
            with safe_open(path, framework="pt") as file:
                data, scales = file.get_tensor("weight_int8"), file.get_tensor("scale_bf16")
                rows, cols = self.src.handle(name).get_slice(name).get_shape()
                if (data.dtype!=torch.int8 or data.shape!=(rows,cols) or scales.dtype!=torch.bfloat16
                        or scales.shape!=(rows,cols//group)):
                    raise ValueError(f"invalid W8A16 buffers in {path}")
                proj = W8Linear(data.to(self.device),scales.to(self.device),rows,cols,launch)
        else:
            proj = W8Linear.pack(self.src.tensor(name).to(self.device),launch,self.search,group)
            if path is not None:
                fd, tmp = tempfile.mkstemp(dir=path.parent,prefix=".dense-",suffix=".tmp")
                os.close(fd)
                try:
                    save_file({"weight_int8":proj.data.cpu(),"scale_bf16":proj.scales.cpu()},tmp,metadata=meta)
                    os.replace(tmp,path)
                finally:
                    if os.path.exists(tmp):
                        os.unlink(tmp)
        self.matrices += 1
        self.payload_bytes += proj.data.nbytes
        self.scale_bytes += proj.scales.nbytes
        return proj


def install_w8(model, load, prefix):
    if load.scope == "all" or load.router_g32 is not None:
        for i, layer in enumerate(model.layers):
            gate = load(f"{prefix}layers.{i}.mlp.gate.weight")
            layer.mlp.gate = W8Router(layer.mlp.gate,gate)
    for parent_name, parent in list(model.named_modules()):
        if load.scope == "delta-head" and not parent_name.endswith(".linear_attn"):
            continue
        for name, proj in list(parent.named_children()):
            selected_delta = (load.delta_scope and parent_name.endswith(".linear_attn") and
                              (load.delta_scope == "all" or name == "out_proj"))
            selected_qsa = (load.qsa_g32 is not None and parent_name.endswith(".self_attn") and
                            name in load.qsa_projections)
            selected_shared = load.shared_g32 is not None and parent_name.endswith(".mlp.shared_expert")
            if load.scope == "head" and not (selected_delta or selected_qsa or selected_shared):
                continue
            if load.scope in ("hc-up-head", "hc-both-head") and not (selected_delta or selected_qsa or selected_shared):
                if not parent_name.endswith("_hyper_connection"):
                    continue
                if name != "input_mix_weight_up" and not (load.scope == "hc-both-head" and name == "input_mix_weight_down"):
                    continue
            if isinstance(proj,nn.Linear):
                if proj.bias is not None:
                    raise ValueError(f"unexpected dense bias in {name}")
                setattr(parent,name,load(f"{prefix}{parent_name}.{name}.weight"))
