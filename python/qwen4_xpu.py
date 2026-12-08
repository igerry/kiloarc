"""Bind the project's routed-expert kernels to the eight layers of a loaded tiny Qwen4."""
import ctypes as c
from pathlib import Path

import torch


class RoutedExperts(torch.nn.Module):
    def __init__(self, original, launch):
        super().__init__()
        self.gate_up = original.gate_up_proj
        self.down = original.down_proj
        self.launch = launch

    def forward(self, x, ids, prob):
        n, h = x.shape
        experts, packed, width = self.gate_up.shape
        inner = packed // 2
        k = ids.shape[1]
        if width != h or self.down.shape != (experts, h, inner) or ids.shape != (n, k) or prob.shape != (n, k):
            raise ValueError("inconsistent expert weights and router output")
        args = (x, ids, prob, self.gate_up, self.down)
        for tensor, dtype in zip(args, (torch.float32, torch.int64, torch.float32, torch.float32, torch.float32)):
            if tensor.dtype != dtype or tensor.device != x.device or not tensor.is_contiguous():
                raise ValueError("routed MoE requires contiguous XPU tensors of the expected dtype")
        if x.device.type != "xpu" or k > experts or not n:
            raise ValueError("invalid XPU dispatch")
        scratch = x.new_empty((n, k, inner))
        out = torch.empty_like(x)
        error = c.create_string_buffer(512)
        stream = torch.xpu.current_stream(x.device)
        # All input producers, both kernels and the next consumer run on this stream.
        status = self.launch(stream.sycl_queue, *(t.data_ptr() for t in (*args, scratch, out)),
                             n, h, inner, k, error, len(error))
        if status:
            raise RuntimeError(error.value.decode())
        return out


def install_experts(model, path: Path):
    library = c.CDLL(str(path.resolve()))
    launch = library.qwen4_routed_moe
    launch.argtypes = [c.c_void_p] * 8 + [c.c_size_t] * 4 + [c.c_char_p, c.c_size_t]
    launch.restype = c.c_int
    for layer in model.model.language_model.layers:
        layer.mlp.experts = RoutedExperts(layer.mlp.experts, launch)


class PackedRoutedExperts(torch.nn.Module):
    """Keep 4-bit routed expert matrices on XPU across decode steps.

    The original kernels take compressed-tensors INT4 group-32 experts. The XMX
    kernels with BF16 intermediates also take the other formats of
    qwen4_checkpoint (one set of kernels per format, named with its suffix).
    """
    def __init__(self, src, prefix, device, launch, tiled=False, gate_library=None, bf16_shared=None,
                 bf16_intermediate=False, count_routes=False, expert_rows=8):
        super().__init__()
        self.launch = launch
        self.tiled = tiled
        self.bf16_shared = bf16_shared
        self.bf16_intermediate = bf16_intermediate
        if expert_rows not in (8, 16) or (expert_rows == 16 and not count_routes):
            raise ValueError("select eight rows or a counted 16-row expert tile")
        self.count_routes, self.expert_rows = count_routes, expert_rows
        self.group = 32
        self.num_experts = 256
        from qwen4_checkpoint import ExpertReader
        self.reader = ExpertReader(src, prefix, device, gate_library)
        self.format = self.reader.format
        if self.reader.layout == "int4":
            first = src.tensor(f"{prefix}.0.gate_proj.weight_shape")
            self.inner, self.hidden = (int(x) for x in first)
        else:
            self.inner, self.hidden = 512, 2048
            if gate_library is None or not (bf16_intermediate and count_routes and expert_rows == 8):
                raise ValueError(f"{self.reader.layout} experts require the default B70 configuration")
        layout = ((self.inner, self.hidden), (self.inner, self.hidden), (self.hidden, self.inner))
        self.xmx_gate = None
        if gate_library is not None:
            if tiled or (self.hidden, self.inner) != (2048,512):
                raise ValueError("XMX gate requires the group-32 35B model and a row-major down projection")
            self._load_gate_packets(src, prefix, device, gate_library)
        for proj, (rows, cols) in zip(("gate", "up", "down"), layout):
            if self.xmx_gate is not None and (proj != "down" or self.bf16_intermediate):
                continue
            for suffix, width, dtype in (("weight_packed", cols // 8, torch.int32),
                                         ("weight_scale", cols // self.group, torch.bfloat16)):
                dest = torch.empty((self.num_experts, rows, width), dtype=dtype, device=device)
                for i in range(0, self.num_experts, 16):
                    values = [src.tensor(f"{prefix}.{e}.{proj}_proj.{suffix}") for e in range(i, i + 16)]
                    if any(v.dtype != dtype or v.shape != (rows, width) for v in values):
                        raise ValueError(f"unsupported {proj} {suffix} in {prefix}")
                    chunk = torch.stack(values)
                    if tiled:
                        chunk = chunk.reshape(16, rows // 16, 16, width).transpose(2, 3).contiguous()
                    dest[i:i+16].copy_(chunk.view(16, rows, width))
                self.register_buffer(f"{proj}_{suffix}", dest, persistent=False)

    def kernel(self, library, name):
        """This expert format's variant of a kernel entry point."""
        return getattr(library, name + self.format.suffix)

    def _load_gate_packets(self, src, prefix, device, library):
        fmt = self.format
        kernel = lambda name: self.kernel(library, name)
        self.xmx_gate = kernel("qwen4_gate_xmx_bf16") if self.bf16_intermediate else library.qwen4_gate_xmx
        self.xmx_gate.argtypes = [c.c_void_p]*5 + [c.c_size_t, c.c_char_p, c.c_size_t]
        self.xmx_gate.restype = c.c_int
        if self.bf16_intermediate:
            self.gate_shared_down = kernel("qwen4_gate_xmx_shared_down")
            self.gate_shared_down.argtypes = [c.c_void_p]*9 + [c.c_char_p, c.c_size_t]
            self.gate_shared_down.restype = c.c_int
            self.finish = kernel("qwen4_down_xmx_bf16")
            self.finish.argtypes = [c.c_void_p]*9 + [c.c_size_t, c.c_char_p, c.c_size_t]
            self.grouped = (getattr(library,f"qwen4_counted_xmx{self.expert_rows}") if self.count_routes
                            else library.qwen4_grouped_xmx)
            self.packed_expert_tiles = (self.count_routes and self.expert_rows == 8 and
                                        hasattr(library,"qwen4_counted_xmx8_packed"))
            if self.packed_expert_tiles:
                self.grouped = kernel("qwen4_counted_xmx8_packed")
            self.grouped.argtypes = [c.c_void_p]*14 + [c.c_size_t, c.c_char_p, c.c_size_t]
            self.grouped.restype = c.c_int
            self.register_buffer("down_packets", self._packets((256,128,16,128+fmt.scale_words), 1, device),
                                 persistent=False)
        else:
            self.finish = library.qwen4_w4_down
            self.finish.argtypes = [c.c_void_p]*10 + [c.c_size_t]*4 + [c.c_char_p, c.c_size_t]
        self.finish.restype = c.c_int
        self.register_buffer("gate_packets", self._packets((256,32,64,256+2*fmt.scale_words), 2, device),
                             persistent=False)
        def pairs(words):
            # Each BF16 DPAS consumes two adjacent K weights per output row.
            tiles = words.shape[:-1]
            return (words.view(torch.uint8).reshape(*tiles,4,16,4).transpose(-2,-1)
                    .contiguous().reshape(*tiles,256).view(torch.int16))
        def tiles(words, scales):
            # Eight K nibbles of one output occupy a complete DPAS source dword.
            size, rows, cols = words.size(0), words.size(1), words.size(2)*8
            words = words.reshape(size, rows//16, 16, cols//32, 4).permute(0, 1, 3, 4, 2)
            # Scale bytes per tile and group: each half (NVFP4) holds 16 outputs.
            halves, width = 32 // fmt.group, fmt.scale_dtype.itemsize
            scales = (scales.contiguous().view(torch.uint8).reshape(size, rows//16, 16, cols//32, halves, width)
                      .permute(0, 1, 3, 4, 2, 5).flatten(-3).contiguous().view(torch.int16))
            return pairs(words.contiguous().flatten(-2).view(torch.int16)), scales
        read = self.reader.read
        for first in range(0,256,8):
            g, gs, gg = read("gate", first, 8, 512, 2048)
            u, us, ug = read("up", first, 8, 512, 2048)
            (g, gs), (u, us) = tiles(g, gs), tiles(u, us)
            self.gate_packets[first:first+8].copy_(torch.cat((g,u,gs,us),dim=-1))
            if fmt.has_global:
                self.gate_globals[first:first+8].copy_(torch.stack((gg,ug),dim=-1))
            if self.bf16_intermediate:
                d, ds, dg = read("down", first, 8, 2048, 512)
                d, ds = tiles(d, ds)
                self.down_packets[first:first+8].copy_(torch.cat((d,ds),dim=-1))
                if fmt.has_global:
                    self.down_globals[first:first+8].copy_(dg)

    def _packets(self, shape, globals_per_expert, device):
        """Packet buffer; NVFP4 keeps its FP32 per-expert scales right after the packets."""
        if not self.format.has_global:
            return torch.empty(shape, dtype=torch.int16, device=device)
        body = torch.Size(shape).numel()
        storage = torch.empty(body*2 + 256*globals_per_expert*4, dtype=torch.uint8, device=device)
        name = "gate_globals" if globals_per_expert == 2 else "down_globals"
        tail = storage[body*2:].view(torch.float32)
        setattr(self, name, tail.view(256, 2) if globals_per_expert == 2 else tail)
        return storage[:body*2].view(torch.int16).view(shape)

    def _forward_xmx(self, x, ids, prob, shared, shared_projection):
        if x.dtype != torch.bfloat16 or ids.size(1) != 8:
            raise ValueError("XMX gate requires BF16 activations and eight routes")
        inputs = x.contiguous()
        route_ids, weights = ids.contiguous(), prob.float().contiguous()
        n = inputs.size(0)
        from qwen4_dense_w8 import dispatch_rows
        grouped = self.bf16_intermediate and dispatch_rows(n) >= 64
        # Counted expert tiles can have one partially occupied tile per expert.
        tile_rows = n + self.num_experts if (grouped and self.packed_expert_tiles) else n
        act = inputs.new_empty((tile_rows,8,self.inner), dtype=x.dtype if self.bf16_intermediate else torch.float32)
        out = inputs.new_empty(inputs.shape, dtype=x.dtype if self.bf16_intermediate or shared is not None else torch.float32)
        queue = torch.xpu.current_stream(x.device).sycl_queue
        error = c.create_string_buffer(256)
        if grouped:
            slots = route_ids.numel()
            order = None if self.count_routes else route_ids.flatten().argsort()
            # Each tile stores one expert ID and its route slots. Each expert can
            # contribute one incomplete tile in addition to the full tiles.
            batch = self.expert_rows
            mapping = torch.empty(((slots+batch-1)//batch + self.num_experts, batch+1), device=x.device, dtype=torch.int32)
            partial = torch.empty((slots, self.hidden), device=x.device, dtype=torch.float32)
            tensors = (inputs, route_ids, order, weights, self.gate_packets, self.down_packets,
                       mapping, act, partial, out)
            extra = [t.data_ptr() for t in shared] if shared is not None else [None]*3
            if self.grouped(queue, *(t.data_ptr() if t is not None else None for t in tensors), *extra, n, error, len(error)):
                raise RuntimeError(error.value.decode())
            return out
        if shared_projection is None:
            status = self.xmx_gate(queue, inputs.data_ptr(), route_ids.data_ptr(), self.gate_packets.data_ptr(),
                                   act.data_ptr(), n, error, len(error))
        else:
            if n != 1 or not self.bf16_intermediate or shared is None:
                raise ValueError("combined shared projection requires one BF16 token and a shared output")
            active, proj = shared_projection
            tensors = (inputs, route_ids, self.gate_packets, act, active, proj.data, proj.scales, shared[0])
            status = self.gate_shared_down(queue, *(t.data_ptr() for t in tensors), error, len(error))
        if status:
            raise RuntimeError(error.value.decode())
        if self.bf16_intermediate:
            args = (route_ids, weights, self.down_packets, act, out)
            dims = (n,)
        else:
            args = (route_ids, weights, self.down_weight_packed, self.down_weight_scale, act, out)
            dims = (n, self.hidden, self.inner, 8)
        extra = [t.data_ptr() for t in shared] if shared is not None else [None]*3
        if self.finish(queue, *(t.data_ptr() for t in args), *extra, *dims, error, len(error)):
            raise RuntimeError(error.value.decode())
        return out.to(x.dtype)

    def forward(self, x, ids, prob, *, shared=None, combined_launch=None, shared_projection=None):
        n, h = x.shape
        k = ids.shape[1]
        if h != self.hidden or ids.shape != (n, k) or prob.shape != ids.shape or ids.dtype != torch.int64:
            raise ValueError("invalid packed expert inputs")
        if self.xmx_gate is not None:
            return self._forward_xmx(x, ids, prob, shared, shared_projection)
        if self.bf16_intermediate and x.dtype != torch.bfloat16:
            raise ValueError("BF16 routed intermediates require BF16 expert inputs")
        direct = self.bf16_shared is not None and (shared is not None or self.bf16_intermediate) and x.dtype == torch.bfloat16
        inputs = (x if direct else x.float()).contiguous()
        ids = ids.contiguous()
        prob = prob.float().contiguous()
        scratch = inputs.new_empty((n, k, self.inner), dtype=torch.bfloat16 if self.bf16_intermediate else torch.float32)
        out = x.new_empty(x.shape, dtype=torch.float32 if shared is None else x.dtype)
        tensors = (inputs, ids, prob, self.gate_weight_packed, self.gate_weight_scale,
                   self.up_weight_packed, self.up_weight_scale, self.down_weight_packed,
                   self.down_weight_scale, scratch, out)
        if shared is not None:
            tensors += shared
        launch = self.launch if shared is None else combined_launch
        if direct:
            launch = self.bf16_shared
        stream = torch.xpu.current_stream(x.device)
        error = c.create_string_buffer(512)
        pointers = [t.data_ptr() for t in tensors]
        if direct and shared is None:
            pointers.extend((None, None, None))
        if launch(stream.sycl_queue, *pointers, n, h, self.inner, k,
                       error, len(error)):
            raise RuntimeError(error.value.decode())
        return out.to(x.dtype)


def packed_launcher(path, tiled=False):
    library = c.CDLL(str(path.resolve()))
    launch = library.qwen4_w4_tile if tiled else library.qwen4_w4
    launch.argtypes = [c.c_void_p] * 12 + [c.c_size_t] * 4 + [c.c_char_p, c.c_size_t]
    launch.restype = c.c_int
    return launch
