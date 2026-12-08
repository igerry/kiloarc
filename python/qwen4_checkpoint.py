"""Routed experts and n-gram tables of the supported Qwen4-35B-A3B checkpoints.

The format is read from the tensor names and types, so no option selects it.

Routed experts (per projection of one expert):
  int4    compressed-tensors pack-quantized INT4, group 32, BF16 scales
  gptq    GPTQ INT4, symmetric, group 32, FP16 scales, no activation order
  mxfp4   compressed-tensors MXFP4: E2M1 codes, one E8M0 scale per 32 inputs
  nvfp4   ModelOpt NVFP4: E2M1 codes, one E4M3 scale per 16 inputs, one FP32 scale
  fp8     FP8 E4M3 with 128x128 block scales
  bf16    BF16, one tensor per expert and projection, or fused gate_up/down tensors
The first four run as stored. FP8 and BF16 experts are quantized to INT4
group 32 while the model loads (the int4 format above).

N-gram table: FP8 with one scale, MXFP8 (FP8 with one E8M0 scale per 32
values) or BF16, read in place from the mapped checkpoint files.
"""
import ctypes as c
from dataclasses import dataclass

import torch

# Offset-binary INT4 nibbles (stored value = code + 8) to two's complement.
SIGN = 0x77777777 ^ -1
PLE_FP8, PLE_BF16, PLE_MXFP8 = 0, 1, 2


@dataclass(frozen=True)
class ExpertFormat:
    name: str
    group: int                 # inputs per scale
    scale_dtype: torch.dtype
    has_global: bool           # one FP32 scale per expert and projection

    @property
    def suffix(self):
        """Kernel symbol suffix; the original INT4 kernels have none."""
        return "" if self.name == "int4" else "_" + self.name

    @property
    def scale_words(self):
        """16-bit scale words per projection, 16-output tile and 32-input group."""
        return 16 * (32 // self.group) * self.scale_dtype.itemsize // 2


INT4 = ExpertFormat("int4", 32, torch.bfloat16, False)
GPTQ = ExpertFormat("gptq", 32, torch.float16, False)
MXFP4 = ExpertFormat("mxfp4", 32, torch.bfloat16, False)
NVFP4 = ExpertFormat("nvfp4", 16, torch.float8_e4m3fn, True)
FORMATS = {"int4": INT4, "gptq": GPTQ, "mxfp4": MXFP4, "nvfp4": NVFP4, "fp8": INT4, "bf16": INT4, "fused": INT4}


def dtype_of(src, name):
    return src.handle(name).get_slice(name).get_dtype()


def expert_layout(src, prefix):
    """The stored layout of the routed experts under prefix (see the module notes)."""
    first = f"{prefix}.0.gate_proj."
    if first + "weight_packed" in src.index:
        kind = dtype_of(src, first + "weight_packed")
        if kind == "I32":
            return "int4"
        if kind == "U8" and dtype_of(src, first + "weight_scale") == "U8":
            return "mxfp4"
    elif first + "qweight" in src.index:
        return "gptq"
    elif first + "weight_scale_2" in src.index:
        return "nvfp4"
    elif first + "weight_scale_inv" in src.index:
        return "fp8"
    elif first + "weight" in src.index and dtype_of(src, first + "weight") == "BF16":
        return "bf16"
    elif f"{prefix}.gate_up_proj" in src.index:
        return "fused"
    raise ValueError(f"unsupported routed expert layout in {prefix}")


def quantize_int4(weights, library=None):
    """Data-free INT4 group 32 with BF16 scales, as in the W4A16-FP8PLE checkpoint.

    For each group of 32 inputs the scale is chosen by the smallest squared error
    over 11 clip ratios from 1.0 to 0.75, with the scale rounded to BF16 before
    it is scored. Returns two's-complement codes packed eight per int32 word and
    the BF16 scales. With the kernel library and XPU weights, one kernel does it
    (gpu/xe2/expert_quant.cpp); otherwise the same arithmetic runs in PyTorch.
    """
    n, rows, cols = weights.shape
    if library is not None and weights.device.type == "xpu":
        source = weights.float().contiguous()
        words = torch.empty((n, rows, cols // 8), dtype=torch.int32, device=weights.device)
        scales = torch.empty((n, rows, cols // 32), dtype=torch.bfloat16, device=weights.device)
        ratios = torch.linspace(1.0, 0.75, 11).to(weights.device)
        launch = library.qwen4_quantize_int4
        launch.argtypes = [c.c_void_p]*3 + [c.c_uint] + [c.c_void_p]*2 + [c.c_size_t, c.c_char_p, c.c_size_t]
        launch.restype = c.c_int
        error = c.create_string_buffer(256)
        queue = torch.xpu.current_stream(weights.device).sycl_queue
        if launch(queue, source.data_ptr(), ratios.data_ptr(), ratios.numel(), words.data_ptr(),
                  scales.data_ptr(), n * rows * cols // 32, error, len(error)):
            raise RuntimeError(error.value.decode())
        return words, scales
    groups = weights.float().reshape(n, rows, cols // 32, 32)
    amax = groups.abs().amax(-1, keepdim=True)
    best_error = best_scale = None
    for ratio in torch.linspace(1.0, 0.75, 11).tolist():
        scale = (amax * ratio / 7.5).bfloat16().float().clamp_min(torch.finfo(torch.bfloat16).tiny)
        codes = (groups / scale).round().clamp(-8, 7)
        error = (codes * scale - groups).square().sum(-1, keepdim=True)
        if best_error is None:
            best_error, best_scale = error, scale
        else:
            better = error < best_error
            best_error = torch.where(better, error, best_error)
            best_scale = torch.where(better, scale, best_scale)
    codes = (groups / best_scale).round().clamp(-8, 7).to(torch.int32) & 15
    codes = codes.reshape(n, rows, cols // 8, 8) << torch.arange(0, 32, 4, device=codes.device, dtype=torch.int32)
    words = codes.sum(-1, dtype=torch.int64).to(torch.int64)
    words = torch.where(words >= 2**31, words - 2**32, words).to(torch.int32)
    return words, best_scale.squeeze(-1).bfloat16()


def _fp8_blocks(src, names, rows, cols, device):
    """FP8 experts with 128x128 block scales, dequantized to FP32 on device."""
    weight = torch.stack([src.tensor(n + "weight") for n in names]).to(device)
    scale = torch.stack([src.tensor(n + "weight_scale_inv") for n in names]).to(device).float()
    count = len(names)
    if (weight.dtype != torch.float8_e4m3fn or weight.shape != (count, rows, cols)
            or rows % 128 or cols % 128 or scale.shape != (count, rows // 128, cols // 128)):
        raise ValueError(f"unexpected FP8 expert tensors {names[0]}")
    blocks = weight.float().view(count, rows // 128, 128, cols // 128, 128)
    return (blocks * scale.view(count, rows // 128, 1, cols // 128, 1)).view(count, rows, cols)


class ExpertReader:
    """Read routed expert projections in the packet format of the XMX kernels.

    read() returns, for experts first..first+count-1 of one projection:
      words   int32 (count, rows, cols/8): eight 4-bit codes per word, input order;
              INT4 codes in two's complement, E2M1 codes as stored
      scales  (count, rows, cols/group) in the format's scale type (E4M3 for NVFP4)
      glob    FP32 (count,) per-expert scales, halved because the kernels expand
              E2M1 codes to twice their value; or None
    """
    def __init__(self, src, prefix, device, library=None):
        self.src, self.prefix, self.device, self.library = src, prefix, device, library
        self.layout = expert_layout(src, prefix)
        self.format = FORMATS[self.layout]
        if self.layout == "gptq":
            config = src.quantization_config()
            if config.get("desc_act") or not config.get("sym", False) or config.get("group_size") != 32 \
                    or config.get("bits") != 4:
                raise ValueError("GPTQ experts must be symmetric 4-bit, group 32, without activation order")
            # Version 1 of the GPTQ checkpoint format stores each zero point minus one.
            self.zero_offset = 1 if config.get("checkpoint_format", "gptq") == "gptq" else 0

    def read(self, projection, first, count, rows, cols):
        names = [f"{self.prefix}.{e}.{projection}_proj." for e in range(first, first + count)]
        tensor = self.src.tensor
        glob = None
        if self.layout == "int4":
            words = torch.stack([tensor(n + "weight_packed") for n in names])
            scales = torch.stack([tensor(n + "weight_scale") for n in names])
            if words.dtype != torch.int32 or scales.dtype != torch.bfloat16:
                raise ValueError(f"unexpected INT4 expert tensors in {self.prefix}")
            words = words ^ SIGN
        elif self.layout == "gptq":
            words, scales = [], []
            expected = torch.arange(cols, dtype=torch.int32) // 32
            for n in names:
                zeros = tensor(n + "qzeros")
                stored = 8 - self.zero_offset
                if not torch.equal(zeros, torch.full_like(zeros, stored * 0x11111111)):
                    raise ValueError(f"GPTQ zero points other than 8 in {n}qzeros")
                if n + "g_idx" in self.src.index and not torch.equal(tensor(n + "g_idx"), expected):
                    raise ValueError(f"GPTQ group order other than sequential in {n}g_idx")
                words.append(tensor(n + "qweight").t())
                scales.append(tensor(n + "scales").t())
            words, scales = torch.stack(words) ^ SIGN, torch.stack(scales)
            if words.dtype != torch.int32 or scales.dtype != torch.float16:
                raise ValueError(f"unexpected GPTQ expert tensors in {self.prefix}")
        elif self.layout == "mxfp4":
            words = torch.stack([tensor(n + "weight_packed") for n in names])
            exponents = torch.stack([tensor(n + "weight_scale") for n in names])
            if words.dtype != torch.uint8 or exponents.dtype != torch.uint8:
                raise ValueError(f"unexpected MXFP4 expert tensors in {self.prefix}")
            if bool((exponents == 255).any()):
                raise ValueError(f"MXFP4 scale NaN in {self.prefix}")
            words = words.contiguous().view(torch.int32)
            # 2**(e-127), halved because the kernels expand E2M1 codes to twice their value (exact).
            scales = torch.ldexp(torch.ones(exponents.shape), exponents.int() - 128).bfloat16()
        elif self.layout == "nvfp4":
            words = torch.stack([tensor(n + "weight") for n in names])
            block = torch.stack([tensor(n + "weight_scale") for n in names])
            if words.dtype != torch.uint8 or block.dtype != torch.float8_e4m3fn:
                raise ValueError(f"unexpected NVFP4 expert tensors in {self.prefix}")
            words = words.contiguous().view(torch.int32)
            if bool(((block.view(torch.uint8) & 0x7f) == 0x7f).any()):
                raise ValueError(f"NVFP4 scale NaN in {self.prefix}")
            scales = block
            # Halved because the kernels expand E2M1 codes to twice their value (exact).
            glob = torch.stack([tensor(n + "weight_scale_2").float().reshape(()) for n in names]) * 0.5
        else:
            if self.layout == "fp8":
                weights = _fp8_blocks(self.src, names, rows, cols, self.device)
            elif self.layout == "bf16":
                weights = torch.stack([tensor(n + "weight") for n in names])
            else:
                if projection == "down":
                    weights = self.src.rows(f"{self.prefix}.down_proj", first, first + count)
                else:
                    fused = self.src.rows(f"{self.prefix}.gate_up_proj", first, first + count)
                    weights = fused[:, :rows] if projection == "gate" else fused[:, rows:]
            if weights.shape != (count, rows, cols):
                raise ValueError(f"unexpected {projection} expert shape in {self.prefix}")
            words, scales = quantize_int4(weights.to(self.device), self.library)
        groups = cols // self.format.group
        if words.shape != (count, rows, cols // 8) or scales.shape != (count, rows, groups):
            raise ValueError(f"unexpected {projection} expert layout in {self.prefix}")
        if scales.dtype != self.format.scale_dtype:
            raise ValueError(f"unexpected {projection} scale type in {self.prefix}")
        return words, scales, glob


def ple_layout(src, base, parts):
    """The n-gram table's format: PLE_FP8 (one scale), PLE_MXFP8 or PLE_BF16."""
    first = f"{base}.shard_0.weight" if parts > 1 else f"{base}.weight"
    kind = dtype_of(src, first)
    if kind == "BF16":
        return PLE_BF16
    if kind == "F8_E4M3":
        if parts > 1 and f"{base}.shard_0.weight_scale" in src.index:
            return PLE_MXFP8
        return PLE_FP8
    raise ValueError(f"unsupported n-gram table type {kind}")
