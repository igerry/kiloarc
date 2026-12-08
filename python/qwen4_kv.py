"""KV cache storage formats for the QSA layers.

BF16 caches are (1, 2, slots, 256) BF16 tensors. A quantized cache keeps the
same shape except for the last dimension, which holds one packed row per head
and position (gpu/xe2/kv_format.hpp), viewed as BF16 slots:

    fp8    256 E4M3 codes and an FP32 scale per vector       136 slots (272 bytes)
    nvfp4  E2M1 codes with an E4M3 scale per 16 elements      72 slots (144 bytes)

Slicing, copying and zeroing along the position dimension therefore work on
both kinds. Readers that need BF16 call ``dense``; writers quantize in the
attention preparation kernel or through ``quantize``.
"""
from contextlib import contextmanager
import ctypes as c

import torch

DIM = 256
CHOICES = ("auto", "bfloat16", "fp8", "fp8_e4m3", "nvfp4")
_CANONICAL = {"auto": "bfloat16", "bfloat16": "bfloat16", "fp8": "fp8", "fp8_e4m3": "fp8", "nvfp4": "nvfp4"}
_CODE = {"fp8": 1, "nvfp4": 2}
_WIDTH = {"bfloat16": DIM, "fp8": 136, "nvfp4": 72}
# Packed four-position groups of the sparse prompt workspace, in BF16 slots per KV head.
_PACKED = {"bfloat16": 16 * 64, "fp8": 544, "nvfp4": 288}
_FORMAT_OF_WIDTH = {width: name for name, width in _WIDTH.items()}


class _State:
    name = "bfloat16"
    library = None


_state = _State()


def configure(library, choice):
    """Select the cache format once, before any cache is allocated."""
    if choice not in CHOICES:
        raise ValueError(f"unknown KV cache dtype {choice!r}; choose one of {', '.join(CHOICES)}")
    name = _CANONICAL[choice]
    if name != "bfloat16":
        missing = [fn for fn in ("qwen4_kv_quantize", "qwen4_kv_dequantize", "qwen4_qsa_live_gather_rows",
                                 "qwen4_prepare_attention_rows", "qwen4_sparse_prompt_attention_rows")
                   if library is None or not hasattr(library, fn)]
        if missing:
            raise ValueError(f"--kv-cache-dtype {choice} needs a kernel library built from this source (make)")
        library.qwen4_kv_quantize.argtypes = [c.c_void_p] * 3 + [c.c_size_t] * 4 + [c.c_int, c.c_char_p, c.c_size_t]
        library.qwen4_kv_quantize.restype = c.c_int
        library.qwen4_kv_dequantize.argtypes = [c.c_void_p] * 5 + [c.c_size_t] * 4 + [c.c_int, c.c_char_p, c.c_size_t]
        library.qwen4_kv_dequantize.restype = c.c_int
    _state.name, _state.library = name, library


def name():
    return _state.name


def quantized():
    return _state.name != "bfloat16"


def code(tensor=None):
    """The kernel format code of the active format, or of a cache tensor."""
    return _CODE[_state.name if tensor is None else format_of(tensor)]


def width():
    return _WIDTH[_state.name]


def packed_width():
    return _PACKED[_state.name]


def format_of(tensor):
    return _FORMAT_OF_WIDTH[tensor.size(-1)]


def is_rows(tensor):
    return tensor.size(-1) != DIM


def bytes_per_position(name=None):
    """Cache bytes per position for one K or V of one head."""
    return 2 * _WIDTH[name or _state.name]


def _rows_packed(tensor):
    # Strides of size-1 dimensions are arbitrary (one-token K/V from a transposed
    # projection keeps a row stride of 512), so only real dimensions are checked.
    return tensor.stride(-1) == 1 and (tensor.size(2) == 1 or tensor.stride(2) == tensor.size(-1))


def _layout(tensor):
    """Rows between heads, for a (1, heads, positions, width) tensor."""
    if tensor.dim() != 4 or tensor.size(0) != 1 or not _rows_packed(tensor):
        raise ValueError("KV caches must be (1, heads, positions, width) with contiguous rows")
    if tensor.size(1) == 1:
        return tensor.size(2)
    if tensor.stride(1) % tensor.size(-1) or tensor.stride(1) // tensor.size(-1) < tensor.size(2):
        raise ValueError("KV cache head stride must be whole rows")
    return tensor.stride(1) // tensor.size(-1)


def _check(status, error):
    if status:
        raise RuntimeError(error.value.decode())


def quantize(source, target=None):
    """Quantize BF16 K or V into ``target`` (rows of the active format), or a new tensor."""
    if source.size(-1) != DIM:
        raise ValueError("only BF16 K/V can be quantized")
    if source.dim() != 4 or not _rows_packed(source) or source.stride(1) % DIM:
        source = source.contiguous()
    if target is None:
        target = source.new_empty((*source.shape[:-1], width()))
    if target.shape[:-1] != source.shape[:-1] or not is_rows(target):
        raise ValueError("quantized K/V target does not match its source")
    error = c.create_string_buffer(256)
    queue = torch.xpu.current_stream(source.device).sycl_queue
    _check(_state.library.qwen4_kv_quantize(queue, source.data_ptr(), target.data_ptr(), source.size(1),
                                            source.size(2), _layout(source), _layout(target), code(target),
                                            error, len(error)), error)
    return target


def dense(keys, values):
    """BF16 K and V for readers; quantized rows are expanded to new tensors."""
    if not is_rows(keys):
        return keys, values
    if keys.shape != values.shape or _layout(keys) != _layout(values):
        raise ValueError("quantized K and V must share one layout")
    out_keys = keys.new_empty((*keys.shape[:-1], DIM))
    out_values = torch.empty_like(out_keys)
    if keys.size(2):
        error = c.create_string_buffer(256)
        queue = torch.xpu.current_stream(keys.device).sycl_queue
        _check(_state.library.qwen4_kv_dequantize(queue, keys.data_ptr(), values.data_ptr(), out_keys.data_ptr(),
                                                  out_values.data_ptr(), keys.size(1), keys.size(2), _layout(keys),
                                                  keys.size(2), code(keys), error, len(error)), error)
    return out_keys, out_values


def allocate_like(reference, positions):
    """A zeroed cache of the active format for ``positions`` slots."""
    return reference.new_zeros((*reference.shape[:-2], positions, width()))


def copy_(target, source):
    """Copy K or V positions, quantizing BF16 sources into a quantized target."""
    if target.size(-1) == source.size(-1):
        return target.copy_(source)
    if is_rows(target) and not is_rows(source):
        return quantize(source, target)
    raise ValueError("cannot copy a quantized KV cache into BF16")


def stored(tensor):
    """``tensor`` in the active format; BF16 caches are quantized when needed."""
    if tensor.size(-1) == width():
        return tensor
    return quantize(tensor)


@contextmanager
def quantizing_cache(cache):
    """While active, a Transformers cache stores the active format and returns BF16.

    The model's own attention calls ``cache.update`` and attends over its
    result, so it sees the same rounded K/V that later readers will. The
    override is removed on exit, so copies of the cache behave normally.
    """
    if not quantized():
        yield cache
        return
    update = cache.update

    def quantized_update(key_states, value_states, layer_idx, *args, **kwargs):
        if key_states.size(-1) != DIM:
            return update(key_states, value_states, layer_idx, *args, **kwargs)
        keys, values = update(quantize(key_states), quantize(value_states), layer_idx, *args, **kwargs)
        return dense(keys, values)

    cache.update = quantized_update
    try:
        yield cache
    finally:
        del cache.update
