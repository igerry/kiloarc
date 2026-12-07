"""Lossless BF16 matrix packing for the B70: keep sign/mantissa and encode exponents."""
import ctypes as c

import numpy as np
import torch


class PackedBF16:
    def __init__(self, weight):
        if weight.dtype != torch.bfloat16 or weight.ndim != 2 or weight.shape[1] % 256:
            raise ValueError("expected a 2-D BF16 matrix with K divisible by 256")
        bits = weight.detach().cpu().contiguous().view(torch.uint16).numpy()
        rows, cols = bits.shape
        groups = cols // 32
        histogram = np.zeros(256, dtype=np.int64)
        for start in range(0, rows, 1024):
            exponents = (bits[start:start+1024] >> 7) & 255
            histogram += np.bincount(exponents.ravel(), minlength=256)
        self.base = int(np.convolve(histogram, np.ones(7, dtype=np.int64), mode="valid").argmax())
        signs = np.empty((rows, cols), dtype=np.uint8)
        planes = np.empty((rows, groups, 3), dtype=np.uint32)
        tile_offsets = np.empty((rows, cols // 256), dtype=np.uint32)
        group_offsets = np.empty((rows, groups), dtype=np.uint8)
        escapes = []
        total_escapes = 0
        for start in range(0, rows, 1024):
            sl = slice(start, min(rows, start + 1024))
            raw = bits[sl]
            signs[sl] = (raw >> 8 & 128) | (raw & 127)
            exponent = ((raw >> 7) & 255).astype(np.uint8)
            common = (exponent >= self.base) & (exponent < self.base + 7)
            codes = np.where(common, exponent - self.base, 7).astype(np.uint8)
            counts = (~common).reshape(-1, 8, 32).sum(-1, dtype=np.uint32)
            cumulative = np.cumsum(counts, axis=1, dtype=np.uint32) - counts
            group_offsets[sl] = cumulative.reshape(-1, groups)
            counts = counts.sum(-1, dtype=np.uint32)
            offsets = np.cumsum(counts, dtype=np.uint64) - counts + total_escapes
            if offsets[-1] + counts[-1] > np.iinfo(np.uint32).max:
                raise ValueError("matrix exceeds 32-bit escape stream indexing")
            tile_offsets[sl] = offsets.reshape(-1, cols // 256)
            for bit in range(3):
                plane = np.packbits((codes >> bit) & 1, axis=-1, bitorder="little").view("<u4")
                planes[sl, :, bit] = plane
            escaped = exponent[~common]
            escapes.append(escaped)
            total_escapes += len(escaped)
        self.arrays = (signs, planes, tile_offsets, group_offsets, np.concatenate(escapes))
        self.shape = rows, cols

    def unpack_rows(self, start, end):
        signs, planes, tile_offsets, group_offsets, escapes = self.arrays
        plane = planes[start:end]
        lanes = np.arange(32, dtype=np.uint32)
        code = np.zeros((*plane.shape[:2], 32), dtype=np.uint8)
        for bit in range(3):
            code |= (((plane[:, :, bit, None] >> lanes) & 1) << bit).astype(np.uint8)
        mask = code == 7
        group = tile_offsets[start:end].repeat(8, axis=1) + group_offsets[start:end]
        index = group[:, :, None] + np.cumsum(mask, axis=-1, dtype=np.uint32) - 1
        exponents = (code + self.base).astype(np.uint16)
        exponents[mask] = escapes[index[mask]]
        sm = signs[start:end].astype(np.uint16)
        return ((sm & 128) << 8) | (exponents.reshape(sm.shape) << 7) | (sm & 127)


class BlockBF16:
    """Each 256-value block uses three or four 128-byte lines plus a header."""

    def __init__(self, weight, xmx=False, fixed_stride=False):
        if weight.ndim != 2 or weight.dtype != torch.bfloat16 or weight.size(1) % 256:
            raise ValueError("expected a BF16 matrix with a multiple of 256 columns")
        self.shape = tuple(weight.shape)
        self.xmx = xmx
        if fixed_stride and not xmx:
            raise ValueError("fixed stride requires XMX tile order")
        self.fixed_stride = fixed_stride
        raw = weight.detach().cpu().view(torch.uint16)
        if xmx:
            rows, cols = self.shape
            if rows % 16:
                raise ValueError("XMX layout requires 16-row tiles")
            raw = raw.reshape(rows//16, 16, cols//16, 8, 2).permute(0, 2, 3, 1, 4)
        bits = raw.contiguous().numpy().reshape(-1, 256)
        high = (bits >> 8) & 127
        base = high.min(axis=1)
        compact = high.max(axis=1) - base < 8
        lines = np.where(compact, 3, 4).astype(np.uint32)
        offsets = np.cumsum(lines, dtype=np.uint64) - lines
        if offsets[-1] >= 1 << 24:
            raise ValueError("matrix exceeds the 24-bit block offset")
        self.header = (offsets.astype(np.uint32) << 8) | np.where(compact, base, 255).astype(np.uint32)
        self.data = np.empty((int(offsets[-1] + lines[-1]), 32), dtype=np.uint32)
        if fixed_stride:
            # Three lines at a known address for every tile. Literal tiles
            # keep their fourth line at the end of the same allocation.
            offsets = 3 * np.arange(len(bits), dtype=np.uint32)
            spill = np.arange(len(bits) - int(compact.sum()), dtype=np.uint32)
            self.header[compact] = base[compact]
            self.header[~compact] = (spill << 8) | 255
        self.compact_blocks = int(compact.sum())
        for i in range(0, len(bits), 4096):
            sl = slice(i, i + 4096)
            mask = compact[sl]
            pos = offsets[sl][mask]
            raw = bits[sl][mask].reshape(-1, 32, 8)
            low = (raw & 255).astype(np.uint8).view('<u4')
            nibble = ((raw >> 12) & 8) | (((raw >> 8) & 127) - base[sl][mask, None, None])
            if xmx:
                stream = low.reshape(-1, 2, 32)
                self.data[pos] = stream[:, 0]
                self.data[pos+1] = stream[:, 1]
                pairs = nibble.reshape(-1, 128, 2).astype(np.uint8)
                self.data[pos+2] = (pairs[:, :, 0] | (pairs[:, :, 1] << 4)).view('<u4')
                literal = bits[sl][~mask].view('<u4').reshape(-1, 4, 32)
                for j in range(3 if fixed_stride else 4):
                    self.data[offsets[sl][~mask]+j] = literal[:, j]
                if fixed_stride:
                    extra = 3*len(bits) + (self.header[sl][~mask] >> 8)
                    self.data[extra] = literal[:, 3]
                continue
            shifts = np.arange(8, dtype=np.uint32)*4
            self.data[pos] = low[:, :, 0]
            self.data[pos+1] = low[:, :, 1]
            self.data[pos+2] = np.bitwise_or.reduce(nibble.astype(np.uint32) << shifts, axis=2)
            literal = bits[sl][~mask].reshape(-1, 32, 8).view('<u4')
            pos = offsets[sl][~mask]
            for j in range(4):
                self.data[pos+j] = literal[:, :, j]

    def unpack_blocks(self, start, end):
        header = self.header[start:end]
        pos = (3*np.arange(start, start+len(header), dtype=np.uint32)
               if self.fixed_stride else header >> 8)
        base = header & 255
        mask = base != 255
        bits = np.empty((len(header), 32, 8), dtype=np.uint16)
        if self.xmx:
            low = np.stack((self.data[pos[mask]], self.data[pos[mask]+1]), axis=1).reshape(-1, 64).view(np.uint8)
            pairs = self.data[pos[mask]+2].view(np.uint8)
            code = np.stack((pairs & 15, pairs >> 4), axis=-1).reshape(-1, 256).astype(np.uint16)
            bits = bits.reshape(-1, 256)
            bits[mask] = ((code & 8) << 12) | (((code & 7) + base[mask, None]) << 8) | low
            last = (3*len(self.header) + (header[~mask] >> 8) if self.fixed_stride else pos[~mask]+3)
            literal = np.stack([self.data[pos[~mask]+j] for j in range(3)] + [self.data[last]], axis=1)
            bits[~mask] = literal.reshape(-1, 128).view(np.uint16)
            return bits
        low = np.stack((self.data[pos[mask]], self.data[pos[mask]+1]), axis=-1).view(np.uint8)
        code = (self.data[pos[mask]+2, :, None] >> (np.arange(8, dtype=np.uint32)*4)) & 15
        bits[mask] = ((code & 8) << 12) | (((code & 7) + base[mask, None, None]) << 8) | low
        literal = np.stack([self.data[pos[~mask]+j] for j in range(4)], axis=-1)
        bits[~mask] = literal.view(np.uint16)
        return bits.reshape(-1, 256)


class BlockLinear(torch.nn.Module):
    """Keep only the encoded decode matrix on the device for this projection."""

    @staticmethod
    def bind(library, fixed_stride=False, reverse_merge=False):
        kernel = library.qwen4_fixed_xmx if fixed_stride else library.qwen4_block_xmx
        if reverse_merge:
            kernel = library.qwen4_block_xmx_reverse
        kernel.argtypes = [c.c_void_p]*5 + [c.c_size_t]*2 + [c.c_char_p, c.c_size_t]
        kernel.restype = c.c_int
        return kernel

    def __init__(self, weight, kernel, fixed_stride=False):
        super().__init__()
        packed = BlockBF16(weight, xmx=True, fixed_stride=fixed_stride)
        self.shape = packed.shape
        self.launch = kernel
        for name in ("header", "data"):
            tensor = torch.from_numpy(getattr(packed, name)).to(weight.device)
            self.register_buffer(name, tensor, persistent=False)

    def forward(self, x):
        rows, cols = self.shape
        if x.shape != (1, 1, cols) or x.dtype != torch.bfloat16 or not x.is_contiguous():
            raise ValueError("block projection requires one contiguous BF16 vector")
        out = x.new_empty((1, 1, rows))
        err = c.create_string_buffer(256)
        queue = torch.xpu.current_stream(x.device).sycl_queue
        if self.launch(queue, self.header.data_ptr(), self.data.data_ptr(), x.data_ptr(),
                       out.data_ptr(), rows, cols, err, len(err)):
            raise RuntimeError(err.value.decode())
        return out
