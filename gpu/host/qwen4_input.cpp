// The checkpoint's token and PLE n-gram tables stay mapped in host memory.
// N-gram rows are stored in one of three formats:
//   0  FP8 codes with one scale per table, expanded through a 256-entry BF16 LUT
//   1  BF16 rows, copied
//   2  FP8 codes with one power-of-two (E8M0) scale per 32 values (MXFP8); the
//      LUT holds the unscaled codes and the products are rounded to BF16
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

enum : int { ple_fp8 = 0, ple_bf16 = 1, ple_mxfp8 = 2 };

uint16_t round_bf16(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7fffffffu) > 0x7f800000u)
        return 0x7fc0;  // the NaN PyTorch produces
    return uint16_t((bits + 0x7fffu + ((bits >> 16) & 1)) >> 16);
}

float widen(uint16_t value) {
    uint32_t bits = uint32_t(value) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

inline void expand_row(const uint8_t *const *shards, const uint8_t *const *scales, const uint16_t *lut,
                       int format, size_t row, size_t height, size_t width, uint16_t *dest) {
    const size_t shard = row / height, local = row % height;
    if (format == ple_bf16) {
        std::memcpy(dest, reinterpret_cast<const uint16_t *>(shards[shard]) + local * width,
                    width * sizeof(uint16_t));
        return;
    }
    const uint8_t *src = shards[shard] + local * width;
    if (format == ple_fp8) {
        for (size_t j = 0; j < width; ++j)
            dest[j] = lut[src[j]];
        return;
    }
    const uint8_t *exponents = scales[shard] + local * (width / 32);
    for (size_t j = 0; j < width; ++j)
        dest[j] = round_bf16(widen(lut[src[j]]) * std::ldexp(1.f, int(exponents[j / 32]) - 127));
}

}  // namespace

extern "C" void qwen4_stage_rows(const uint16_t *embedding, const uint8_t *const *shards,
                                 const uint16_t *lut, const int64_t *tokens, const int64_t *rows,
                                 uint16_t *dest, size_t count, size_t heads, size_t shard_height,
                                 size_t row_width, const uint8_t *const *scales, int format) {
    for (size_t t = 0; t < count; ++t)
        std::memcpy(dest + t * 2048, embedding + size_t(tokens[t]) * 2048, 2048 * sizeof(uint16_t));
    dest += count * 2048;
    for (size_t i = 0; i < count * heads; ++i)
        expand_row(shards, scales, lut, format, rows[i], shard_height, row_width, dest + i * row_width);
}

// Single-token form of the three-token PLE hash. Unsigned multiplication
// implements the checkpoint's wraparound; remainder uses signed int64.
extern "C" void qwen4_stage_one(const uint16_t *embedding, const uint8_t *const *shards,
        const uint16_t *lut, const int64_t *mult, const int64_t *sizes, const int64_t *offsets,
        uint16_t *dest, int64_t token, int64_t previous, int64_t older, int64_t position,
        size_t heads, size_t height, size_t width, const uint8_t *const *scales, int format) {
    std::memcpy(dest,embedding+size_t(token)*2048,2048*sizeof(uint16_t));
    uint64_t mixed=uint64_t(token)*uint64_t(mult[0]);
    for (size_t g=0; g<2; ++g) {
        mixed^=uint64_t(g==0 ? previous : older)*uint64_t(mult[g+1]);
        int64_t signed_hash;
        std::memcpy(&signed_hash,&mixed,sizeof(mixed));
        for (size_t h=g*heads; h<(g+1)*heads; ++h) {
            int64_t r=signed_hash%sizes[h];
            size_t row=size_t((r<0 ? r+sizes[h] : r)+offsets[h]);
            expand_row(shards,scales,lut,format,row,height,width,dest+2048+h*width);
        }
    }
    std::memcpy(dest+2048+2*heads*width,&position,sizeof(position));
}

// Expand a disjoint range of host PLE rows.
extern "C" void qwen4_ple_rows(const uint8_t *const *shards, const uint16_t *lut,
                               const int64_t *rows, uint16_t *dest, size_t first, size_t end,
                               size_t height, size_t width, const uint8_t *const *scales, int format) {
    for (size_t i = first; i < end; ++i)
        expand_row(shards, scales, lut, format, rows[i], height, width, dest + i * width);
}
