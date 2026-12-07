// The checkpoint's token and FP8 PLE tables stay mapped in host memory.
#include <cstdint>
#include <cstring>

extern "C" void qwen4_stage_rows(const uint16_t *embedding, const uint8_t *const *shards,
                                 const uint16_t *lut, const int64_t *tokens, const int64_t *rows,
                                 uint16_t *dest, size_t count, size_t heads, size_t shard_height,
                                 size_t row_width) {
    for (size_t t = 0; t < count; ++t)
        std::memcpy(dest + t * 2048, embedding + size_t(tokens[t]) * 2048, 2048 * sizeof(uint16_t));
    dest += count * 2048;
    for (size_t i = 0; i < count * heads; ++i) {
        const size_t row = rows[i];
        const uint8_t *src = shards[row / shard_height] + (row % shard_height) * row_width;
        for (size_t j = 0; j < row_width; ++j)
            dest[i * row_width + j] = lut[src[j]];
    }
}

// Single-token form of the three-token PLE hash. Unsigned multiplication
// implements the checkpoint's wraparound; remainder uses signed int64.
extern "C" void qwen4_stage_one(const uint16_t *embedding, const uint8_t *const *shards,
        const uint16_t *lut, const int64_t *mult, const int64_t *sizes, const int64_t *offsets,
        uint16_t *dest, int64_t token, int64_t previous, int64_t older, int64_t position,
        size_t heads, size_t height, size_t width) {
    std::memcpy(dest,embedding+size_t(token)*2048,2048*sizeof(uint16_t));
    uint64_t mixed=uint64_t(token)*uint64_t(mult[0]);
    for (size_t g=0; g<2; ++g) {
        mixed^=uint64_t(g==0 ? previous : older)*uint64_t(mult[g+1]);
        int64_t signed_hash;
        std::memcpy(&signed_hash,&mixed,sizeof(mixed));
        for (size_t h=g*heads; h<(g+1)*heads; ++h) {
            int64_t r=signed_hash%sizes[h];
            size_t row=size_t((r<0 ? r+sizes[h] : r)+offsets[h]);
            const uint8_t *src=shards[row/height]+(row%height)*width;
            for (size_t j=0; j<width; ++j) dest[2048+h*width+j]=lut[src[j]];
        }
    }
    std::memcpy(dest+2048+2*heads*width,&position,sizeof(position));
}

// Expand a disjoint range of host FP8 PLE rows using the checkpoint's scale LUT.
extern "C" void qwen4_ple_rows(const uint8_t *const *shards, const uint16_t *lut,
                               const int64_t *rows, uint16_t *dest, size_t first, size_t end,
                               size_t height, size_t width) {
    for (size_t i = first; i < end; ++i) {
        const size_t row = rows[i];
        const uint8_t *src = shards[row / height] + (row % height) * width;
        for (size_t j = 0; j < width; ++j)
            dest[i * width + j] = lut[src[j]];
    }
}
