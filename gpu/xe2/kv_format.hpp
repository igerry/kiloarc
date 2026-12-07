// Quantized KV cache rows. One row holds one head's 256-wide key or value
// vector at one position.
//
//   fp8    256 E4M3 codes, the FP32 vector scale, padding: 272 bytes.
//   nvfp4  128 bytes of E2M1 codes (element 2k in the low nibble of byte k),
//          then one E4M3 scale per 16 elements: 144 bytes. The rounding
//          follows vLLM's Qwen4 store, the format the model was trained for.
//
// Every writer and reader shares these conversions, so a value read back is
// always bf16(decoded code * scale).
#pragma once
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdint>

namespace kv {

constexpr unsigned dim = 256, chunk = 16, chunks = dim / chunk;
enum Format : int { bf16 = 0, fp8 = 1, nvfp4 = 2 };

inline bool valid(int format) { return format == fp8 || format == nvfp4; }
inline unsigned row_bytes(int format) { return format == nvfp4 ? 144u : 272u; }

// a / b rounded to nearest for positive normal operands. The library is built
// with fast math, which approximates the division operator; one FMA
// correction of the approximate quotient restores the rounded result.
inline float divide(float a, float b) {
    const float y = 1.f / b;
    const float q = a * y;
    return sycl::fma(sycl::fma(-q, b, a), y, q);
}

// E4M3 with round-to-nearest-even and saturation; never produces NaN codes.
inline uint8_t encode_fp8(float v) {
    const uint32_t sign = v < 0.f ? 0x80u : 0u;
    const float a = sycl::fmin(sycl::fabs(v), 448.f);
    if (a < 0.015625f) {
        // Subnormal range, steps of 2^-9. A result of 8 is the smallest normal.
        return uint8_t(sign | uint32_t(sycl::rint(a * 512.f)));
    }
    uint32_t bits = sycl::bit_cast<uint32_t>(a);
    bits += 0x7ffffu + ((bits >> 20) & 1u);
    uint32_t code = (((bits >> 23) - 120u) << 3) | ((bits >> 20) & 7u);
    if (code > 0x7eu) code = 0x7eu;
    return uint8_t(sign | code);
}

inline float decode_fp8(uint32_t code) {
    const uint32_t e = (code >> 3) & 15u, m = code & 7u;
    const float a = e ? sycl::bit_cast<float>(((e + 120u) << 23) | (m << 20)) : float(m) * (1.f / 512.f);
    return (code & 0x80u) ? -a : a;
}

// E2M1: 0, 0.5, 1, 1.5, 2, 3, 4, 6, with the sign in bit 3.
inline float decode_fp4(uint32_t code) {
    const uint32_t e = (code >> 1) & 3u, m = code & 1u;
    const float a = e ? sycl::bit_cast<float>(((e + 126u) << 23) | (m << 22)) : 0.5f * float(m);
    return (code & 8u) ? -a : a;
}

// The E4M3 block scale for a 16-element block with largest magnitude amax.
inline uint8_t fp4_scale(float amax) {
    return encode_fp8(sycl::clamp(amax * (1.f / 6.f), 1.f / 512.f, 448.f));
}

// Scaled midpoints with alternating strictness round to nearest even
// without dividing; every threshold product is exact in FP32.
inline uint32_t encode_fp4(float x, float scale) {
    const float a = sycl::fabs(x);
    const uint32_t code = uint32_t(a > 0.25f * scale) + uint32_t(a >= 0.75f * scale)
        + uint32_t(a > 1.25f * scale) + uint32_t(a >= 1.75f * scale) + uint32_t(a > 2.5f * scale)
        + uint32_t(a >= 3.5f * scale) + uint32_t(a > 5.f * scale);
    return code | ((sycl::bit_cast<uint32_t>(x) >> 31) << 3);
}

// Elements [16 * index, 16 * index + 16) of a row, as BF16.
inline sycl::vec<sycl::ext::oneapi::bfloat16, chunk> load_chunk(const uint8_t *row, unsigned index, int format) {
    using bf = sycl::ext::oneapi::bfloat16;
    sycl::vec<bf, chunk> out;
    if (format == nvfp4) {
        const auto codes = *reinterpret_cast<const sycl::vec<uint8_t, chunk / 2> *>(row + index * (chunk / 2));
        const float scale = decode_fp8(row[dim / 2 + index]);
        #pragma unroll
        for (unsigned j = 0; j < chunk / 2; ++j) {
            out[2 * j] = bf(decode_fp4(codes[j] & 15u) * scale);
            out[2 * j + 1] = bf(decode_fp4(codes[j] >> 4) * scale);
        }
    } else {
        const auto codes = *reinterpret_cast<const sycl::vec<uint8_t, chunk> *>(row + index * chunk);
        const float scale = *reinterpret_cast<const float *>(row + dim);
        #pragma unroll
        for (unsigned j = 0; j < chunk; ++j) out[j] = bf(decode_fp8(codes[j]) * scale);
    }
    return out;
}

// Quantize one vector held one element per work-item of a 256-wide group.
// Every work-item of the group must call this; `magnitudes` and `codes` are
// 256-entry local buffers.
template <class Item>
inline void store_row(const Item &it, unsigned lane, float x, int format, uint8_t *row,
                      float *magnitudes, uint8_t *codes) {
    if (format == fp8) {
        const float amax = sycl::reduce_over_group(it.get_group(), sycl::fabs(x), sycl::maximum<float>());
        const float inverse = amax > 0.f ? divide(448.f, amax) : 0.f;
        row[lane] = encode_fp8(x * inverse);
        if (!lane) *reinterpret_cast<float *>(row + dim) = divide(amax, 448.f);
        return;
    }
    magnitudes[lane] = sycl::fabs(x);
    sycl::group_barrier(it.get_group());
    const unsigned first = lane & ~(chunk - 1);
    float amax = 0.f;
    #pragma unroll
    for (unsigned j = 0; j < chunk; ++j) amax = sycl::fmax(amax, magnitudes[first + j]);
    const uint8_t scale_code = fp4_scale(amax);
    codes[lane] = uint8_t(encode_fp4(x, decode_fp8(scale_code)));
    if (lane == first) row[dim / 2 + lane / chunk] = scale_code;
    sycl::group_barrier(it.get_group());
    if (lane < dim / 2) row[lane] = uint8_t(codes[2 * lane] | (codes[2 * lane + 1] << 4));
    sycl::group_barrier(it.get_group());
}

} // namespace kv
