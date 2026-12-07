// Matrix-vector product over the lossless exponent planes in qwen4_bf16.py.
// Each SIMD32 reads a contiguous 256-weight tile, eight values per lane.
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdint>
#include <cstdio>
#include <limits>

using bf16 = sycl::ext::oneapi::bfloat16;

extern "C" int qwen4_packed_gemv(sycl::queue *q, const uint8_t *signs, const uint32_t *planes,
        const uint32_t *tile_offsets, const uint8_t *group_offsets, const uint8_t *escapes,
        const bf16 *input, bf16 *out, size_t rows, size_t cols, uint32_t base, char *error, size_t n) {
    try {
        if (!rows || !cols || cols % 256 || base > 249)
            throw std::invalid_argument("invalid packed BF16 matrix");
        q->parallel_for(sycl::nd_range<1>(rows * 128, 128), [=](sycl::nd_item<1> it)
                [[sycl::reqd_sub_group_size(32)]] {
            const auto sg = it.get_sub_group();
            const unsigned lane = sg.get_local_linear_id();
            const size_t row = it.get_group_linear_id();
            float sum = 0;
            for (size_t t = sg.get_group_linear_id(); t < cols / 256; t += 4) {
                const size_t tile = row * (cols / 256) + t;
                const uint32_t shared_plane = lane < 24 ? planes[tile * 24 + lane] : 0;
                const uint32_t offset = lane < 8 ? group_offsets[tile * 8 + lane] : 0;
                const uint32_t start = tile_offsets[tile];
                for (unsigned g = 0; g < 8; ++g) {
                    const uint32_t a = sycl::group_broadcast(sg, shared_plane, 3*g);
                    const uint32_t b = sycl::group_broadcast(sg, shared_plane, 3*g+1);
                    const uint32_t c = sycl::group_broadcast(sg, shared_plane, 3*g+2);
                    const uint32_t off = sycl::group_broadcast(sg, offset, g);
                    const uint32_t code = ((a >> lane) & 1) | (((b >> lane) & 1) << 1)
                                        | (((c >> lane) & 1) << 2);
                    uint32_t exp = base + code;
                    if (code == 7) exp = escapes[start + off + sycl::popcount(a & b & c & ((1u << lane) - 1))];
                    const size_t k = t * 256 + g * 32 + lane;
                    const uint32_t sm = signs[row * cols + k];
                    const uint32_t bits = ((sm & 128) << 24) | (exp << 23) | ((sm & 127) << 16);
                    sum = sycl::fma(sycl::bit_cast<float>(bits), float(input[k]), sum);
                }
            }
            sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
            if (it.get_local_linear_id() == 0) out[row] = bf16(sum);
        });
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(error, n, "%s", ex.what());
        return 1;
    }
}

// One conservative lower maximum per block and one upper bound per row.
extern "C" int qwen4_head_bounds(sycl::queue *q, const int32_t *dot, const float *scale,
        const float *scales, const float *xn, const float *xe, const float *wn, const float *we,
        bf16 *upper, bf16 *block_lower, size_t rows, char *error, size_t n) {
    try {
        q->parallel_for(sycl::nd_range<1>(((rows+255)/256)*256, 256), [=](sycl::nd_item<1> it) {
            const size_t i = it.get_global_linear_id();
            float lower = -std::numeric_limits<float>::infinity();
            if (i < rows) {
                const float estimate = (float(dot[i]) * (*scale)) * scales[i];
                const float radius = (we[i]*(*xn) + (wn[i]+we[i])*(*xe)
                                     + wn[i]*(*xn)*0.0006f)*1.002f + 1e-25f;
                lower = float(bf16(estimate-radius));
                upper[i] = bf16(estimate+radius);
            }
            lower = sycl::reduce_over_group(it.get_group(), lower, sycl::maximum<float>());
            if (it.get_local_linear_id() == 0) block_lower[it.get_group_linear_id()] = bf16(lower);
        });
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(error, n, "%s", ex.what());
        return 1;
    }
}

// Only rows whose coarse upper bound overlaps the best lower bound need a
// dense read. Return intervals for the possible native BF16-rounded score.
extern "C" int qwen4_refine_head(sycl::queue *q, const bf16 *dense, const bf16 *x,
        const bf16 *upper, const bf16 *threshold, const float *row_norm, const float *x_norm,
        bf16 *refined_lo, bf16 *refined_hi, size_t rows, char *error, size_t n) {
    try {
        q->parallel_for(sycl::nd_range<1>(((rows + 255) / 256) * 256, 256), [=](sycl::nd_item<1> it)
                [[sycl::reqd_sub_group_size(32)]] {
            const size_t row = it.get_global_linear_id();
            const auto sg = it.get_sub_group();
            const unsigned lane = sg.get_local_linear_id();
            const bool active = row < rows && float(upper[row]) >= float(*threshold);
            uint32_t mask = sycl::reduce_over_group(sg, active ? (1u << lane) : 0u,
                                                    sycl::bit_or<uint32_t>());
            float lo = -std::numeric_limits<float>::infinity(), hi = lo;
            while (mask) {
                const unsigned owner = sycl::ctz(mask);
                const size_t candidate = row-lane+owner;
                float sum = 0, magnitude = 0;
                for (size_t i = lane; i < 2048; i += 32) {
                    const float w = float(dense[candidate*2048+i]), v = float(x[i]);
                    sum = sycl::fma(w, v, sum);
                    magnitude += sycl::fabs(w*v);
                }
                sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
                magnitude = sycl::reduce_over_group(sg, magnitude, sycl::plus<float>());
                if (lane == owner) {
                    const float err = 0.0006f*magnitude + 1e-6f*row_norm[row]*(*x_norm) + 1e-25f;
                    lo = sum - err;
                    hi = sum + err;
                }
                mask &= mask-1;
            }
            if (row < rows) { refined_lo[row] = bf16(lo); refined_hi[row] = bf16(hi); }
        });
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(error, n, "%s", ex.what());
        return 1;
    }
}

// Each lane handles eight adjacent K values. A subgroup reads three complete
// cache lines for common blocks or four literal lines for exponent outliers.
extern "C" int qwen4_block_gemv(sycl::queue *q, const uint32_t *headers, const uint32_t *data,
        const bf16 *input, bf16 *out, size_t rows, size_t cols, char *error, size_t n) {
    try {
        if (!rows || !cols || cols % 256)
            throw std::invalid_argument("invalid block BF16 matrix");
        q->parallel_for(sycl::nd_range<1>(rows*128, 128), [=](sycl::nd_item<1> it)
                [[sycl::reqd_sub_group_size(32)]] {
            const auto sg = it.get_sub_group();
            const size_t row = it.get_group_linear_id(), lane = sg.get_local_linear_id();
            float sum = 0;
            for (size_t t = sg.get_group_linear_id(); t < cols/256; t += 4) {
                const uint32_t header = headers[row*(cols/256)+t], base = header & 255;
                const uint32_t *p = data + size_t(header >> 8)*32+lane;
                const bf16 *x = input+t*256+lane*8;
                if (base == 255) {
                    #pragma unroll
                    for (unsigned j = 0; j < 4; ++j) {
                        uint32_t pair = p[j*32];
                        sum = sycl::fma(sycl::bit_cast<float>(pair << 16), float(x[j*2]), sum);
                        sum = sycl::fma(sycl::bit_cast<float>(pair & 0xffff0000u), float(x[j*2+1]), sum);
                    }
                } else {
                    const uint32_t codes = p[64];
                    #pragma unroll
                    for (unsigned j = 0; j < 2; ++j) {
                        uint32_t low = p[j*32];
                        #pragma unroll
                        for (unsigned k = 0; k < 4; ++k) {
                            unsigned code = codes >> (16*j+4*k);
                            uint32_t word = ((code&8u)<<28) | ((base+(code&7u))<<24)
                                          | (((low>>(8*k))&255u)<<16);
                            sum = sycl::fma(sycl::bit_cast<float>(word), float(x[j*4+k]), sum);
                        }
                    }
                }
            }
            sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
            if (!it.get_local_linear_id()) out[row] = bf16(sum);
        });
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(error, n, "%s", ex.what());
        return 1;
    }
}
