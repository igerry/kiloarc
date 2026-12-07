// 16 output rows are adjacent at each packed K word. One SIMD16 load serves
// 16 independent output columns, while every lane reuses the same activations.
#include <sycl/sycl.hpp>
#include <cstdint>
#include <cstdio>
#include <stdexcept>

namespace {
constexpr size_t rows = 16;
constexpr size_t parts = 8;
constexpr size_t threads = rows * parts;

float tile_dot(const uint32_t *words, const uint16_t *scales, size_t tile, const float *x,
               size_t cols, size_t lane, size_t first, size_t stride) {
    const size_t groups = cols / 32;
    words += tile * (cols / 8) * rows;
    scales += tile * groups * rows;
    float sum = 0;
    for (size_t g = first; g < groups; g += stride) {
        const float scale = sycl::bit_cast<float>(uint32_t(scales[g * rows + lane]) << 16);
        float block = 0;
        #pragma unroll
        for (size_t j = 0; j < 4; ++j) {
            const uint32_t w = words[(g * 4 + j) * rows + lane];
            #pragma unroll
            for (size_t n = 0; n < 8; ++n) {
                const int weight = int((w >> (n * 4)) & 15u) - 8;
                block = sycl::fma(float(weight), x[g * 32 + j * 8 + n], block);
            }
        }
        sum = sycl::fma(scale, block, sum);
    }
    return sum;
}
}

extern "C" int qwen4_w4_tile(sycl::queue *q, const float *x, const int64_t *ids, const float *prob,
                             const uint32_t *gate, const uint16_t *gs, const uint32_t *up, const uint16_t *us,
                             const uint32_t *down, const uint16_t *ds, float *act, float *out, size_t tokens,
                             size_t hidden, size_t inner, size_t top_k, char *error, size_t error_size) {
    try {
        if (hidden % 32 || inner % 32 || top_k != parts || !q->has_property<sycl::property::queue::in_order>())
            throw std::runtime_error("tiled W4 requires an ordered queue, complete groups and eight experts");
        q->submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> gates(threads, h), ups(threads, h);
            h.parallel_for(sycl::nd_range<1>(tokens * top_k * (inner / rows) * threads, threads),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    const size_t id = it.get_local_linear_id(), group = it.get_group_linear_id();
                    const size_t lane = id % rows, part = id / rows, slot = group / (inner / rows);
                    const size_t tile = size_t(ids[slot]) * (inner / rows) + group % (inner / rows);
                    const float *inp = x + (slot / top_k) * hidden;
                    gates[id] = tile_dot(gate, gs, tile, inp, hidden, lane, part, parts);
                    ups[id] = tile_dot(up, us, tile, inp, hidden, lane, part, parts);
                    it.barrier(sycl::access::fence_space::local_space);
                    if (!part) {
                        float g = 0, u = 0;
                        for (size_t p = 0; p < parts; ++p) {
                            g += gates[p * rows + lane];
                            u += ups[p * rows + lane];
                        }
                        act[group * rows + lane] = g * u / (1.f + sycl::exp(-g));
                    }
                });
        });
        q->submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> values(threads, h);
            h.parallel_for(sycl::nd_range<1>(tokens * (hidden / rows) * threads, threads),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    const size_t id = it.get_local_linear_id(), group = it.get_group_linear_id();
                    const size_t lane = id % rows, part = id / rows, token = group / (hidden / rows);
                    const size_t slot = token * top_k + part;
                    const size_t tile = size_t(ids[slot]) * (hidden / rows) + group % (hidden / rows);
                    values[id] = prob[slot] * tile_dot(down, ds, tile, act + slot * inner, inner, lane, 0, 1);
                    it.barrier(sycl::access::fence_space::local_space);
                    if (!part) {
                        float sum = 0;
                        for (size_t p = 0; p < parts; ++p) sum += values[p * rows + lane];
                        out[group * rows + lane] = sum;
                    }
                });
        });
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(error, error_size, "%s", ex.what());
        return 1;
    }
}
