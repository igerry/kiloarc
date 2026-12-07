// Qwen4 W4A16 compressed-tensors layout: 8 biased int4s per word, BF16 scale per 32 inputs.
// Each SIMD16 computes one output row. Group several independent rows per workgroup.
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <type_traits>

static inline float scale_value(uint16_t bits) {
    return sycl::bit_cast<float>(uint32_t(bits) << 16);
}

template<typename Activation>
static inline float partial_dot(const uint32_t *row, const uint16_t *scales,
                                const Activation *x, size_t cols, size_t lane) {
    float sum = 0;
    for (size_t word = lane; word < cols / 8; word += 16) {
        const uint32_t packed = row[word];
        const float scale = scale_value(scales[word / 4]);
        float block = 0;
        #pragma unroll
        for (size_t nibble = 0; nibble < 8; ++nibble) {
            const int w = int((packed >> (4 * nibble)) & 15u) - 8;
            block = sycl::fma(float(w), float(x[word * 8 + nibble]), block);
        }
        sum = sycl::fma(block, scale, sum);
    }
    return sum;
}

using bf16 = sycl::ext::oneapi::bfloat16;

// A subgroup owns one of the eight active experts. Keep its lane partials
// separate until the original route-ordered FP32 FMA and SIMD16 reduction.
template<typename Intermediate>
static void down_top8(sycl::queue &q, const int64_t *ids, const float *prob,
                      const uint32_t *down, const uint16_t *scales, const Intermediate *act,
                      const bf16 *shared, const uint16_t *gate, const bf16 *sigmoid, bf16 *out) {
    constexpr unsigned hidden = 2048, inner = 512, width = 16, experts = 8;
    q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> partial(experts * width, h);
        h.parallel_for(sycl::nd_range<1>(hidden * experts * width, experts * width),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const unsigned col = it.get_group_linear_id();
                const auto sg = it.get_sub_group();
                const unsigned expert = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
                const unsigned row = unsigned(ids[expert]) * hidden + col;
                partial[expert * width + lane] = partial_dot(down + row * (inner / 8),
                    scales + row * (inner / 32), act + expert * inner, inner, lane);
                it.barrier(sycl::access::fence_space::local_space);
                if (expert == 0) {
                    float sum = 0;
                    #pragma unroll
                    for (unsigned e = 0; e < experts; ++e)
                        sum = sycl::fma(partial[e * width + lane], prob[e], sum);
                    sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
                    if (lane == 0) {
                        const bf16 scaled = bf16(float(sigmoid[*gate]) * float(shared[col]));
                        out[col] = bf16(float(bf16(sum)) + float(scaled));
                    }
                }
            });
    });
}

template<bool Combine, bool GateUp = true, typename Input = float, typename Intermediate = float>
static int launch(sycl::queue *q, const Input *x, const int64_t *ids, const float *prob,
                         const uint32_t *gate, const uint16_t *gate_scale,
                         const uint32_t *up, const uint16_t *up_scale,
                         const uint32_t *down, const uint16_t *down_scale,
                         Intermediate *act, void *out, const bf16 *shared, const uint16_t *shared_gate,
                         const bf16 *sigmoid_lut, size_t tokens, size_t hidden, size_t inner,
                         size_t top_k, char *error, size_t error_size) {
    try {
        if (hidden % 32 || inner % 32 || !q->has_property<sycl::property::queue::in_order>())
            throw std::runtime_error("unsupported W4 shape or stream");
        const sycl::range<1> local(hidden % 128 == 0 && inner % 128 == 0 ? 128 : 16);
        if constexpr (GateUp) q->parallel_for(sycl::nd_range<1>(tokens * top_k * inner * 16, local),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const size_t idx = it.get_global_linear_id() / 16, lane = it.get_sub_group().get_local_linear_id();
                const size_t slot = idx / inner, t = slot / top_k;
                const size_t row = size_t(ids[slot]) * inner + idx % inner;
                const size_t word = row * (hidden / 8), scale = row * (hidden / 32);
                float g = 0, u = 0;
                if constexpr (std::is_same_v<Input, bf16>) {
                    for (size_t j = lane; j < hidden / 8; j += 16) {
                        uint32_t gw = gate[word+j], uw = up[word+j];
                        float gd = 0, ud = 0;
                        #pragma unroll
                        for (unsigned k = 0; k < 8; ++k) {
                            float a = float(x[t * hidden + j * 8 + k]);
                            gd = sycl::fma(float(int((gw >> (4*k)) & 15) - 8), a, gd);
                            ud = sycl::fma(float(int((uw >> (4*k)) & 15) - 8), a, ud);
                        }
                        g = sycl::fma(gd, scale_value(gate_scale[scale+j/4]), g);
                        u = sycl::fma(ud, scale_value(up_scale[scale+j/4]), u);
                    }
                } else {
                    g = partial_dot(gate + word, gate_scale + scale, x + t * hidden, hidden, lane);
                    u = partial_dot(up + word, up_scale + scale, x + t * hidden, hidden, lane);
                }
                g = sycl::reduce_over_group(it.get_sub_group(), g, sycl::plus<float>());
                u = sycl::reduce_over_group(it.get_sub_group(), u, sycl::plus<float>());
                if (lane == 0) act[idx] = g * u / (1.f + sycl::exp(-g));
            });
        if constexpr (Combine && std::is_same_v<Input, bf16>) {
            if (tokens == 1 && hidden == 2048 && inner == 512 && top_k == 8) {
                down_top8(*q, ids, prob, down, down_scale, act, shared, shared_gate,
                          sigmoid_lut, static_cast<bf16 *>(out));
                return 0;
            }
        }
        q->parallel_for(sycl::nd_range<1>(tokens * hidden * 16, local),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const size_t idx = it.get_global_linear_id() / 16, lane = it.get_sub_group().get_local_linear_id();
                const size_t t = idx / hidden, h = idx % hidden;
                float sum = 0;
                for (size_t k = 0; k < top_k; ++k) {
                    const size_t slot = t * top_k + k, row = size_t(ids[slot]) * hidden + h;
                    const float value = partial_dot(down + row * (inner / 8),
                        down_scale + row * (inner / 32), act + slot * inner, inner, lane);
                    sum = sycl::fma(value, prob[slot], sum);
                }
                sum = sycl::reduce_over_group(it.get_sub_group(), sum, sycl::plus<float>());
                if (lane == 0) {
                    if constexpr (Combine) {
                        const bf16 scaled = bf16(float(sigmoid_lut[shared_gate[t]]) * float(shared[idx]));
                        static_cast<bf16 *>(out)[idx] = bf16(float(bf16(sum)) + float(scaled));
                    } else {
                        static_cast<float *>(out)[idx] = sum;
                    }
                }
            });
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(error, error_size, "%s", ex.what());
        return 1;
    }
}

extern "C" int qwen4_w4(sycl::queue *q, const float *x, const int64_t *ids, const float *prob,
        const uint32_t *gate, const uint16_t *gs, const uint32_t *up, const uint16_t *us,
        const uint32_t *down, const uint16_t *ds, float *act, float *out, size_t tokens,
        size_t hidden, size_t inner, size_t top_k, char *err, size_t n) {
    return launch<false>(q, x, ids, prob, gate, gs, up, us, down, ds, act, out,
                         nullptr, nullptr, nullptr, tokens, hidden, inner, top_k, err, n);
}

extern "C" int qwen4_w4_shared(sycl::queue *q, const float *x, const int64_t *ids, const float *prob,
        const uint32_t *gate, const uint16_t *gs, const uint32_t *up, const uint16_t *us,
        const uint32_t *down, const uint16_t *ds, float *act, bf16 *out, const bf16 *shared,
        const uint16_t *shared_gate, const bf16 *sigmoid_lut, size_t tokens,
        size_t hidden, size_t inner, size_t top_k, char *err, size_t n) {
    return launch<true>(q, x, ids, prob, gate, gs, up, us, down, ds, act, out,
                        shared, shared_gate, sigmoid_lut, tokens, hidden, inner, top_k, err, n);
}

extern "C" int qwen4_w4_shared_bf16(sycl::queue *q, const bf16 *x, const int64_t *ids, const float *prob,
        const uint32_t *gate, const uint16_t *gs, const uint32_t *up, const uint16_t *us,
        const uint32_t *down, const uint16_t *ds, float *act, bf16 *out, const bf16 *shared,
        const uint16_t *shared_gate, const bf16 *sigmoid_lut, size_t tokens,
        size_t hidden, size_t inner, size_t top_k, char *err, size_t n) {
    return launch<true>(q, x, ids, prob, gate, gs, up, us, down, ds, act, out,
                        shared, shared_gate, sigmoid_lut, tokens, hidden, inner, top_k, err, n);
}

// Round the SwiGLU result to BF16 before the down projection.
extern "C" int qwen4_w4_bf16_intermediate(sycl::queue *q, const bf16 *x, const int64_t *ids, const float *prob,
        const uint32_t *gate, const uint16_t *gs, const uint32_t *up, const uint16_t *us,
        const uint32_t *down, const uint16_t *ds, bf16 *act, void *out, const bf16 *shared,
        const uint16_t *shared_gate, const bf16 *sigmoid_lut, size_t tokens,
        size_t hidden, size_t inner, size_t top_k, char *err, size_t n) {
    if (shared)
        return launch<true>(q, x, ids, prob, gate, gs, up, us, down, ds, act, out,
                            shared, shared_gate, sigmoid_lut, tokens, hidden, inner, top_k, err, n);
    return launch<false>(q, x, ids, prob, gate, gs, up, us, down, ds, act, out,
                         nullptr, nullptr, nullptr, tokens, hidden, inner, top_k, err, n);
}

// Reuse the row-major FP32 down projection with an independently computed gate/up.
extern "C" int qwen4_w4_down(sycl::queue *q, const int64_t *ids, const float *prob,
        const uint32_t *down, const uint16_t *ds, float *act, void *out, const bf16 *shared,
        const uint16_t *shared_gate, const bf16 *sigmoid_lut, size_t tokens, size_t hidden,
        size_t inner, size_t top_k, char *err, size_t n) {
    if (shared)
        return launch<true, false, float>(q, nullptr, ids, prob, nullptr, nullptr, nullptr, nullptr,
            down, ds, act, out, shared, shared_gate, sigmoid_lut, tokens, hidden, inner, top_k, err, n);
    return launch<false, false, float>(q, nullptr, ids, prob, nullptr, nullptr, nullptr, nullptr,
        down, ds, act, out, nullptr, nullptr, nullptr, tokens, hidden, inner, top_k, err, n);
}
