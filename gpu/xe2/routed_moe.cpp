// FP32 reference-shape route for the tiny model. Buffers belong to the caller's XPU stream.
#include <sycl/sycl.hpp>
#include <cstdint>
#include <cstdio>
#include <exception>

extern "C" int qwen4_routed_moe(sycl::queue *queue, const float *x, const int64_t *ids,
                                const float *prob, const float *gate_up, const float *down,
                                float *act, float *out, size_t tokens, size_t hidden,
                                size_t inner, size_t top_k, char *error, size_t error_size) {
    try {
        if (!queue->has_property<sycl::property::queue::in_order>())
            throw std::runtime_error("routed MoE needs an ordered XPU stream");

        // Produce SiLU(gate) * up once per selected expert neuron. Input rows are shared
        // across its two projections. No per-token copy of either expert matrix.
        queue->parallel_for(sycl::range<3>(tokens, top_k, inner), [=](sycl::id<3> idx) {
            const size_t t = idx[0], slot = idx[1], i = idx[2];
            const size_t expert = ids[t * top_k + slot];
            const float *gate_row = gate_up + (expert * 2 * inner + i) * hidden;
            const float *up_row = gate_row + inner * hidden;
            float g = 0, u = 0;
            for (size_t h = 0; h < hidden; ++h) {
                const float v = x[t * hidden + h];
                g = sycl::fma(v, gate_row[h], g);
                u = sycl::fma(v, up_row[h], u);
            }
            act[(t * top_k + slot) * inner + i] = (g / (1.f + sycl::exp(-g))) * u;
        });
        // One final writer per output coordinate; routing weights are already normalized.
        queue->parallel_for(sycl::range<2>(tokens, hidden), [=](sycl::id<2> idx) {
            const size_t t = idx[0], h = idx[1];
            float mixed = 0;
            for (size_t slot = 0; slot < top_k; ++slot) {
                const size_t row = t * top_k + slot;
                const size_t expert = ids[row];
                const float *w = down + (expert * hidden + h) * inner;
                float sum = 0;
                for (size_t i = 0; i < inner; ++i)
                    sum = sycl::fma(w[i], act[row * inner + i], sum);
                mixed = sycl::fma(sum, prob[row], mixed);
            }
            out[t * hidden + h] = mixed;
        });
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(error, error_size, "%s", ex.what());
        return 1;
    }
}
