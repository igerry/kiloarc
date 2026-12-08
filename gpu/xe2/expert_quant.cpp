// Load-time INT4 quantization of FP8 and BF16 routed experts.
//
// Data-free round-to-nearest INT4, group 32, symmetric, BF16 scales: for each
// group the scale amax * ratio / 7.5 is rounded to BF16 and scored by the
// squared error of the rounded group, over the clip ratios given by the host
// (1.0 down to 0.75); the first smallest error wins. One work-item per group.
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include "kv_format.hpp"
#include <cstdint>
#include <cstdio>

using bf16 = sycl::ext::oneapi::bfloat16;

extern "C" int qwen4_quantize_int4(sycl::queue *q, const float *weights, const float *ratios,
                                   unsigned ratio_count, int32_t *words, bf16 *scales,
                                   size_t groups, char *err, size_t n) {
    try {
        if (ratio_count == 0 || ratio_count > 16)
            throw std::invalid_argument("between 1 and 16 clip ratios");
        q->parallel_for(sycl::range<1>(groups), [=](sycl::id<1> id) {
            const size_t group = id[0];
            const float *w = weights + group * 32;
            float values[32], amax = 0.f;
            for (unsigned j = 0; j < 32; ++j) {
                values[j] = w[j];
                amax = sycl::fmax(amax, sycl::fabs(values[j]));
            }
            constexpr float tiny = 1.17549435e-38f;  // smallest normal BF16
            float best_error = 0.f, best_scale = tiny;
            for (unsigned r = 0; r < ratio_count; ++r) {
                const float clipped = amax * ratios[r];
                float scale = float(bf16(kv::divide(clipped, 7.5f)));
                scale = sycl::fmax(scale, tiny);
                float error = 0.f;
                for (unsigned j = 0; j < 32; ++j) {
                    const float code = sycl::clamp(sycl::rint(kv::divide(values[j], scale)), -8.f, 7.f);
                    const float product = code * scale;
                    const float diff = product - values[j];
                    error += diff * diff;
                }
                if (r == 0 || error < best_error) {
                    best_error = error;
                    best_scale = scale;
                }
            }
            scales[group] = bf16(best_scale);
            for (unsigned word = 0; word < 4; ++word) {
                uint32_t packed = 0;
                for (unsigned j = 0; j < 8; ++j) {
                    const float code = sycl::clamp(sycl::rint(kv::divide(values[word * 8 + j], best_scale)), -8.f, 7.f);
                    packed |= (uint32_t(int32_t(code)) & 15u) << (4 * j);
                }
                words[group * 4 + word] = int32_t(packed);
            }
        });
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(err, n, "%s", ex.what());
        return 1;
    }
}
