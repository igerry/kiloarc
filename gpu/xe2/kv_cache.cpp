// Quantized KV cache rows (kv_format.hpp): conversion to and from BF16, and
// the selected-key gather of sparse decode.
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdint>
#include <cstdio>
#include <stdexcept>

#include "kv_format.hpp"

using bf16 = sycl::ext::oneapi::bfloat16;

namespace {

template <class Work>
int submit(Work &&work, char *error, size_t bytes) {
    try {
        work();
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(error, bytes, "%s", ex.what());
        return 1;
    }
}

void check_format(int format) {
    if (!kv::valid(format)) throw std::invalid_argument("unknown KV cache format");
}

using chunk_t = sycl::vec<bf16, kv::chunk>;

} // namespace

// BF16 vectors (head-major, `src_stride` vectors per head) to rows
// (`dst_stride` rows per head).
extern "C" int qwen4_kv_quantize(sycl::queue *q, const bf16 *src, uint8_t *dst, size_t heads,
        size_t tokens, size_t src_stride, size_t dst_stride, int format, char *error, size_t bytes) {
    return submit([&] {
        check_format(format);
        if (!heads || !tokens) return;
        if (tokens > src_stride || tokens > dst_stride) throw std::invalid_argument("invalid KV quantize strides");
        const size_t row_bytes = kv::row_bytes(format);
        q->submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> magnitudes(kv::dim, h);
            sycl::local_accessor<uint8_t, 1> codes(kv::dim, h);
            h.parallel_for(sycl::nd_range<1>(heads * tokens * kv::dim, kv::dim), [=](sycl::nd_item<1> it) {
                const size_t job = it.get_group_linear_id(), head = job / tokens, t = job % tokens;
                const unsigned lane = it.get_local_linear_id();
                const float x = src[(head * src_stride + t) * kv::dim + lane];
                kv::store_row(it, lane, x, format, dst + (head * dst_stride + t) * row_bytes,
                              &magnitudes[0], &codes[0]);
            });
        });
    }, error, bytes);
}

// Rows of keys and values to BF16, both with the same strides.
extern "C" int qwen4_kv_dequantize(sycl::queue *q, const uint8_t *keys, const uint8_t *values,
        bf16 *out_keys, bf16 *out_values, size_t heads, size_t tokens, size_t src_stride, size_t dst_stride,
        int format, char *error, size_t bytes) {
    return submit([&] {
        check_format(format);
        if (!heads || !tokens) return;
        if (tokens > src_stride || tokens > dst_stride) throw std::invalid_argument("invalid KV dequantize strides");
        const size_t row_bytes = kv::row_bytes(format), vectors = heads * tokens;
        q->parallel_for(sycl::range<1>(2 * vectors * kv::chunks), [=](sycl::id<1> index) {
            const size_t i = index[0], part = i % kv::chunks, vector = i / kv::chunks;
            const bool value = vector >= vectors;
            const size_t local = value ? vector - vectors : vector;
            const size_t head = local / tokens, t = local % tokens;
            const uint8_t *row = (value ? values : keys) + (head * src_stride + t) * row_bytes;
            bf16 *out = (value ? out_values : out_keys) + (head * dst_stride + t) * kv::dim + part * kv::chunk;
            *reinterpret_cast<chunk_t *>(out) = kv::load_chunk(row, part, format);
        });
    }, error, bytes);
}

// Sparse decode: copy the selected positions of `rows` requests to BF16,
// as qwen4_qsa_live_gather (one row) and qwen4_qsa_live_gather_pair (two).
// Slots past each row's last selected index are zero.
extern "C" int qwen4_qsa_live_gather_rows(sycl::queue *q, const uint8_t *keys, const uint8_t *values,
        const int64_t *indices, bf16 *selected_keys, bf16 *selected_values, const int64_t *selected_last,
        size_t rows, size_t context, size_t pitch, int format, char *error, size_t bytes) {
    return submit([&] {
        check_format(format);
        if (!rows || rows > 4 || !pitch || !context)
            throw std::invalid_argument("invalid quantized QSA gather dimensions");
        constexpr size_t heads = 2;
        const size_t row_bytes = kv::row_bytes(format);
        q->parallel_for(sycl::range<1>(rows * heads * pitch * kv::chunks), [=](sycl::id<1> index) {
            const size_t i = index[0], part = i % kv::chunks, job = i / kv::chunks;
            const size_t row = job / (heads * pitch), head = (job / pitch) % heads, slot = job % pitch;
            const size_t used = size_t(selected_last[row]) + 1;
            // Without selected_keys only the values are gathered (the scores read the keys).
            chunk_t k(bf16(0.f)), v(bf16(0.f));
            if (slot < used) {
                const size_t source = (head * context + size_t(indices[row * pitch + slot])) * row_bytes;
                if (selected_keys) k = kv::load_chunk(keys + source, part, format);
                v = kv::load_chunk(values + source, part, format);
            }
            const size_t dst = job * kv::dim + part * kv::chunk;
            if (selected_keys) *reinterpret_cast<chunk_t *>(selected_keys + dst) = k;
            *reinterpret_cast<chunk_t *>(selected_values + dst) = v;
        });
    }, error, bytes);
}
