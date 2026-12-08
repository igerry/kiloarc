// Single-token grouped DeltaNet recurrence. A group updates 16 value columns
// of a single value head. The FP32 state stays in key-by-value order.
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <array>
#include <cstdint>
#include <cstdio>
#include <stdexcept>

// Rows: Tokens consecutive positions of one request. The state after token t
// goes to snapshots[t]; the first token starts from snapshots[*start].
template<class T, unsigned Tokens = 1, bool Independent = false, bool Rows = false>
static void submit(sycl::queue &q, const T *qkv, const T *alpha, const T *beta,
                   const T *a_log, const T *dt_bias, const float *state,
                   float *next, T *out, const uint8_t *accepted=nullptr, float *first=nullptr,
                   size_t requests=1, std::array<float *,4> request_states={},
                   const int64_t *start=nullptr, std::array<float *,4> snapshots={}) {
    static_assert(Tokens >= 1 && Tokens <= 4 && (Tokens <= 2 || Rows));
    constexpr size_t keys = 16, heads = 32, dim = 128, tile = 16;
    q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> qs(dim, h), ks(dim, h), sums(dim, h), delta(tile, h);
        h.parallel_for(sycl::nd_range<1>(requests * heads * (dim / tile) * dim, dim),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                constexpr size_t groups_per_request=heads*(dim/tile);
                const size_t id=it.get_local_linear_id(), job=it.get_group_linear_id();
                const size_t request=Independent ? job/groups_per_request : 0;
                const size_t group=Independent ? job%groups_per_request : job;
                const size_t head = group / (dim / tile), parent = head / (heads / keys);
                const size_t lane = id % tile, chunk = id / tile;
                const size_t col = (group % (dim / tile)) * tile + lane;
                const float *initial = Independent ? request_states[request] : state;
                if constexpr (Rows) initial = snapshots[*start];
                else if constexpr (Tokens == 2) initial = *accepted ? state : first;
                float values[16];
                for (unsigned token = 0; token < Tokens; ++token) {
                    const T *qkv_row = qkv, *alpha_row = alpha, *beta_row = beta;
                    float *next_row = next;
                    if constexpr (Tokens > 1 || Independent) {
                        // The fused projection writes [QKV, Z, alpha, beta] per token.
                        qkv_row = qkv + (request+token)*12352;
                        alpha_row = qkv_row + 12288;
                        beta_row = qkv_row + 12320;
                        if constexpr (Rows) next_row = snapshots[token];
                        else next_row = Independent ? request_states[request] : token == 0 ? first : next;
                    }
                    const float raw_q = float(qkv_row[parent * dim + id]);
                    const float raw_k = float(qkv_row[(keys + parent) * dim + id]);
                    const float norm_q = sycl::reduce_over_group(it.get_group(), raw_q * raw_q, sycl::plus<float>());
                    const float norm_k = sycl::reduce_over_group(it.get_group(), raw_k * raw_k, sycl::plus<float>());
                    qs[id] = raw_q * sycl::rsqrt(norm_q + 1e-6f) * sycl::rsqrt(float(dim));
                    ks[id] = raw_k * sycl::rsqrt(norm_k + 1e-6f);
                    const float a = float(alpha_row[head]) + float(dt_bias[head]);
                    const float softplus = sycl::max(a, 0.f) + sycl::log1p(sycl::exp(-sycl::fabs(a)));
                    const float decay = sycl::exp(-sycl::exp(float(a_log[head])) * softplus);
                    it.barrier(sycl::access::fence_space::local_space);

                    float mem = 0;
                    for (size_t i = 0; i < 16; ++i) {
                        const size_t row = chunk * 16 + i;
                        if (token == 0) values[i] = initial[(head * dim + row) * dim + col];
                        values[i] *= decay;
                        mem = sycl::fma(values[i], ks[row], mem);
                    }
                    sums[id] = mem;
                    it.barrier(sycl::access::fence_space::local_space);
                    if (chunk == 0) {
                        float total = 0;
                        for (size_t j = 0; j < 8; ++j) total += sums[j * tile + lane];
                        const float v = float(qkv_row[(2 * keys + head) * dim + col]);
                        const float b = float(T(1.f / (1.f + sycl::exp(-float(beta_row[head])))));
                        delta[lane] = (v - total) * b;
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    float attention = 0;
                    for (size_t i = 0; i < 16; ++i) {
                        const size_t row = chunk * 16 + i;
                        const float updated = sycl::fma(ks[row], delta[lane], values[i]);
                        next_row[(head * dim + row) * dim + col] = updated;
                        if constexpr (Tokens > 1) values[i] = updated;
                        attention = sycl::fma(updated, qs[row], attention);
                    }
                    sums[id] = attention;
                    it.barrier(sycl::access::fence_space::local_space);
                    if (chunk == 0) {
                        float total = 0;
                        for (size_t j = 0; j < 8; ++j) total += sums[j * tile + lane];
                        out[((request+token)*heads+head)*dim+col] = T(total);
                    }
                    if constexpr (Tokens > 1) it.barrier(sycl::access::fence_space::local_space);
                }
            });
    });
}

extern "C" int qwen4_delta_step(sycl::queue *q, const void *qkv, const void *alpha, const void *beta,
                               const void *a_log, const void *dt_bias, const float *state, float *next,
                               void *out, int bf16, char *err, size_t err_size) {
    try {
        if (!q->has_property<sycl::property::queue::in_order>())
            throw std::runtime_error("DeltaNet requires an ordered queue");
        auto run = [&](auto type) {
            using T = decltype(type);
            submit(*q, static_cast<const T *>(qkv), static_cast<const T *>(alpha),
                   static_cast<const T *>(beta), static_cast<const T *>(a_log),
                   static_cast<const T *>(dt_bias), state, next, static_cast<T *>(out));
        };
        if (bf16) run(sycl::ext::oneapi::bfloat16{}); else run(sycl::half{});
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(err, err_size, "%s", ex.what());
        return 1;
    }
}

using bf16 = sycl::ext::oneapi::bfloat16;

extern "C" int qwen4_delta_step_pair(sycl::queue *q, const bf16 *packed,
        const bf16 *a_log, const bf16 *dt_bias, const uint8_t *accepted,
        float *first, float *last, bf16 *out, char *err, size_t n) {
    try {
        if (!q->has_property<sycl::property::queue::in_order>())
            throw std::runtime_error("DeltaNet requires an ordered queue");
        // Each work-item exclusively owns its state elements. Reading either
        // saved row and subsequently overwriting it is safe within this launch.
        submit<bf16,2>(*q,packed,nullptr,nullptr,a_log,dt_bias,last,last,out,accepted,first);
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(err,n,"%s",ex.what());
        return 1;
    }
}

// Two to four consecutive positions of one request (speculative verification).
// snapshots[t] receives the state after position t; position 0 starts from
// snapshots[*start]. Each work-item reads its start elements before writing.
extern "C" int qwen4_delta_step_rows(sycl::queue *q, const bf16 *packed,
        const bf16 *a_log, const bf16 *dt_bias, const int64_t *start, float *const *snapshots,
        bf16 *out, size_t rows, char *err, size_t n) {
    try {
        if (rows<2 || rows>4 || !q->has_property<sycl::property::queue::in_order>())
            throw std::invalid_argument("DeltaNet verification needs two to four positions and an ordered queue");
        std::array<float *,4> states{};
        for (unsigned i=0;i<rows;++i) states[i]=snapshots[i];
        if (rows==2) submit<bf16,2,false,true>(*q,packed,nullptr,nullptr,a_log,dt_bias,nullptr,nullptr,out,
                                               nullptr,nullptr,1,{},start,states);
        else if (rows==3) submit<bf16,3,false,true>(*q,packed,nullptr,nullptr,a_log,dt_bias,nullptr,nullptr,out,
                                                    nullptr,nullptr,1,{},start,states);
        else submit<bf16,4,false,true>(*q,packed,nullptr,nullptr,a_log,dt_bias,nullptr,nullptr,out,
                                       nullptr,nullptr,1,{},start,states);
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(err,n,"%s",ex.what());
        return 1;
    }
}

extern "C" int qwen4_delta_step_batch(sycl::queue *q, const bf16 *packed,
        const bf16 *a_log, const bf16 *dt_bias, float *const *states, bf16 *out,
        size_t rows, char *err, size_t n) {
    try {
        if (rows<2 || rows>4 || !q->has_property<sycl::property::queue::in_order>())
            throw std::invalid_argument("independent DeltaNet recurrence needs two to four requests and an ordered queue");
        std::array<float *,4> request_states{};
        for (unsigned i=0;i<rows;++i) request_states[i]=states[i];
        submit<bf16,1,true>(*q,packed,nullptr,nullptr,a_log,dt_bias,nullptr,nullptr,out,
                           nullptr,nullptr,rows,request_states);
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(err,n,"%s",ex.what());
        return 1;
    }
}

// Expand the 16 normalized key heads into the 32 value heads and lay out
// the operands for the reference FP32 short-chunk matrix operations.
extern "C" int qwen4_delta_operands(sycl::queue *q, const float *unit, const bf16 *qkv,
        const bf16 *beta, const float *last_decay, float *operands, size_t tokens,
        char *err, size_t n) {
    try {
        const size_t stride = 32*tokens*128;
        q->parallel_for(sycl::range<1>(stride), [=](sycl::id<1> id) {
            const size_t i = id[0], h = i/(tokens*128), t = i/128%tokens, lane = i%128;
            const size_t qidx = t*4096+(h/2)*128+lane;
            const float k = unit[qidx+2048], b = float(beta[t*32+h]);
            operands[i] = unit[qidx] * 0.08838834764831844f;
            operands[stride+i] = k;
            operands[2*stride+i] = k*b;
            operands[3*stride+i] = float(qkv[t*8192+4096+h*128+lane])*b;
            operands[4*stride+i] = k*last_decay[h*tokens+t];
        });
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(err, n, "%s", ex.what());
        return 1;
    }
}
