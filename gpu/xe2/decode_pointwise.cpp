// Qwen4-35B, one text token. Explicit BF16 rounding preserves the ordering
// of the HF elementwise operations around the FP32 reductions.
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>
#include <type_traits>
#include <limits>
#include <stdexcept>

#include "kv_format.hpp"

using bf16 = sycl::ext::oneapi::bfloat16;

static inline float sigmoid(float x) { return 1.f / (1.f + sycl::exp(-x)); }

template<class Launch>
static int dispatch(Launch launch, char *error, size_t n) {
    try { launch(); return 0; }
    catch (const std::exception &ex) { std::snprintf(error, n, "%s", ex.what()); return 1; }
}

// A sequence of minimal, observable kernels on the same queue as the model.
extern "C" int qwen4_launch_probe(sycl::queue *q, uint32_t *output, size_t count,
                                  char *error, size_t n) {
    return dispatch([&] {
        for (uint32_t i = 0; i < count; ++i)
            q->single_task([=] { output[i] = i + 1; });
    }, error, n);
}

extern "C" int qwen4_inject(sycl::queue *q, const bf16 *residual, const bf16 *value,
                            const bf16 *inject, bf16 *out, size_t tokens, char *error, size_t n) {
    return dispatch([&] {
        q->parallel_for(sycl::range<1>(tokens * 8192), [=](sycl::id<1> id) {
            const size_t i = id[0];
            const float gate = 2.f * float(bf16(sigmoid(float(inject[i / 2048]) * .25f)));
            const bf16 v = bf16(float(value[(i / 8192) * 2048 + i % 2048]) * gate);
            out[i] = bf16(float(residual[i]) + float(v));
        });
    }, error, n);
}

extern "C" int qwen4_conv_silu_table(sycl::queue *q, bf16 *table, char *err, size_t n) {
    return dispatch([&] {
        q->parallel_for(sycl::range<1>(65536), [=](sycl::id<1> id) {
            const float sum=float(sycl::bit_cast<bf16>(uint16_t(id[0])));
            table[id[0]]=bf16(sum*sigmoid(sum));
        });
    },err,n);
}

extern "C" int qwen4_ple_gate(sycl::queue *q, const bf16 *key, const bf16 *query, const bf16 *value,
        const bf16 *sigmoid_lut, bf16 *gated, char *err, size_t n) {
    return dispatch([&] {
        q->parallel_for(sycl::nd_range<1>(4*256,256),[=](sycl::nd_item<1> it) {
            const unsigned stream=it.get_group_linear_id(), lane=it.get_local_linear_id();
            float sum=0;
            for (unsigned c=lane; c<2048; c+=256) {
                unsigned i=stream*2048+c;
                sum+=float(bf16(float(key[i])*float(query[i])));
            }
            sum=sycl::reduce_over_group(it.get_group(),sum,sycl::plus<float>());
            float scaled=float(bf16(float(bf16(sum))*(1.f/45.25483399593904f)));
            bf16 root=bf16(sycl::sqrt(sycl::max(sycl::fabs(scaled),float(bf16(1.e-6f)))));
            bf16 signed_root=scaled==0 ? bf16(0.f) : bf16(sycl::copysign(float(root),scaled));
            float gate=float(sigmoid_lut[sycl::bit_cast<uint16_t>(signed_root)]);
            for (unsigned c=lane; c<2048; c+=256) gated[stream*2048+c]=bf16(gate*float(value[c]));
        });
    },err,n);
}

extern "C" int qwen4_ple_conv_add(sycl::queue *q, const bf16 *normed, bf16 *history,
        const bf16 *weight, const bf16 *silu_lut, const bf16 *gated, const bf16 *x, bf16 *out,
        char *err, size_t n) {
    return dispatch([&] {
        q->parallel_for(sycl::range<1>(8192),[=](sycl::id<1> id) {
            const unsigned c=id[0];
            bf16 *state=history+c*9;
            float sum=0;
            for (unsigned k=0; k<3; ++k)
                sum=sycl::fma(float(state[k*3]),float(weight[c*4+k]),sum);
            sum=sycl::fma(float(normed[c]),float(weight[c*4+3]),sum);
            for (unsigned k=0; k<8; ++k) state[k]=state[k+1];
            state[8]=normed[c];
            const bf16 activated=silu_lut[sycl::bit_cast<uint16_t>(bf16(sum))];
            const bf16 delta=bf16(float(gated[c])+float(activated));
            out[c]=bf16(float(x[c])+float(delta));
        });
    },err,n);
}

// Two to four consecutive positions of one request (speculative verification): each row with the arithmetic of
// qwen4_ple_gate on that row alone.
extern "C" int qwen4_ple_gate_rows(sycl::queue *q, const bf16 *key, const bf16 *query, const bf16 *value,
        const bf16 *sigmoid_lut, bf16 *gated, size_t tokens, char *err, size_t n) {
    return dispatch([&] {
        q->parallel_for(sycl::nd_range<1>(tokens*4*256,256),[=](sycl::nd_item<1> it) {
            const unsigned job=it.get_group_linear_id(), lane=it.get_local_linear_id();
            const unsigned token=job/4, stream=job%4;
            float sum=0;
            for (unsigned c=lane; c<2048; c+=256) {
                unsigned i=token*8192+stream*2048+c;
                sum+=float(bf16(float(key[i])*float(query[i])));
            }
            sum=sycl::reduce_over_group(it.get_group(),sum,sycl::plus<float>());
            float scaled=float(bf16(float(bf16(sum))*(1.f/45.25483399593904f)));
            bf16 root=bf16(sycl::sqrt(sycl::max(sycl::fabs(scaled),float(bf16(1.e-6f)))));
            bf16 signed_root=scaled==0 ? bf16(0.f) : bf16(sycl::copysign(float(root),scaled));
            float gate=float(sigmoid_lut[sycl::bit_cast<uint16_t>(signed_root)]);
            for (unsigned c=lane; c<2048; c+=256)
                gated[token*8192+stream*2048+c]=bf16(gate*float(value[token*2048+c]));
        });
    },err,n);
}

// The rows in order, each as qwen4_ple_conv_add: a row's window holds the rows before it.
extern "C" int qwen4_ple_conv_add_rows(sycl::queue *q, const bf16 *normed, bf16 *history,
        const bf16 *weight, const bf16 *silu_lut, const bf16 *gated, const bf16 *x, bf16 *out,
        size_t tokens, char *err, size_t n) {
    return dispatch([&] {
        q->parallel_for(sycl::range<1>(8192),[=](sycl::id<1> id) {
            const unsigned c=id[0];
            bf16 *state=history+c*9;
            for (unsigned t=0; t<tokens; ++t) {
                const unsigned i=t*8192+c;
                float sum=0;
                for (unsigned k=0; k<3; ++k)
                    sum=sycl::fma(float(state[k*3]),float(weight[c*4+k]),sum);
                sum=sycl::fma(float(normed[i]),float(weight[c*4+3]),sum);
                for (unsigned k=0; k<8; ++k) state[k]=state[k+1];
                state[8]=normed[i];
                const bf16 activated=silu_lut[sycl::bit_cast<uint16_t>(bf16(sum))];
                const bf16 delta=bf16(float(gated[i])+float(activated));
                out[i]=bf16(float(x[i])+float(delta));
            }
        });
    },err,n);
}

extern "C" int qwen4_host_input_supported(sycl::queue *q, const void *host) {
    return sycl::get_pointer_type(host,q->get_context())==sycl::usm::alloc::host;
}

extern "C" int qwen4_read_host_input(sycl::queue *q, bf16 *x, bf16 *ple, int64_t *pos,
        const bf16 *host, char *err, size_t n) {
    return dispatch([&] {
        q->parallel_for(sycl::range<1>(256),[=](sycl::id<1> id) {
            using Vec=sycl::vec<bf16,8>;
            const unsigned i=id[0];
            auto token=reinterpret_cast<const Vec*>(host)[i];
            reinterpret_cast<Vec*>(ple)[i]=reinterpret_cast<const Vec*>(host+2048)[i];
            for (unsigned stream=0; stream<4; ++stream) reinterpret_cast<Vec*>(x)[stream*256+i]=token;
            if (!i) *pos=*reinterpret_cast<const int64_t*>(host+4096);
        });
    },err,n);
}

extern "C" int qwen4_read_draft_embeddings(sycl::queue *q, bf16 *out, const int64_t *ids,
        const bf16 *host, char *err, size_t n) {
    return dispatch([&] {
        q->parallel_for(sycl::range<1>(512),[=](sycl::id<1> id) {
            using Vec=sycl::vec<bf16,8>;
            const unsigned i=id[0], row=i/256;
            const size_t token=static_cast<size_t>(ids[row]);
            reinterpret_cast<Vec*>(out)[i]=reinterpret_cast<const Vec*>(host)[token*256+i%256];
        });
    },err,n);
}

extern "C" int qwen4_conv_step(sycl::queue *q, const bf16 *input, bf16 *state, const bf16 *weight,
                               bf16 *out, char *error, size_t n) {
    return dispatch([&] {
        q->parallel_for(sycl::range<1>(8192), [=](sycl::id<1> id) {
            const size_t h = id[0], row = h * 4;
            float sum = 0;
            for (size_t i = 0; i < 3; ++i) {
                const bf16 v = state[row + i + 1];
                state[row + i] = v;
                sum = sycl::fma(float(v), float(weight[row+i]), sum);
            }
            state[row+3] = input[h];
            sum = float(bf16(sycl::fma(float(input[h]), float(weight[row+3]), sum)));
            out[h] = bf16(sum * sigmoid(sum));
        });
    }, error, n);
}

// gate_stride: elements between gate rows (the gate may be columns of a wider projection).
static int prompt_delta_norm(sycl::queue *q, const bf16 *value, const bf16 *gate, const bf16 *weight, bf16 *out,
                             float eps, size_t tokens, size_t gate_stride, char *error, size_t n) {
    return dispatch([&] {
        q->parallel_for(sycl::nd_range<1>(tokens * 32 * 128, 128), [=](sycl::nd_item<1> it) {
            const size_t i = it.get_global_linear_id();
            const float v = float(value[i]), z = float(gate[i / 4096 * gate_stride + i % 4096]);
            const float sum = sycl::reduce_over_group(it.get_group(), v * v, sycl::plus<float>());
            const bf16 norm = bf16(v * sycl::rsqrt(sum / 128.f + eps));
            const bf16 scaled = bf16(float(norm) * float(weight[i % 128]));
            out[i] = bf16(float(scaled) * sigmoid(z));
        });
    }, error, n);
}

extern "C" int qwen4_prompt_delta_norm(sycl::queue *q, const bf16 *value, const bf16 *gate,
                                const bf16 *weight, bf16 *out, float eps, size_t tokens, char *error, size_t n) {
    return prompt_delta_norm(q, value, gate, weight, out, eps, tokens, 4096, error, n);
}

extern "C" int qwen4_prompt_delta_norm_strided(sycl::queue *q, const bf16 *value, const bf16 *gate,
        const bf16 *weight, bf16 *out, float eps, size_t tokens, size_t gate_stride, char *error, size_t n) {
    return prompt_delta_norm(q, value, gate, weight, out, eps, tokens, gate_stride, error, n);
}

extern "C" int qwen4_delta_norm(sycl::queue *q, const bf16 *value, const bf16 *gate,
                                const bf16 *weight, bf16 *out, float eps, char *error, size_t n) {
    return dispatch([&] {
        q->parallel_for(sycl::nd_range<1>(32 * 128, 128), [=](sycl::nd_item<1> it) {
            const size_t i = it.get_global_linear_id();
            const float v = float(value[i]), z = float(gate[i]);
            const float sum = sycl::reduce_over_group(it.get_group(), v * v, sycl::plus<float>());
            const bf16 norm = bf16(v * sycl::rsqrt(sum / 128.f + eps));
            const bf16 scaled = bf16(float(norm) * float(weight[i % 128]));
            out[i] = bf16(float(scaled) * sigmoid(z));
        });
    }, error, n);
}

// Keep the BF16 rounding points of the four-way hyper-connection.
extern "C" int qwen4_hc_combine(sycl::queue *q, const bf16 *norm, const bf16 *projected, bf16 *out,
                                size_t tokens, char *error, size_t n) {
    return dispatch([&] {
        // Four adjacent channels per work-item, loaded as one vector; the same arithmetic per channel.
        using Vec = sycl::vec<bf16,4>;
        q->parallel_for(sycl::range<1>(tokens * 512), [=](sycl::id<1> id) {
            const size_t t = id[0] / 512, h = id[0] % 512 * 4;
            float sum[4] = {};
            for (size_t stream = 0; stream < 4; ++stream) {
                const size_t i = (t * 4 + stream) * 2048 + h;
                const Vec a = *reinterpret_cast<const Vec*>(norm + i);
                const Vec b = *reinterpret_cast<const Vec*>(projected + i);
                for (int j = 0; j < 4; ++j)
                    sum[j] += float(bf16(float(a[j]) * float(bf16(sigmoid(float(b[j]))))));
            }
            Vec result;
            for (int j = 0; j < 4; ++j) result[j] = bf16(sum[j] * .25f);
            *reinterpret_cast<Vec*>(out + t * 2048 + h) = result;
        });
    }, error, n);
}

// Match the XPU FP32 mean's order: four independent accumulators per lane,
// high/low folds down to 32 lanes, then a neighboring-pair tree.
template<bool AddResidual, unsigned FixedWidth = 0>
static int hc_norm(sycl::queue *q, const bf16 *x, const bf16 *weight, bf16 *out,
                   const bf16 *value, const bf16 *inject, bf16 *combined,
                   float eps, size_t tokens, char *error, size_t n) {
    return dispatch([&] {
        size_t width = FixedWidth;
        if constexpr (FixedWidth == 0) {
            size_t rows = 1;
            while (rows < 32 && rows * 2 <= tokens * 4) rows *= 2;
            width = 1024 / rows;
        }
        q->submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> partial(width, h);
            h.parallel_for(sycl::nd_range<1>(tokens * 4 * width, width), [=](sycl::nd_item<1> it)
                    [[sycl::reqd_sub_group_size(32)]] {
                const size_t base = it.get_group_linear_id() * 2048, lane = it.get_local_linear_id();
                float gate = 0;
                if constexpr (AddResidual)
                    gate = 2.f * float(bf16(sigmoid(float(inject[base / 2048]) * .25f)));
                // Each lane's four adjacent values are loaded and stored as one vector.
                using Vec = sycl::vec<bf16,4>;
                float sum[4] = {};
                for (size_t i = lane * 4; i < 2048; i += width * 4) {
                    const Vec input = *reinterpret_cast<const Vec*>(x + base + i);
                    Vec delta, next;
                    if constexpr (AddResidual)
                        delta = *reinterpret_cast<const Vec*>(value + base / 8192 * 2048 + i);
                    for (size_t j = 0; j < 4; ++j) {
                        float v = float(input[j]);
                        if constexpr (AddResidual) {
                            const bf16 product = bf16(float(delta[j]) * gate);
                            next[j] = bf16(v + float(product));
                            v = float(next[j]);
                        }
                        sum[j] += v * v;
                    }
                    if constexpr (AddResidual)
                        *reinterpret_cast<Vec*>(combined + base + i) = next;
                }
                float v = ((sum[0] + sum[1]) + sum[2]) + sum[3];
                partial[lane] = v;
                for (size_t off = width / 2; off >= 32; off /= 2) {
                    it.barrier(sycl::access::fence_space::local_space);
                    if (lane < off) {
                        v += partial[lane + off];
                        partial[lane] = v;
                    }
                }
                if (lane < 32) {
                    auto sg = it.get_sub_group();
                    for (int shift = 1; shift < 32; shift *= 2)
                        v += sycl::shift_group_left(sg, v, shift);
                    if (lane == 0) partial[0] = sycl::rsqrt(v / 2048.f + eps);
                }
                it.barrier(sycl::access::fence_space::local_space);
                const float inv = partial[0];
                const bf16 *src = AddResidual ? combined : x;
                for (size_t i = lane*4; i < 2048; i += width*4) {
                    const Vec held = *reinterpret_cast<const Vec*>(src + base + i);
                    const Vec w = *reinterpret_cast<const Vec*>(weight + (base + i) % 8192);
                    Vec normalized;
                    for (size_t j = 0; j < 4; ++j)
                        normalized[j] = bf16((float(held[j]) * inv) * (1.f + float(w[j])));
                    *reinterpret_cast<Vec*>(out + base + i) = normalized;
                }
            });
        });
    }, error, n);
}

extern "C" int qwen4_hc_norm(sycl::queue *q, const bf16 *x, const bf16 *weight,
                             bf16 *out, float eps, size_t tokens, char *error, size_t n) {
    return hc_norm<false>(q, x, weight, out, nullptr, nullptr, nullptr, eps, tokens, error, n);
}

// Any number of rows, each with the single-row path's 256-lane reduction.
extern "C" int qwen4_hc_norm_rows(sycl::queue *q, const bf16 *x, const bf16 *weight,
                                  bf16 *out, float eps, size_t tokens, char *error, size_t n) {
    return hc_norm<false,256>(q, x, weight, out, nullptr, nullptr, nullptr, eps, tokens, error, n);
}

extern "C" int qwen4_hc_norm_pair(sycl::queue *q, const bf16 *x, const bf16 *weight,
                                  bf16 *out, float eps, char *error, size_t n) {
    // Use the same 256-lane reduction for each token as the single-row path.
    return hc_norm<false,256>(q, x, weight, out, nullptr, nullptr, nullptr, eps, 2, error, n);
}

// At one token the reference uses 256 lanes, each holding two groups
// of four adjacent BF16 values. Retain both groups across the RMS reduction.
static int residual_norm_decode(sycl::queue *q, const bf16 *x, const bf16 *weight,
        bf16 *out, const bf16 *value, const bf16 *inject, bf16 *combined,
        float eps, size_t tokens, char *error, size_t n) {
    using Vec = sycl::vec<bf16,4>;
    return dispatch([&] {
        q->submit([&](sycl::handler &h) {
            sycl::local_accessor<float,1> partial(256,h);
            h.parallel_for(sycl::nd_range<1>(tokens*4*256,256), [=](sycl::nd_item<1> it)
                    [[sycl::reqd_sub_group_size(32)]] {
                const unsigned job=it.get_group_linear_id(), lane=it.get_local_linear_id();
                const unsigned token=job/4, stream=job%4, base=job*2048;
                const float gate=2.f*float(bf16(sigmoid(float(inject[job])*.25f)));
                Vec held[2];
                float squares[4] = {};
                for (unsigned half=0; half<2; ++half) {
                    unsigned channel = (half*256+lane)*4, offset = base+channel;
                    auto input = *reinterpret_cast<const Vec*>(x+offset);
                    auto delta = *reinterpret_cast<const Vec*>(value+token*2048+channel);
                    for (unsigned j=0; j<4; ++j) {
                        const bf16 product = bf16(float(delta[j])*gate);
                        const bf16 next = bf16(float(input[j])+float(product));
                        held[half][j] = next;
                        squares[j] += float(next)*float(next);
                    }
                    *reinterpret_cast<Vec*>(combined+offset) = held[half];
                }
                partial[lane] = ((squares[0]+squares[1])+squares[2])+squares[3];
                it.barrier(sycl::access::fence_space::local_space);
                if (lane < 32) {
                    // Fold 256 -> 128 -> 64 -> 32 in the reference order.
                    float low = (partial[lane]+partial[lane+128])+(partial[lane+64]+partial[lane+192]);
                    float high = (partial[lane+32]+partial[lane+160])+(partial[lane+96]+partial[lane+224]);
                    float sum = low+high;
                    for (unsigned shift=1; shift<32; shift*=2)
                        sum += sycl::shift_group_left(it.get_sub_group(),sum,shift);
                    if (!lane) partial[0] = sycl::rsqrt(sum/2048.f+eps);
                }
                it.barrier(sycl::access::fence_space::local_space);
                const float inv = partial[0];
                for (unsigned half=0; half<2; ++half) {
                    const unsigned channel=(half*256+lane)*4;
                    auto w = *reinterpret_cast<const Vec*>(weight+stream*2048+channel);
                    Vec normalized;
                    for (unsigned j=0; j<4; ++j)
                        normalized[j] = bf16((float(held[half][j])*inv)*(1.f+float(w[j])));
                    *reinterpret_cast<Vec*>(out+base+channel) = normalized;
                }
            });
        });
    },error,n);
}

extern "C" int qwen4_residual_norm(sycl::queue *q, const bf16 *x, const bf16 *weight,
        bf16 *out, const bf16 *value, const bf16 *inject, bf16 *combined,
        float eps, size_t tokens, char *error, size_t n) {
    if (tokens == 1) return residual_norm_decode(q,x,weight,out,value,inject,combined,eps,1,error,n);
    return hc_norm<true>(q, x, weight, out, value, inject, combined, eps, tokens, error, n);
}

extern "C" int qwen4_residual_norm_decode_batch(sycl::queue *q, const bf16 *x, const bf16 *weight,
        bf16 *out, const bf16 *value, const bf16 *inject, bf16 *combined,
        float eps, size_t tokens, char *error, size_t n) {
    return residual_norm_decode(q,x,weight,out,value,inject,combined,eps,tokens,error,n);
}

extern "C" int qwen4_hc_norm_decode_batch(sycl::queue *q, const bf16 *x, const bf16 *weight,
        bf16 *out, float eps, size_t tokens, char *error, size_t n) {
    return hc_norm<false,256>(q,x,weight,out,nullptr,nullptr,nullptr,eps,tokens,error,n);
}

// Fixed Qwen4 routing width. Positive FP32 probabilities sort by their bits.
// The low byte preserves ascending expert index for equal probabilities.
static inline void store_top8(sycl::sub_group sg, uint64_t (&available)[16], unsigned lane, size_t t,
                              bool normalize, int64_t *ids, float *weights) {
    float top[8], sum = 0.f;
    for (size_t k = 0; k < 8; ++k) {
        uint64_t best = 0;
        for (auto v : available) best = sycl::max(best, v);
        best = sycl::reduce_over_group(sg, best, sycl::maximum<uint64_t>());
        const size_t e = 255 - (best & 255u);
        if ((e % 16) == lane) available[e / 16] = 0;
        top[k] = sycl::bit_cast<float>(uint32_t(best >> 8));
        sum += top[k];
        if (lane == 0) ids[t * 8 + k] = e;
    }
    if (lane < 8)
        weights[t * 8 + lane] = float(bf16(normalize ? top[lane] / sum : top[lane]));
}

// Each token uses one group. Produce the shared SwiGLU operand alongside
// routing, preserving the BF16 SiLU and product rounding boundaries.
template<bool SharedGate, bool Activate=true, typename Weight=float, typename Logit=bf16, unsigned GateRows=1>
static int route_and_activate(sycl::queue *q, const Logit *logits, const uint16_t *gate,
        const bf16 *up, const bf16 *silu_lut, int64_t *ids, Weight *weights, bf16 *active,
        const bf16 *x, const bf16 *gate_weight, bf16 *gate_out,
        size_t tokens, size_t router_pitch, size_t gate_pitch, size_t up_pitch, int normalize,
        char *err, size_t n) {
    return dispatch([&] {
        q->submit([&](sycl::handler &h) {
            sycl::local_accessor<uint64_t,1> sorted(8*16,h);
            h.parallel_for(sycl::nd_range<1>((tokens+(SharedGate ? (GateRows ? GateRows : tokens) : 0))*256,256), [=](sycl::nd_item<1> it)
                    [[sycl::reqd_sub_group_size(16)]] {
                unsigned t=it.get_group_linear_id(), lane=it.get_local_linear_id();
                if constexpr (SharedGate) {
                    if (GateRows == 1 ? t == tokens : t >= tokens) {
                        using Vec = sycl::vec<bf16,8>;
                        const unsigned row = GateRows == 1 ? 0 : t-tokens;
                        auto a = reinterpret_cast<const Vec*>(x)[row*256+lane];
                        auto w = reinterpret_cast<const Vec*>(gate_weight)[lane];
                        float sum = 0;
                        for (unsigned j=0; j<8; ++j)
                            sum = sycl::fma(float(a[j]),float(w[j]),sum);
                        sum = sycl::reduce_over_group(it.get_group(),sum,sycl::plus<float>());
                        if (!lane) gate_out[row] = bf16(sum);
                        return;
                    }
                }
                if constexpr (Activate)
                    for (unsigned i=lane; i<512; i+=256)
                        active[t*512+i] = bf16(float(silu_lut[gate[t*gate_pitch+i]]) * float(up[t*up_pitch+i]));
                float z=float(logits[t*router_pitch+lane]);
                float maximum=sycl::reduce_over_group(it.get_group(),z,sycl::maximum<float>());
                float e=sycl::exp(z-maximum);
                float total=sycl::reduce_over_group(it.get_group(),e,sycl::plus<float>());
                const auto sg = it.get_sub_group();
                const unsigned rank = sg.get_local_linear_id(), block = sg.get_group_linear_id();
                uint32_t ordered = sycl::bit_cast<uint32_t>(e/total);
                if constexpr (std::is_same_v<Logit,float>) {
                    // Rank the FP32 logits and use probabilities only for mixing.
                    const uint32_t bits = sycl::bit_cast<uint32_t>(z);
                    ordered = (bits << 1) == 0 ? 0x80000000u :
                              (bits & 0x80000000u) ? ~bits : bits ^ 0x80000000u;
                }
                uint64_t key = (uint64_t(ordered) << 8) | (255u-lane);
                // Sort each set of 16 in registers. Only its first eight can win.
                for (unsigned span=2; span<=16; span*=2) {
                    for (unsigned stride=span/2; stride; stride/=2) {
                        uint64_t peer = sycl::permute_group_by_xor(sg,key,stride);
                        bool high = ((rank & span) == 0) == ((rank & stride) == 0);
                        key = high ? sycl::max(key,peer) : sycl::min(key,peer);
                    }
                }
                if (rank < 8) sorted[rank*16+block] = key;
                it.barrier(sycl::access::fence_space::local_space);
                if (block) return;
                // One lane per sorted list. Only the winning list advances.
                unsigned cursor = 0;
                key = sorted[rank];
                float selected = 0.f, sum = 0.f;
                for (unsigned k=0; k<8; ++k) {
                    uint64_t best = sycl::reduce_over_group(sg,key,sycl::maximum<uint64_t>());
                    const unsigned expert = 255u-(best & 255u);
                    float score;
                    if constexpr (std::is_same_v<Logit,float>)
                        score = sycl::exp(logits[t*router_pitch+expert]-maximum)/total;
                    else
                        score = sycl::bit_cast<float>(uint32_t(best >> 8));
                    if (rank == k) {
                        ids[t*8+k] = expert;
                        selected = score;
                    }
                    sum += score;
                    if (k < 7 && best == key) key = sorted[++cursor*16+rank];
                }
                if (rank < 8) weights[t*8+rank] = float(bf16(normalize ? selected/sum : selected));
            });
        });
    },err,n);
}

extern "C" int qwen4_prompt_route(sycl::queue *q, const bf16 *logits, int64_t *ids,
        bf16 *weights, size_t tokens, int normalize, char *err, size_t n) {
    return route_and_activate<false,false>(q,logits,nullptr,nullptr,nullptr,ids,weights,nullptr,
                                           nullptr,nullptr,nullptr,tokens,256,0,0,normalize,err,n);
}

extern "C" int qwen4_route_and_activate(sycl::queue *q, const bf16 *logits, const uint16_t *gate,
        const bf16 *up, const bf16 *silu_lut, int64_t *ids, float *weights, bf16 *active,
        size_t tokens, size_t router_pitch, size_t gate_pitch, size_t up_pitch, int normalize,
        char *err, size_t n) {
    return route_and_activate<false>(q,logits,gate,up,silu_lut,ids,weights,active,nullptr,nullptr,nullptr,
                                     tokens,router_pitch,gate_pitch,up_pitch,normalize,err,n);
}

extern "C" int qwen4_prompt_route_fp32(sycl::queue *q, const float *logits, int64_t *ids,
        bf16 *weights, size_t tokens, int normalize, char *err, size_t n) {
    return route_and_activate<false,false>(q,logits,nullptr,nullptr,nullptr,ids,weights,nullptr,
                                           nullptr,nullptr,nullptr,tokens,256,0,0,normalize,err,n);
}

extern "C" int qwen4_route_and_activate_fp32(sycl::queue *q, const float *logits, const uint16_t *gate,
        const bf16 *up, const bf16 *silu_lut, int64_t *ids, float *weights, bf16 *active,
        size_t tokens, size_t router_pitch, size_t gate_pitch, size_t up_pitch, int normalize,
        char *err, size_t n) {
    return route_and_activate<false>(q,logits,gate,up,silu_lut,ids,weights,active,nullptr,nullptr,nullptr,
                                     tokens,router_pitch,gate_pitch,up_pitch,normalize,err,n);
}

extern "C" int qwen4_route_with_shared_gate(sycl::queue *q, const bf16 *logits, const uint16_t *gate,
        const bf16 *up, const bf16 *silu_lut, int64_t *ids, float *weights, bf16 *active,
        const bf16 *x, const bf16 *gate_weight, bf16 *gate_out,
        size_t tokens, size_t router_pitch, size_t gate_pitch, size_t up_pitch, int normalize,
        char *err, size_t n) {
    if (tokens != 1) {
        std::snprintf(err,n,"combined shared gate requires one token");
        return 1;
    }
    return route_and_activate<true>(q,logits,gate,up,silu_lut,ids,weights,active,x,gate_weight,gate_out,
                                    tokens,router_pitch,gate_pitch,up_pitch,normalize,err,n);
}

extern "C" int qwen4_route_with_shared_gate_pair(sycl::queue *q, const bf16 *logits, const uint16_t *gate,
        const bf16 *up, const bf16 *silu_lut, int64_t *ids, float *weights, bf16 *active,
        const bf16 *x, const bf16 *gate_weight, bf16 *gate_out,
        size_t tokens, size_t router_pitch, size_t gate_pitch, size_t up_pitch, int normalize,
        char *err, size_t n) {
    if (tokens != 2) {
        std::snprintf(err,n,"paired shared gate requires two tokens");
        return 1;
    }
    return route_and_activate<true,true,float,bf16,2>(q,logits,gate,up,silu_lut,ids,weights,active,
            x,gate_weight,gate_out,2,router_pitch,gate_pitch,up_pitch,normalize,err,n);
}

extern "C" int qwen4_route_with_shared_gate_batch(sycl::queue *q, const bf16 *logits, const uint16_t *gate,
        const bf16 *up, const bf16 *silu_lut, int64_t *ids, float *weights, bf16 *active,
        const bf16 *x, const bf16 *gate_weight, bf16 *gate_out,
        size_t tokens, size_t router_pitch, size_t gate_pitch, size_t up_pitch, int normalize,
        char *err, size_t n) {
    return route_and_activate<true,true,float,bf16,0>(q,logits,gate,up,silu_lut,ids,weights,active,
            x,gate_weight,gate_out,tokens,router_pitch,gate_pitch,up_pitch,normalize,err,n);
}

extern "C" int qwen4_top8(sycl::queue *q, const float *prob, int64_t *ids, float *weights,
                          size_t tokens, int normalize, char *error, size_t n) {
    return dispatch([&] {
        q->parallel_for(sycl::nd_range<1>(tokens * 16, 16), [=](sycl::nd_item<1> it)
                [[sycl::reqd_sub_group_size(16)]] {
            const size_t t = it.get_group_linear_id(), lane = it.get_local_linear_id();
            uint64_t available[16];
            for (size_t j = 0; j < 16; ++j) {
                const size_t e = j * 16 + lane;
                const uint32_t bits = sycl::bit_cast<uint32_t>(prob[t * 256 + e]);
                available[j] = (uint64_t(bits) << 8) | (255u - e);
            }
            store_top8(it.get_sub_group(), available, lane, t, normalize, ids, weights);
        });
    }, error, n);
}

// Normalize Q/K per head, rotate their first 64 lanes, and publish K/V to
// the same cache used by decode. prompt_pos contains runtime cache indices.
template<bool KeysOnly, bool Remember=false>
static int prepare_attention(sycl::queue *q, const bf16 *qgate, const bf16 *key,
            const bf16 *value, const bf16 *qw, const bf16 *kw, const bf16 *cosine,
            const bf16 *sine, const int64_t *prompt_pos, bf16 *query, bf16 *keys, bf16 *values,
            size_t tokens, size_t capacity, size_t offset, float eps, char *error, size_t n,
            const bf16 *hidden=nullptr, bf16 *remembered=nullptr) {
    return dispatch([&] {
        constexpr size_t qheads=KeysOnly?0:16, heads=qheads+2;
        q->submit([&](sycl::handler &h) {
            sycl::local_accessor<bf16, 1> normalized(256, h);
            h.parallel_for(sycl::nd_range<1>(tokens * heads * 256, 256), [=](sycl::nd_item<1> it) {
                const size_t t = it.get_group_linear_id() / heads, head = it.get_group_linear_id() % heads;
                const size_t i = it.get_local_linear_id(), pos = KeysOnly ? t : prompt_pos[t];
                if constexpr (Remember) {
                    if (head == 0) {
                        for (size_t element = i; element < 2048; element += 256)
                            remembered[pos * 2048 + element] = hidden[t * 2048 + element];
                    }
                }
                const bool is_key = head >= qheads;
                const size_t kv = (t * 2 + (is_key ? head - qheads : 0)) * 256 + i;
                const float raw = is_key ? float(key[kv]) : float(qgate[(t * 16 + head) * 512 + i]);
                const float sum = sycl::reduce_over_group(it.get_group(), raw * raw, sycl::plus<float>());
                const float scale = 1.f + float(is_key ? kw[i] : qw[i]);
                normalized[i] = bf16((raw * sycl::rsqrt(sum / 256.f + eps)) * scale);
                it.barrier(sycl::access::fence_space::local_space);
                bf16 y = normalized[i];
                if (i < 64) {
                    const float rotated = i < 32 ? -float(normalized[i+32]) : float(normalized[i-32]);
                    const bf16 u = bf16(float(y) * float(cosine[pos * 64 + i]));
                    const bf16 v = bf16(rotated * float(sine[pos * 64 + i]));
                    y = bf16(float(u) + float(v));
                }
                if (is_key) {
                    const size_t dst = ((head-qheads) * capacity + pos + offset) * 256 + i;
                    keys[dst] = y;
                    values[dst] = value[kv];
                } else {
                    query[(head * tokens + t) * 256 + i] = y;
                }
            });
        });
    }, error, n);
}

extern "C" int qwen4_prepare_attention(sycl::queue *q, const bf16 *qgate, const bf16 *key,
            const bf16 *value, const bf16 *qw, const bf16 *kw, const bf16 *cosine,
            const bf16 *sine, const int64_t *prompt_pos, bf16 *query, bf16 *keys, bf16 *values,
            size_t tokens, size_t capacity, float eps, char *error, size_t n) {
    return prepare_attention<false>(q,qgate,key,value,qw,kw,cosine,sine,prompt_pos,
                                    query,keys,values,tokens,capacity,0,eps,error,n);
}

// Store the indexer's input with the dense KV write. The layer projects
// these rows in one batch if a retained session later needs sparse keys.
extern "C" int qwen4_prepare_attention_remember(sycl::queue *q, const bf16 *qgate, const bf16 *key,
            const bf16 *value, const bf16 *qw, const bf16 *kw, const bf16 *cosine,
            const bf16 *sine, const int64_t *prompt_pos, bf16 *query, bf16 *keys, bf16 *values,
            const bf16 *hidden, bf16 *remembered, size_t tokens, size_t capacity,
            float eps, char *error, size_t n) {
    return prepare_attention<false,true>(q,qgate,key,value,qw,kw,cosine,sine,prompt_pos,
                                         query,keys,values,tokens,capacity,0,eps,error,n,hidden,remembered);
}

// The same Q/K preparation, writing K/V as quantized cache rows
// (kv_format.hpp). The BF16 entry points above are unchanged.
template<bool Remember>
static int prepare_attention_rows(sycl::queue *q, const bf16 *qgate, const bf16 *key,
            const bf16 *value, const bf16 *qw, const bf16 *kw, const bf16 *cosine,
            const bf16 *sine, const int64_t *prompt_pos, bf16 *query, uint8_t *keys, uint8_t *values,
            size_t tokens, size_t capacity, int format, float eps, char *error, size_t n,
            const bf16 *hidden=nullptr, bf16 *remembered=nullptr) {
    return dispatch([&] {
        if (!kv::valid(format)) throw std::invalid_argument("unknown KV cache format");
        constexpr size_t qheads=16, heads=qheads+2;
        const size_t row_bytes = kv::row_bytes(format);
        q->submit([&](sycl::handler &h) {
            sycl::local_accessor<bf16, 1> normalized(256, h);
            sycl::local_accessor<float, 1> magnitudes(256, h);
            sycl::local_accessor<uint8_t, 1> codes(256, h);
            h.parallel_for(sycl::nd_range<1>(tokens * heads * 256, 256), [=](sycl::nd_item<1> it) {
                const size_t t = it.get_group_linear_id() / heads, head = it.get_group_linear_id() % heads;
                const size_t i = it.get_local_linear_id(), pos = prompt_pos[t];
                if constexpr (Remember) {
                    if (head == 0) {
                        for (size_t element = i; element < 2048; element += 256)
                            remembered[pos * 2048 + element] = hidden[t * 2048 + element];
                    }
                }
                const bool is_key = head >= qheads;
                const size_t kv_index = (t * 2 + (is_key ? head - qheads : 0)) * 256 + i;
                const float raw = is_key ? float(key[kv_index]) : float(qgate[(t * 16 + head) * 512 + i]);
                const float sum = sycl::reduce_over_group(it.get_group(), raw * raw, sycl::plus<float>());
                const float scale = 1.f + float(is_key ? kw[i] : qw[i]);
                normalized[i] = bf16((raw * sycl::rsqrt(sum / 256.f + eps)) * scale);
                it.barrier(sycl::access::fence_space::local_space);
                bf16 y = normalized[i];
                if (i < 64) {
                    const float rotated = i < 32 ? -float(normalized[i+32]) : float(normalized[i-32]);
                    const bf16 u = bf16(float(y) * float(cosine[pos * 64 + i]));
                    const bf16 v = bf16(rotated * float(sine[pos * 64 + i]));
                    y = bf16(float(u) + float(v));
                }
                if (is_key) {
                    const size_t row = ((head-qheads) * capacity + pos) * row_bytes;
                    kv::store_row(it, i, float(y), format, keys + row, &magnitudes[0], &codes[0]);
                    kv::store_row(it, i, float(value[kv_index]), format, values + row, &magnitudes[0], &codes[0]);
                } else {
                    query[(head * tokens + t) * 256 + i] = y;
                }
            });
        });
    }, error, n);
}

extern "C" int qwen4_prepare_attention_rows(sycl::queue *q, const bf16 *qgate, const bf16 *key,
            const bf16 *value, const bf16 *qw, const bf16 *kw, const bf16 *cosine,
            const bf16 *sine, const int64_t *prompt_pos, bf16 *query, uint8_t *keys, uint8_t *values,
            size_t tokens, size_t capacity, int format, float eps, char *error, size_t n) {
    return prepare_attention_rows<false>(q,qgate,key,value,qw,kw,cosine,sine,prompt_pos,
                                         query,keys,values,tokens,capacity,format,eps,error,n);
}

extern "C" int qwen4_prepare_attention_remember_rows(sycl::queue *q, const bf16 *qgate, const bf16 *key,
            const bf16 *value, const bf16 *qw, const bf16 *kw, const bf16 *cosine,
            const bf16 *sine, const int64_t *prompt_pos, bf16 *query, uint8_t *keys, uint8_t *values,
            const bf16 *hidden, bf16 *remembered, size_t tokens, size_t capacity, int format,
            float eps, char *error, size_t n) {
    return prepare_attention_rows<true>(q,qgate,key,value,qw,kw,cosine,sine,prompt_pos,
                                        query,keys,values,tokens,capacity,format,eps,error,n,hidden,remembered);
}

extern "C" int qwen4_prepare_draft_kv(sycl::queue *q, const bf16 *key,const bf16 *value,
        const bf16 *kw, const bf16 *cosine, const bf16 *sine, bf16 *keys, bf16 *values,
        size_t tokens, size_t capacity, size_t offset, float eps, char *error, size_t n) {
    if (!tokens || offset>capacity || tokens>capacity-offset) {
        std::snprintf(error,n,"invalid draft K/V range");
        return 1;
    }
    return prepare_attention<true>(q,nullptr,key,value,nullptr,kw,cosine,sine,nullptr,
                                   nullptr,keys,values,tokens,capacity,offset,eps,error,n);
}

// Cached QSA after the BF16 query-key product. Each group owns 64 value
// channels of one query head. The four groups share a KV head's cached rows.
extern "C" int qwen4_short_attention_output(sycl::queue *q, const bf16 *dots, const bf16 *values,
        const uint16_t *gate, const bf16 *sigmoid_lut, const int64_t *pos, bf16 *out,
        size_t slots, size_t capacity, float scale, char *error, size_t n) {
    return dispatch([&] {
        if (!slots || slots > 128 || slots > capacity)
            throw std::invalid_argument("short QSA requires at most 128 reachable keys");
        q->submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> probabilities(128,h), partial(256,h);
            h.parallel_for(sycl::nd_range<1>(16*4*256,256), [=](sycl::nd_item<1> it) {
                const unsigned group = it.get_group_linear_id(), head = group / 4;
                const unsigned lane = it.get_local_linear_id(), part = lane / 64;
                const unsigned channel = (group % 4)*64 + lane % 64;
                const unsigned length = sycl::min(size_t(pos[0]+1), slots);
                float logit = lane < length ? float(bf16(float(dots[head*slots+lane])*scale))
                                            : -std::numeric_limits<float>::infinity();
                float maximum = sycl::reduce_over_group(it.get_group(), logit, sycl::maximum<float>());
                float e = sycl::exp(logit-maximum);
                float total = sycl::reduce_over_group(it.get_group(), e, sycl::plus<float>());
                if (lane < length) probabilities[lane] = float(bf16(e/total));
                it.barrier(sycl::access::fence_space::local_space);
                const unsigned chunk = (length+3)/4;
                float sum = 0;
                for (unsigned t=part*chunk; t<sycl::min(length,(part+1)*chunk); ++t)
                    sum = sycl::fma(probabilities[t],float(values[((head/8)*capacity+t)*256+channel]),sum);
                partial[lane] = sum;
                it.barrier(sycl::access::fence_space::local_space);
                if (part == 0) {
                    for (unsigned i=1; i<4; ++i) sum += partial[i*64+lane];
                    out[head*256+channel] = bf16(float(bf16(sum))*float(sigmoid_lut[gate[head*512+channel]]));
                }
            });
        });
    },error,n);
}

// Four injection outputs are too narrow for the general matrix-multiply
// schedule. Split K across subgroups and reduce in FP32 before BF16 storage.
extern "C" int qwen4_hc_projection(sycl::queue *q, const bf16 *x, const bf16 *weight,
                                    bf16 *out, const uint16_t *down, const bf16 *silu_lut, bf16 *low,
                                    size_t tokens, char *err, size_t n) {
    // One group per token reads its input once for all four outputs; each output keeps its
    // own per-lane sums and group reduction.
    return dispatch([&] {
        q->parallel_for(sycl::nd_range<1>(tokens * 256, 256), [=](sycl::nd_item<1> it) {
            const size_t token = it.get_group_linear_id(), lane = it.get_local_linear_id();
            const size_t at = token * 256 + lane;
            low[at] = silu_lut[down[at]];
            float sum[4] = {};
            for (size_t i = lane; i < 8192; i += 256) {
                const float v = float(x[token*8192+i]);
                for (size_t s = 0; s < 4; ++s)
                    sum[s] = sycl::fma(v, float(weight[s*8192+i]), sum[s]);
            }
            for (size_t s = 0; s < 4; ++s) {
                const float total = sycl::reduce_over_group(it.get_group(), sum[s], sycl::plus<float>());
                if (!lane) out[token*4+s] = bf16(total);
            }
        });
    }, err, n);
}

// A fresh prompt has zero history. Write the four inputs needed by the next
// decode step while computing the causal depthwise convolution. Each
// work-item produces up to 16 contiguous positions in one channel; the
// multiply-add order per position is the same as one position at a time.
// stride: elements between input rows (the input may be the leading columns of a wider projection).
static int prompt_conv(sycl::queue *q, const bf16 *input, bf16 *state, const bf16 *weight, bf16 *out,
                       size_t tokens, size_t stride, char *error, size_t n) {
    constexpr size_t channels = 8192, tile = 16;
    return dispatch([&] {
        const size_t groups = (tokens + tile - 1) / tile;
        q->parallel_for(sycl::range<1>(channels * groups), [=](sycl::id<1> id) {
            const size_t channel = id[0] % channels;
            const size_t start = id[0] / channels * tile;
            const size_t end = start + tile < tokens ? start + tile : tokens;
            auto tap = [&](size_t back) {
                return start >= back ? float(input[(start-back)*stride+channel]) : 0.f;
            };
            float a = tap(3), b = tap(2), c = tap(1);
            const float w0 = float(weight[channel*4]), w1 = float(weight[channel*4+1]);
            const float w2 = float(weight[channel*4+2]), w3 = float(weight[channel*4+3]);
            for (size_t row = start; row < end; ++row) {
                const float d = float(input[row*stride+channel]);
                float sum = sycl::fma(a,w0,0.f);
                sum = sycl::fma(b,w1,sum);
                sum = sycl::fma(c,w2,sum);
                sum = sycl::fma(d,w3,sum);
                out[row*channels+channel] = bf16(sum);
                a = b;
                b = c;
                c = d;
            }
            if (end == tokens)
                for (size_t i = 0; i < 4; ++i)
                    state[channel*4+i] = tokens + i >= 4 ? input[(tokens+i-4)*stride+channel] : bf16(0.f);
        });
    }, error, n);
}

extern "C" int qwen4_prompt_conv(sycl::queue *q, const bf16 *input, bf16 *state,
                                const bf16 *weight, bf16 *out, size_t tokens, char *error, size_t n) {
    return prompt_conv(q, input, state, weight, out, tokens, 8192, error, n);
}

extern "C" int qwen4_prompt_conv_strided(sycl::queue *q, const bf16 *input, bf16 *state,
        const bf16 *weight, bf16 *out, size_t tokens, size_t stride, char *error, size_t n) {
    return prompt_conv(q, input, state, weight, out, tokens, stride, error, n);
}


// Continuation reads the three required history taps from the fixed cache.
// Each work-item produces up to 16 contiguous positions in one channel.
static int prompt_conv_resume(sycl::queue *queue, const bf16 *input, const bf16 *history,
        const bf16 *weight, bf16 *out, size_t tokens, size_t stride, char *error, size_t bytes) {
    constexpr size_t channels = 8192, tile = 16;
    return dispatch([&] {
        const size_t groups = (tokens + tile - 1) / tile;
        queue->parallel_for(sycl::range<1>(channels * groups), [=](sycl::id<1> id) {
            const size_t channel = id[0] % channels;
            const size_t start = id[0] / channels * tile;
            const size_t end = start + tile < tokens ? start + tile : tokens;
            float a = start ? float(input[(start-3)*stride+channel]) : float(history[channel*4+1]);
            float b = start ? float(input[(start-2)*stride+channel]) : float(history[channel*4+2]);
            float c = start ? float(input[(start-1)*stride+channel]) : float(history[channel*4+3]);
            const float w0 = float(weight[channel*4]), w1 = float(weight[channel*4+1]);
            const float w2 = float(weight[channel*4+2]), w3 = float(weight[channel*4+3]);
            for (size_t row = start; row < end; ++row) {
                const float d = float(input[row*stride+channel]);
                float sum = sycl::fma(a,w0,0.f);
                sum = sycl::fma(b,w1,sum);
                sum = sycl::fma(c,w2,sum);
                sum = sycl::fma(d,w3,sum);
                out[row*channels+channel] = bf16(sum);
                a = b;
                b = c;
                c = d;
            }
        });
    }, error, bytes);
}

extern "C" int qwen4_prompt_conv_resume(sycl::queue *queue, const bf16 *input, const bf16 *history,
        const bf16 *weight, bf16 *out, size_t tokens, char *error, size_t bytes) {
    return prompt_conv_resume(queue, input, history, weight, out, tokens, 8192, error, bytes);
}

extern "C" int qwen4_prompt_conv_resume_strided(sycl::queue *queue, const bf16 *input, const bf16 *history,
        const bf16 *weight, bf16 *out, size_t tokens, size_t stride, char *error, size_t bytes) {
    return prompt_conv_resume(queue, input, history, weight, out, tokens, stride, error, bytes);
}

// Form both outputs and the committed FP32 state for a zero-state two-row chunk.
extern "C" int qwen4_delta_zero_pair(sycl::queue *q, const float *keys, const float *qk,
        const float *system, const float *pairwise, const float *values, float *out,
        float *state, char *error, size_t bytes) {
    return dispatch([&] {
        q->parallel_for(sycl::range<1>(32*128*128), [=](sycl::id<1> id) {
#pragma clang fp contract(off)
            const unsigned slot=id[0], head=slot/(128*128);
            const unsigned key=(slot/128)%128, column=slot%128;
            const unsigned base=head*256;
            const float carry=pairwise[head*4+2];
            const float first=values[base+column];
            // Match the separate multiply and add in ATen's forward solve.
            const float second=values[base+128+column]-(system[head*4+2]*carry)*first;
            const float old_key=keys[base+key]*carry;
            state[slot]=sycl::fma(keys[base+128+key],second,old_key*first);
            if (!key) {
                out[head*128+column]=qk[head*4]*first;
                out[4096+head*128+column]=sycl::fma(qk[head*4+3],second,qk[head*4+2]*carry*first);
            }
        });
    }, error, bytes);
}
