// Prompt DeltaNet recurrence in chunks of 64 tokens (the WY form of the chunked gated delta rule), in FP32 on the
// vector units. Used for prompt pieces of at least 64 rows; shorter pieces keep the token-serial kernel.
//
// Per value head h, with the state S (key x value, 128 x 128) at the start of a chunk, cumulative log decay G_t
// inside the chunk (gamma_t = exp(G_t)), keys k_t, queries q_t, values v_t and beta_t:
//   A[t,s] = beta_t exp(G_t - G_s) k_t.k_s           (s < t)
//   (I + A) W  = diag(beta gamma) K,  (I + A) U0 = diag(beta) V        (forward substitution)
//   U = U0 - W S
//   o_t = gamma_t q_t S + sum_{s<=t} exp(G_t - G_s) (q_t.k_s) U_s
//   S' = gamma_C S + sum_t exp(G_C - G_t) k_t U_t^T
// Inputs as for the token-serial kernel, except the log decay g instead of exp(g).
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>

namespace es = sycl::ext::intel::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;

namespace {
constexpr unsigned D = 128, H = 32, KH = 16, C = 64;

ESIMD_INLINE es::simd<float,16> bf16_row16(const bf16 *p) {
    es::simd<uint16_t,16> raw = es::block_load<uint16_t,16>(reinterpret_cast<const uint16_t*>(p));
    es::simd<uint32_t,16> wide = raw;
    wide <<= 16;
    return wide.bit_cast_view<float>().read();
}

// One work-group of 16 threads per head and chunk, all chunks at once: forms W, U0, P (the masked q.k matrix with
// decay) and G. Keys are transposed into local memory in two halves of 64 rows; the forward substitution goes by
// 16-row blocks, and after a diagonal block is solved the rows below it are updated independently.
static void prepare(sycl::queue *queue, const float *query, const float *key, const bf16 *value,
                     const float *logdecay, const bf16 *beta, float *W, float *U, float *P, float *G,
                     size_t tokens) {
    const size_t chunks = (tokens + C - 1) / C;
    queue->parallel_for(sycl::nd_range<1>(H*chunks*16, 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        constexpr unsigned Aoff = 64*C*4;
        es::slm_init<(64*C + C*C)*sizeof(float)>();
        const unsigned tid = it.get_local_id(0);
        const unsigned group = it.get_group(0), h = group % H, c = group / H, t0 = c*C;
        const unsigned len = tokens - t0 < C ? unsigned(tokens - t0) : C;
        const size_t job = size_t(h)*chunks + c;
        es::simd<float,C> g, b;
        #pragma unroll
        for (unsigned j = 0; j < C; j += 16) {
            es::simd<uint32_t,16> pos(j, 1);
            es::simd_mask<16> live = pos < len;
            es::simd<uint32_t,16> clamped = es::merge(pos, es::simd<uint32_t,16>(len-1), live);
            es::simd<uint32_t,16> index = (clamped + t0) * H + h;
            es::simd<float,16> zero = 0.f;
            g.template select<16,1>(j) = es::merge(es::gather<float,16>(logdecay, index*4), zero, live);
            es::simd<uint16_t,16> raw = es::gather<uint16_t,16>(reinterpret_cast<const uint16_t*>(beta), index*2);
            es::simd<uint32_t,16> wide = raw;
            wide <<= 16;
            es::simd<float,16> bv = wide.bit_cast_view<float>().read();
            b.template select<16,1>(j) = es::merge(bv, zero, live);
        }
        es::simd<float,C> Gs = g;
        #pragma unroll
        for (unsigned j = 1; j < C; ++j)
            Gs.template select<1,1>(j) = Gs.template select<1,1>(j-1) + g.template select<1,1>(j);
        es::simd<float,4*C> kk = 0.f, qk = 0.f;
        const unsigned last_block = tid / 4;
        for (unsigned part = 0; part < 2; ++part) {
            if (part) es::barrier();
            #pragma unroll
            for (unsigned r = 0; r < 4; ++r) {
                const unsigned s = tid*4 + r, at = s < len ? s : len - 1;
                es::simd<float,64> row = es::block_load<float,64>(key + (size_t(t0+at)*KH + h/2)*D + part*64);
                if (s >= len) row = 0.f;
                #pragma unroll
                for (unsigned i = 0; i < 64; i += 16) {
                    es::simd<uint32_t,16> offsets((i*C + s)*4, C*4);
                    es::slm_scatter<float,16>(offsets, row.template select<16,1>(i));
                }
            }
            es::barrier();
            for (unsigned i0 = 0; i0 < 64; i0 += 16) {
                es::simd<float,4*16> ks, qs;
                #pragma unroll
                for (unsigned r = 0; r < 4; ++r) {
                    const unsigned t = tid*4 + r, at = t < len ? t : len - 1;
                    const size_t off = (size_t(t0+at)*KH + h/2)*D + part*64 + i0;
                    ks.template select<16,1>(r*16) = es::block_load<float,16>(key + off);
                    qs.template select<16,1>(r*16) = es::block_load<float,16>(query + off);
                }
                #pragma unroll
                for (unsigned j = 0; j < 16; ++j) {
                    es::simd<float,C> kt = es::slm_block_load<float,C>((i0+j)*C*4);
                    #pragma unroll
                    for (unsigned blk = 0; blk < 4; ++blk) {
                        if (blk <= last_block) {
                            #pragma unroll
                            for (unsigned r = 0; r < 4; ++r) {
                                kk.template select<16,1>(r*C + blk*16) += float(ks[r*16+j]) * kt.template select<16,1>(blk*16);
                                qk.template select<16,1>(r*C + blk*16) += float(qs[r*16+j]) * kt.template select<16,1>(blk*16);
                            }
                        }
                    }
                }
            }
        }
        es::simd<uint32_t,C> sidx(0, 1);
        es::simd<float,C> zero = 0.f;
        #pragma unroll
        for (unsigned r = 0; r < 4; ++r) {
            const unsigned t = tid*4 + r;
            const float Gt = Gs[t], bt = b[t];
            es::simd<float,C> diff = Gt - Gs;
            diff = es::merge(diff, zero, sidx <= t);
            es::simd<float,C> e = es::exp(diff);
            es::simd<float,C> krow = kk.template select<C,1>(r*C), qrow = qk.template select<C,1>(r*C);
            es::simd<float,C> arow = es::merge(krow * e * bt, zero, sidx < t);
            es::simd<float,C> prow = es::merge(qrow * e, zero, sidx <= t);
            es::slm_block_store<float,C>(Aoff + t*C*4, arow);
            es::block_store<float,C>(P + (job*C + t)*C, prow);
        }
        if (tid == 0) es::block_store<float,C>(G + job*C, Gs);
        es::barrier();
        const bool keys = tid < 8;
        const unsigned cb = (tid % 8) * 16;
        es::simd<float,C> eg = es::exp(Gs);
        es::simd<float,C*16> R;
        float *dst = (keys ? W : U) + job*C*D + cb;
        if (keys) {
            #pragma unroll
            for (unsigned t = 0; t < C; ++t) {
                const unsigned at = t < len ? t : len - 1;
                R.template select<16,1>(t*16) = es::block_load<float,16>(key + (size_t(t0+at)*KH + h/2)*D + cb)
                                                 * (float(b[t]) * float(eg[t]));
            }
        } else {
            #pragma unroll
            for (unsigned t = 0; t < C; ++t) {
                const unsigned at = t < len ? t : len - 1;
                R.template select<16,1>(t*16) = bf16_row16(value + (size_t(t0+at)*H + h)*D + cb) * float(b[t]);
            }
        }
        #pragma unroll
        for (unsigned I = 0; I < 4; ++I) {
            #pragma unroll
            for (unsigned a = 1; a < 16; ++a) {
                const unsigned t = I*16 + a;
                es::simd<float,16> arow = es::slm_block_load<float,16>(Aoff + (t*C + I*16)*4);
                #pragma unroll
                for (unsigned j = 0; j < a; ++j)
                    R.template select<16,1>(t*16) -= float(arow[j]) * R.template select<16,1>((I*16+j)*16);
            }
            #pragma unroll
            for (unsigned t = (I+1)*16; t < C; ++t) {
                es::simd<float,16> arow = es::slm_block_load<float,16>(Aoff + (t*C + I*16)*4);
                #pragma unroll
                for (unsigned j = 0; j < 16; ++j)
                    R.template select<16,1>(t*16) -= float(arow[j]) * R.template select<16,1>((I*16+j)*16);
            }
        }
        #pragma unroll
        for (unsigned t = 0; t < C; ++t)
            es::block_store<float,16>(dst + t*D, R.template select<16,1>(t*16));
    });
}

// The chunk-to-chunk state: 64 threads per head, 16 value columns x 16 key rows each. Forms U = U0 - W S from
// partial sums over the eight row blocks in local memory (a quarter chunk at a time), writes U over U0 and the
// state at the start of every chunk (Sc, [chunk][key][value]) for the outputs. Each thread reads its tile of the
// initial state before writing the same tile of the final state, so both may be one buffer.
static void states(sycl::queue *queue, const float *key, const float *W, float *U, const float *G, float *Sc,
                     float *final_state, const float *initial, size_t tokens) {
    const size_t chunks = (tokens + C - 1) / C;
    queue->parallel_for(sycl::nd_range<1>(H*64, 64), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        constexpr unsigned partial = 8*16*D*4;
        es::slm_init<partial + C*D*4>();
        const unsigned tid = it.get_local_id(0), h = it.get_group(0);
        const unsigned cb = (tid % 8) * 16, rb = tid / 8, r0 = rb * 16;
        es::simd<float,16*16> S = 0.f;
        if (initial) {
            #pragma unroll
            for (unsigned i = 0; i < 16; ++i)
                S.template select<16,1>(i*16) = es::block_load<float,16>(initial + (size_t(h)*D + r0 + i)*D + cb);
        }
        for (size_t c = 0; c < chunks; ++c) {
            const size_t job = size_t(h)*chunks + c, t0 = c*C;
            const unsigned len = tokens - t0 < C ? unsigned(tokens - t0) : C;
            #pragma unroll
            for (unsigned i = 0; i < 16; ++i)
                es::block_store<float,16>(Sc + (job*D + r0 + i)*D + cb, S.template select<16,1>(i*16));
            for (unsigned quarter = 0; quarter < 4; ++quarter) {
                #pragma unroll
                for (unsigned tb = 0; tb < 16; tb += 8) {
                    es::simd<float,8*16> acc = 0.f, w;
                    #pragma unroll
                    for (unsigned r = 0; r < 8; ++r)
                        w.template select<16,1>(r*16) = es::block_load<float,16>(W + (job*C + quarter*16 + tb + r)*D + r0);
                    #pragma unroll
                    for (unsigned j = 0; j < 16; ++j)
                        #pragma unroll
                        for (unsigned r = 0; r < 8; ++r)
                            acc.template select<16,1>(r*16) -= float(w[r*16+j]) * S.template select<16,1>(j*16);
                    #pragma unroll
                    for (unsigned r = 0; r < 8; ++r)
                        es::slm_block_store<float,16>(((rb*16 + tb + r)*D + cb)*4, acc.template select<16,1>(r*16));
                }
                es::barrier();
                #pragma unroll
                for (unsigned r = 0; r < 2; ++r) {
                    const unsigned local = rb*2 + r, t = quarter*16 + local;
                    float *row = U + (job*C + t)*D + cb;
                    es::simd<float,16> sum = es::slm_block_load<float,16>(((0*16 + local)*D + cb)*4);
                    #pragma unroll
                    for (unsigned k = 1; k < 8; ++k)
                        sum += es::slm_block_load<float,16>(((k*16 + local)*D + cb)*4);
                    es::simd<float,16> u = es::block_load<float,16>(row) + sum;
                    es::block_store<float,16>(row, u);
                    es::slm_block_store<float,16>(partial + (t*D + cb)*4, u);
                }
                es::barrier();
            }
            es::simd<float,C> Gc = es::block_load<float,C>(G + job*C);
            const float last = Gc[C-1];
            es::simd<float,C> factor = es::exp(last - Gc);
            es::simd<float,16> whole = es::exp(es::simd<float,16>(last));
            S *= float(whole[0]);
            for (unsigned tb = 0; tb < len; tb += 8) {
                es::simd<float,8*16> kt, u;
                #pragma unroll
                for (unsigned r = 0; r < 8; ++r) {
                    const unsigned t = tb + r < len ? tb + r : len - 1;
                    kt.template select<16,1>(r*16) = es::block_load<float,16>(key + ((t0+t)*KH + h/2)*D + r0);
                    u.template select<16,1>(r*16) = es::slm_block_load<float,16>(partial + ((tb+r)*D + cb)*4);
                }
                #pragma unroll
                for (unsigned r = 0; r < 8; ++r) {
                    const float f = factor[tb + r];
                    #pragma unroll
                    for (unsigned i = 0; i < 16; ++i)
                        S.template select<16,1>(i*16) += (float(kt[r*16+i]) * f) * u.template select<16,1>(r*16);
                }
            }
        }
        #pragma unroll
        for (unsigned i = 0; i < 16; ++i)
            es::block_store<float,16>(final_state + (size_t(h)*D + r0 + i)*D + cb, S.template select<16,1>(i*16));
    });
}

// Outputs of all chunks at once: o_t = gamma_t q_t Sc + sum_s P[t,s] U_s; eight threads per head and chunk,
// 16 value columns each.
static void outputs(sycl::queue *queue, const float *query, const float *U, const float *P, const float *G,
                    const float *Sc, bf16 *out, size_t tokens) {
    const size_t chunks = (tokens + C - 1) / C;
    queue->parallel_for(sycl::nd_range<1>(H*chunks*8, 8), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const unsigned tid = it.get_local_id(0), group = it.get_group(0), h = group % H, c = group / H;
        const unsigned cb = tid*16;
        const size_t job = size_t(h)*chunks + c, t0 = size_t(c)*C;
        const unsigned len = tokens - t0 < C ? unsigned(tokens - t0) : C;
        es::simd<float,C*16> acc = 0.f;
        for (unsigned i0 = 0; i0 < D; i0 += 16) {
            es::simd<float,16*16> s;
            #pragma unroll
            for (unsigned j = 0; j < 16; ++j)
                s.template select<16,1>(j*16) = es::block_load<float,16>(Sc + (job*D + i0 + j)*D + cb);
            #pragma unroll
            for (unsigned tb = 0; tb < C; tb += 8) {
                es::simd<float,8*16> qs;
                #pragma unroll
                for (unsigned r = 0; r < 8; ++r) {
                    const unsigned t = tb + r < len ? tb + r : len - 1;
                    qs.template select<16,1>(r*16) = es::block_load<float,16>(query + ((t0+t)*KH + h/2)*D + i0);
                }
                #pragma unroll
                for (unsigned j = 0; j < 16; ++j)
                    #pragma unroll
                    for (unsigned r = 0; r < 8; ++r)
                        acc.template select<16,1>((tb+r)*16) += float(qs[r*16+j]) * s.template select<16,1>(j*16);
            }
        }
        es::simd<float,C> eg = es::exp(es::block_load<float,C>(G + job*C));
        #pragma unroll
        for (unsigned t = 0; t < C; ++t)
            acc.template select<16,1>(t*16) *= float(eg[t]);
        for (unsigned s0 = 0; s0 < C; s0 += 16) {
            es::simd<float,16*16> u;
            #pragma unroll
            for (unsigned j = 0; j < 16; ++j)
                u.template select<16,1>(j*16) = es::block_load<float,16>(U + (job*C + s0 + j)*D + cb);
            #pragma unroll
            for (unsigned tb = 0; tb < C; tb += 8) {
                if (tb + 8 > s0) {
                    es::simd<float,8*16> p;
                    #pragma unroll
                    for (unsigned r = 0; r < 8; ++r)
                        p.template select<16,1>(r*16) = es::block_load<float,16>(P + (job*C + tb + r)*C + s0);
                    #pragma unroll
                    for (unsigned j = 0; j < 16; ++j)
                        #pragma unroll
                        for (unsigned r = 0; r < 8; ++r)
                            acc.template select<16,1>((tb+r)*16) += float(p[r*16+j]) * u.template select<16,1>(j*16);
                }
            }
        }
        #pragma unroll
        for (unsigned t = 0; t < C; ++t) {
            if (t < len) {
                es::simd<bf16,16> o = acc.template select<16,1>(t*16);
                es::block_store<bf16,16>(out + ((t0+t)*H + h)*D + cb, o);
            }
        }
    });
}

inline size_t work_floats(size_t tokens) {
    const size_t chunks = (tokens + C - 1) / C;
    return H*chunks*C*(2*D + C + 1) + H*chunks*D*D;
}
}  // namespace

extern "C" size_t qwen4_delta_chunks_work(size_t tokens) { return work_floats(tokens); }

// work holds qwen4_delta_chunks_work(tokens) floats. initial may be null (zero state) or equal to final_state.
extern "C" int qwen4_delta_chunks(sycl::queue *queue, const float *query, const float *key, const bf16 *value,
                                  const float *logdecay, const bf16 *beta, bf16 *out, float *final_state,
                                  const float *initial, float *work, size_t tokens, char *error, size_t bytes) {
    try {
        if (!tokens) return 0;
        const size_t chunks = (tokens + C - 1) / C, block = H*chunks*C;
        float *W = work, *U = W + block*D, *P = U + block*D, *G = P + block*C, *Sc = G + block;
        prepare(queue, query, key, value, logdecay, beta, W, U, P, G, tokens);
        states(queue, key, W, U, G, Sc, final_state, initial, tokens);
        outputs(queue, query, U, P, G, Sc, out, tokens);
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(error, bytes, "%s", ex.what());
        return 1;
    }
}
