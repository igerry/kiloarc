// Fresh-prompt DeltaNet recurrence; each work-item owns one state column.
// q and k are normalized FP32, q includes the head scale, and decay is exp(g).
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>

namespace es = sycl::ext::intel::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;

template<bool Limited, bool Resume=false, bool Snapshot=false>
static int prompt_rows(sycl::queue *queue, const float *query, const float *key,
                          const bf16 *value, const float *decay, const bf16 *beta,
                          bf16 *out, float *final_state, const int64_t *valid_tokens,
                          size_t tokens, char *error, size_t bytes,
                          const float *initial_state=nullptr, float *first_state=nullptr) {
    constexpr int dim = 128, heads = 32, key_heads = 16;
    try {
        queue->parallel_for(sycl::range<1>(heads * dim), [=](sycl::id<1> item) SYCL_ESIMD_KERNEL {
            const size_t h = item[0] / dim, col = item[0] % dim;
            es::simd<float,dim> state = 0.f;
            if constexpr (Resume) {
                es::simd<uint32_t,16> offsets(0, dim*sizeof(float));
                const float *column = initial_state + h*dim*dim + col;
                for (int i = 0; i < dim; i += 16)
                    state.template select<16,1>(i) = es::gather<float,16>(column+i*dim, offsets);
            }
            size_t length = tokens;
            if constexpr (Limited) {
                const size_t valid = size_t(*valid_tokens);
                length = valid < tokens ? valid : tokens;
            }
            for (size_t t = 0; t < length; ++t) {
                const size_t qk = (t*key_heads+h/2)*dim;
                const size_t hv = t*heads+h;
                auto k = es::block_load<float,dim>(key+qk);
                auto q = es::block_load<float,dim>(query+qk);
                state *= decay[hv];
                float predicted = es::reduce<float>(state*k, std::plus<>());
                float update = (float(value[hv*dim+col])-predicted)*float(beta[hv]);
                state += update*k;
                out[hv*dim+col] = bf16(es::reduce<float>(state*q, std::plus<>()));
                if constexpr (Snapshot) {
                    if (t == 0)
                        for (int i = 0; i < dim; ++i)
                            first_state[(h*dim+i)*dim+col] = state[i];
                }
            }
            if constexpr (Limited)
                for (size_t t = length; t < tokens; ++t)
                    out[(t*heads+h)*dim+col] = bf16(0.f);
            // Cache layout is [head, key, value], as required by cached decode.
            for (int i = 0; i < dim; ++i)
                final_state[(h*dim+i)*dim+col] = state[i];
        });
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(error,bytes,"%s",ex.what());
        return 1;
    }
}

extern "C" int delta_rows(sycl::queue *queue, const float *query, const float *key,
                          const bf16 *value, const float *decay, const bf16 *beta,
                          bf16 *out, float *final_state, size_t tokens, char *error, size_t bytes) {
    return prompt_rows<false>(queue, query, key, value, decay, beta, out, final_state,
                              nullptr, tokens, error, bytes);
}

extern "C" int delta_rows_limited(sycl::queue *queue, const float *query, const float *key,
                                  const bf16 *value, const float *decay, const bf16 *beta,
                                  bf16 *out, float *final_state, const int64_t *valid_tokens,
                                  size_t tokens, char *error, size_t bytes) {
    return prompt_rows<true>(queue, query, key, value, decay, beta, out, final_state,
                             valid_tokens, tokens, error, bytes);
}

extern "C" int delta_rows_resume(sycl::queue *queue, const float *query, const float *key,
                                 const bf16 *value, const float *decay, const bf16 *beta,
                                 bf16 *out, float *final_state, const float *initial_state,
                                 size_t tokens, char *error, size_t bytes) {
    return prompt_rows<false,true>(queue, query, key, value, decay, beta, out, final_state,
                                   nullptr, tokens, error, bytes, initial_state);
}

extern "C" int delta_rows_verify(sycl::queue *queue, const float *query, const float *key,
                                 const bf16 *value, const float *decay, const bf16 *beta,
                                 bf16 *out, float *final_state, const float *initial_state,
                                 float *first_state, size_t tokens, char *error, size_t bytes) {
    if (tokens != 2) {
        std::snprintf(error,bytes,"DeltaNet snapshot requires two positions");
        return 1;
    }
    return prompt_rows<false,true,true>(queue, query, key, value, decay, beta, out, final_state,
                                        nullptr, tokens, error, bytes, initial_state, first_state);
}

// Prepare contiguous recurrence operands directly from four-tap convolution output.
// Log selects the log decay g (for the chunked kernel) instead of exp(g).
template<bool Log>
static int prompt_delta_inputs(sycl::queue *q,const uint16_t *filtered,
        const bf16 *silu,const bf16 *alpha,const bf16 *beta_logits,const bf16 *a_log,
        const bf16 *dt_bias,float *query,float *key,bf16 *value,float *decay,bf16 *beta,
        size_t tokens,char *err,size_t bytes) {
    try {
        q->parallel_for(sycl::nd_range<1>(tokens*32*128,128),[=](sycl::nd_item<1> it) {
            const size_t h=it.get_group_linear_id()%32,t=it.get_group_linear_id()/32;
            const unsigned lane=it.get_local_linear_id();
            const size_t row=t*8192, v=(t*32+h)*128+lane;
            value[v]=silu[filtered[row+4096+h*128+lane]];
            if (h<16) {
                const size_t k=h*128+lane,index=t*2048+k;
                float a=float(silu[filtered[row+k]]), b=float(silu[filtered[row+2048+k]]);
                float aa=sycl::reduce_over_group(it.get_group(),a*a,sycl::plus<float>());
                float bb=sycl::reduce_over_group(it.get_group(),b*b,sycl::plus<float>());
                query[index]=(a*sycl::rsqrt(aa+1.e-6f))*0.08838834764831845f;
                key[index]=b*sycl::rsqrt(bb+1.e-6f);
            }
            if (!lane) {
                const size_t i=t*32+h;
                const float x=float(alpha[i])+float(dt_bias[h]);
                const float sp=x>20.f ? x : sycl::log1p(sycl::exp(x));
                const float g=-sycl::exp(float(a_log[h]))*sp;
                decay[i]=Log ? g : sycl::exp(g);
                beta[i]=bf16(1.f/(1.f+sycl::exp(-float(beta_logits[i]))));
            }
        });
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(err,bytes,"%s",ex.what());
        return 1;
    }
}

extern "C" int qwen4_prompt_delta_inputs(sycl::queue *q,const uint16_t *filtered,
        const bf16 *silu,const bf16 *alpha,const bf16 *beta_logits,const bf16 *a_log,
        const bf16 *dt_bias,float *query,float *key,bf16 *value,float *decay,bf16 *beta,
        size_t tokens,char *err,size_t bytes) {
    return prompt_delta_inputs<false>(q,filtered,silu,alpha,beta_logits,a_log,dt_bias,query,key,value,
                                      decay,beta,tokens,err,bytes);
}

extern "C" int qwen4_prompt_delta_inputs_log(sycl::queue *q,const uint16_t *filtered,
        const bf16 *silu,const bf16 *alpha,const bf16 *beta_logits,const bf16 *a_log,
        const bf16 *dt_bias,float *query,float *key,bf16 *value,float *logdecay,bf16 *beta,
        size_t tokens,char *err,size_t bytes) {
    return prompt_delta_inputs<true>(q,filtered,silu,alpha,beta_logits,a_log,dt_bias,query,key,value,
                                     logdecay,beta,tokens,err,bytes);
}
