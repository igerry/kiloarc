// Group-32/128 signed INT8 weights, BF16 input, BF16 DPAS with FP32 accumulation.
// All integer weights are exactly representable in BF16. Scale each group dot
// before merging it with the other input groups.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include "w8_group.hpp"
#include <array>
#include <cstdint>
#include <cstdio>
#include <type_traits>

namespace es = sycl::ext::intel::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;

// Dispatch independent group dots for all sixteen output tiles. Optionally
// compute the four injection rows on spare work-items in this first pass.
template<unsigned Group, bool EarlyInject = false, unsigned Tokens = 1>
static int hc_down(sycl::queue *q, const bf16 *x, const int8_t *weight,
        const bf16 *scales, const bf16 *inject_weight, const bf16 *silu_lut,
        float *dots, bf16 *low, bf16 *inject, char *err, size_t n,
        bool project=true, bool reduce_low=true, bool reduce_inject=true) {
    try {
        constexpr unsigned width = 16, groups = 8192 / Group, tiles = 16, parts = 8;
        constexpr unsigned jobs = tiles * groups;
        constexpr unsigned row_jobs = jobs + (EarlyInject ? 64 : 0);
        constexpr unsigned row_dots = jobs * width + (EarlyInject ? 1024 : 0);
        if (project && Tokens==4 && !EarlyInject) {
            q->parallel_for(sycl::range<1>(jobs),[=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
                const unsigned block=id[0], g=block%groups;
                es::simd<float,4*width> dot=0;
                #pragma unroll
                for (unsigned k=0;k<Group;k+=width) {
                    es::simd<int16_t,256> codes=es::block_load<int8_t,256>(weight+(block*Group+k)*width);
                    es::simd<float,256> values=codes;
                    es::simd<bf16,256> w=values;
                    es::simd<bf16,4*width> a;
                    #pragma unroll
                    for (unsigned t=0;t<4;++t)
                        a.template select<width,1>(t*width)=es::block_load<bf16,width>(x+t*8192+g*Group+k);
                    dot=es::xmx::dpas<8,4,float>(dot,w,a);
                }
                #pragma unroll
                for (unsigned t=0;t<4;++t)
                    es::block_store(dots+t*row_dots+block*width,dot.template select<width,1>(t*width).read());
            });
        } else if (project) q->parallel_for(sycl::range<1>(Tokens * row_jobs), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            unsigned block = id[0], token = 0;
            if constexpr (Tokens > 1) {
                token = block / row_jobs;
                block %= row_jobs;
            }
            const unsigned g = block % groups;
            const bf16 *token_input = x + token * 8192;
            float *token_dots = dots + token * row_dots;
            if constexpr (EarlyInject) {
                if (block >= jobs) {
                    const unsigned row = (block - jobs) / 16, lane = (block - jobs) % 16 * width;
                    es::simd<float,width> sum = 0;
                    for (unsigned k = lane; k < 8192; k += 256) {
                        es::simd<float,width> a = es::block_load<bf16,width>(token_input + k);
                        es::simd<float,width> w = es::block_load<bf16,width>(inject_weight + row * 8192 + k);
                        sum += a * w;
                    }
                    es::block_store(token_dots + jobs * width + row * 256 + lane, sum);
                    return;
                }
            }
            es::simd<float, width> dot = 0;
            #pragma unroll
            for (unsigned k = 0; k < Group; k += width) {
                auto codes = es::block_load<int8_t, 256>(weight + (block * Group + k) * width);
                es::simd<int16_t, 256> integers = codes;
                es::simd<float, 256> values = integers;
                es::simd<bf16, 256> b = values;
                auto a = es::block_load<bf16, width>(token_input + g * Group + k);
                dot = es::xmx::dpas<8, 1, float>(dot, b, a);
            }
            es::block_store(token_dots + block * width, dot);
        });
        if (reduce_low || reduce_inject) q->submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> partial(parts * width, h);
            const unsigned workgroups = (reduce_low ? tiles : 0) + (reduce_inject ? 4 : 0);
            h.parallel_for(sycl::nd_range<1>(Tokens * workgroups * 256, 256), [=](sycl::nd_item<1> it) {
                unsigned tile = it.get_group_linear_id(), token = 0;
                if constexpr (Tokens > 1) {
                    token = tile / workgroups;
                    tile %= workgroups;
                }
                tile += reduce_low ? 0 : tiles;
                const unsigned lane = it.get_local_linear_id();
                const bf16 *token_input = x + token * 8192;
                const float *token_dots = dots + token * row_dots;
                if (tile >= tiles) {
                    unsigned row = tile - tiles;
                    float sum = 0;
                    if constexpr (EarlyInject) {
                        sum = token_dots[jobs * width + row * 256 + lane];
                    } else {
                        for (unsigned i = lane; i < 8192; i += 256)
                            sum = sycl::fma(float(token_input[i]), float(inject_weight[row * 8192 + i]), sum);
                    }
                    sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
                    if (!lane) inject[token * 4 + row] = bf16(sum);
                    return;
                }
                if (lane < parts * width) {
                    float sum = 0;
                    for (unsigned g = lane / width; g < groups; g += parts) {
                        unsigned i = (tile * groups + g) * width + lane % width;
                        sum = sycl::fma(token_dots[i], float(scales[i]), sum);
                    }
                    partial[lane] = sum;
                }
                it.barrier(sycl::access::fence_space::local_space);
                if (lane < width) {
                    float sum = partial[lane];
                    for (unsigned j = 1; j < parts; ++j) sum += partial[j * width + lane];
                    low[token * 256 + tile * width + lane] = silu_lut[sycl::bit_cast<uint16_t>(bf16(sum))];
                }
            });
        });
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(err, n, "%s", ex.what());
        return 1;
    }
}

extern "C" int qwen4_w8_hc_down(sycl::queue *q, const bf16 *x, const int8_t *weight,
        const bf16 *scales, const bf16 *inject_weight, const bf16 *silu_lut,
        float *dots, bf16 *low, bf16 *inject, char *err, size_t n) {
    return hc_down<128>(q,x,weight,scales,inject_weight,silu_lut,dots,low,inject,err,n);
}

extern "C" int qwen4_w8_hc_down_g32(sycl::queue *q, const bf16 *x, const int8_t *weight,
        const bf16 *scales, const bf16 *inject_weight, const bf16 *silu_lut,
        float *dots, bf16 *low, bf16 *inject, char *err, size_t n) {
    return hc_down<32>(q,x,weight,scales,inject_weight,silu_lut,dots,low,inject,err,n);
}

extern "C" int qwen4_w8_hc_down_early_inject(sycl::queue *q, const bf16 *x, const int8_t *weight,
        const bf16 *scales, const bf16 *inject_weight, const bf16 *silu_lut,
        float *dots, bf16 *low, bf16 *inject, char *err, size_t n) {
    return hc_down<32,true>(q,x,weight,scales,inject_weight,silu_lut,dots,low,inject,err,n);
}

extern "C" int qwen4_w8_hc_down_phase(sycl::queue *q, const bf16 *x, const int8_t *weight,
        const bf16 *scales, const bf16 *inject_weight, const bf16 *silu_lut,
        float *dots, bf16 *low, bf16 *inject, size_t phase, char *err, size_t n) {
    return hc_down<32>(q,x,weight,scales,inject_weight,silu_lut,dots,low,inject,err,n,
                       phase==1,phase==2 || phase==3,phase==2 || phase==4);
}

// Stage complete input vectors with coalesced loads. Each lane subsequently
// evaluates its original 32 ordered terms in workgroup memory.
template<unsigned Tokens>
static int hc_down_staged(sycl::queue *q, const bf16 *x, const int8_t *weight,
        const bf16 *scales, const bf16 *inject_weight, const bf16 *silu_lut,
        float *dots, bf16 *low, bf16 *inject, char *err, size_t n) {
    const int status = hc_down<32,false,Tokens>(q,x,weight,scales,inject_weight,silu_lut,dots,low,inject,err,n,true,false,false);
    if (status) return status;
    try {
        q->submit([&](sycl::handler &h) {
            sycl::local_accessor<float,1> scratch(8192,h);
            h.parallel_for(sycl::nd_range<1>(Tokens*20*256,256), [=](sycl::nd_item<1> it) {
                unsigned tile=it.get_group_linear_id(), token=0;
                if constexpr (Tokens > 1) {
                    token=tile/20;
                    tile%=20;
                }
                const unsigned lane=it.get_local_linear_id();
                const bf16 *token_input=x+token*8192;
                const float *token_dots=dots+token*65536;
                float sum=0;
                if (tile>=16) {
                    const unsigned row=tile-16;
                    #pragma unroll
                    for (unsigned j=0; j<4; ++j) {
                        const unsigned k=(j*256+lane)*8;
                        auto a=*reinterpret_cast<const sycl::vec<bf16,8>*>(token_input+k);
                        auto b=*reinterpret_cast<const sycl::vec<bf16,8>*>(inject_weight+row*8192+k);
                        #pragma unroll
                        for (unsigned v=0; v<8; ++v) scratch[k+v]=float(a[v])*float(b[v]);
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    #pragma unroll
                    for (unsigned j=0; j<32; ++j) sum+=scratch[j*256+lane];
                    sum=sycl::reduce_over_group(it.get_group(),sum,sycl::plus<float>());
                    if (!lane) inject[token*4+row]=bf16(sum);
                    return;
                }
                const unsigned base=tile*4096+lane*16;
                auto d=*reinterpret_cast<const sycl::vec<float,16>*>(token_dots+base);
                auto s=*reinterpret_cast<const sycl::vec<bf16,16>*>(scales+base);
                #pragma unroll
                for (unsigned v=0; v<16; ++v) {
                    scratch[lane*16+v]=d[v];
                    scratch[4096+lane*16+v]=float(s[v]);
                }
                it.barrier(sycl::access::fence_space::local_space);
                if (lane<128) {
                    #pragma unroll
                    for (unsigned j=0; j<32; ++j) {
                        const unsigned k=j*128+lane;
                        sum=sycl::fma(scratch[k],scratch[k+4096],sum);
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);
                if (lane<128) scratch[lane]=sum;
                it.barrier(sycl::access::fence_space::local_space);
                if (lane<16) {
                    for (unsigned part=1; part<8; ++part) sum+=scratch[part*16+lane];
                    low[token*256+tile*16+lane]=silu_lut[sycl::bit_cast<uint16_t>(bf16(sum))];
                }
            });
        });
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(err,n,"%s",ex.what());
        return 1;
    }
}

extern "C" int qwen4_w8_hc_down_staged(sycl::queue *q, const bf16 *x, const int8_t *weight,
        const bf16 *scales, const bf16 *inject_weight, const bf16 *silu_lut,
        float *dots, bf16 *low, bf16 *inject, char *err, size_t n) {
    return hc_down_staged<1>(q,x,weight,scales,inject_weight,silu_lut,dots,low,inject,err,n);
}

extern "C" int qwen4_w8_hc_down_staged_pair(sycl::queue *q, const bf16 *x, const int8_t *weight,
        const bf16 *scales, const bf16 *inject_weight, const bf16 *silu_lut,
        float *dots, bf16 *low, bf16 *inject, char *err, size_t n) {
    return hc_down_staged<2>(q,x,weight,scales,inject_weight,silu_lut,dots,low,inject,err,n);
}

extern "C" int qwen4_w8_hc_down_staged_three(sycl::queue *q, const bf16 *x, const int8_t *weight,
        const bf16 *scales, const bf16 *inject_weight, const bf16 *silu_lut,
        float *dots, bf16 *low, bf16 *inject, char *err, size_t n) {
    return hc_down_staged<3>(q,x,weight,scales,inject_weight,silu_lut,dots,low,inject,err,n);
}

extern "C" int qwen4_w8_hc_down_staged_four(sycl::queue *q, const bf16 *x, const int8_t *weight,
        const bf16 *scales, const bf16 *inject_weight, const bf16 *silu_lut,
        float *dots, bf16 *low, bf16 *inject, char *err, size_t n) {
    return hc_down_staged<4>(q,x,weight,scales,inject_weight,silu_lut,dots,low,inject,err,n);
}

// Update four-tap causal convolution state for the sixteen projected channels.
ESIMD_INLINE es::simd<bf16,16> convolve_window(es::simd<bf16,16> input,
        es::simd<bf16,64> &history, es::simd<bf16,64> &kernel, const uint16_t *silu) {
    es::simd<float,16> sum=0;
    #pragma unroll
    for (unsigned tap=0; tap<4; ++tap) {
        es::simd<bf16,16> sample=input;
        if (tap<3) sample=history.select<16,4>(tap+1).read();
        history.select<16,4>(tap)=sample;
        es::simd<float,16> v=sample, w=kernel.select<16,4>(tap).read();
        sum+=v*w;
    }
    es::simd<bf16,16> rounded=sum;
    es::simd<uint32_t,16> offsets=rounded.bit_cast_view<uint16_t>().read();
    auto values=es::gather<uint16_t,16>(silu,offsets*2);
    return values.bit_cast_view<bf16>().read();
}

ESIMD_INLINE es::simd<bf16,16> convolve_tile(es::simd<bf16,16> input, bf16 *state,
        const bf16 *weights, const uint16_t *silu) {
    auto history=es::block_load<bf16,64>(state);
    auto kernel=es::block_load<bf16,64>(weights);
    auto output=convolve_window(input,history,kernel,silu);
    es::block_store(state,history);
    return output;
}

// Journal: the convolution of `tokens` consecutive positions of one request. Each
// channel keeps 3+tokens taps; the first window starts at tap *journal_start.
template<int M, unsigned Group=128, unsigned FixedCols=0, typename Output=bf16, bool Convolve=false, typename Code=int8_t, bool LoopTokens=false, bool PackedA=false, bool Journal=false>
static void submit(sycl::queue &q, const Code *weight, const bf16 *scales, const bf16 *x,
                   Output *out, size_t tokens, size_t rows, size_t cols,
                   bf16 *state=nullptr, const bf16 *conv_weight=nullptr, const uint16_t *silu=nullptr, int64_t *length=nullptr, const uint8_t *accepted=nullptr,
                   std::array<bf16 *,4> request_states={}, std::array<int64_t *,4> request_lengths={},
                   const int64_t *journal_start=nullptr) {
    constexpr unsigned width=16, group=Group;
    const unsigned groups=(FixedCols ? FixedCols : cols)/group;
    const unsigned parts=sycl::min(groups,8u);
    const size_t tiles=rows/width;
    const size_t chunks=(tokens+M-1)/M;
    const size_t strips=LoopTokens ? sycl::min(chunks,sycl::max(size_t(1),size_t(512)/tiles)) : chunks;
    const size_t workgroups=tiles*strips;
    q.parallel_for(sycl::nd_range<1>(workgroups*parts,parts),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        es::slm_init<8*M*width*sizeof(float)>();
        const size_t pg=it.get_group_linear_id();
        const size_t tile=FixedCols ? pg : pg%tiles;
        const unsigned part=it.get_local_linear_id();
        const size_t first=FixedCols ? 0 : pg/tiles;
        // A decode workgroup owns exactly one token tile. Keep its iteration
        // count constant so the compiler can remove the prompt strip loop.
        for (size_t offset=0; offset<(LoopTokens ? chunks-first : 1); offset+=(LoopTokens ? strips : 1)) {
            const size_t token=FixedCols ? 0 : (first+offset)*M;
            es::simd<float,M*width> sum=0;
            for (unsigned g=part; g<groups; g+=parts) {
                const size_t block=tile*groups+g;
                es::simd<float,M*width> group_sum=0;
                if constexpr (FixedCols && M==1) {
                    static_assert(Group == 32);
                    // Each of the eight parts walks every eighth group. Fetch both
                    // DPAS operands of that group in one contiguous read.
                    group_sum = w8::group_dot(weight + block*512, x + g*32);
                } else {
                    #pragma unroll
                    for (unsigned k=0; k<group/width; ++k) {
                        const Code *w=weight+(block*(group/width)+k)*256;
                        es::simd<bf16,256> b;
                        if constexpr (std::is_same_v<Code,bf16>) {
                            b=es::block_load<bf16,256>(w);
                        } else {
                            es::simd<int16_t,256> integers=es::block_load<int8_t,256>(w);
                            es::simd<float,256> values=integers;
                            b=values;
                        }
                        es::simd<bf16,M*width> a;
                        if constexpr (PackedA) {
                            static_assert(M==16 && Group==32);
                            const size_t col=g*group+k*width;
                            #pragma unroll
                            for (unsigned half=0; half<2; ++half)
                                a.template select<8*width,1>(half*8*width)=
                                    es::block_load<bf16,8*width>(x+((token/8+half)*cols+col)*8);
                        } else {
                            #pragma unroll
                            for (unsigned m=0;m<M;++m) {
                                const size_t t = token+m < tokens ? token+m : tokens-1;
                                a.template select<width,1>(m*width)=es::block_load<bf16,width>(x+t*cols+g*group+k*width);
                            }
                        }
                        if constexpr (M <= 8) {
                            group_sum=es::xmx::dpas<8,M,float>(group_sum,b,a);
                        } else {
                            static_assert(M == 16);
                            #pragma unroll
                            for (unsigned half=0; half<2; ++half) {
                                auto acc=group_sum.template select<8*width,1>(half*8*width);
                                auto input=a.template select<8*width,1>(half*8*width).read();
                                acc=es::xmx::dpas<8,8,float>(acc.read(),b,input);
                            }
                        }
                    }
                }
                es::simd<float,width> scale=es::block_load<bf16,width>(scales+block*width);
                #pragma unroll
                for (unsigned m=0;m<M;++m)
                    sum.template select<width,1>(m*width)+=group_sum.template select<width,1>(m*width)*scale;
            }
            es::slm_block_store<float,M*width>(part*M*width*4,sum);
            es::barrier();
            if (!part) {
                for (unsigned j=1;j<parts;++j) sum+=es::slm_block_load<float,M*width>(j*M*width*4);
                es::simd<bf16,64> history, conv_kernel;
                es::simd<uint32_t,width> tap_offsets(0,5*sizeof(uint16_t));
                uint16_t *journal = nullptr;
                const unsigned stride=Journal ? unsigned(tokens)+3 : 5;
                es::simd<uint32_t,width> journal_offsets(0,stride*sizeof(uint16_t));
                if constexpr (Convolve && Journal) {
                    static_assert(M==4 && FixedCols==2048);
                    if (tile<8192/width) {
                        journal=reinterpret_cast<uint16_t *>(state)+tile*width*stride;
                        const unsigned offset=unsigned(*journal_start);
                        #pragma unroll
                        for (unsigned tap=0;tap<4;++tap) {
                            auto bits=es::gather<uint16_t,width>(journal+offset+tap,journal_offsets);
                            history.template select<width,4>(tap)=bits.template bit_cast_view<bf16>().read();
                        }
                        conv_kernel=es::block_load<bf16,64>(conv_weight+tile*width*4);
                    }
                }
                if constexpr (Convolve && M==2) {
                    if (tile<8192/width) {
                        journal=reinterpret_cast<uint16_t *>(state)+tile*width*5;
                        const unsigned offset=*accepted ? 1 : 0;
                        #pragma unroll
                        for (unsigned tap=0;tap<4;++tap) {
                            auto bits=es::gather<uint16_t,width>(journal+offset+tap,tap_offsets);
                            history.template select<width,4>(tap)=bits.template bit_cast_view<bf16>().read();
                        }
                        conv_kernel=es::block_load<bf16,64>(conv_weight+tile*width*4);
                    }
                }
                for (unsigned m=0;m<M && token+m<tokens;++m) {
                    es::simd<Output,width> result=sum.template select<width,1>(m*width).read();
                    if constexpr (Convolve && M==1) {
                        static_assert(FixedCols==2048);
                        if (tile==0) *length+=1;
                        if (tile<8192/width) {
                            size_t offset=tile*width*4;
                            result=convolve_tile(result,state+offset,conv_weight+offset,silu);
                        }
                    } else if constexpr (Convolve && Journal) {
                        if (journal) {
                            result=convolve_window(result,history,conv_kernel,silu);
                            // Journal tap j holds sequence element j+1 of (old window, inputs):
                            // each row adds its oldest retained tap, the last row all four.
                            if (m+1<tokens) {
                                auto tap=history.template select<width,4>(0).read();
                                es::scatter<uint16_t,width>(journal+m,journal_offsets,
                                                            tap.template bit_cast_view<uint16_t>().read());
                            } else {
                                #pragma unroll
                                for (unsigned k=0;k<4;++k) {
                                    auto tap=history.template select<width,4>(k).read();
                                    es::scatter<uint16_t,width>(journal+m+k,journal_offsets,
                                                                tap.template bit_cast_view<uint16_t>().read());
                                }
                            }
                        }
                    } else if constexpr (Convolve && M==4) {
                        static_assert(FixedCols==2048);
                        if (tile==0) *request_lengths[m]+=1;
                        if (tile<8192/width) {
                            const size_t offset=tile*width*4;
                            result=convolve_tile(result,request_states[m]+offset,conv_weight+offset,silu);
                        }
                    } else if constexpr (Convolve && M==2) {
                        if (journal) {
                            result=convolve_window(result,history,conv_kernel,silu);
                            if (m==0) {
                                auto tap=history.template select<width,4>(0).read();
                                es::scatter<uint16_t,width>(journal,tap_offsets,tap.template bit_cast_view<uint16_t>().read());
                            } else {
                                #pragma unroll
                                for (unsigned k=0;k<4;++k) {
                                    auto tap=history.template select<width,4>(k).read();
                                    es::scatter<uint16_t,width>(journal+k+1,tap_offsets,
                                                                tap.template bit_cast_view<uint16_t>().read());
                                }
                            }
                        }
                    }
                    es::block_store(out+(token+m)*rows+tile*width,result);
                }
            }
            // Finish reading every partial before reusing SLM for the next chunk.
            if constexpr (LoopTokens) es::barrier();
        }
    });
}

extern "C" int qwen4_w8_project_conv(sycl::queue *q, const int8_t *w, const bf16 *scale,
        const bf16 *x, bf16 *state, const bf16 *conv_weight, const uint16_t *silu,
        int64_t *length, bf16 *out, char *err, size_t n) {
    try {
        submit<1,32,2048,bf16,true>(*q,w,scale,x,out,1,12352,2048,state,conv_weight,silu,length);
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(err,n,"%s",ex.what());
        return 1;
    }
}

extern "C" int qwen4_w8_project_conv_pair(sycl::queue *q, const int8_t *w, const bf16 *scale,
        const bf16 *x, bf16 *journal, const bf16 *conv_weight, const uint16_t *silu,
        const uint8_t *accepted, bf16 *out, char *err, size_t n) {
    try {
        submit<2,32,2048,bf16,true>(*q,w,scale,x,out,2,12352,2048,journal,conv_weight,silu,nullptr,accepted);
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(err,n,"%s",ex.what());
        return 1;
    }
}

// Two to four consecutive positions of one request. `journal` holds 3+rows taps per
// channel; the window of the first position starts at tap *start.
extern "C" int qwen4_w8_project_conv_rows(sycl::queue *q, const int8_t *w, const bf16 *scale,
        const bf16 *x, bf16 *journal, const bf16 *conv_weight, const uint16_t *silu,
        const int64_t *start, bf16 *out, size_t rows, char *err, size_t n) {
    try {
        if (rows<2 || rows>4)
            throw std::invalid_argument("DeltaNet verification projection needs two to four positions");
        submit<4,32,2048,bf16,true,int8_t,false,false,true>(*q,w,scale,x,out,rows,12352,2048,journal,conv_weight,
                                                        silu,nullptr,nullptr,{},{},start);
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(err,n,"%s",ex.what());
        return 1;
    }
}

extern "C" int qwen4_w8_project_conv_batch(sycl::queue *q, const int8_t *w, const bf16 *scale,
        const bf16 *x, bf16 *const *states, const bf16 *conv_weight, const uint16_t *silu,
        int64_t *const *lengths, bf16 *out, size_t rows, char *err, size_t n) {
    try {
        if (rows<2 || rows>4)
            throw std::invalid_argument("independent DeltaNet projection needs two to four requests");
        std::array<bf16 *,4> request_states{};
        std::array<int64_t *,4> request_lengths{};
        for (unsigned i=0;i<rows;++i) {
            request_states[i]=states[i];
            request_lengths[i]=lengths[i];
        }
        submit<4,32,2048,bf16,true>(*q,w,scale,x,out,rows,12352,2048,nullptr,conv_weight,silu,
                                  nullptr,nullptr,request_states,request_lengths);
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(err,n,"%s",ex.what());
        return 1;
    }
}

// Keep the accumulator precision when ordering vocabulary scores for argmax.
template<unsigned Group>
static int vocab_logits(sycl::queue *q, const int8_t *w, const bf16 *scale,
        const bf16 *x, float *out, size_t tokens, size_t rows, size_t cols, char *err, size_t n) {
    try {
        if (!tokens || !rows || !cols || rows % 16 || cols % Group)
            throw std::invalid_argument("invalid tiled W8 vocabulary projection");
        if constexpr (Group==32) {
            if (tokens==1 && cols==2048) {
                submit<1,32,2048,float>(*q,w,scale,x,out,tokens,rows,cols);
                return 0;
            }
        }
        if (tokens == 1) submit<1,Group>(*q,w,scale,x,out,tokens,rows,cols);
        else if (tokens == 2) submit<2,Group>(*q,w,scale,x,out,tokens,rows,cols);
        else submit<4,Group>(*q,w,scale,x,out,tokens,rows,cols);
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(err,n,"%s",ex.what());
        return 1;
    }
}

extern "C" int qwen4_w8_logits(sycl::queue *q, const int8_t *w, const bf16 *scale,
        const bf16 *x, float *out, size_t tokens, size_t rows, size_t cols, char *err, size_t n) {
    return vocab_logits<128>(q,w,scale,x,out,tokens,rows,cols,err,n);
}

extern "C" int qwen4_w8_logits_g32(sycl::queue *q, const int8_t *w, const bf16 *scale,
        const bf16 *x, float *out, size_t tokens, size_t rows, size_t cols, char *err, size_t n) {
    return vocab_logits<32>(q,w,scale,x,out,tokens,rows,cols,err,n);
}

extern "C" int qwen4_dense_w8_g32(sycl::queue *q, const int8_t *w, const bf16 *scale,
        const bf16 *x, bf16 *out, size_t tokens, size_t rows, size_t cols, char *err, size_t n) {
    try {
        if (!tokens || !rows || !cols || rows % 16 || cols % 32)
            throw std::invalid_argument("invalid group-32 XMX projection");
        if (tokens == 1 && cols == 2048 && (rows == 12352 || rows == 9216 || rows == 1280))
            submit<1,32,2048>(*q,w,scale,x,out,tokens,rows,cols);
        else if (tokens == 1 && rows == 2048 && cols == 4096)
            submit<1,32,4096>(*q,w,scale,x,out,tokens,rows,cols);
        else if (tokens == 1 && rows == 2048 && cols == 512)
            submit<1,32,512>(*q,w,scale,x,out,tokens,rows,cols);
        else if (tokens == 1) submit<1,32>(*q,w,scale,x,out,tokens,rows,cols);
        else if (tokens == 2) submit<2,32>(*q,w,scale,x,out,tokens,rows,cols);
        else if (tokens >= 64) submit<8,32>(*q,w,scale,x,out,tokens,rows,cols);
        else submit<4,32>(*q,w,scale,x,out,tokens,rows,cols);
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(err,n,"%s",ex.what());
        return 1;
    }
}

extern "C" int qwen4_dense_w8_rows16(sycl::queue *q, const int8_t *w, const bf16 *scale,
        const bf16 *x, bf16 *out, size_t tokens, size_t rows, size_t cols, char *err, size_t n) {
    if (tokens < 64) return qwen4_dense_w8_g32(q,w,scale,x,out,tokens,rows,cols,err,n);
    try {
        if (!rows || !cols || rows%16 || cols%32)
            throw std::invalid_argument("invalid group-32 XMX projection");
        submit<16,32,0,bf16,false,int8_t,true>(*q,w,scale,x,out,tokens,rows,cols);
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(err,n,"%s",ex.what());
        return 1;
    }
}

extern "C" int qwen4_dense_w8(sycl::queue *q, const int8_t *w, const bf16 *scale,
        const bf16 *x, bf16 *out, size_t tokens, size_t rows, size_t cols, char *err, size_t n) {
    try {
        if (!tokens || !rows || !cols || cols%128) throw std::invalid_argument("invalid W8A16 projection");
        if (rows%16) {
            // Narrow router/HC gates are stored row-major to avoid padded weight reads.
            q->parallel_for(sycl::nd_range<1>(tokens*rows*128,128),[=](sycl::nd_item<1> it) {
                const size_t t=it.get_group_linear_id()/rows,r=it.get_group_linear_id()%rows;
                const unsigned lane=it.get_local_linear_id();
                float sum=0;
                for (size_t k=lane;k<cols;k+=128)
                    sum+=float(x[t*cols+k])*float(w[r*cols+k])*float(scale[(r*cols+k)/128]);
                sum=sycl::reduce_over_group(it.get_group(),sum,sycl::plus<float>());
                if (!lane) out[t*rows+r]=bf16(sum);
            });
        } else if (tokens==1) submit<1>(*q,w,scale,x,out,tokens,rows,cols);
        else if (tokens==2) submit<2>(*q,w,scale,x,out,tokens,rows,cols);
        else if (tokens >= 64) submit<8>(*q,w,scale,x,out,tokens,rows,cols);
        else submit<4>(*q,w,scale,x,out,tokens,rows,cols);
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(err,n,"%s",ex.what());
        return 1;
    }
}

// X3's packed activation operand has layout [token/8][column/16][8][16].
extern "C" int qwen4_pack_prompt_g32(sycl::queue *q, const bf16 *x, bf16 *packed,
        size_t tokens, size_t cols, char *error, size_t bytes) {
    if (!tokens || !cols || cols%16) return 1;
    try {
        const size_t tiles=cols/256;
        if (cols%256) throw std::invalid_argument("packed prompt requires 256-column tiles");
        q->parallel_for(sycl::range<1>(((tokens+15)/16)*2*tiles),[=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            const size_t t0=(id[0]/tiles)*8, col=(id[0]%tiles)*256;
            es::simd<bf16,8*256> in;
            #pragma unroll
            for (unsigned t=0; t<8; ++t)
                in.select<256,1>(t*256)=es::block_load<bf16,256>(x+(t0+t<tokens ? t0+t : tokens-1)*cols+col);
            #pragma unroll
            for (unsigned k=0; k<16; ++k) {
                es::simd<bf16,128> tile;
                #pragma unroll
                for (unsigned t=0; t<8; ++t)
                    tile.select<16,1>(t*16)=in.select<16,1>(t*256+k*16).read();
                es::block_store(packed+((t0/8)*cols+col+k*16)*8,tile);
            }
        });
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(error,bytes,"%s",ex.what());
        return 1;
    }
}

extern "C" int qwen4_row_loop_packed_x(sycl::queue *q, const int8_t *w, const bf16 *s,
        const bf16 *x, bf16 *out, size_t tokens, size_t rows, size_t cols, char *error, size_t bytes) {
    if (!tokens || !rows || rows%16 || !cols || cols%32) return 1;
    try {
        submit<16,32,0,bf16,false,int8_t,true,true>(*q,w,s,x,out,tokens,rows,cols);
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(error,bytes,"%s",ex.what());
        return 1;
    }
}

// X4. One work-item owns a token chunk and sums its 64 groups in order.
extern "C" int qwen4_packed_x_serial_groups(sycl::queue *q, const int8_t *w, const bf16 *s,
        const bf16 *x, bf16 *out, size_t tokens, size_t rows, size_t cols, char *error, size_t bytes) {
    constexpr unsigned width=16, parts=8, chunk_size=16;
    if (!tokens || !rows || rows%width || !cols || cols%32) return 1;
    try {
        const size_t chunks=(tokens+chunk_size-1)/chunk_size, tiles=rows/width;
        const size_t stripes=sycl::min((chunks+parts-1)/parts,sycl::max(size_t(1),size_t(512)/tiles));
        q->parallel_for(sycl::nd_range<1>(tiles*stripes*parts,parts),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            size_t tile=it.get_group_linear_id()%tiles, stripe=it.get_group_linear_id()/tiles, groups=cols/32;
            for (size_t token=(stripe*parts+it.get_local_linear_id())*chunk_size; token<tokens; token+=stripes*parts*chunk_size) {
                es::simd<float,chunk_size*width> sum=0;
                for (size_t g=0; g<groups; ++g) {
                    size_t block=tile*groups+g;
                    es::simd<float,chunk_size*width> dot=0;
                    #pragma unroll
                    for (unsigned k=0; k<2; ++k) {
                        es::simd<int16_t,256> ints=es::block_load<int8_t,256>(w+(block*2+k)*256);
                        es::simd<float,256> values=ints;
                        es::simd<bf16,256> operand=values;
                        #pragma unroll
                        for (unsigned h=0; h<2; ++h) {
                            auto a=es::block_load<bf16,128>(x+((token/8+h)*cols+g*32+k*width)*8);
                            auto acc=dot.select<128,1>(h*128);
                            acc=es::xmx::dpas<8,8,float>(acc.read(),operand,a);
                        }
                    }
                    es::simd<float,width> scale=es::block_load<bf16,width>(s+block*width);
                    #pragma unroll
                    for (unsigned m=0; m<chunk_size; ++m) sum.select<width,1>(m*width)+=dot.select<width,1>(m*width)*scale;
                }
                #pragma unroll
                for (unsigned m=0; m<chunk_size && token+m<tokens; ++m) {
                    es::simd<bf16,width> value=sum.select<width,1>(m*width).read();
                    es::block_store(out+(token+m)*rows+tile*width,value);
                }
            }
        });
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(error,bytes,"%s",ex.what());
        return 1;
    }
}

// A tiled group-32 W8 weight (W8Linear.pack: per 16-row tile and 32-column group, bytes [k][j][row][e] for column
// k*16+j*2+e) as row-major BF16, bf16(float(code)*float(scale)). Long prompts multiply by it with a BF16 matmul.
extern "C" int qwen4_w8_dequant_g32(sycl::queue *q, const int8_t *w, const bf16 *s, bf16 *out,
        size_t rows, size_t cols, char *error, size_t bytes) {
    if (!rows || rows%16 || !cols || cols%32) return 1;
    try {
        const size_t groups=cols/32;
        q->parallel_for(sycl::range<1>(rows/16*groups),[=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            const size_t block=id[0], tile=block/groups, g=block%groups;
            es::simd<int16_t,512> codes=es::block_load<int8_t,512>(w+block*512);
            es::simd<float,16> scale=es::block_load<bf16,16>(s+block*16);
            #pragma unroll
            for (unsigned r=0; r<16; ++r) {
                es::simd<int16_t,32> row;
                #pragma unroll
                for (unsigned k=0; k<2; ++k) {
                    row.select<8,2>(k*16)=codes.select<8,32>(k*256+r*2);
                    row.select<8,2>(k*16+1)=codes.select<8,32>(k*256+r*2+1);
                }
                es::simd<float,32> values=row;
                values*=float(scale[r]);
                es::simd<bf16,32> rounded=values;
                es::block_store(out+(tile*16+r)*cols+g*32,rounded);
            }
        });
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(error,bytes,"%s",ex.what());
        return 1;
    }
}
