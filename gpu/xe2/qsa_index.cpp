// Xe2 QSA index kernels for FP32 scoring and exact cutoff compaction.
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <cstdint>
#include <cstdio>

using bf16 = sycl::ext::oneapi::bfloat16;
namespace es = sycl::ext::intel::esimd;

template<class Launch>
static int submit(Launch launch, char *error, size_t bytes) {
    try {
        launch();
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(error,bytes,"%s",ex.what());
        return 1;
    }
}

template<class Query, class Key>
static int score_groups(sycl::queue *q, const Query *query, const Key *keys, float *scores,
                        size_t groups, char *error, size_t bytes,
                        const int64_t *last=nullptr, size_t budget=0) {
    return submit([&] {
        constexpr size_t lanes=16, subgroups=8, width=128, heads=4;
        q->parallel_for(sycl::nd_range<1>(((groups+subgroups-1)/subgroups)*subgroups*lanes,
                                         subgroups*lanes), [=](sycl::nd_item<1> it)
                                         [[sycl::reqd_sub_group_size(lanes)]] {
            auto sg=it.get_sub_group();
            const size_t group=it.get_global_linear_id()/lanes, lane=sg.get_local_linear_id();
            const size_t complete=last ? (size_t(*last)+1)/4 : groups;
            if (group>=complete || (last && complete<=budget)) return;
            float sum[heads]={};
            for (size_t j=lane; j<width; j+=lanes) {
                float k=float(keys[group*width+j]);
                #pragma unroll
                for (size_t h=0; h<heads; ++h)
                    sum[h]=sycl::fma(float(query[h*width+j]),k,sum[h]);
            }
            float score=0;
            #pragma unroll
            for (size_t h=0; h<heads; ++h)
                score+=sycl::fmax(0.f,sycl::reduce_over_group(sg,sum[h],sycl::plus<float>()));
            if (!lane) scores[group]=score*0.08838834764831845f;
        });
    },error,bytes);
}

extern "C" int qwen4_qsa_score_f32(sycl::queue *q, const float *query, const float *compressed,
                                  float *scores, size_t groups, char *error, size_t bytes) {
    return score_groups(q,query,compressed,scores,groups,error,bytes);
}

extern "C" int qwen4_qsa_score_bf16(sycl::queue *q, const float *query, const bf16 *compressed,
                                   float *scores, size_t groups, char *error, size_t bytes) {
    return score_groups(q,query,compressed,scores,groups,error,bytes);
}

template<size_t lanes=256>
static inline void emit_groups(sycl::nd_item<1> it, const float *scores, float threshold,
                               int64_t *indices, size_t groups, size_t keep, size_t tail) {
    constexpr size_t ratio=4;
    const auto wg=it.get_group();
    const size_t lane=it.get_local_linear_id();
    const size_t stride=(groups+lanes-1)/lanes;
    const size_t begin=lane*stride, end=sycl::min(begin+stride,groups);
    int higher=0, equal=0;
    for (size_t i=begin; i<end; ++i) {
        higher+=scores[i]>threshold;
        equal+=scores[i]==threshold;
    }
    const int remaining=int(keep)-sycl::reduce_over_group(wg,higher,sycl::plus<int>());
    const int prev_equal=sycl::exclusive_scan_over_group(wg,equal,sycl::plus<int>());
    int allowed=sycl::clamp(remaining-prev_equal,0,equal);
    int rank=sycl::exclusive_scan_over_group(wg,higher+allowed,sycl::plus<int>());
    for (size_t i=begin; i<end; ++i) {
        const float s=scores[i];
        const bool tie=(s==threshold && allowed>0);
        if (s>threshold || tie) {
            for (size_t t=0; t<ratio; ++t)
                indices[rank*ratio+t]=int64_t(i*ratio+t);
            ++rank;
            allowed-=tie;
        }
    }
    if (lane<tail) indices[keep*ratio+lane]=int64_t(groups*ratio+lane);
}

// The smaller group ID wins ties, and keys are emitted in physical KV order.
extern "C" int qwen4_qsa_cutoff(sycl::queue *q, const float *scores, const float *cutoff,
                               int64_t *indices, size_t groups, size_t keep, size_t tail,
                               char *error, size_t bytes) {
    return submit([&] {
        if (!groups || !keep || keep>groups || tail>=4)
            throw std::invalid_argument("invalid QSA group count, budget or tail");
        q->parallel_for(sycl::nd_range<1>(256,256),[=](sycl::nd_item<1> it) {
            emit_groups(it,scores,*cutoff,indices,groups,keep,tail);
        });
    },error,bytes);
}

// Exact rank selection for finite, nonnegative FP32 QSA scores. Refine only
// the selected radix bin, then emit the chosen keys in the same workgroup.
// Up to 8,192 groups (32,768 tokens) each lane keeps its scores in registers.
// Longer contexts re-read the scores from memory on every radix pass; both
// variants select the same groups. Above 4,096 groups the work-group has 1,024
// lanes instead of 256 to fill the Xe core; the selection does not depend on it.
constexpr size_t register_groups=8192, wide_groups=4096, max_index_groups=size_t(1)<<22;

template<bool Global, unsigned Lanes>
static int rank_groups_impl(sycl::queue *q, const float *scores, int64_t *indices,
                       size_t max_groups, size_t budget, size_t fixed_tail, char *error, size_t bytes,
                       const int64_t *last, int64_t *selected_last,
                       size_t rows, size_t prefix, size_t output_pitch) {
    return submit([&] {
        constexpr unsigned lanes=Lanes, bins=256, banks=8, max_scores=register_groups;
        if (!max_groups || max_groups>(Global ? max_index_groups : max_scores) || !budget
            || budget>max_groups || fixed_tail>=4)
            throw std::invalid_argument("invalid QSA radix selection dimensions");
        q->submit([&](sycl::handler &h) {
            sycl::local_accessor<unsigned,1> histogram(banks*bins,h), winner(3,h);
            h.parallel_for(sycl::nd_range<1>(rows*lanes,lanes),[=](sycl::nd_item<1> it) {
                using Counter=sycl::atomic_ref<unsigned,sycl::memory_order::relaxed,
                                               sycl::memory_scope::work_group,sycl::access::address_space::local_space>;
                const auto wg=it.get_group();
                const unsigned lane=it.get_local_linear_id(), bank=lane%banks;
                const size_t row=it.get_group_linear_id();
                const size_t length=last ? size_t(last[row])+1 : output_pitch ? prefix+row+1 : max_groups*4+fixed_tail;
                const size_t groups=length/4, tail=length%4, keep=sycl::min(groups,budget);
                auto *selected=indices+row*output_pitch;
                const auto *row_scores=scores+row*max_groups;
                if (selected_last && !lane) selected_last[row]=int64_t(keep*4+tail)-1;
                if (output_pitch)
                    for (size_t slot=keep*4+tail+lane;slot<output_pitch;slot+=lanes) selected[slot]=-1;
                if (keep==groups) {
                    for (size_t slot=lane; slot<length; slot+=lanes) selected[slot]=int64_t(slot);
                    return;
                }
                const unsigned stride=(groups+lanes-1)/lanes, begin=lane*stride;
                const unsigned size=begin<groups ? sycl::min(stride,unsigned(groups)-begin) : 0u;
                unsigned bits[Global ? 1 : max_scores/lanes];
#define KILOARC_BIT(i) (Global ? (sycl::bit_cast<unsigned>(row_scores[begin+(i)]) & 0x7fffffffu) : bits[i])
                unsigned lowest=UINT32_MAX, highest=0;
                for (unsigned i=0; i<size; ++i) {
                    const unsigned value=sycl::bit_cast<unsigned>(row_scores[begin+i]) & 0x7fffffffu;
                    if constexpr (!Global) bits[i]=value;
                    lowest=sycl::min(lowest,value);
                    highest=sycl::max(highest,value);
                }
                const unsigned lo=sycl::reduce_over_group(wg,lowest,sycl::minimum<unsigned>());
                const unsigned hi=sycl::reduce_over_group(wg,highest,sycl::maximum<unsigned>());
                if (lo==hi) {
                    emit_groups<lanes>(it,row_scores,sycl::bit_cast<float>(lo),selected,groups,keep,tail);
                    return;
                }

                int shift=sycl::max(0,24-int(sycl::clz(lo^hi)));
                unsigned mask=shift==24 ? 0u : (~0u << (shift+8));
                unsigned prefix=hi & mask, rank=keep;
                for (;;) {
                    if (lane<bins)
                        for (unsigned b=0; b<banks; ++b) histogram[b*bins+lane]=0;
                    it.barrier(sycl::access::fence_space::local_space);
                    for (unsigned i=0; i<size; ++i) {
                        const unsigned value=KILOARC_BIT(i);
                        if ((value&mask)==prefix)
                            Counter(histogram[bank*bins+((value>>shift)&255u)]).fetch_add(1);
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    const unsigned digit=255u-lane;
                    unsigned count=0;
                    if (lane<bins)
                        for (unsigned b=0; b<banks; ++b) count+=histogram[b*bins+digit];
                    const unsigned above=sycl::exclusive_scan_over_group(wg,count,sycl::plus<unsigned>());
                    if (above<rank && rank<=above+count) {
                        winner[0]=digit;
                        winner[1]=rank-above;
                        winner[2]=count;
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    const unsigned choice=winner[0], in_bin=winner[2];
                    rank=winner[1];
                    mask|=255u<<shift;
                    prefix|=choice<<shift;
                    if (shift==0) break;
                    if (rank==1 || rank==in_bin) {
                        unsigned min_bit=UINT32_MAX,max_bit=0;
                        for (unsigned i=0; i<size; ++i) {
                            const unsigned value=KILOARC_BIT(i);
                            if ((value&mask)==prefix) {
                                min_bit=sycl::min(min_bit,value);
                                max_bit=sycl::max(max_bit,value);
                            }
                        }
                        prefix=rank==1 ? sycl::reduce_over_group(wg,max_bit,sycl::maximum<unsigned>()) :
                                        sycl::reduce_over_group(wg,min_bit,sycl::minimum<unsigned>());
                        break;
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    shift=sycl::max(0,shift-8);
                }
                emit_groups<lanes>(it,row_scores,sycl::bit_cast<float>(prefix),selected,groups,keep,tail);
#undef KILOARC_BIT
            });
        });
    },error,bytes);
}

static int rank_groups(sycl::queue *q, const float *scores, int64_t *indices,
                       size_t max_groups, size_t budget, size_t fixed_tail, char *error, size_t bytes,
                       const int64_t *last=nullptr, int64_t *selected_last=nullptr,
                       size_t rows=1, size_t prefix=0, size_t output_pitch=0) {
    if (max_groups<=wide_groups)
        return rank_groups_impl<false,256>(q,scores,indices,max_groups,budget,fixed_tail,error,bytes,
                                           last,selected_last,rows,prefix,output_pitch);
    if (max_groups<=register_groups)
        return rank_groups_impl<false,1024>(q,scores,indices,max_groups,budget,fixed_tail,error,bytes,
                                            last,selected_last,rows,prefix,output_pitch);
    return rank_groups_impl<true,1024>(q,scores,indices,max_groups,budget,fixed_tail,error,bytes,
                                       last,selected_last,rows,prefix,output_pitch);
}

extern "C" int qwen4_qsa_radix(sycl::queue *q, const float *scores, int64_t *indices,
                              size_t groups, size_t keep, size_t tail, char *error, size_t bytes) {
    return rank_groups(q,scores,indices,groups,keep,tail,error,bytes);
}

extern "C" int qwen4_qsa_live_index(sycl::queue *q, const bf16 *query, const bf16 *pools,
        const int64_t *last, float *scores, int64_t *indices, int64_t *selected_last,
        size_t groups, size_t keep, char *error, size_t bytes) {
    if (!q->has_property<sycl::property::queue::in_order>() ||
        !groups || groups>max_index_groups || !keep || keep>groups) {
        std::snprintf(error,bytes,"invalid QSA live index dimensions or queue");
        return 1;
    }
    if (score_groups(q,query,pools,scores,groups,error,bytes,last,keep)) return 1;
    return rank_groups(q,scores,indices,groups,keep,0,error,bytes,last,selected_last);
}

// Score consecutive queries together while loading each pooled key once. Each row
// repeats the one-row score arithmetic of score_groups.
template<unsigned Rows>
static int live_index_rows(sycl::queue *q, const bf16 *query, const bf16 *pools,
        const int64_t *last, float *scores, int64_t *indices, int64_t *selected_last,
        size_t groups, size_t keep, char *error, size_t bytes) {
    constexpr size_t lanes=16, subgroups=8, width=128, heads=4, pitch=2051;
    if (!q->has_property<sycl::property::queue::in_order>() ||
        !groups || groups>max_index_groups || keep!=512 || keep>groups) {
        std::snprintf(error,bytes,"invalid QSA row index dimensions or queue");
        return 1;
    }
    if (submit([&] {
        q->parallel_for(sycl::nd_range<1>(((groups+subgroups-1)/subgroups)*subgroups*lanes,
                                         subgroups*lanes), [=](sycl::nd_item<1> it)
                                         [[sycl::reqd_sub_group_size(lanes)]] {
            const auto sg=it.get_sub_group();
            const size_t group=it.get_global_linear_id()/lanes, lane=sg.get_local_linear_id();
            // Rows are consecutive positions: the last row reaches the most groups.
            const size_t final=(size_t(last[Rows-1])+1)/4;
            if (group>=groups || group>=final || final<=keep) return;
            float sum[Rows][heads]={};
            for (size_t j=lane; j<width; j+=lanes) {
                const float key=float(pools[group*width+j]);
                #pragma unroll
                for (size_t row=0; row<Rows; ++row)
                    #pragma unroll
                    for (size_t h=0; h<heads; ++h)
                        sum[row][h]=sycl::fma(float(query[(row*heads+h)*width+j]),key,sum[row][h]);
            }
            #pragma unroll
            for (size_t row=0; row<Rows; ++row) {
                const size_t complete=(size_t(last[row])+1)/4;
                if (group<complete && complete>keep) {
                    float score=0;
                    #pragma unroll
                    for (size_t h=0; h<heads; ++h)
                        score+=sycl::fmax(0.f,sycl::reduce_over_group(sg,sum[row][h],sycl::plus<float>()));
                    if (!lane) scores[row*groups+group]=score*0.08838834764831845f;
                }
            }
        });
    },error,bytes)) return 1;
    return rank_groups(q,scores,indices,groups,keep,0,error,bytes,last,selected_last,Rows,0,pitch);
}

extern "C" int qwen4_qsa_live_index_pair(sycl::queue *q, const bf16 *query, const bf16 *pools,
        const int64_t *last, float *scores, int64_t *indices, int64_t *selected_last,
        size_t groups, size_t keep, char *error, size_t bytes) {
    return live_index_rows<2>(q,query,pools,last,scores,indices,selected_last,groups,keep,error,bytes);
}

// Up to four consecutive rows (verification of several drafts): one score and one
// selection submission, each row selected as qwen4_qsa_live_index selects it.
extern "C" int qwen4_qsa_live_index_n(sycl::queue *q, const bf16 *query, const bf16 *pools,
        const int64_t *last, float *scores, int64_t *indices, int64_t *selected_last,
        size_t groups, size_t keep, size_t rows, char *error, size_t bytes) {
    switch (rows) {
    case 2: return live_index_rows<2>(q,query,pools,last,scores,indices,selected_last,groups,keep,error,bytes);
    case 3: return live_index_rows<3>(q,query,pools,last,scores,indices,selected_last,groups,keep,error,bytes);
    case 4: return live_index_rows<4>(q,query,pools,last,scores,indices,selected_last,groups,keep,error,bytes);
    default:
        std::snprintf(error,bytes,"QSA row index needs two to four rows");
        return 1;
    }
}

// Projected queries contain four heads. Two adjacent queries fill the eight
// DPAS repeats. The four head products reduce in FP32 before stable ranking.
static void prompt_scores(sycl::queue &q, const bf16 *query, const bf16 *keys, bf16 *packed,
                          float *scores, size_t groups, size_t rows) {
    constexpr unsigned width=16, dim=128, heads=4, features=dim/width;
    const size_t tiles=(groups+width-1)/width;
    q.parallel_for(sycl::range<1>(tiles*features),[=](sycl::id<1> index) SYCL_ESIMD_KERNEL {
        const unsigned tile=index[0]/features, part=index[0]%features;
        es::simd<bf16,width*width> vnni=bf16(0.f);
        #pragma unroll
        for (unsigned lane=0;lane<width;++lane) {
            const unsigned key=tile*width+lane;
            if (key<groups) {
                auto row=es::block_load<bf16,width>(keys+key*dim+part*width);
                vnni.template bit_cast_view<uint32_t,width/2,width>()
                    .template select<width/2,1,1,1>(0,lane)=
                    row.template bit_cast_view<uint32_t,width/2,1>();
            }
        }
        es::block_store(packed+index[0]*width*width,vnni);
    });
    q.parallel_for(sycl::range<1>(((rows+1)/2)*tiles),[=](sycl::id<1> index) SYCL_ESIMD_KERNEL {
        const unsigned tile=index[0]%tiles, row=2*(index[0]/tiles);
        es::simd<float,width*2*heads> dot=0.f;
        #pragma unroll
        for (unsigned part=0;part<features;++part) {
            const auto weights=es::block_load<bf16,width*width>(packed+(tile*features+part)*width*width);
            es::simd<bf16,width*2*heads> activations=bf16(0.f);
            #pragma unroll
            for (unsigned h=0;h<2*heads;++h) {
                if (row+h/heads<rows)
                    activations.template select<width,1>(h*width)=
                        es::block_load<bf16,width>(query+((row+h/heads)*heads+h%heads)*dim+part*width);
            }
            dot=es::xmx::dpas<8,2*heads,float>(dot,weights,activations);
        }
        dot=es::max<float>(dot,0.f);
        #pragma unroll
        for (unsigned r=0;r<2;++r) {
            if (row+r<rows) {
                es::simd<float,width> result=dot.template select<width,1>(r*heads*width);
                #pragma unroll
                for (unsigned h=1;h<heads;++h) result+=dot.template select<width,1>((r*heads+h)*width);
                result*=0.08838834764831845f;
                const es::simd<uint32_t,width> lanes(0,1);
                const es::simd<uint32_t,width> positions=tile*width+lanes;
                auto *target=scores+(row+r)*groups;
                if ((tile+1)*width<=groups) es::block_store(target+tile*width,result);
                else es::scatter<float,width>(target,positions*sizeof(float),result,positions<groups);
            }
        }
    });
}

// Match the FP32 ReLU, four-head key-score sum, and scale used before ranking.
extern "C" int qwen4_qsa_prompt_head_reduce(sycl::queue *queue, const float *products, float *scores,
        size_t groups, size_t rows, char *error, size_t bytes) {
    return submit([&] {
        if (!rows || rows>1024 || !groups || groups>max_index_groups)
            throw std::invalid_argument("invalid QSA prompt score dimensions");
        queue->parallel_for(sycl::range<1>(rows*groups),[=](sycl::id<1> it) {
            const unsigned index=it[0], row=index/groups, col=index%groups;
            const float *head=products+row*4*groups+col;
            float total=0.f;
            #pragma unroll
            for (unsigned i=0;i<4;++i) {
                const float value=head[i*groups];
                total+=value<0.f ? 0.f : value;
            }
            scores[index]=total*0.08838834764831845f;
        });
    },error,bytes);
}

extern "C" int qwen4_qsa_prompt_rank(sycl::queue *queue, const float *scores, int64_t *indices,
        size_t groups, size_t rows, size_t prefix, char *error, size_t bytes) {
    constexpr unsigned keep=512, pitch=keep*4+3;
    if (!queue->has_property<sycl::property::queue::in_order>() || !rows || rows>1024 ||
        prefix<keep*4 || prefix+rows>max_index_groups*4 || groups<(prefix+rows)/4 || groups>max_index_groups) {
        std::snprintf(error,bytes,"invalid QSA prompt index dimensions or queue");
        return 1;
    }
    return rank_groups(queue,scores,indices,groups,keep,0,error,bytes,nullptr,nullptr,rows,prefix,pitch);
}

extern "C" int qwen4_qsa_prompt_index(sycl::queue *queue, const bf16 *query, const bf16 *pools,
        bf16 *packed, float *scores, int64_t *indices, size_t groups, size_t rows, size_t prefix,
        char *error, size_t bytes) {
    if (!queue->has_property<sycl::property::queue::in_order>() || !rows || rows>1024 ||
        prefix<2048 || prefix+rows>max_index_groups*4 || groups<(prefix+rows)/4 || groups>max_index_groups) {
        std::snprintf(error,bytes,"invalid QSA prompt index dimensions or queue");
        return 1;
    }
    if (submit([&]{ prompt_scores(*queue,query,pools,packed,scores,groups,rows); },error,bytes)) return 1;
    return qwen4_qsa_prompt_rank(queue,scores,indices,groups,rows,prefix,error,bytes);
}

template<unsigned Rows=1>
static int gather_selected(sycl::queue *q, const bf16 *keys, const bf16 *values,
                           const int64_t *indices, bf16 *selected_keys, bf16 *selected_values,
                           size_t context, size_t count, size_t pitch, char *error, size_t bytes,
                           const int64_t *selected_last=nullptr) {
    return submit([&] {
        constexpr size_t heads=2, width=256;
        if (!count || count>context || pitch<count)
            throw std::invalid_argument("invalid QSA gather dimensions");
        q->parallel_for(sycl::range<1>(Rows*heads*pitch),[=](sycl::id<1> it) SYCL_ESIMD_KERNEL {
            const size_t job=it[0], row=job/(heads*pitch), head=(job/pitch)%heads, slot=job%pitch;
            const size_t dst=job*width;
            const size_t used=selected_last ? size_t(selected_last[row])+1 : count;
            if (slot<used) {
                const size_t src=(head*context+indices[row*pitch+slot])*width;
                es::block_store(selected_keys+dst,es::block_load<bf16,width>(keys+src));
                es::block_store(selected_values+dst,es::block_load<bf16,width>(values+src));
            } else {
                es::simd<bf16,width> zeros=bf16(0.f);
                es::block_store(selected_keys+dst,zeros);
                es::block_store(selected_values+dst,zeros);
            }
        });
    },error,bytes);
}

extern "C" int qwen4_qsa_gather(sycl::queue *q, const bf16 *keys, const bf16 *values,
        const int64_t *indices, bf16 *selected_keys, bf16 *selected_values,
        size_t context, size_t count, size_t pitch, char *error, size_t bytes) {
    return gather_selected(q,keys,values,indices,selected_keys,selected_values,context,count,pitch,error,bytes);
}

extern "C" int qwen4_qsa_live_gather(sycl::queue *q, const bf16 *keys, const bf16 *values,
        const int64_t *indices, bf16 *selected_keys, bf16 *selected_values, const int64_t *selected_last,
        size_t context, size_t pitch, char *error, size_t bytes) {
    return gather_selected(q,keys,values,indices,selected_keys,selected_values,context,pitch,pitch,
                           error,bytes,selected_last);
}

extern "C" int qwen4_qsa_live_gather_pair(sycl::queue *q, const bf16 *keys, const bf16 *values,
        const int64_t *indices, bf16 *selected_keys, bf16 *selected_values, const int64_t *selected_last,
        size_t context, size_t pitch, char *error, size_t bytes) {
    return gather_selected<2>(q,keys,values,indices,selected_keys,selected_values,context,pitch,pitch,
                              error,bytes,selected_last);
}

extern "C" int qwen4_qsa_live_gather_n(sycl::queue *q, const bf16 *keys, const bf16 *values,
        const int64_t *indices, bf16 *selected_keys, bf16 *selected_values, const int64_t *selected_last,
        size_t context, size_t pitch, size_t rows, char *error, size_t bytes);

// RMS norm with (1+weight) over one 128-wide index head, then RoPE on its first 64 lanes.
// Shared by the one-row and the many-row update, so both round identically.
static inline bf16 index_norm_rope(const sycl::nd_item<1> &it, const sycl::local_accessor<bf16,1> &norm,
        float value, float weight, const bf16 *cosine, const bf16 *sine, float epsilon) {
    const unsigned i=it.get_local_linear_id();
    const float total=sycl::reduce_over_group(it.get_group(),value*value,sycl::plus<float>());
    norm[i]=bf16((value*sycl::rsqrt(total/128.f+epsilon))*weight);
    it.barrier(sycl::access::fence_space::local_space);
    bf16 output=norm[i];
    if (i<64) {
        const float c=float(cosine[i]), s=float(sine[i]);
        const float partner=i<32 ? -float(norm[i+32]) : float(norm[i-32]);
        const bf16 u=bf16(float(output)*c), v=bf16(partner*s);
        output=bf16(float(u)+float(v));
    }
    return output;
}

// The compressed key of one group from its four raw keys, in slot order.
static inline float index_group_mean(float k0, float k1, float k2, float k3) {
    return float(bf16((((k0+k1)+k2)+k3)*.25f));
}

// One row of projected index features. Only completed groups can be selected.
extern "C" int qwen4_index_update(sycl::queue *q, const bf16 *projected,
        const bf16 *query_weight, const bf16 *key_weight,
        const bf16 *cosine, const bf16 *sine, const int64_t *position,
        bf16 *tail, bf16 *pools, bf16 *queries, float epsilon, char *error, size_t bytes) {
    return submit([&] {
        q->submit([&](sycl::handler &h) {
            sycl::local_accessor<bf16,1> norm(128,h);
            h.parallel_for(sycl::nd_range<1>(640,128),[=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const unsigned head=it.get_group_linear_id(), i=it.get_local_linear_id();
                const size_t pos=*position, slot=pos%4;
                const bool key=head==4;
                float value=projected[head*128+i];
                if (key) {
                    tail[slot*256+i]=bf16(value);
                    if (i<64) {
                        tail[slot*256+128+i]=cosine[pos*64+i];
                        tail[slot*256+192+i]=sine[pos*64+i];
                    }
                    if (slot!=3) return;
                    value=index_group_mean(float(tail[i]),float(tail[256+i]),float(tail[512+i]),value);
                }
                const float weight=1.f+float(key ? key_weight[i] : query_weight[i]);
                const bf16 output=index_norm_rope(it,norm,value,weight,
                                                  key ? tail+128 : cosine+pos*64,
                                                  key ? tail+192 : sine+pos*64,epsilon);
                if (key) pools[(pos/4)*128+i]=output;
                else queries[head*128+i]=output;
            });
        });
    }, error, bytes);
}

// Rows start..start+rows-1 of projected index features at once, with the same result as
// qwen4_index_update applied to each row in order (queries are not produced): every group
// completed in the range is compressed, then the tail holds the last row of each slot.
extern "C" int qwen4_index_update_rows(sycl::queue *q, const bf16 *projected, const bf16 *key_weight,
        const bf16 *cosine, const bf16 *sine, size_t start, size_t rows,
        bf16 *tail, bf16 *pools, float epsilon, char *error, size_t bytes) {
    if (!q->has_property<sycl::property::queue::in_order>()) {
        std::snprintf(error,bytes,"the index row update needs an in-order queue");
        return 1;
    }
    return submit([&] {
        if (!rows) return;
        const size_t end=start+rows, first=start/4, groups=end/4-first;
        if (groups) q->submit([&](sycl::handler &h) {
            sycl::local_accessor<bf16,1> norm(128,h);
            h.parallel_for(sycl::nd_range<1>(groups*128,128),[=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const size_t group=first+it.get_group_linear_id(), base=group*4;
                const unsigned i=it.get_local_linear_id();
                float k[4];
                #pragma unroll
                for (unsigned slot=0;slot<4;++slot) {
                    const size_t pos=base+slot;
                    k[slot]=pos>=start ? float(projected[(pos-start)*640+512+i]) : float(tail[slot*256+i]);
                }
                const float value=index_group_mean(k[0],k[1],k[2],k[3]);
                const bool own=base>=start;
                pools[group*128+i]=index_norm_rope(it,norm,value,1.f+float(key_weight[i]),
                                                   own ? cosine+base*64 : tail+128,
                                                   own ? sine+base*64 : tail+192,epsilon);
            });
        });
        q->parallel_for(sycl::range<1>(4*128),[=](sycl::id<1> id) {
            const size_t slot=id[0]/128, i=id[0]%128;
            // The last position of this slot; none before position 0 (an unsigned
            // wrap would read before the inputs).
            const size_t back=((end-1)%4+4-slot)%4;
            if (back>end-1) return;
            const size_t pos=(end-1)-back;
            if (pos<start) return;
            tail[slot*256+i]=projected[(pos-start)*640+512+i];
            if (i<64) {
                tail[slot*256+128+i]=cosine[pos*64+i];
                tail[slot*256+192+i]=sine[pos*64+i];
            }
        });
    }, error, bytes);
}

// Four slots per work-item; Rows consecutive verification rows in one submission.
template<unsigned Rows=1>
static int gather_grouped(sycl::queue *q, const bf16 *keys, const bf16 *values,
        const int64_t *indices, bf16 *selected_keys, bf16 *selected_values, const int64_t *last,
        size_t context, size_t pitch, char *error, size_t bytes) {
    return submit([&] {
        constexpr size_t width=256, chunk=4, heads=2;
        const size_t groups=(pitch+chunk-1)/chunk;
        q->parallel_for(sycl::range<1>(Rows*heads*groups),[=](sycl::id<1> it) SYCL_ESIMD_KERNEL {
            const size_t work=it[0], row=work/(heads*groups), head=(work/groups)%heads;
            const size_t begin=(work%groups)*chunk;
            const size_t used=size_t(last[row])+1;
            const int64_t *row_indices=indices+row*pitch;
            const es::simd<bf16,width> zero=bf16(0.f);
            #pragma unroll
            for (size_t lane=0;lane<chunk;++lane) {
                const size_t slot=begin+lane;
                if (slot>=pitch) continue;
                const size_t dst=((row*heads+head)*pitch+slot)*width;
                // Without selected_keys only the values are gathered (the scores read the keys).
                if (slot<used) {
                    const size_t src=(head*context+row_indices[slot])*width;
                    if (selected_keys) es::block_store(selected_keys+dst,es::block_load<bf16,width>(keys+src));
                    es::block_store(selected_values+dst,es::block_load<bf16,width>(values+src));
                } else {
                    if (selected_keys) es::block_store(selected_keys+dst,zero);
                    es::block_store(selected_values+dst,zero);
                }
            }
        });
    }, error, bytes);
}

extern "C" int qwen4_live_gather_grouped(sycl::queue *q, const bf16 *keys, const bf16 *values,
        const int64_t *indices, bf16 *selected_keys, bf16 *selected_values, const int64_t *last,
        size_t context, size_t pitch, char *error, size_t bytes) {
    return gather_grouped<1>(q,keys,values,indices,selected_keys,selected_values,last,context,pitch,error,bytes);
}

extern "C" int qwen4_qsa_live_gather_n(sycl::queue *q, const bf16 *keys, const bf16 *values,
        const int64_t *indices, bf16 *selected_keys, bf16 *selected_values, const int64_t *selected_last,
        size_t context, size_t pitch, size_t rows, char *error, size_t bytes) {
    switch (rows) {
    case 2: return gather_grouped<2>(q,keys,values,indices,selected_keys,selected_values,selected_last,
                                     context,pitch,error,bytes);
    case 3: return gather_grouped<3>(q,keys,values,indices,selected_keys,selected_values,selected_last,
                                     context,pitch,error,bytes);
    case 4: return gather_grouped<4>(q,keys,values,indices,selected_keys,selected_values,selected_last,
                                     context,pitch,error,bytes);
    default:
        std::snprintf(error,bytes,"QSA row gather needs two to four rows");
        return 1;
    }
}
