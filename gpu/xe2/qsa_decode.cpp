// Batch-one QSA over dense or previously gathered K/V. Preserve the BF16
// score, probability, value sum and gating boundaries of the decoder.
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>

#include "kv_format.hpp"

using bf16 = sycl::ext::oneapi::bfloat16;
namespace es = sycl::ext::intel::esimd;

template<unsigned Rows, bool Prompt=false, bool BlockLoads=false, bool RowKV=false>
static void apply_values(sycl::queue &q, const bf16 *values, const uint16_t *gate,
        const bf16 *lut, const int64_t *last, const bf16 *probabilities, bf16 *out,
        size_t slots, size_t capacity, size_t rows=Rows) {
    constexpr unsigned dim=256, heads=16, kv_heads=2, heads_per_kv=heads/kv_heads;
    constexpr unsigned width=16, parts=Prompt?1:16;
    const unsigned pitch=(slots+width-1)/width*width;
    // One V tile feeds all eight queries sharing this KV head. DPAS consumes
    // V as VNNI pairs along the token dimension and all eight BF16 weight rows.
    q.parallel_for(sycl::nd_range<1>(rows*kv_heads*(dim/width)*parts,parts),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            constexpr unsigned accum=width*heads_per_kv;
            es::slm_init<parts*accum*sizeof(float)>();
            const unsigned job=it.get_group_linear_id(), part=it.get_local_linear_id();
            const unsigned kv=(job/(dim/width))%kv_heads, row=job/(kv_heads*(dim/width));
            const unsigned channel=(job%(dim/width))*width;
            const size_t end=Prompt ? slots : last[row]+1;
            const unsigned length=end<slots ? end : slots;
            const bf16 *surface=values+((RowKV ? row*kv_heads : 0)+kv)*capacity*dim;
            const bf16 *v=surface+channel;
            const bf16 *p=probabilities+(Prompt ? kv*heads_per_kv*rows+row : row*heads+kv*heads_per_kv)*pitch;
            const size_t weight_stride=Prompt ? rows*pitch : pitch;
            es::simd<float,accum> sum=0.f;
            for (unsigned t=part*width;t<length;t+=parts*width) {
                es::simd<bf16,width*width> vnni;
                es::simd<bf16,accum> weights;
                const bool full_block = BlockLoads && t+width<=capacity
                                        && (reinterpret_cast<uintptr_t>(surface)%64)==0;
                if (full_block) {
                    // Transform adjacent BF16 token rows into the two-row
                    // interleave consumed by DPAS.
                    auto packed=es::load_2d<uint16_t,width,width,1,false,true>(
                        reinterpret_cast<const uint16_t*>(surface),
                        dim*sizeof(bf16)-1,capacity-1,dim*sizeof(bf16)-1,channel,t);
                    vnni=packed.template bit_cast_view<bf16>().read();
                } else {
                    #pragma unroll
                    for (unsigned j=0;j<width/2;++j) {
                        const unsigned first=t+2*j;
                        es::simd<bf16,width> a=bf16(0.f),b=bf16(0.f);
                        if (first<capacity) a=es::block_load<bf16,width>(v+first*dim);
                        if (first+1<capacity) b=es::block_load<bf16,width>(v+(first+1)*dim);
                        vnni.template select<width,2>(j*2*width)=a;
                        vnni.template select<width,2>(j*2*width+1)=b;
                    }
                }
                #pragma unroll
                for (unsigned head=0;head<heads_per_kv;++head)
                    weights.template select<width,1>(head*width)=es::block_load<bf16,width>(p+head*weight_stride+t);
                sum=es::xmx::dpas<8,heads_per_kv,float>(sum,vnni,weights);
            }
            es::slm_block_store<float,accum>(part*accum*sizeof(float),sum);
            es::barrier();
            if (!part) {
                for (unsigned j=1;j<parts;++j) sum+=es::slm_block_load<float,accum>(j*accum*sizeof(float));
                #pragma unroll
                for (unsigned k=0;k<heads_per_kv;++k) {
                    const unsigned head=row*heads+kv*heads_per_kv+k;
                    auto code=es::block_load<uint16_t,width>(gate+head*2*dim+channel);
                    es::simd<uint32_t,width> offsets=code;
                    auto bits=es::gather<uint16_t,width>(reinterpret_cast<const uint16_t*>(lut),offsets*2);
                    es::simd<float,width> gating=bits.template bit_cast_view<bf16>().read();
                    es::simd<bf16,width> value=sum.template select<width,1>(k*width).read();
                    es::simd<float,width> rounded_value=value;
                    es::simd<bf16,width> result=rounded_value*gating;
                    es::block_store(out+head*dim+channel,result);
                }
            }
        });
}

template<unsigned Rows, bool Scaled, bool RowKV=false, bool BlockLoads=false, bool CacheExp=false>
static void weighted(sycl::queue &q, const bf16 *scores, const bf16 *values,
        const uint16_t *gate, const bf16 *lut, const int64_t *last, bf16 *probabilities,
        bf16 *out, size_t slots, size_t capacity, float scale) {
    constexpr unsigned heads=16, lanes=256, width=16;
    const unsigned pitch=(slots+width-1)/width*width;
    q.parallel_for(sycl::nd_range<1>(Rows*heads*lanes,lanes),[=](sycl::nd_item<1> it) {
        const unsigned job=it.get_group_linear_id(), row=job/heads, lane=it.get_local_linear_id();
        const size_t end=last[row]+1;
        const unsigned length=end<slots ? end : slots;
        const bf16 *logits=scores+job*slots;
        auto score = [&](unsigned i) {
            if constexpr (Scaled) return float(logits[i]);
            else return float(bf16(float(logits[i])*scale));
        };
        float local_max=-std::numeric_limits<float>::infinity();
        for (unsigned i=lane;i<length;i+=lanes) local_max=sycl::max(local_max,score(i));
        const float maximum=sycl::reduce_over_group(it.get_group(),local_max,sycl::maximum<float>());
        float local_sum=0.f;
        float exponent[9];
        for (unsigned i=lane;i<length;i+=lanes) {
            const float exp=sycl::exp(score(i)-maximum);
            if constexpr (CacheExp) exponent[i/lanes]=exp;
            local_sum+=exp;
        }
        const float total=sycl::reduce_over_group(it.get_group(),local_sum,sycl::plus<float>());
        bf16 *prob=probabilities+job*pitch;
        for (unsigned i=lane;i<pitch;i+=lanes)
            prob[i]=i<length ? bf16((CacheExp ? exponent[i/lanes] : sycl::exp(score(i)-maximum))/total) : bf16(0.f);
    });

    apply_values<Rows,false,BlockLoads,RowKV>(q,values,gate,lut,last,probabilities,out,slots,capacity);
}

template<unsigned Rows>
static void qsa(sycl::queue &q, const bf16 *query, const bf16 *keys, const bf16 *values,
        const uint16_t *gate, const bf16 *lut, const int64_t *last, bf16 *scores,
        bf16 *out, bf16 *probabilities, size_t slots, size_t capacity, float scale) {
    constexpr unsigned dim=256, qheads=16, heads_per_kv=8, lanes=256;
    constexpr unsigned subgroup=16, keys_per_group=lanes/subgroup;
    const unsigned blocks=(slots+keys_per_group-1)/keys_per_group;
    q.parallel_for(sycl::nd_range<1>(Rows*qheads*blocks*lanes,lanes),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(subgroup)]] {
            const unsigned job=it.get_group_linear_id(), local=it.get_local_linear_id();
            const unsigned head=(job/blocks)%qheads, row=job/(blocks*qheads);
            const unsigned key=(job%blocks)*keys_per_group+local/subgroup;
            const unsigned lane=local%subgroup;
            const unsigned length=sycl::min(size_t(last[row]+1), slots);
            float sum=0.f;
            if (key<length) {
                const bf16 *a=query+(head*Rows+row)*dim+lane*16;
                const bf16 *b=keys+((head/heads_per_kv)*capacity+key)*dim+lane*16;
                auto av=*reinterpret_cast<const sycl::vec<bf16,16> *>(a);
                auto bv=*reinterpret_cast<const sycl::vec<bf16,16> *>(b);
                #pragma unroll
                for (unsigned i=0;i<16;++i) sum=sycl::fma(float(av[i]),float(bv[i]),sum);
            }
            sum=sycl::reduce_over_group(it.get_sub_group(),sum,sycl::plus<float>());
            if (lane==0 && key<length) scores[(row*qheads+head)*slots+key]=bf16(float(bf16(sum))*scale);
        });
    weighted<Rows,true>(q,scores,values,gate,lut,last,probabilities,out,slots,capacity,scale);
}

extern "C" int qwen4_decode_qsa(sycl::queue *q, const bf16 *query, const bf16 *keys,
        const bf16 *values, const uint16_t *gate, const bf16 *lut, const int64_t *last,
        bf16 *scores, bf16 *out, bf16 *probabilities, size_t rows, size_t slots, size_t capacity,
        float scale, char *error, size_t bytes) {
    try {
        if ((rows!=1 && rows!=2) || slots<129 || slots>2051 || slots>capacity)
            throw std::invalid_argument("native QSA needs one or two rows and 129–2051 reachable slots");
        if (!q->has_property<sycl::property::queue::in_order>())
            throw std::runtime_error("native QSA needs an ordered queue");
        if (rows==1) qsa<1>(*q,query,keys,values,gate,lut,last,scores,out,probabilities,slots,capacity,scale);
        else qsa<2>(*q,query,keys,values,gate,lut,last,scores,out,probabilities,slots,capacity,scale);
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(error,bytes,"%s",ex.what());
        return 1;
    }
}


extern "C" int qwen4_weighted_qsa(sycl::queue *q, const bf16 *dots, const bf16 *values,
        const uint16_t *gate, const bf16 *lut, const int64_t *last, bf16 *out, bf16 *probabilities,
        size_t rows, size_t slots, size_t capacity, float scale, char *error, size_t bytes) {
    try {
        if ((rows!=1 && rows!=2) || slots<129 || slots>2051 || slots>capacity)
            throw std::invalid_argument("native QSA weighting needs one or two rows and 129–2051 slots");
        if (rows==1) weighted<1,false>(*q,dots,values,gate,lut,last,probabilities,out,slots,capacity,scale);
        else weighted<2,false>(*q,dots,values,gate,lut,last,probabilities,out,slots,capacity,scale);
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(error,bytes,"%s",ex.what());
        return 1;
    }
}

// Load V with the ordinary B70 2-D block reader while retaining the
// weighted decoder's BF16 scale and softmax reduction.
extern "C" int qwen4_weighted_qsa_b70(sycl::queue *q, const bf16 *dots, const bf16 *values,
        const uint16_t *gate, const bf16 *lut, const int64_t *last, bf16 *out, bf16 *probabilities,
        size_t rows, size_t slots, size_t capacity, float scale, char *error, size_t bytes) {
    try {
        if ((rows!=1 && rows!=2) || slots<129 || slots>2051 || slots>capacity)
            throw std::invalid_argument("native QSA weighting needs one or two rows and 129–2051 slots");
        const bool block_loads = q->get_device().get_info<sycl::ext::intel::esimd::info::device::has_2d_block_io_support>();
        if (!block_loads)
            return qwen4_weighted_qsa(q,dots,values,gate,lut,last,out,probabilities,rows,slots,capacity,scale,error,bytes);
        if (rows==1) weighted<1,false,false,true>(*q,dots,values,gate,lut,last,probabilities,out,slots,capacity,scale);
        else weighted<2,false,false,true>(*q,dots,values,gate,lut,last,probabilities,out,slots,capacity,scale);
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(error,bytes,"%s",ex.what());
        return 1;
    }
}

extern "C" int qwen4_weighted_qsa_pair(sycl::queue *q, const bf16 *dots, const bf16 *values,
        const uint16_t *gate, const bf16 *lut, const int64_t *last, bf16 *out, bf16 *probabilities,
        float scale, char *error, size_t bytes) {
    constexpr size_t pitch=2051;
    try {
        const bool block_loads = q->get_device().get_info<sycl::ext::intel::esimd::info::device::has_2d_block_io_support>();
        if (block_loads)
            weighted<2,false,true,true>(*q,dots,values,gate,lut,last,probabilities,out,pitch,pitch,scale);
        else
            weighted<2,false,true>(*q,dots,values,gate,lut,last,probabilities,out,pitch,pitch,scale);
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(error,bytes,"%s",ex.what());
        return 1;
    }
}

extern "C" int qwen4_av_qsa(sycl::queue *q, const bf16 *probabilities, const bf16 *values,
        const uint16_t *gate, const bf16 *lut, const int64_t *last, bf16 *out,
        size_t rows, size_t slots, size_t capacity, char *error, size_t bytes) {
    try {
        if ((rows!=1 && rows!=2) || slots<129 || slots>2051 || slots>capacity)
            throw std::invalid_argument("native QSA AV needs one or two rows and 129–2051 slots");
        const bool block_loads = q->get_device().get_info<sycl::ext::intel::esimd::info::device::has_2d_block_io_support>();
        if (block_loads) {
            if (rows==1) apply_values<1,false,true>(*q,values,gate,lut,last,probabilities,out,slots,capacity);
            else apply_values<2,false,true>(*q,values,gate,lut,last,probabilities,out,slots,capacity);
        } else {
            if (rows==1) apply_values<1>(*q,values,gate,lut,last,probabilities,out,slots,capacity);
            else apply_values<2>(*q,values,gate,lut,last,probabilities,out,slots,capacity);
        }
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(error,bytes,"%s",ex.what());
        return 1;
    }
}

// Fresh short prompts have head-major BF16 weights from the reference softmax.
extern "C" int qwen4_prompt_dense_av(sycl::queue *q, const bf16 *probabilities, const bf16 *values,
        const uint16_t *gate, const bf16 *lut, bf16 *out, size_t rows, char *error, size_t bytes) {
    try {
        if (rows<17 || rows>64) throw std::invalid_argument("dense prompt AV needs 17 to 64 rows");
        apply_values<0,true>(*q,values,gate,lut,nullptr,probabilities,out,rows,rows,rows);
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(error,bytes,"%s",ex.what());
        return 1;
    }
}

// Combine the two pointwise steps preceding the reference BF16 softmax.
extern "C" int qwen4_qsa_scale_mask(sycl::queue *q, const bf16 *dots, const int64_t *last,
        bf16 *scores, size_t rows, size_t slots, float scale, char *error, size_t bytes) {
    try {
        if (!rows || rows>2 || slots<129 || slots>2051)
            throw std::invalid_argument("QSA score masking needs one or two rows and 129–2051 slots");
        q->parallel_for(sycl::range<1>(rows*16*slots),[=](sycl::id<1> index) {
            const size_t i=index[0], row=i/(slots*16), key=i%slots;
            scores[i]=key<=size_t(last[row]) ? bf16(float(dots[i])*scale)
                         : bf16(-std::numeric_limits<float>::infinity());
        });
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(error,bytes,"%s",ex.what());
        return 1;
    }
}

extern "C" int qwen4_weighted_sparse_fast(sycl::queue *q, const bf16 *dots, const bf16 *values,
        const uint16_t *gate, const bf16 *lut, const int64_t *last, bf16 *out, bf16 *probabilities,
        size_t slots, float scale, char *error, size_t bytes) {
    try {
        const bool block_loads=q->get_device().get_info<sycl::ext::intel::esimd::info::device::has_2d_block_io_support>();
        if (block_loads) weighted<1,false,false,true,true>(*q,dots,values,gate,lut,last,probabilities,out,slots,slots,scale);
        else weighted<1,false,false,false,true>(*q,dots,values,gate,lut,last,probabilities,out,slots,slots,scale);
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(error,bytes,"%s",ex.what());
        return 1;
    }
}


// Decode QSA scores whose arithmetic depends only on the causal length. Every
// score is the same 16-lane dot whatever the slot count. With RowKV each row
// reads its own gathered K/V surface.
template<bool RowKV>
static void invariant_scores(sycl::queue &q, const bf16 *query, const bf16 *keys, const int64_t *last,
        bf16 *scores, size_t rows, size_t slots, size_t capacity, float scale) {
    constexpr unsigned dim=256, kv_heads=2, heads_per_kv=8, subgroup=16, keys_per_group=16;
    const unsigned blocks=(slots+keys_per_group-1)/keys_per_group;
    // A subgroup reads one key row once and scores it for the eight
    // query heads sharing its KV head.
    q.parallel_for(sycl::nd_range<1>(rows*kv_heads*blocks*subgroup*keys_per_group,subgroup*keys_per_group),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(subgroup)]] {
            const unsigned job=it.get_group_linear_id(), local=it.get_local_linear_id();
            const unsigned row=job/(kv_heads*blocks), kv=(job/blocks)%kv_heads;
            const unsigned key=(job%blocks)*keys_per_group+local/subgroup;
            const unsigned lane=local%subgroup;
            const unsigned length=sycl::min(size_t(last[row]+1), slots);
            const bf16 *row_keys=keys+(RowKV ? size_t(row)*kv_heads*capacity*dim : 0);
            const bf16 *row_query=query+size_t(row)*kv_heads*heads_per_kv*dim;
            bf16 *row_scores=scores+size_t(row)*kv_heads*heads_per_kv*slots;
            float sums[heads_per_kv];
            #pragma unroll
            for (unsigned h=0;h<heads_per_kv;++h) sums[h]=0.f;
            if (key<length) {
                const bf16 *b=row_keys+(kv*capacity+key)*dim+lane*16;
                auto bv=*reinterpret_cast<const sycl::vec<bf16,16> *>(b);
                #pragma unroll
                for (unsigned h=0;h<heads_per_kv;++h) {
                    const bf16 *a=row_query+(kv*heads_per_kv+h)*dim+lane*16;
                    auto av=*reinterpret_cast<const sycl::vec<bf16,16> *>(a);
                    float sum=0.f;
                    #pragma unroll
                    for (unsigned i=0;i<16;++i) sum=sycl::fma(float(av[i]),float(bv[i]),sum);
                    sums[h]=sum;
                }
            }
            #pragma unroll
            for (unsigned h=0;h<heads_per_kv;++h) {
                const float sum=sycl::reduce_over_group(it.get_sub_group(),sums[h],sycl::plus<float>());
                if (lane==0 && key<length)
                    row_scores[(kv*heads_per_kv+h)*slots+key]=bf16(float(bf16(sum))*scale);
            }
        });
}

// invariant_scores reading each selected key straight from the K/V cache (BF16 when
// format < 0, else quantized rows of kv_format.hpp) through the row's selection
// indices, instead of from a gathered copy. The key values are those the gather
// would have written, so every score is the same.
static void cached_scores(sycl::queue &q, const bf16 *query, const void *cache, const int64_t *indices,
        const int64_t *last, bf16 *scores, size_t rows, size_t slots, size_t pitch, size_t context,
        int format, float scale) {
    constexpr unsigned dim=256, kv_heads=2, heads_per_kv=8, subgroup=16, keys_per_group=16;
    const unsigned blocks=(slots+keys_per_group-1)/keys_per_group;
    const size_t row_bytes=format<0 ? dim*sizeof(bf16) : kv::row_bytes(format);
    q.parallel_for(sycl::nd_range<1>(rows*kv_heads*blocks*subgroup*keys_per_group,subgroup*keys_per_group),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(subgroup)]] {
            const unsigned job=it.get_group_linear_id(), local=it.get_local_linear_id();
            const unsigned row=job/(kv_heads*blocks), kv=(job/blocks)%kv_heads;
            const unsigned key=(job%blocks)*keys_per_group+local/subgroup;
            const unsigned lane=local%subgroup;
            const unsigned length=sycl::min(size_t(last[row]+1), slots);
            const bf16 *row_query=query+size_t(row)*kv_heads*heads_per_kv*dim;
            bf16 *row_scores=scores+size_t(row)*kv_heads*heads_per_kv*slots;
            float sums[heads_per_kv];
            #pragma unroll
            for (unsigned h=0;h<heads_per_kv;++h) sums[h]=0.f;
            if (key<length) {
                const uint8_t *source=static_cast<const uint8_t *>(cache)
                    +(kv*context+size_t(indices[size_t(row)*pitch+key]))*row_bytes;
                sycl::vec<bf16,16> bv;
                if (format<0) bv=*reinterpret_cast<const sycl::vec<bf16,16> *>(source+lane*16*sizeof(bf16));
                else bv=kv::load_chunk(source,lane,format);
                #pragma unroll
                for (unsigned h=0;h<heads_per_kv;++h) {
                    const bf16 *a=row_query+(kv*heads_per_kv+h)*dim+lane*16;
                    auto av=*reinterpret_cast<const sycl::vec<bf16,16> *>(a);
                    float sum=0.f;
                    #pragma unroll
                    for (unsigned i=0;i<16;++i) sum=sycl::fma(float(av[i]),float(bv[i]),sum);
                    sums[h]=sum;
                }
            }
            #pragma unroll
            for (unsigned h=0;h<heads_per_kv;++h) {
                const float sum=sycl::reduce_over_group(it.get_sub_group(),sums[h],sycl::plus<float>());
                if (lane==0 && key<length)
                    row_scores[(kv*heads_per_kv+h)*slots+key]=bf16(float(bf16(sum))*scale);
            }
        });
}

// One-row decode QSA whose arithmetic depends only on the causal length.
// The softmax and value sums run over the reachable keys only, so a request's
// output does not change with its generation limit.
extern "C" int qwen4_invariant_qsa(sycl::queue *q, const bf16 *query, const bf16 *keys,
        const bf16 *values, const uint16_t *gate, const bf16 *lut, const int64_t *last,
        bf16 *scores, bf16 *out, bf16 *probabilities, size_t slots, size_t capacity,
        float scale, char *error, size_t bytes) {
    try {
        if (!slots || slots>2051 || slots>capacity)
            throw std::invalid_argument("invariant QSA needs 1–2051 reachable slots");
        if (!q->has_property<sycl::property::queue::in_order>())
            throw std::runtime_error("invariant QSA needs an ordered queue");
        invariant_scores<false>(*q,query,keys,last,scores,1,slots,capacity,scale);
        const bool block_loads=q->get_device().get_info<sycl::ext::intel::esimd::info::device::has_2d_block_io_support>();
        if (block_loads) weighted<1,true,false,true>(*q,scores,values,gate,lut,last,probabilities,out,slots,capacity,scale);
        else weighted<1,true>(*q,scores,values,gate,lut,last,probabilities,out,slots,capacity,scale);
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(error,bytes,"%s",ex.what());
        return 1;
    }
}

// Two to four rows in three submissions; every row repeats the one-row arithmetic
// above. With RowKV each row reads its own gathered K/V (rows x 2 heads x capacity),
// otherwise all rows read one cache, each up to its own causal length.
template<unsigned Rows, bool RowKV=true>
static void invariant_rows(sycl::queue &q, const bf16 *query, const bf16 *keys, const bf16 *values,
        const uint16_t *gate, const bf16 *lut, const int64_t *last, bf16 *scores, bf16 *out,
        bf16 *probabilities, size_t slots, size_t capacity, float scale, bool block_loads) {
    invariant_scores<RowKV>(q,query,keys,last,scores,Rows,slots,capacity,scale);
    if (block_loads) weighted<Rows,true,RowKV,true>(q,scores,values,gate,lut,last,probabilities,out,slots,capacity,scale);
    else weighted<Rows,true,RowKV>(q,scores,values,gate,lut,last,probabilities,out,slots,capacity,scale);
}

template<bool RowKV>
static int invariant_qsa_rows(sycl::queue *q, const bf16 *query, const bf16 *keys,
        const bf16 *values, const uint16_t *gate, const bf16 *lut, const int64_t *last,
        bf16 *scores, bf16 *out, bf16 *probabilities, size_t rows, size_t slots, size_t capacity,
        float scale, char *error, size_t bytes) {
    try {
        if (!slots || slots>2051 || slots>capacity)
            throw std::invalid_argument("invariant QSA needs 1–2051 reachable slots");
        if (!q->has_property<sycl::property::queue::in_order>())
            throw std::runtime_error("invariant QSA needs an ordered queue");
        const bool block_loads=q->get_device().get_info<sycl::ext::intel::esimd::info::device::has_2d_block_io_support>();
        switch (rows) {
        case 2: invariant_rows<2,RowKV>(*q,query,keys,values,gate,lut,last,scores,out,probabilities,slots,capacity,scale,block_loads); break;
        case 3: invariant_rows<3,RowKV>(*q,query,keys,values,gate,lut,last,scores,out,probabilities,slots,capacity,scale,block_loads); break;
        case 4: invariant_rows<4,RowKV>(*q,query,keys,values,gate,lut,last,scores,out,probabilities,slots,capacity,scale,block_loads); break;
        default: throw std::invalid_argument("invariant QSA rows needs two to four rows");
        }
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(error,bytes,"%s",ex.what());
        return 1;
    }
}

extern "C" int qwen4_invariant_qsa_n(sycl::queue *q, const bf16 *query, const bf16 *keys,
        const bf16 *values, const uint16_t *gate, const bf16 *lut, const int64_t *last,
        bf16 *scores, bf16 *out, bf16 *probabilities, size_t rows, size_t slots, size_t capacity,
        float scale, char *error, size_t bytes) {
    return invariant_qsa_rows<true>(q,query,keys,values,gate,lut,last,scores,out,probabilities,
                                    rows,slots,capacity,scale,error,bytes);
}

// Dense decode of consecutive rows over one K/V cache (verification of MTP drafts below
// the selection budget): each row's scores, softmax and value sums as qwen4_invariant_qsa.
extern "C" int qwen4_invariant_qsa_shared_n(sycl::queue *q, const bf16 *query, const bf16 *keys,
        const bf16 *values, const uint16_t *gate, const bf16 *lut, const int64_t *last,
        bf16 *scores, bf16 *out, bf16 *probabilities, size_t rows, size_t slots, size_t capacity,
        float scale, char *error, size_t bytes) {
    return invariant_qsa_rows<false>(q,query,keys,values,gate,lut,last,scores,out,probabilities,
                                     rows,slots,capacity,scale,error,bytes);
}

// Sparse decode of one to four rows with the keys read from the K/V cache through the
// selection indices (cached_scores) and the values from the gather: the same arithmetic
// as qwen4_invariant_qsa (one row) and qwen4_invariant_qsa_n (two to four).
extern "C" int qwen4_invariant_qsa_cached(sycl::queue *q, const bf16 *query, const void *cache,
        const int64_t *indices, const bf16 *values, const uint16_t *gate, const bf16 *lut, const int64_t *last,
        bf16 *scores, bf16 *out, bf16 *probabilities, size_t rows, size_t slots, size_t capacity,
        size_t context, int format, float scale, char *error, size_t bytes) {
    try {
        if (!slots || slots>2051 || slots>capacity)
            throw std::invalid_argument("invariant QSA needs 1–2051 reachable slots");
        if (format>=0 && !kv::valid(format))
            throw std::invalid_argument("unknown KV cache format");
        if (!q->has_property<sycl::property::queue::in_order>())
            throw std::runtime_error("invariant QSA needs an ordered queue");
        if (rows<1 || rows>4) throw std::invalid_argument("invariant QSA takes one to four rows");
        cached_scores(*q,query,cache,indices,last,scores,rows,slots,capacity,context,format,scale);
        const bool block_loads=q->get_device().get_info<sycl::ext::intel::esimd::info::device::has_2d_block_io_support>();
        switch (rows) {
        case 1:
            if (block_loads) weighted<1,true,false,true>(*q,scores,values,gate,lut,last,probabilities,out,slots,capacity,scale);
            else weighted<1,true>(*q,scores,values,gate,lut,last,probabilities,out,slots,capacity,scale);
            break;
        case 2:
            if (block_loads) weighted<2,true,true,true>(*q,scores,values,gate,lut,last,probabilities,out,slots,capacity,scale);
            else weighted<2,true,true>(*q,scores,values,gate,lut,last,probabilities,out,slots,capacity,scale);
            break;
        case 3:
            if (block_loads) weighted<3,true,true,true>(*q,scores,values,gate,lut,last,probabilities,out,slots,capacity,scale);
            else weighted<3,true,true>(*q,scores,values,gate,lut,last,probabilities,out,slots,capacity,scale);
            break;
        default:
            if (block_loads) weighted<4,true,true,true>(*q,scores,values,gate,lut,last,probabilities,out,slots,capacity,scale);
            else weighted<4,true,true>(*q,scores,values,gate,lut,last,probabilities,out,slots,capacity,scale);
        }
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(error,bytes,"%s",ex.what());
        return 1;
    }
}
