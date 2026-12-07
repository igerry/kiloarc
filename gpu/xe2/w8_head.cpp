// Exact greedy selection from a W8A16 group-32 head. The upper nibbles
// supply an interval for each tile; surviving tiles use the original weights.
#include <sycl/sycl.hpp>
#include "w8_group.hpp"
#include <limits>
#include <stdexcept>
#include <cstdio>

namespace es = sycl::ext::intel::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;
constexpr unsigned width=16, groups=64, parts=8;

ESIMD_INLINE es::simd<bf16,256> midpoint(const uint8_t *packed) {
    es::simd<uint32_t,128> bytes=es::block_load<uint8_t,128>(packed);
    es::simd<uint32_t,128> bits=((bytes<<12)&0xf000u)|((bytes<<24)&0xf0000000u);
    es::simd<int16_t,256> signed_codes=bits.bit_cast_view<int16_t>();
    es::simd<float,256> values=(signed_codes >> 8) + 8;
    return values;
}

extern "C" int qwen4_w8_head_bounds(sycl::queue *q, const uint8_t *packed, const bf16 *scale,
        const bf16 *x, float *group_l1, float *estimate, float *upper,
        size_t tiles, char *err, size_t n) {
    try {
        q->parallel_for(sycl::nd_range<1>(groups*32,32),[=](sycl::nd_item<1> it) {
            float v=sycl::fabs(float(x[it.get_global_linear_id()]));
            float l1=sycl::reduce_over_group(it.get_group(),v,sycl::plus<float>());
            if (!it.get_local_linear_id()) group_l1[it.get_group_linear_id()]=l1;
        });
        q->parallel_for(sycl::nd_range<1>(tiles*parts,parts), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            es::slm_init<parts*width*2*sizeof(float)>();
            const unsigned tile=it.get_group_linear_id(), part=it.get_local_linear_id();
            es::simd<float,width> score=0, radius=0;
            for (unsigned g=part; g<groups; g+=parts) {
                const size_t block=tile*groups+g;
                const uint8_t *codes=packed+block*256;
                es::simd<float,width> dot=0;
                dot=es::xmx::dpas<8,1,float>(dot,midpoint(codes),es::block_load<bf16,width>(x+32*g));
                dot=es::xmx::dpas<8,1,float>(dot,midpoint(codes+128),es::block_load<bf16,width>(x+32*g+16));
                es::simd<float,width> scales=es::block_load<bf16,width>(scale+block*width);
                score+=dot*scales;
                const float l1=group_l1[g];
                if (l1>=0.f && l1<=1.e20f) radius+=scales*l1;
                else radius=std::numeric_limits<float>::infinity();
            }
            es::slm_block_store<float,width>(part*128,score);
            es::slm_block_store<float,width>(part*128+64,radius);
            es::barrier();
            if (!part) {
                for (unsigned j=1; j<parts; ++j) {
                    score+=es::slm_block_load<float,width>(j*128);
                    radius+=es::slm_block_load<float,width>(j*128+64);
                }
                estimate[tile]=es::hmax<float>(score);
                // |w - midpoint| <= 8 codes. The extra 0.5 covers FP32
                // dot/reduction roundoff in both scores and the L1 bound.
                es::simd<float,width> hi=score+radius*8.5f+1.e-6f;
                hi.merge(std::numeric_limits<float>::infinity(),!(hi<=std::numeric_limits<float>::max()));
                upper[tile]=es::hmax<float>(hi);
            }
        });
        return 0;
    } catch (const std::exception &ex) { std::snprintf(err,n,"%s",ex.what()); return 1; }
}

enum class HeadOutput { threshold, winner, logits };

template<HeadOutput Mode>
static void exact_tiles(sycl::queue &q, const int8_t *w, const bf16 *scale, const bf16 *x,
        const int64_t *best, const float *threshold, const float *upper, void *output, size_t tiles) {
    constexpr bool Seed=Mode==HeadOutput::threshold;
    float *out=static_cast<float*>(output);
    int64_t *winners=static_cast<int64_t*>(output);
    q.parallel_for(sycl::nd_range<1>((Seed?1:tiles)*parts,parts), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        es::slm_init<parts*width*sizeof(float)>();
        const unsigned dst=it.get_group_linear_id(), part=it.get_local_linear_id();
        const size_t tile=Seed ? size_t(*best) : dst;
        es::simd<float,width> sum=0;
        if constexpr (!Seed) {
            if (upper[tile]<*threshold) {
                if (!part) {
                    if constexpr (Mode==HeadOutput::winner) winners[dst]=0;
                    else {
                        sum=-std::numeric_limits<float>::infinity();
                        es::block_store(out+dst*width,sum);
                    }
                }
                return;
            }
        }
        for (unsigned g=part; g<groups; g+=parts) {
            size_t block=tile*groups+g;
            auto dot=w8::group_dot(w+block*512,x+g*32);
            es::simd<float,width> scales=es::block_load<bf16,width>(scale+block*width);
            sum+=dot*scales;
        }
        es::slm_block_store<float,width>(part*64,sum);
        es::barrier();
        if (!part) {
            for (unsigned j=1;j<parts;++j) sum+=es::slm_block_load<float,width>(j*64);
            if constexpr (Seed) *out=es::hmax<float>(sum);
            else if constexpr (Mode==HeadOutput::logits) es::block_store(out+dst*width,sum);
            else {
                // Signed FP32 ordering, followed by the complemented token ID.
                // Canonicalize signed zero and let the earliest NaN win like torch.argmax.
                es::simd<uint32_t,width> bits=sum.bit_cast_view<uint32_t>();
                es::simd<uint32_t,width> order=bits^0x80000000u;
                order.merge(~bits,(bits & 0x80000000u)!=0u);
                order.merge(0x80000000u,sum==0.f);
                order.merge(0xffffffffu,sum!=sum);
                uint32_t top=es::hmax<uint32_t>(order);
                es::simd<uint32_t,width> lanes(0,1);
                lanes.merge(width,order!=top);
                uint32_t row=dst*width+es::hmin<uint32_t>(lanes);
                winners[dst]=(int64_t(top)<<31)|(0x7fffffffu-row);
            }
        }
    });
}

extern "C" int qwen4_w8_head_exact(sycl::queue *q, const int8_t *w, const bf16 *scale,
        const bf16 *x, const int64_t *best, const float *threshold, const float *upper,
        void *out, size_t tiles, int mode, char *err, size_t n) {
    try {
        if (mode==1) exact_tiles<HeadOutput::threshold>(*q,w,scale,x,best,threshold,upper,out,tiles);
        else if (mode==2) exact_tiles<HeadOutput::winner>(*q,w,scale,x,best,threshold,upper,out,tiles);
        else exact_tiles<HeadOutput::logits>(*q,w,scale,x,best,threshold,upper,out,tiles);
        return 0;
    } catch (const std::exception &ex) { std::snprintf(err,n,"%s",ex.what()); return 1; }
}

namespace {
constexpr unsigned pair_rows = 2;
constexpr unsigned pair_width = pair_rows * width;

ESIMD_INLINE es::simd<bf16,pair_width> pair_input(const bf16 *x, unsigned col) {
    es::simd<bf16,pair_width> input;
    input.select<width,1>(0) = es::block_load<bf16,width>(x+col);
    input.select<width,1>(width) = es::block_load<bf16,width>(x+2048+col);
    return input;
}

ESIMD_INLINE es::simd<float,pair_width> pair_dot(const int8_t *weight, const bf16 *x, unsigned col) {
    auto codes = es::block_load<int8_t,512>(weight);
    es::simd<float,pair_width> sum = 0;
    #pragma unroll
    for (unsigned k=0; k<2; ++k) {
        es::simd<int16_t,256> integers = codes.select<256,1>(k*256).read();
        es::simd<float,256> values = integers;
        es::simd<bf16,256> b = values;
        sum = es::xmx::dpas<8,pair_rows,float>(sum,b,pair_input(x,col+k*width));
    }
    return sum;
}

ESIMD_INLINE int64_t packed_winner(es::simd<float,width> score, unsigned tile) {
    es::simd<uint32_t,width> bits = score.bit_cast_view<uint32_t>();
    es::simd<uint32_t,width> order = bits ^ 0x80000000u;
    order.merge(~bits,(bits & 0x80000000u)!=0u);
    order.merge(0x80000000u,score==0.f);
    order.merge(0xffffffffu,score!=score);
    uint32_t top = es::hmax<uint32_t>(order);
    es::simd<uint32_t,width> lanes(0,1);
    lanes.merge(width,order!=top);
    return (int64_t(top)<<31)|(0x7fffffffu-(tile*width+es::hmin<uint32_t>(lanes)));
}
}

extern "C" int qwen4_w8_head_bounds_pair(sycl::queue *q, const uint8_t *packed, const bf16 *scale,
        const bf16 *x, float *group_l1, float *estimate, float *upper, size_t tiles,
        char *err, size_t n) {
    try {
        q->parallel_for(sycl::nd_range<1>(pair_rows*groups*32,32),[=](sycl::nd_item<1> it) {
            float v = sycl::fabs(float(x[it.get_global_linear_id()]));
            float l1 = sycl::reduce_over_group(it.get_group(),v,sycl::plus<float>());
            if (!it.get_local_linear_id()) group_l1[it.get_group_linear_id()] = l1;
        });
        q->parallel_for(sycl::nd_range<1>(tiles*parts,parts),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            constexpr unsigned part_bytes = 2*pair_width*sizeof(float);
            es::slm_init<parts*part_bytes>();
            const unsigned tile = it.get_group_linear_id(), part = it.get_local_linear_id();
            es::simd<float,pair_width> score = 0, radius = 0;
            for (unsigned g=part; g<groups; g+=parts) {
                const size_t block = tile*groups+g;
                const uint8_t *codes = packed+block*256;
                es::simd<float,pair_width> dot = 0;
                dot = es::xmx::dpas<8,pair_rows,float>(dot,midpoint(codes),pair_input(x,32*g));
                dot = es::xmx::dpas<8,pair_rows,float>(dot,midpoint(codes+128),pair_input(x,32*g+16));
                es::simd<float,width> scales = es::block_load<bf16,width>(scale+block*width);
                #pragma unroll
                for (unsigned row=0; row<pair_rows; ++row) {
                    score.select<width,1>(row*width) += dot.select<width,1>(row*width)*scales;
                    const float l1 = group_l1[row*groups+g];
                    if (l1>=0.f && l1<=1.e20f) radius.select<width,1>(row*width) += scales*l1;
                    else radius.select<width,1>(row*width) = std::numeric_limits<float>::infinity();
                }
            }
            es::slm_block_store<float,pair_width>(part*part_bytes,score);
            es::slm_block_store<float,pair_width>(part*part_bytes+pair_width*sizeof(float),radius);
            es::barrier();
            if (!part) {
                for (unsigned j=1; j<parts; ++j) {
                    score += es::slm_block_load<float,pair_width>(j*part_bytes);
                    radius += es::slm_block_load<float,pair_width>(j*part_bytes+pair_width*sizeof(float));
                }
                es::simd<float,pair_width> hi = score+radius*8.5f+1.e-6f;
                hi.merge(std::numeric_limits<float>::infinity(),!(hi<=std::numeric_limits<float>::max()));
                #pragma unroll
                for (unsigned row=0; row<pair_rows; ++row) {
                    estimate[row*tiles+tile] = es::hmax<float>(score.select<width,1>(row*width).read());
                    upper[row*tiles+tile] = es::hmax<float>(hi.select<width,1>(row*width).read());
                }
            }
        });
        return 0;
    } catch (const std::exception &ex) { std::snprintf(err,n,"%s",ex.what()); return 1; }
}

extern "C" int qwen4_w8_head_refine_pair(sycl::queue *q, const int8_t *w, const bf16 *scale,
        const bf16 *x, const int64_t *seeds, float *threshold, const float *upper,
        int64_t *out, size_t tiles, char *err, size_t n) {
    try {
        for (unsigned row=0; row<pair_rows; ++row)
            exact_tiles<HeadOutput::threshold>(*q,w,scale,x+row*2048,seeds+row,nullptr,nullptr,
                                               threshold+row,tiles);
        q->parallel_for(sycl::nd_range<1>(tiles*parts,parts), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            es::slm_init<parts*pair_width*sizeof(float)>();
            const unsigned tile = it.get_group_linear_id(), part = it.get_local_linear_id();
            const bool first = !(upper[tile]<threshold[0]);
            const bool second = !(upper[tiles+tile]<threshold[1]);
            if (!first && !second) {
                if (!part) out[tile] = out[tiles+tile] = 0;
                return;
            }
            es::simd<float,pair_width> sum = 0;
            for (unsigned g=part; g<groups; g+=parts) {
                const size_t block = tile*groups+g;
                auto dot = pair_dot(w+block*512,x,g*32);
                es::simd<float,width> scales = es::block_load<bf16,width>(scale+block*width);
                sum.select<width,1>(0) += dot.select<width,1>(0)*scales;
                sum.select<width,1>(width) += dot.select<width,1>(width)*scales;
            }
            es::slm_block_store<float,pair_width>(part*pair_width*sizeof(float),sum);
            es::barrier();
            if (!part) {
                for (unsigned j=1; j<parts; ++j)
                    sum += es::slm_block_load<float,pair_width>(j*pair_width*sizeof(float));
                out[tile] = first ? packed_winner(sum.select<width,1>(0).read(),tile) : 0;
                out[tiles+tile] = second ? packed_winner(sum.select<width,1>(width).read(),tile) : 0;
            }
        });
        return 0;
    } catch (const std::exception &ex) { std::snprintf(err,n,"%s",ex.what()); return 1; }
}

// Inverse-CDF sampling from the already sorted, small top-k list.
extern "C" int qwen4_sample_topk(sycl::queue *q, const float *scores, const int64_t *ids,
        const float *uniform, int64_t *output, size_t count, float temperature, float top_p,
        char *error, size_t bytes) {
    try {
        if (!count || count>32 || !(temperature>0.f) || !(top_p>0.f && top_p<=1.f))
            throw std::invalid_argument("invalid small top-k sampling parameters");
        q->submit([&](sycl::handler &h) {
            sycl::local_accessor<float,1> probabilities(32,h);
            h.parallel_for(sycl::nd_range<1>(32,32),[=](sycl::nd_item<1> it)
                [[sycl::reqd_sub_group_size(32)]] {
                const unsigned lane=it.get_local_linear_id();
                const float exp=lane<count ? sycl::exp((scores[lane]-scores[0])/temperature) : 0.f;
                const float total=sycl::reduce_over_group(it.get_sub_group(),exp,sycl::plus<float>());
                probabilities[lane]=exp/total;
                it.barrier(sycl::access::fence_space::local_space);
                if (lane) return;
                float limit=0.f;
                for (unsigned i=0;i<count && limit<top_p;++i) limit+=probabilities[i];
                const float point=(*uniform)*limit;
                float mass=0.f;
                for (unsigned i=0;i<count;++i) {
                    mass+=probabilities[i];
                    if (mass>point) {
                        *output=ids[i];
                        return;
                    }
                }
                *output=ids[count-1];
            });
        });
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(error,bytes,"%s",ex.what());
        return 1;
    }
}

namespace {
// Maxima from k distinct blocks give a lower bound on the vocabulary's
// kth score. Gather all scores above a conservative bound, then sort exactly.
constexpr unsigned tile_size = 128;
constexpr unsigned tile_limit = 4096;
constexpr unsigned block_limit = 128;
constexpr unsigned candidates = 128;
constexpr unsigned shards = 8;
constexpr unsigned bins = 64;
constexpr float invalid = std::numeric_limits<float>::infinity();
using Counter = sycl::atomic_ref<unsigned, sycl::memory_order::relaxed,
                                 sycl::memory_scope::work_group, sycl::access::address_space::local_space>;

void tile_maxima(sycl::queue &q, const float *scores, float *peaks, unsigned tiles) {
    constexpr unsigned lanes = 32, subgroups = 4;
    q.parallel_for(sycl::nd_range<1>(((tiles+subgroups-1)/subgroups)*subgroups*lanes,subgroups*lanes),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(lanes)]] {
            const unsigned tile = it.get_global_linear_id()/lanes;
            const auto subgroup = it.get_sub_group();
            const unsigned lane = subgroup.get_local_linear_id();
            if (tile >= tiles) return;
            float max = -invalid;
            for (unsigned i = lane; i < tile_size; i += lanes) {
                const float value = scores[tile*tile_size+i];
                max = sycl::fmax(max, sycl::fabs(value) < 1e6f ? value : invalid);
            }
            max = sycl::reduce_over_group(subgroup, max, sycl::maximum<float>());
            if (lane == 0) peaks[tile] = max;
        });
}

void shortlist_blocks(sycl::queue &q, const float *peaks, float *threshold, int *blocked,
                      unsigned *blocks, unsigned tiles, unsigned k) {
    constexpr unsigned lanes = 256;
    q.submit([&](sycl::handler &h) {
        sycl::local_accessor<unsigned,1> histogram(shards*bins,h);
        h.parallel_for(sycl::nd_range<1>(lanes,lanes), [=](sycl::nd_item<1> it) {
            const auto wg = it.get_group();
            const unsigned lane = it.get_local_linear_id();
            float values[tile_limit/lanes];
            const unsigned i0 = lane*(tile_limit/lanes);
            const unsigned n = i0<tiles ? sycl::min(tile_limit/lanes,tiles-i0) : 0;
            float hi = -invalid, lo = invalid;
            for (unsigned i=0; i<n; ++i) {
                values[i] = peaks[i0+i];
                lo = sycl::fmin(lo,values[i]);
                hi = sycl::fmax(hi,values[i]);
            }
            lo = sycl::reduce_over_group(wg,lo,sycl::minimum<float>());
            hi = sycl::reduce_over_group(wg,hi,sycl::maximum<float>());
            if (!sycl::isfinite(hi) || hi-lo < 1e-20f) {
                if (!lane) *blocked = -1;
                return;
            }
            const float scale = (bins-1)/(hi-lo);
            auto bin = [=](float value) { return sycl::min(unsigned((value-lo)*scale),bins-1); };
            for (unsigned i=lane;i<shards*bins;i+=lanes) histogram[i]=0;
            it.barrier(sycl::access::fence_space::local_space);
            for (unsigned i=0;i<n;++i) Counter(histogram[(lane%shards)*bins+bin(values[i])]).fetch_add(1);
            it.barrier(sycl::access::fence_space::local_space);
            unsigned in_bin=0;
            if (lane<bins) {
                for (unsigned b=0;b<shards;++b) in_bin+=histogram[b*bins+bins-1-lane];
            }
            const unsigned above=sycl::exclusive_scan_over_group(wg,in_bin,sycl::plus<unsigned>());
            const unsigned chosen=sycl::reduce_over_group(
                wg,above<k && k<=above+in_bin ? bins-1-lane : 0u,sycl::maximum<unsigned>());
            unsigned count=0;
            float lower=invalid;
            for (unsigned i=0;i<n;++i) {
                auto digit=bin(values[i]);
                count+=digit>=chosen;
                if (digit==chosen) lower=sycl::fmin(lower,values[i]);
            }
            const unsigned total=sycl::reduce_over_group(wg,count,sycl::plus<unsigned>());
            const float cut=sycl::reduce_over_group(wg,lower,sycl::minimum<float>());
            if (!lane) {
                *blocked=total<=block_limit ? int(total) : -1;
                *threshold=cut;
            }
            if (total>block_limit) return;
            unsigned pos=sycl::exclusive_scan_over_group(wg,count,sycl::plus<unsigned>());
            for (unsigned i=0;i<n;++i)
                if (values[i]>=cut) blocks[pos++]=i0+i;
        });
    });
}

void sample_shortlist(sycl::queue &q, const float *scores, const float *threshold,
                      const int *blocked, const unsigned *blocks, const float *uniform,
                      int64_t *selected, unsigned k, float temperature, float top_p) {
    constexpr unsigned lanes=128;
    q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float,1> values(candidates,h), probability(32,h);
        sycl::local_accessor<unsigned,1> ids(candidates,h), count(1,h);
        h.parallel_for(sycl::nd_range<1>(lanes,lanes),[=](sycl::nd_item<1> it)
            [[sycl::reqd_sub_group_size(32)]] {
            const unsigned lane=it.get_local_linear_id();
            const int total=*blocked;
            if (total<0) {
                if (!lane) *selected=-1;
                return;
            }
            if (!lane) count[0]=0;
            values[lane]=-invalid;
            ids[lane]=0;
            it.barrier(sycl::access::fence_space::local_space);
            const float cut=*threshold;
            for (int i=0;i<total;++i) {
                const unsigned id=blocks[i]*tile_size+lane;
                const float value=scores[id];
                if (value>=cut) {
                    const unsigned slot=Counter(count[0]).fetch_add(1);
                    if (slot<candidates) {
                        values[slot]=value;
                        ids[slot]=id;
                    }
                }
            }
            it.barrier(sycl::access::fence_space::local_space);
            const unsigned n=count[0];
            if (n<k || n>candidates) {
                if (!lane) *selected=-1;
                return;
            }
            const auto sg=it.get_sub_group();
            float value=values[lane];
            unsigned id=ids[lane];
            it.barrier(sycl::access::fence_space::local_space);
            for (unsigned width=2;width<=candidates;width*=2) {
                for (unsigned stride=width/2;stride;stride/=2) {
                    const unsigned peer=lane^stride;
                    float other;
                    unsigned other_id;
                    if (stride<32) {
                        other=sycl::permute_group_by_xor(sg,value,stride);
                        other_id=sycl::permute_group_by_xor(sg,id,stride);
                    } else {
                        values[lane]=value;
                        ids[lane]=id;
                        it.barrier(sycl::access::fence_space::local_space);
                        other=values[peer];
                        other_id=ids[peer];
                        it.barrier(sycl::access::fence_space::local_space);
                    }
                    const bool keep_high=(lane<peer)==((lane&width)==0);
                    if (keep_high ? value<other : value>other) {
                        value=other;
                        id=other_id;
                    }
                }
            }
            if (lane<=32) {
                values[lane]=value;
                ids[lane]=id;
            }
            it.barrier(sycl::access::fence_space::local_space);
            if (lane>=32) return;
            const bool tie=lane<k && lane+1<n && values[lane]==values[lane+1];
            if (sycl::any_of_group(sg,tie)) {
                // Preserve the existing Torch ordering for equal scores.
                if (!lane) *selected=-1;
                return;
            }
            const float exp=lane<k ? sycl::exp((values[lane]-values[0])/temperature) : 0.f;
            const float sum=sycl::reduce_over_group(sg,exp,sycl::plus<float>());
            probability[lane]=exp/sum;
            sycl::group_barrier(sg);
            if (lane) return;
            float limit=0.f;
            for (unsigned i=0;i<k && limit<top_p;++i) limit+=probability[i];
            const float point=(*uniform)*limit;
            float mass=0.f;
            for (unsigned i=0;i<k;++i) {
                mass+=probability[i];
                if (mass>point) {
                    *selected=ids[i];
                    return;
                }
            }
            *selected=ids[k-1];
        });
    });
}
} // namespace

extern "C" int qwen4_sample_shortlist(sycl::queue *q, const float *scores, float *peaks,
        float *threshold, int *blocked, unsigned *blocks, const float *uniform,
        int64_t *selected, unsigned size, unsigned k, float temperature, float top_p,
        char *error, size_t bytes) {
    try {
        if (size%tile_size || size/tile_size>tile_limit || size/tile_size<k
                || !k || k>32 || !(temperature>0.f) || !(top_p>0.f && top_p<=1.f))
            throw std::invalid_argument("unsupported vocabulary shortlist layout or sampling parameters");
        tile_maxima(*q,scores,peaks,size/tile_size);
        shortlist_blocks(*q,peaks,threshold,blocked,blocks,size/tile_size,k);
        sample_shortlist(*q,scores,threshold,blocked,blocks,uniform,selected,k,temperature,top_p);
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(error,bytes,"%s",ex.what());
        return 1;
    }
}
