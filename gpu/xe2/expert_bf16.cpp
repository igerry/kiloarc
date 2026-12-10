// Expand two 4-bit codes per byte to a VNNI pair of exact BF16 values.
// The scale belongs to the full 32-input dot (16 inputs for NVFP4) and is applied in FP32.
//
// Weight formats of the routed experts. Every format keeps the same packet
// layout: per expert, 16-output tile and 32-input group, the codes of each
// projection (256 bytes) followed by its scales.
//   int4   signed INT4, one BF16 scale per 32 inputs
//   gptq   signed INT4, one FP16 scale per 32 inputs
//   mxfp4  E2M1, one power-of-two scale per 32 inputs (stored as BF16)
//   nvfp4  E2M1, one E4M3 scale per 16 inputs (stored as E4M3 bytes), and one
//          FP32 scale per expert and projection after the packets
// E2M1 codes expand to twice their value, which keeps them integers; the
// host halves the per-expert FP32 scales to match. E4M3 converts to FP32
// exactly. All of these steps are exact, and every format's packets have
// the same size.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include "w8_group.hpp"
#include <cstdio>
#include <cstdint>
#include <type_traits>

namespace es = sycl::ext::intel::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;

enum ExpertWeights : int { int4 = 0, gptq = 1, mxfp4 = 2, nvfp4 = 3 };

template<int F> struct Format {
    static constexpr bool e2m1 = F == mxfp4 || F == nvfp4;
    static constexpr unsigned halves = F == nvfp4 ? 2 : 1;      // scales per output and 32-input group
    static constexpr bool global = F == nvfp4;
    static constexpr unsigned scales = 32;                       // scale bytes per projection and group
    static constexpr unsigned step = scales/halves;              // bytes between the two NVFP4 halves
    static constexpr unsigned gate = 512 + 2*scales;             // 576 bytes
    static constexpr unsigned down = 256 + scales;               // 288 bytes
    using scale_t = std::conditional_t<F == gptq, sycl::half, bf16>;
};

// Per-expert FP32 scales follow the packets: (gate, up) pairs, or one per expert for down.
template<int F> ESIMD_INLINE const float *global_scales(const uint8_t *packets, unsigned tiles,
                                                        unsigned groups, unsigned stride) {
    return reinterpret_cast<const float*>(packets + size_t(256)*tiles*groups*stride);
}

template<int F> ESIMD_INLINE es::simd<float,16> load_scales(const uint8_t *p) {
    if constexpr (F == nvfp4) {
        // E4M3 to FP32: sign, 4-bit exponent (bias 7), 3-bit mantissa; checkpoints have no NaN.
        es::simd<uint32_t,16> bits = es::block_load<uint8_t,16>(p);
        es::simd<uint32_t,16> exponent = (bits >> 3) & 15u, mantissa = bits & 7u;
        es::simd<uint32_t,16> wide = ((bits & 0x80u) << 24) | ((exponent + 120u) << 23) | (mantissa << 20);
        es::simd<float,16> value = wide.bit_cast_view<float>();
        es::simd<float,16> subnormal = es::simd<float,16>(mantissa) * 0x1p-9f;
        subnormal.merge(-subnormal, (bits & 0x80u) != 0);
        value.merge(subnormal, exponent == 0);
        return value;
    } else {
        using S = typename Format<F>::scale_t;
        return es::block_load<S,16>(reinterpret_cast<const S*>(p));
    }
}

template<int F=int4>
ESIMD_INLINE es::simd<bf16,256> unpack(const uint8_t *src) {
    es::simd<uint32_t,128> codes = es::block_load<uint8_t,128>(src);
    if constexpr (!Format<F>::e2m1) {
        // (code ^ 8) in the low mantissa bits of 128.0 is 136 + code exactly; subtract 136.
        es::simd<uint16_t,256> nibbles;
        nibbles.select<128,2>(0) = codes & 0xfu;
        nibbles.select<128,2>(1) = codes >> 4;
        es::simd<uint16_t,256> bits = (nibbles ^ 8u) | 0x4300u;
        es::simd<float,256> exact = bits.bit_cast_view<bf16>().read();
        exact -= 136.f;
        return exact;
    } else {
        // Magnitudes 0..7 of E2M1 are 0, .5, 1, 1.5, 2, 3, 4, 6; twice that is
        // 0, 1, 2, 3, 4, 6, 8, 12, whose BF16 bits are 0x3f80 + 0x40*m from m=2 on.
        es::simd<uint32_t,128> spread = (codes & 0xfu) | ((codes << 12) & 0xf0000u);
        es::simd<uint16_t,256> nibble = spread.bit_cast_view<uint16_t>();
        es::simd<uint16_t,256> magnitude = nibble & 7;
        es::simd<uint16_t,256> bits = magnitude*0x40 + 0x3f80;
        bits.merge(es::simd<uint16_t,256>(0x3f80), magnitude == 1);
        bits.merge(es::simd<uint16_t,256>(0), magnitude == 0);
        bits |= (nibble & 8) << 12;
        es::simd<bf16,256> values = bits.bit_cast_view<bf16>();
        return values;
    }
}


template<typename Activation, unsigned SharedRows=0, int F=int4>
static int gate_xmx(sycl::queue *q, const bf16 *x, const int64_t *ids,
        const uint8_t *packets, Activation *act, size_t tokens, char *err, size_t n,
        const bf16 *shared_input=nullptr, const int8_t *shared_weight=nullptr,
        const bf16 *shared_scale=nullptr, bf16 *shared_output=nullptr) {
    try {
        constexpr unsigned width=16, inner=512, hidden=2048, routes=8, parts=8;
        constexpr unsigned routed_tiles = routes*(inner/width);
        const size_t tiles = tokens*routed_tiles + SharedRows*(hidden/width);
        q->parallel_for(sycl::nd_range<1>(tiles*parts,parts),
                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            es::slm_init<parts*width*2*sizeof(float)>();
            const unsigned tile=it.get_group_linear_id(), part=it.get_local_linear_id();
            if constexpr (SharedRows != 0) {
                constexpr unsigned outputs=hidden/width;
                if (tile >= SharedRows*routed_tiles) {
                    const unsigned id = tile-SharedRows*routed_tiles;
                    const unsigned row = SharedRows == 1 ? 0 : id/outputs;
                    const unsigned row_tile = SharedRows == 1 ? id : id%outputs;
                    es::simd<float,width> sum=0;
                    for (unsigned g=part; g<inner/32; g+=parts) {
                        const unsigned block=row_tile*(inner/32)+g;
                        auto dot=w8::group_dot(shared_weight+block*512, shared_input+row*inner+g*32);
                        es::simd<float,width> scale=es::block_load<bf16,width>(shared_scale+block*width);
                        sum+=dot*scale;
                    }
                    es::slm_block_store<float,width>(part*width*sizeof(float), sum);
                    es::barrier();
                    if (!part) {
                        for (unsigned j=1; j<parts; ++j)
                            sum+=es::slm_block_load<float,width>(j*width*sizeof(float));
                        es::simd<bf16,width> result=sum;
                        es::block_store(shared_output+row*hidden+row_tile*width,result);
                    }
                    return;
                }
            }
            const unsigned slot=tile/(inner/width), token=slot/routes;
            const size_t base=(size_t(ids[slot])*(inner/width)+tile%(inner/width))*(hidden/32);
            es::simd<float,width> gate=0, up=0, zero=0;
            for (unsigned g=part; g<hidden/32; g+=parts) {
                const uint8_t *p=packets+(base+g)*Format<F>::gate;
                const bf16 *input=x+token*hidden+g*32;
                auto a=es::block_load<bf16,width>(input);
                auto b=es::block_load<bf16,width>(input+width);
                if constexpr (Format<F>::halves == 1) {
                    auto gv=es::xmx::dpas<8,1,float>(zero,unpack<F>(p),a);
                    auto uv=es::xmx::dpas<8,1,float>(zero,unpack<F>(p+256),a);
                    gv=es::xmx::dpas<8,1,float>(gv,unpack<F>(p+128),b);
                    uv=es::xmx::dpas<8,1,float>(uv,unpack<F>(p+384),b);
                    es::simd<float,width> gs=load_scales<F>(p+512);
                    es::simd<float,width> us=load_scales<F>(p+512+Format<F>::scales);
                    gate+=gv*gs;
                    up+=uv*us;
                } else {
                    auto g0=es::xmx::dpas<8,1,float>(zero,unpack<F>(p),a);
                    auto g1=es::xmx::dpas<8,1,float>(zero,unpack<F>(p+128),b);
                    auto u0=es::xmx::dpas<8,1,float>(zero,unpack<F>(p+256),a);
                    auto u1=es::xmx::dpas<8,1,float>(zero,unpack<F>(p+384),b);
                    constexpr unsigned g=512, u=512+Format<F>::scales, step=Format<F>::step;
                    gate+=g0*load_scales<F>(p+g);
                    gate+=g1*load_scales<F>(p+g+step);
                    up+=u0*load_scales<F>(p+u);
                    up+=u1*load_scales<F>(p+u+step);
                }
            }
            es::slm_block_store<float,width>(part*128,gate);
            es::slm_block_store<float,width>(part*128+64,up);
            es::barrier();
            if (!part) {
                for (unsigned j=1;j<parts;++j) {
                    gate+=es::slm_block_load<float,width>(j*128);
                    up+=es::slm_block_load<float,width>(j*128+64);
                }
                if constexpr (Format<F>::global) {
                    const float *scale=global_scales<F>(packets,inner/width,hidden/32,Format<F>::gate)+2*ids[slot];
                    gate*=scale[0];
                    up*=scale[1];
                }
                es::simd<Activation,width> activated = gate*up/(1.f+es::exp(-gate));
                es::block_store(act+tile*width,activated);
            }
        });
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(err,n,"%s",ex.what());
        return 1;
    }
}

extern "C" int qwen4_gate_xmx(sycl::queue *q, const bf16 *x, const int64_t *ids,
        const uint8_t *packets, float *act, size_t tokens, char *err, size_t n) {
    return gate_xmx(q,x,ids,packets,act,tokens,err,n);
}

extern "C" int qwen4_gate_xmx_bf16(sycl::queue *q, const bf16 *x, const int64_t *ids,
        const uint8_t *packets, bf16 *act, size_t tokens, char *err, size_t n) {
    return gate_xmx(q,x,ids,packets,act,tokens,err,n);
}

extern "C" int qwen4_gate_xmx_shared_down(sycl::queue *q, const bf16 *x, const int64_t *ids,
        const uint8_t *packets, bf16 *act, const bf16 *shared_input, const int8_t *weight,
        const bf16 *scales, bf16 *out, char *err, size_t n) {
    return gate_xmx<bf16,1>(q,x,ids,packets,act,1,err,n,shared_input,weight,scales,out);
}

extern "C" int qwen4_gate_xmx_shared_down_pair(sycl::queue *q, const bf16 *x, const int64_t *ids,
        const uint8_t *packets, bf16 *act, const bf16 *shared_input, const int8_t *weight,
        const bf16 *scales, bf16 *out, char *err, size_t n) {
    return gate_xmx<bf16,2>(q,x,ids,packets,act,2,err,n,shared_input,weight,scales,out);
}

extern "C" int qwen4_gate_xmx_shared_down_three(sycl::queue *q, const bf16 *x, const int64_t *ids,
        const uint8_t *packets, bf16 *act, const bf16 *shared_input, const int8_t *weight,
        const bf16 *scales, bf16 *out, char *err, size_t n) {
    return gate_xmx<bf16,3>(q,x,ids,packets,act,3,err,n,shared_input,weight,scales,out);
}

extern "C" int qwen4_gate_xmx_shared_down_four(sycl::queue *q, const bf16 *x, const int64_t *ids,
        const uint8_t *packets, bf16 *act, const bf16 *shared_input, const int8_t *weight,
        const bf16 *scales, bf16 *out, char *err, size_t n) {
    return gate_xmx<bf16,4>(q,x,ids,packets,act,4,err,n,shared_input,weight,scales,out);
}

// A workgroup produces 16 output channels from all eight selected experts.
// Each 288-byte packet contains 32 signed INT4 codes per output and its scale.
template<int F=int4>
static int down_xmx(sycl::queue *q, const int64_t *ids, const float *weights,
        const uint8_t *packets, const bf16 *act, bf16 *out, const bf16 *shared,
        const uint16_t *shared_gate, const bf16 *sigmoid, size_t tokens, char *err, size_t n) {
    try {
        constexpr unsigned width=16, hidden=2048, inner=512, routes=8, parts=4;
        constexpr unsigned tiles=hidden/width, groups=inner/32, local=routes*parts;
        q->parallel_for(sycl::nd_range<1>(tokens*tiles*local,local),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                es::slm_init<local*width*sizeof(float)>();
                const unsigned job=it.get_group_linear_id(), thread=it.get_local_linear_id();
                const unsigned token=job/tiles, route=thread/parts, part=thread%parts;
                const unsigned slot=token*routes+route;
                const size_t base=(size_t(ids[slot])*tiles+job%tiles)*groups;
                es::simd<float,width> sum=0, zero=0;
                for (unsigned g=part; g<groups; g+=parts) {
                    const uint8_t *p=packets+(base+g)*Format<F>::down;
                    const bf16 *a=act+slot*inner+g*32;
                    if constexpr (Format<F>::halves == 1) {
                        auto dot=es::xmx::dpas<8,1,float>(zero,unpack<F>(p),es::block_load<bf16,width>(a));
                        dot=es::xmx::dpas<8,1,float>(dot,unpack<F>(p+128),es::block_load<bf16,width>(a+width));
                        es::simd<float,width> scale=load_scales<F>(p+256);
                        sum+=dot*scale;
                    } else {
                        auto d0=es::xmx::dpas<8,1,float>(zero,unpack<F>(p),es::block_load<bf16,width>(a));
                        auto d1=es::xmx::dpas<8,1,float>(zero,unpack<F>(p+128),es::block_load<bf16,width>(a+width));
                        sum+=d0*load_scales<F>(p+256);
                        sum+=d1*load_scales<F>(p+256+Format<F>::step);
                    }
                }
                const unsigned offset=thread*width*sizeof(float);
                es::slm_block_store<float,width>(offset,sum);
                es::barrier();
                if (!part) {
                    for (unsigned j=1; j<parts; ++j)
                        sum+=es::slm_block_load<float,width>(offset+j*width*sizeof(float));
                    if constexpr (Format<F>::global)
                        sum*=global_scales<F>(packets,tiles,groups,Format<F>::down)[ids[slot]];
                    es::slm_block_store<float,width>(offset,sum);
                }
                es::barrier();
                if (!thread) {
                    es::simd<float,width> mixed=0;
                    for (unsigned r=0; r<routes; ++r)
                        mixed+=es::slm_block_load<float,width>(r*parts*width*sizeof(float))*weights[token*routes+r];
                    es::simd<bf16,width> result=mixed;
                    if (shared) {
                        es::simd<float,width> values=es::block_load<bf16,width>(shared+job*width);
                        es::simd<bf16,width> scaled=values*float(sigmoid[shared_gate[token]]);
                        es::simd<float,width> left=result, right=scaled;
                        result=left+right;
                    }
                    es::block_store(out+job*width,result);
                }
            });
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(err,n,"%s",ex.what());
        return 1;
    }
}

extern "C" int qwen4_down_xmx_bf16(sycl::queue *q, const int64_t *ids, const float *weights,
        const uint8_t *packets, const bf16 *act, bf16 *out, const bf16 *shared,
        const uint16_t *shared_gate, const bf16 *sigmoid, size_t tokens, char *err, size_t n) {
    return down_xmx(q,ids,weights,packets,act,out,shared,shared_gate,sigmoid,tokens,err,n);
}

// Match the one-token kernel's K partitions and FP32 merge order. Each DPAS
// now applies one weight tile to eight different tokens routed to that expert.
constexpr unsigned batch_rows = 8;
constexpr unsigned map_stride = batch_rows + 1;

static void route_tiles(sycl::queue &q, const int64_t *ids, const int64_t *order,
                        int32_t *map, unsigned slots, unsigned max_tiles) {
    constexpr unsigned experts = 256;
    q.parallel_for(sycl::nd_range<1>(experts, experts), [=](sycl::nd_item<1> it) {
        const unsigned e = it.get_local_linear_id();
        auto lower = [&](unsigned key) {
            unsigned lo = 0, hi = slots;
            while (lo < hi) {
                unsigned mid = lo + (hi - lo)/2;
                if (ids[order[mid]] < key) lo = mid+1;
                else hi = mid;
            }
            return lo;
        };
        const unsigned start = lower(e), end = lower(e+1);
        const unsigned tiles = (end-start+batch_rows-1)/batch_rows;
        const unsigned first = sycl::exclusive_scan_over_group(it.get_group(), tiles, sycl::plus<unsigned>());
        const unsigned total = sycl::reduce_over_group(it.get_group(), tiles, sycl::plus<unsigned>());
        for (unsigned i = 0; i < tiles; ++i) {
            int32_t *entry = map + (first+i)*map_stride;
            entry[0] = e;
            for (unsigned m = 0; m < batch_rows; ++m) {
                unsigned pos = start+i*batch_rows+m;
                entry[1+m] = pos < end ? int32_t(order[pos]) : -1;
            }
        }
        for (unsigned i = total+e; i < max_tiles; i += experts) map[i*map_stride] = -1;
    });
}

// Each routed slot is independent until the final top-8 sum in original slot order.
template<unsigned Batch, bool Limited=false>
static void counted_route_tiles(sycl::queue &q, const int64_t *ids, int32_t *map,
                                unsigned slots, unsigned max_tiles, const int64_t *valid_tokens) {
    constexpr unsigned experts = 256;
    q.submit([&](sycl::handler &handler) {
        sycl::local_accessor<unsigned,1> count(experts,handler), first(experts,handler);
        handler.parallel_for(sycl::nd_range<1>(experts,experts), [=](sycl::nd_item<1> it) {
            using Counter = sycl::atomic_ref<unsigned,sycl::memory_order::relaxed,
                                             sycl::memory_scope::work_group,sycl::access::address_space::local_space>;
            const unsigned lane = it.get_local_linear_id();
            unsigned live_slots = slots;
            if constexpr (Limited) live_slots = sycl::min(slots, 8u * unsigned(*valid_tokens));
            count[lane] = 0;
            it.barrier(sycl::access::fence_space::local_space);
            for (unsigned i=lane; i<live_slots; i+=experts) Counter(count[ids[i]]).fetch_add(1);
            it.barrier(sycl::access::fence_space::local_space);
            const unsigned tiles = (count[lane]+Batch-1)/Batch;
            const unsigned base = sycl::exclusive_scan_over_group(it.get_group(),tiles,sycl::plus<unsigned>());
            const unsigned total = sycl::reduce_over_group(it.get_group(),tiles,sycl::plus<unsigned>());
            first[lane] = base;
            for (unsigned t=0; t<tiles; ++t) {
                int32_t *entry = map+(base+t)*(Batch+1);
                entry[0] = lane;
                for (unsigned r=1; r<=Batch; ++r) entry[r] = -1;
            }
            for (unsigned t=total+lane; t<max_tiles; t+=experts) map[t*(Batch+1)] = -1;
            count[lane] = 0;
            it.barrier(sycl::access::fence_space::global_and_local);
            for (unsigned i=lane; i<live_slots; i+=experts) {
                const unsigned expert = ids[i];
                const unsigned offset = Counter(count[expert]).fetch_add(1);
                map[(first[expert]+offset/Batch)*(Batch+1)+1+offset%Batch] = i;
            }
        });
    });
}

// Cols adjacent 16-output tiles per work-item share each activation load. Every output keeps the same K partition,
// group order and FP32 scaling whatever Cols is.
template<unsigned N>
ESIMD_INLINE void slm_store_pieces(unsigned offset, es::simd<float,N> value) {
    #pragma unroll
    for (unsigned i=0; i<N; i+=128)
        es::slm_block_store<float,128>(offset+i*sizeof(float),value.template select<128,1>(i));
}

template<unsigned N>
ESIMD_INLINE es::simd<float,N> slm_load_pieces(unsigned offset) {
    es::simd<float,N> value;
    #pragma unroll
    for (unsigned i=0; i<N; i+=128)
        value.template select<128,1>(i)=es::slm_block_load<float,128>(offset+i*sizeof(float));
    return value;
}

template<bool Gate, unsigned Batch=batch_rows, bool Packed=false, bool Serial=false, int F=int4, unsigned Cols=1>
static void grouped_projection(sycl::queue &q, const int32_t *map, const bf16 *x,
                               const uint8_t *packets, bf16 *activated, float *down, unsigned max_tiles) {
    constexpr unsigned width=16, lanes=Batch*width, in=Gate?2048:512, out=Gate?512:2048;
    static_assert(!Serial || (Packed && !Gate));
    static_assert(lanes % 128 == 0 && (out/width) % Cols == 0);
    constexpr unsigned parts=Serial?1:(Gate?8:4), groups=in/32, stride=Gate?Format<F>::gate:Format<F>::down;
    constexpr unsigned tiles=out/width, jobs=tiles/Cols, span=Cols*lanes;
    constexpr unsigned part_bytes=span*sizeof(float)*(Gate?2:1);
    q.parallel_for(sycl::nd_range<1>(size_t(max_tiles)*jobs*parts,parts),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        if constexpr (!Serial) es::slm_init<parts*part_bytes>();
        const unsigned job=it.get_group_linear_id(), part=it.get_local_linear_id();
        const unsigned route=job/jobs, first=job%jobs*Cols;
        const int32_t *entry=map+route*(Batch+1);
        const int expert=entry[0];
        if (expert < 0) return;
        es::simd<float,span> sum=0, up=0;
        for (unsigned g=part; g<groups; g+=parts) {
            es::simd<bf16,Batch*width> a,b;
            if constexpr (Packed && !Gate) {
                static_assert(Batch == 8);
                const size_t offset = (size_t(route)*in + g*32)*Batch;
                a=es::block_load<bf16,8*width>(x+offset);
                b=es::block_load<bf16,8*width>(x+offset+8*width);
            } else {
                #pragma unroll
                for (unsigned m=0; m<Batch; ++m) {
                    const int index=entry[1+m];
                    const unsigned slot=index<0 ? entry[1] : index;
                    const bf16 *v=x+size_t(Gate?slot/8:slot)*in+g*32;
                    a.template select<width,1>(m*width)=es::block_load<bf16,width>(v);
                    b.template select<width,1>(m*width)=es::block_load<bf16,width>(v+width);
                }
            }
            #pragma unroll
            for (unsigned c=0; c<Cols; ++c) {
                const uint8_t *p=packets+((size_t(expert)*tiles+first+c)*groups+g)*stride;
                auto w0 = unpack<F>(p), w1 = unpack<F>(p+128);
                es::simd<bf16,256> u0,u1;
                constexpr unsigned scales=Gate?512:256, step=Format<F>::step;
                es::simd<float,width> scale=load_scales<F>(p+scales), scale1;
                es::simd<float,width> us, us1;
                if constexpr (Format<F>::halves == 2) scale1=load_scales<F>(p+scales+step);
                if constexpr (Gate) {
                    u0=unpack<F>(p+256); u1=unpack<F>(p+384);
                    us=load_scales<F>(p+scales+Format<F>::scales);
                    if constexpr (Format<F>::halves == 2) us1=load_scales<F>(p+scales+Format<F>::scales+step);
                }
                #pragma unroll
                for (unsigned start=0; start<Batch; start+=8) {
                    const es::simd<bf16,8*width> as=a.template select<8*width,1>(start*width);
                    const es::simd<bf16,8*width> bs=b.template select<8*width,1>(start*width);
                    const unsigned at=c*lanes+start*width;
                    es::simd<float,8*width> zero=0;
                    if constexpr (Format<F>::halves == 1) {
                        auto dot=es::xmx::dpas<8,8,float>(zero,w0,as);
                        dot=es::xmx::dpas<8,8,float>(dot,w1,bs);
                        #pragma unroll
                        for (unsigned m=0; m<8; ++m)
                            sum.template select<width,1>(at+m*width)+=dot.template select<width,1>(m*width)*scale;
                        if constexpr (Gate) {
                            auto ud=es::xmx::dpas<8,8,float>(zero,u0,as);
                            ud=es::xmx::dpas<8,8,float>(ud,u1,bs);
                            #pragma unroll
                            for (unsigned m=0; m<8; ++m)
                                up.template select<width,1>(at+m*width)+=ud.template select<width,1>(m*width)*us;
                        }
                    } else {
                        auto d0=es::xmx::dpas<8,8,float>(zero,w0,as);
                        auto d1=es::xmx::dpas<8,8,float>(zero,w1,bs);
                        #pragma unroll
                        for (unsigned m=0; m<8; ++m) {
                            sum.template select<width,1>(at+m*width)+=d0.template select<width,1>(m*width)*scale;
                            sum.template select<width,1>(at+m*width)+=d1.template select<width,1>(m*width)*scale1;
                        }
                        if constexpr (Gate) {
                            auto e0=es::xmx::dpas<8,8,float>(zero,u0,as);
                            auto e1=es::xmx::dpas<8,8,float>(zero,u1,bs);
                            #pragma unroll
                            for (unsigned m=0; m<8; ++m) {
                                up.template select<width,1>(at+m*width)+=e0.template select<width,1>(m*width)*us;
                                up.template select<width,1>(at+m*width)+=e1.template select<width,1>(m*width)*us1;
                            }
                        }
                    }
                }
            }
        }
        if constexpr (!Serial) {
            slm_store_pieces<span>(part*part_bytes,sum);
            if constexpr (Gate) slm_store_pieces<span>(part*part_bytes+span*sizeof(float),up);
            es::barrier();
        }
        if (part) return;
        if constexpr (!Serial) {
            for (unsigned j=1; j<parts; ++j) {
                sum+=slm_load_pieces<span>(j*part_bytes);
                if constexpr (Gate) up+=slm_load_pieces<span>(j*part_bytes+span*sizeof(float));
            }
        }
        if constexpr (Format<F>::global) {
            const float *global=global_scales<F>(packets,tiles,groups,stride);
            if constexpr (Gate) {
                sum*=global[2*expert];
                up*=global[2*expert+1];
            } else sum*=global[expert];
        }
        if constexpr (Gate) sum=sum*up/(1.f+es::exp(-sum));
        #pragma unroll
        for (unsigned c=0; c<Cols; ++c) {
            const unsigned tile=first+c;
            if constexpr (Packed && Gate) {
                // Gate and down share this route tile. Write its BF16 DPAS
                // operand directly, including the harmless inactive tail lanes.
                static_assert(Batch == 8);
                es::simd<bf16,lanes> packed=sum.template select<lanes,1>(c*lanes);
                es::block_store(activated+(size_t(route)*tiles+tile)*lanes,packed);
                continue;
            } else {
                #pragma unroll
                for (unsigned m=0; m<Batch; ++m) {
                    const int slot=entry[1+m];
                    if (slot>=0) {
                        const size_t offset=size_t(slot)*out+tile*width;
                        es::simd<float,width> row=sum.template select<width,1>(c*lanes+m*width);
                        if constexpr (Gate) {
                            es::simd<bf16,width> rounded=row;
                            es::block_store(activated+offset,rounded);
                        } else es::block_store(down+offset,row);
                    }
                }
            }
        }
    });
}

// Prompt chunks: two column tiles per work-item (measured on the B70: about a quarter faster than one).
template<unsigned Batch, bool Packed=false, bool SerialDown=false, bool Limited=false, int F=int4,
         unsigned Cols=(Packed ? 2 : 1)>
static int grouped_xmx(sycl::queue *q, const bf16 *x, const int64_t *ids,
        const int64_t *order, const float *weights, const uint8_t *gate_up, const uint8_t *down,
        int32_t *map, bf16 *act, float *partial, bf16 *out, const bf16 *shared,
        const uint16_t *shared_gate, const bf16 *sigmoid, size_t tokens, char *err, size_t n,
        const int64_t *valid_tokens=nullptr) {
    try {
        const unsigned slots=tokens*8, max_tiles=(slots+Batch-1)/Batch+256;
        if (order) {
            if constexpr (Batch == 8) route_tiles(*q,ids,order,map,slots,max_tiles);
            else throw std::invalid_argument("16-slot projection requires counted routes");
        } else counted_route_tiles<Batch,Limited>(*q,ids,map,slots,max_tiles,valid_tokens);
        grouped_projection<true,Batch,Packed,false,F,Cols>(*q,map,x,gate_up,act,partial,max_tiles);
        grouped_projection<false,Batch,Packed,SerialDown,F,Cols>(*q,map,act,down,act,partial,max_tiles);
        q->parallel_for(sycl::range<1>(tokens*2048/16),[=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            const unsigned token=id[0]/128, col=id[0]%128*16;
            if constexpr (Limited) {
                if (token >= unsigned(*valid_tokens)) {
                    es::simd<bf16,16> zeros = bf16(0.f);
                    es::block_store(out+id[0]*16, zeros);
                    return;
                }
            }
            es::simd<float,16> sum=0;
            for (unsigned r=0; r<8; ++r) {
                const unsigned slot=token*8+r;
                sum+=es::block_load<float,16>(partial+size_t(slot)*2048+col)*weights[slot];
            }
            es::simd<bf16,16> result=sum;
            if (shared) {
                es::simd<float,16> values=es::block_load<bf16,16>(shared+id[0]*16);
                es::simd<bf16,16> scaled=values*float(sigmoid[shared_gate[token]]);
                es::simd<float,16> left=result,right=scaled;
                result=left+right;
            }
            es::block_store(out+id[0]*16,result);
        });
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(err,n,"%s",ex.what());
        return 1;
    }
}

extern "C" int qwen4_grouped_xmx(sycl::queue *q, const bf16 *x, const int64_t *ids,
        const int64_t *order, const float *weights, const uint8_t *gate_up, const uint8_t *down,
        int32_t *map, bf16 *act, float *partial, bf16 *out, const bf16 *shared,
        const uint16_t *shared_gate, const bf16 *sigmoid, size_t tokens, char *err, size_t n) {
    return grouped_xmx<8>(q,x,ids,order,weights,gate_up,down,map,act,partial,out,shared,shared_gate,sigmoid,tokens,err,n);
}

extern "C" int qwen4_counted_xmx8(sycl::queue *q, const bf16 *x, const int64_t *ids,
        const int64_t *order, const float *weights, const uint8_t *gate_up, const uint8_t *down,
        int32_t *map, bf16 *act, float *partial, bf16 *out, const bf16 *shared,
        const uint16_t *shared_gate, const bf16 *sigmoid, size_t tokens, char *err, size_t n) {
    return grouped_xmx<8>(q,x,ids,order,weights,gate_up,down,map,act,partial,out,shared,shared_gate,sigmoid,tokens,err,n);
}

extern "C" int qwen4_counted_xmx16(sycl::queue *q, const bf16 *x, const int64_t *ids,
        const int64_t *order, const float *weights, const uint8_t *gate_up, const uint8_t *down,
        int32_t *map, bf16 *act, float *partial, bf16 *out, const bf16 *shared,
        const uint16_t *shared_gate, const bf16 *sigmoid, size_t tokens, char *err, size_t n) {
    return grouped_xmx<16>(q,x,ids,order,weights,gate_up,down,map,act,partial,out,shared,shared_gate,sigmoid,tokens,err,n);
}
extern "C" int qwen4_counted_xmx8_packed(sycl::queue *q, const bf16 *x, const int64_t *ids,
        const int64_t *order, const float *weights, const uint8_t *gate_up, const uint8_t *down,
        int32_t *map, bf16 *act, float *partial, bf16 *out, const bf16 *shared,
        const uint16_t *shared_gate, const bf16 *sigmoid, size_t tokens, char *err, size_t n) {
    // Stream the packed down-projection groups in one work-item per tile.
    return grouped_xmx<8,true,true>(q,x,ids,order,weights,gate_up,down,map,act,partial,out,shared,shared_gate,sigmoid,tokens,err,n);
}

extern "C" int qwen4_counted_xmx8_packed_limited(sycl::queue *q, const bf16 *x, const int64_t *ids,
        const int64_t *order, const float *weights, const uint8_t *gate_up, const uint8_t *down,
        int32_t *map, bf16 *act, float *partial, bf16 *out, const bf16 *shared,
        const uint16_t *shared_gate, const bf16 *sigmoid, const int64_t *valid_tokens,
        size_t tokens, char *err, size_t n) {
    if (order || !valid_tokens) {
        std::snprintf(err,n,"bounded prompts require counted expert routes and a device length");
        return 1;
    }
    return grouped_xmx<8,true,true,true>(q,x,ids,order,weights,gate_up,down,map,act,partial,out,
                                         shared,shared_gate,sigmoid,tokens,err,n,valid_tokens);
}

// The same entry points for the other expert weight formats, named with a suffix.
#define QWEN4_EXPERT_FORMAT(F, SUFFIX) \
extern "C" int qwen4_gate_xmx_bf16_##SUFFIX(sycl::queue *q, const bf16 *x, const int64_t *ids, \
        const uint8_t *packets, bf16 *act, size_t tokens, char *err, size_t n) { \
    return gate_xmx<bf16,0,F>(q,x,ids,packets,act,tokens,err,n); \
} \
extern "C" int qwen4_gate_xmx_shared_down_##SUFFIX(sycl::queue *q, const bf16 *x, const int64_t *ids, \
        const uint8_t *packets, bf16 *act, const bf16 *shared_input, const int8_t *weight, \
        const bf16 *scales, bf16 *out, char *err, size_t n) { \
    return gate_xmx<bf16,1,F>(q,x,ids,packets,act,1,err,n,shared_input,weight,scales,out); \
} \
extern "C" int qwen4_gate_xmx_shared_down_pair_##SUFFIX(sycl::queue *q, const bf16 *x, const int64_t *ids, \
        const uint8_t *packets, bf16 *act, const bf16 *shared_input, const int8_t *weight, \
        const bf16 *scales, bf16 *out, char *err, size_t n) { \
    return gate_xmx<bf16,2,F>(q,x,ids,packets,act,2,err,n,shared_input,weight,scales,out); \
} \
extern "C" int qwen4_gate_xmx_shared_down_three_##SUFFIX(sycl::queue *q, const bf16 *x, const int64_t *ids, \
        const uint8_t *packets, bf16 *act, const bf16 *shared_input, const int8_t *weight, \
        const bf16 *scales, bf16 *out, char *err, size_t n) { \
    return gate_xmx<bf16,3,F>(q,x,ids,packets,act,3,err,n,shared_input,weight,scales,out); \
} \
extern "C" int qwen4_gate_xmx_shared_down_four_##SUFFIX(sycl::queue *q, const bf16 *x, const int64_t *ids, \
        const uint8_t *packets, bf16 *act, const bf16 *shared_input, const int8_t *weight, \
        const bf16 *scales, bf16 *out, char *err, size_t n) { \
    return gate_xmx<bf16,4,F>(q,x,ids,packets,act,4,err,n,shared_input,weight,scales,out); \
} \
extern "C" int qwen4_down_xmx_bf16_##SUFFIX(sycl::queue *q, const int64_t *ids, const float *weights, \
        const uint8_t *packets, const bf16 *act, bf16 *out, const bf16 *shared, \
        const uint16_t *shared_gate, const bf16 *sigmoid, size_t tokens, char *err, size_t n) { \
    return down_xmx<F>(q,ids,weights,packets,act,out,shared,shared_gate,sigmoid,tokens,err,n); \
} \
extern "C" int qwen4_counted_xmx8_packed_##SUFFIX(sycl::queue *q, const bf16 *x, const int64_t *ids, \
        const int64_t *order, const float *weights, const uint8_t *gate_up, const uint8_t *down, \
        int32_t *map, bf16 *act, float *partial, bf16 *out, const bf16 *shared, \
        const uint16_t *shared_gate, const bf16 *sigmoid, size_t tokens, char *err, size_t n) { \
    return grouped_xmx<8,true,true,false,F>(q,x,ids,order,weights,gate_up,down,map,act,partial,out, \
                                            shared,shared_gate,sigmoid,tokens,err,n); \
} \
extern "C" int qwen4_counted_xmx8_packed_limited_##SUFFIX(sycl::queue *q, const bf16 *x, const int64_t *ids, \
        const int64_t *order, const float *weights, const uint8_t *gate_up, const uint8_t *down, \
        int32_t *map, bf16 *act, float *partial, bf16 *out, const bf16 *shared, \
        const uint16_t *shared_gate, const bf16 *sigmoid, const int64_t *valid_tokens, \
        size_t tokens, char *err, size_t n) { \
    if (order || !valid_tokens) { \
        std::snprintf(err,n,"bounded prompts require counted expert routes and a device length"); \
        return 1; \
    } \
    return grouped_xmx<8,true,true,true,F>(q,x,ids,order,weights,gate_up,down,map,act,partial,out, \
                                           shared,shared_gate,sigmoid,tokens,err,n,valid_tokens); \
}

QWEN4_EXPERT_FORMAT(gptq, gptq)
QWEN4_EXPERT_FORMAT(mxfp4, mxfp4)
QWEN4_EXPERT_FORMAT(nvfp4, nvfp4)
