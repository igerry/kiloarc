// Qwen4 sparse prompt attention. The indexer emits sorted four-token groups.
// Pack each physical group once, then read it directly for each query row.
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

namespace {
constexpr unsigned dim=256, width=16, per_kv=8, heads=16, kv_heads=2;
constexpr unsigned group=4, group_values=group*width, channels=dim/width;
constexpr unsigned budget=2048, slots=budget+group-1, pitch=budget+width;
constexpr unsigned tiles=pitch/width;

inline unsigned selected_count(size_t context, size_t rows, unsigned row) {
    const unsigned length=context-rows+row+1;
    return (length<budget ? length/group*group : budget)+length%group;
}

void pack(sycl::queue &queue, const bf16 *keys, const bf16 *values, bf16 *packed_keys,
          bf16 *packed_values, size_t context, size_t stride, size_t group_stride, size_t begin, size_t end) {
    const auto groups=end-begin;
    queue.parallel_for(sycl::range<1>(kv_heads*groups*channels),[=](sycl::id<1> index) SYCL_ESIMD_KERNEL {
        const unsigned job=index[0], kv=job/(groups*channels), physical=begin+(job/channels)%groups;
        const unsigned channel=(job%channels)*width;
        es::simd<bf16,group_values> key_tile=bf16(0.f), value_tile=bf16(0.f);
        #pragma unroll
        for (unsigned j=0;j<group;++j) {
            const unsigned position=physical*group+j;
            if (position<context) {
                const size_t at=(kv*stride+position)*dim+channel;
                auto k=es::block_load<bf16,width>(keys+at);
                auto v=es::block_load<bf16,width>(values+at);
                #pragma unroll
                for (unsigned pair=0;pair<width/2;++pair)
                    key_tile.template select<2,1>(pair*2*group+2*j)=k.template select<2,1>(pair*2);
                value_tile.template select<width,2>((j/2)*2*width+j%2)=v;
            }
        }
        const size_t destination=((kv*group_stride+physical)*channels+job%channels)*group_values;
        es::block_store(packed_keys+destination,key_tile);
        es::block_store(packed_values+destination,value_tile);
    });
}

// One work-item scores four consecutive 16-key tiles of one (row, KV head) and loads each column's eight query
// rows once for the four (14% faster than one tile on the B70); every tile's dpas sequence is unchanged.
void dot(sycl::queue &queue, const bf16 *query, const bf16 *packed_keys, const int64_t *indices,
         bf16 *scores, size_t rows, size_t groups, float scale) {
    constexpr unsigned T=4, blocks=(tiles+T-1)/T;
    queue.parallel_for(sycl::range<1>(rows*kv_heads*blocks),[=](sycl::id<1> index) SYCL_ESIMD_KERNEL {
        const unsigned job=index[0], block=job%blocks, kv=(job/blocks)%kv_heads, row=job/(blocks*kv_heads);
        const int64_t *selected=indices+row*slots;
        int physical[T][width/group];
        #pragma unroll
        for (unsigned t=0;t<T;++t) {
            #pragma unroll
            for (unsigned k=0;k<width/group;++k) {
                const unsigned pick=(block*T+t)*width+k*group;
                int64_t position=pick<slots ? selected[pick] : -1;
                physical[t][k]=position>=0 ? position/group : -1;
            }
        }
        es::simd<float,T*width*per_kv> accum=0.f;
        for (unsigned column=0;column<channels;++column) {
            es::simd<bf16,width*per_kv> queries;
            #pragma unroll
            for (unsigned h=0;h<per_kv;++h) {
                const auto *src=query+((kv*per_kv+h)*rows+row)*dim+column*width;
                queries.template select<width,1>(h*width)=es::block_load<bf16,width>(src);
            }
            #pragma unroll
            for (unsigned t=0;t<T;++t) {
                es::simd<bf16,width*width> key_tile=bf16(0.f);
                #pragma unroll
                for (unsigned k=0;k<width/group;++k) {
                    if (physical[t][k]>=0) {
                        const auto *src=packed_keys+((kv*groups+physical[t][k])*channels+column)*group_values;
                        auto part=es::block_load<bf16,group_values>(src);
                        key_tile.template bit_cast_view<uint32_t,width/2,width>()
                            .template select<width/2,1,group,1>(0,k*group)=
                            part.template bit_cast_view<uint32_t,width/2,group>();
                    }
                }
                es::simd<float,width*per_kv> acc=accum.template select<width*per_kv,1>(t*width*per_kv);
                accum.template select<width*per_kv,1>(t*width*per_kv)=
                    es::xmx::dpas<8,per_kv,float>(acc,key_tile,queries);
            }
        }
        #pragma unroll
        for (unsigned t=0;t<T;++t) {
            const unsigned tile=block*T+t;
            if (!(tile<tiles)) continue;
            #pragma unroll
            for (unsigned h=0;h<per_kv;++h) {
                es::simd<bf16,width> raw=accum.template select<width,1>((t*per_kv+h)*width);
                es::simd<float,width> rounded=raw;
                es::simd<bf16,width> scaled=rounded*scale;
                es::block_store(scores+(row*heads+kv*per_kv+h)*pitch+tile*width,scaled);
            }
        }
    });
}

void normalize(sycl::queue &queue, bf16 *scores, size_t context, size_t rows) {
    constexpr unsigned lanes=256;
    queue.parallel_for(sycl::nd_range<1>(rows*heads*lanes,lanes),[=](sycl::nd_item<1> it) {
        const unsigned job=it.get_group_linear_id(), lane=it.get_local_linear_id();
        const unsigned length=selected_count(context,rows,job/heads);
        auto *p=scores+job*pitch;
        float local=-std::numeric_limits<float>::infinity();
        for (unsigned i=lane;i<length;i+=lanes) local=sycl::max(local,float(p[i]));
        const float largest=sycl::reduce_over_group(it.get_group(),local,sycl::maximum<float>());
        constexpr unsigned positions_per_lane=(pitch+lanes-1)/lanes;
        float weight[positions_per_lane];
        local=0.f;
        #pragma unroll
        for (unsigned j=0;j<positions_per_lane;++j) {
            const unsigned i=j*lanes+lane;
            weight[j]=i<length ? sycl::exp(float(p[i])-largest) : 0.f;
            local+=weight[j];
        }
        const float total=sycl::reduce_over_group(it.get_group(),local,sycl::plus<float>());
        #pragma unroll
        for (unsigned j=0;j<positions_per_lane;++j) {
            const unsigned i=j*lanes+lane;
            if (i<pitch) p[i]=bf16(i<length ? weight[j]/total : 0.f);
        }
    });
}

// Aggregation: a work-group of 16 parts handles four value columns of one (row, KV head); each part loads a tile's
// group numbers and attention weights once for the four columns (2.8 times faster than one column per work-group on
// the B70). The sum over parts is spread over all parts: part p adds slice p of every partial in part order, the
// order of a serial sum, then gates its slice.
constexpr unsigned agg_parts=16, agg_columns=4, agg_accumulator=width*per_kv;
constexpr unsigned agg_blocks=channels/agg_columns, agg_slice=agg_columns*agg_accumulator/agg_parts;

inline void aggregate_finish(es::simd<float,agg_columns*agg_accumulator> sum, unsigned part, unsigned block,
                             unsigned row, unsigned kv, const uint16_t *gate, const uint16_t *sigmoid, bf16 *out) {
    #pragma unroll
    for (unsigned c=0;c<agg_columns;++c)
        es::slm_block_store<float,agg_accumulator>((part*agg_columns+c)*agg_accumulator*sizeof(float),
                                                   sum.template select<agg_accumulator,1>(c*agg_accumulator));
    es::barrier();
    es::simd<float,agg_slice> total=es::slm_block_load<float,agg_slice>(part*agg_slice*sizeof(float));
    for (unsigned j=1;j<agg_parts;++j)
        total+=es::slm_block_load<float,agg_slice>((j*agg_columns*agg_accumulator+part*agg_slice)*sizeof(float));
    #pragma unroll
    for (unsigned s=0;s<agg_slice/width;++s) {
        const unsigned flat=part*agg_slice+s*width, c=flat/agg_accumulator, h=(flat%agg_accumulator)/width;
        const unsigned channel=(block*agg_columns+c)*width;
        const unsigned head=row*heads+kv*per_kv+h;
        auto code=es::block_load<uint16_t,width>(gate+head*2*dim+channel);
        es::simd<uint32_t,width> offsets=code;
        auto bits=es::gather<uint16_t,width>(sigmoid,offsets*2);
        es::simd<float,width> gating=bits.template bit_cast_view<bf16>().read();
        es::simd<bf16,width> value=total.template select<width,1>(s*width);
        es::simd<float,width> rounded=value;
        es::simd<bf16,width> result=rounded*gating;
        es::block_store(out+head*dim+channel,result);
    }
}

void aggregate(sycl::queue &queue, const bf16 *packed_values, const int64_t *indices,
               const uint16_t *gate, const uint16_t *sigmoid, const bf16 *weights, bf16 *out,
               size_t context, size_t rows, size_t groups) {
    constexpr unsigned parts=agg_parts, C=agg_columns, accumulator=agg_accumulator, blocks=agg_blocks;
    queue.parallel_for(sycl::nd_range<1>(rows*kv_heads*blocks*parts,parts),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            es::slm_init<parts*C*accumulator*sizeof(float)>();
            const unsigned job=it.get_group_linear_id(), part=it.get_local_linear_id();
            const unsigned block=job%blocks, kv=(job/blocks)%kv_heads, row=job/(blocks*kv_heads);
            const unsigned length=selected_count(context,rows,row);
            const int64_t *selected=indices+row*slots;
            const bf16 *prob=weights+(row*heads+kv*per_kv)*pitch;
            es::simd<float,C*accumulator> sum=0.f;
            for (unsigned tile=part*width;tile<length;tile+=parts*width) {
                es::simd<bf16,accumulator> attention;
                #pragma unroll
                for (unsigned h=0;h<per_kv;++h)
                    attention.template select<width,1>(h*width)=es::block_load<bf16,width>(prob+h*pitch+tile);
                unsigned physical[width/group];
                #pragma unroll
                for (unsigned k=0;k<width/group;++k) {
                    const unsigned pick=tile+k*group;
                    physical[k]=pick<length ? unsigned(selected[pick]/group) : ~0u;
                }
                #pragma unroll
                for (unsigned c=0;c<C;++c) {
                    const unsigned column=block*C+c;
                    es::simd<bf16,width*width> value_tile=bf16(0.f);
                    #pragma unroll
                    for (unsigned k=0;k<width/group;++k) {
                        if (physical[k]!=~0u) {
                            const auto *src=packed_values+((kv*groups+physical[k])*channels+column)*group_values;
                            value_tile.template select<group_values,1>(k*group_values)=
                                es::block_load<bf16,group_values>(src);
                        }
                    }
                    es::simd<float,accumulator> acc=sum.template select<accumulator,1>(c*accumulator);
                    sum.template select<accumulator,1>(c*accumulator)=
                        es::xmx::dpas<8,per_kv,float>(acc,value_tile,attention);
                }
            }
            aggregate_finish(sum,part,block,row,kv,gate,sigmoid,out);
        });
}
// Quantized cache rows (kv_format.hpp). The packed workspace keeps the BF16
// tile order of each four-position group and channel column, as codes:
//   fp8    16 columns x 64 codes, then the four FP32 position scales; 1088 bytes.
//   nvfp4  16 columns x 32 bytes of nibbles, then per column the four E4M3
//          position scales of that 16-channel block; 576 bytes.
// dot_rows and aggregate_rows rebuild each BF16 tile from these codes.
constexpr unsigned columns_bytes(int format) { return format == kv::nvfp4 ? 512 : 1024; }
constexpr unsigned packed_group_bytes(int format) { return format == kv::nvfp4 ? 576 : 1088; }

template<unsigned N>
inline void store_bytes(uint8_t *dst, const uint8_t (&src)[N]) {
    for (unsigned b=0;b<N/16;++b) {
        sycl::vec<uint8_t,16> block;
        for (unsigned i=0;i<16;++i) block[i]=src[16*b+i];
        *reinterpret_cast<sycl::vec<uint8_t,16>*>(dst+16*b)=block;
    }
}

void pack_rows(sycl::queue &queue, const uint8_t *keys, const uint8_t *values, uint8_t *packed_keys,
               uint8_t *packed_values, size_t context, size_t stride, size_t group_stride,
               size_t begin, size_t end, int format) {
    const auto groups=end-begin;
    const size_t row_bytes=kv::row_bytes(format), group_bytes=packed_group_bytes(format);
    const size_t scales=columns_bytes(format);
    queue.parallel_for(sycl::range<1>(kv_heads*groups*channels),[=](sycl::id<1> index) {
        const unsigned job=index[0], kv_head=job/(groups*channels), physical=begin+(job/channels)%groups;
        const unsigned column=job%channels;
        const size_t base=(kv_head*group_stride+physical)*group_bytes;
        uint8_t *kout=packed_keys+base, *vout=packed_values+base;
        if (format==kv::fp8) {
            uint8_t ktile[group_values]={}, vtile[group_values]={};
            for (unsigned j=0;j<group;++j) {
                const unsigned position=physical*group+j;
                float kscale=0.f, vscale=0.f;
                if (position<context) {
                    const uint8_t *krow=keys+(kv_head*stride+position)*row_bytes;
                    const uint8_t *vrow=values+(kv_head*stride+position)*row_bytes;
                    for (unsigned c=0;c<width;++c) {
                        ktile[(c/2)*2*group+2*j+c%2]=krow[column*width+c];
                        vtile[(j/2)*2*width+2*c+j%2]=vrow[column*width+c];
                    }
                    kscale=*reinterpret_cast<const float*>(krow+kv::dim);
                    vscale=*reinterpret_cast<const float*>(vrow+kv::dim);
                }
                if (!column) {
                    reinterpret_cast<float*>(kout+scales)[j]=kscale;
                    reinterpret_cast<float*>(vout+scales)[j]=vscale;
                }
            }
            store_bytes(kout+column*group_values,ktile);
            store_bytes(vout+column*group_values,vtile);
            return;
        }
        // NVFP4: a key tile byte holds channels 2p and 2p+1 of one position,
        // which is already a byte of the row. A value tile byte holds one
        // channel of positions 2q and 2q+1.
        constexpr unsigned half=group_values/2;
        uint8_t ktile[half]={}, vtile[half]={};
        uint8_t vcodes[group][width];
        for (unsigned j=0;j<group;++j) {
            const unsigned position=physical*group+j;
            uint8_t kscale=0, vscale=0;
            for (unsigned c=0;c<width;++c) vcodes[j][c]=0;
            if (position<context) {
                const uint8_t *krow=keys+(kv_head*stride+position)*row_bytes;
                const uint8_t *vrow=values+(kv_head*stride+position)*row_bytes;
                for (unsigned p=0;p<width/2;++p) {
                    ktile[p*group+j]=krow[column*(width/2)+p];
                    const uint8_t byte=vrow[column*(width/2)+p];
                    vcodes[j][2*p]=byte&15u;
                    vcodes[j][2*p+1]=byte>>4;
                }
                kscale=krow[kv::dim/2+column];
                vscale=vrow[kv::dim/2+column];
            }
            kout[scales+column*group+j]=kscale;
            vout[scales+column*group+j]=vscale;
        }
        for (unsigned q=0;q<group/2;++q)
            for (unsigned c=0;c<width;++c)
                vtile[q*width+c]=uint8_t(vcodes[2*q][c]|(vcodes[2*q+1][c]<<4));
        store_bytes(kout+column*half,ktile);
        store_bytes(vout+column*half,vtile);
    });
}

template<int N>
inline es::simd<float,N> fp8_values(es::simd<uint32_t,N> code) {
    es::simd<uint32_t,N> e=(code>>3)&15u, m=code&7u;
    es::simd<uint32_t,N> bits=((e+120u)<<23)|(m<<20);
    es::simd<float,N> normal=bits.template bit_cast_view<float>().read();
    es::simd<float,N> small=es::simd<float,N>(m)*(1.f/512.f);
    es::simd<float,N> magnitude=es::merge(small,normal,e==0u);
    return es::merge(-magnitude,magnitude,(code&0x80u)!=0u);
}

template<int N>
inline es::simd<float,N> fp4_values(es::simd<uint32_t,N> code) {
    es::simd<uint32_t,N> e=(code>>1)&3u, m=code&1u;
    es::simd<uint32_t,N> bits=((e+126u)<<23)|(m<<22);
    es::simd<float,N> normal=bits.template bit_cast_view<float>().read();
    es::simd<float,N> small=es::simd<float,N>(m)*0.5f;
    es::simd<float,N> magnitude=es::merge(small,normal,e==0u);
    return es::merge(-magnitude,magnitude,(code&8u)!=0u);
}

// The 64 tile values of one group and column, before position scales.
template<int Format>
inline es::simd<float,group_values> tile_codes(const uint8_t *group_base, unsigned column) {
    if constexpr (Format==kv::fp8) {
        es::simd<uint8_t,group_values> codes=es::block_load<uint8_t,group_values>(group_base+column*group_values);
        return fp8_values<group_values>(es::simd<uint32_t,group_values>(codes));
    } else {
        es::simd<uint8_t,group_values/2> bytes=es::block_load<uint8_t,group_values/2>(group_base+column*(group_values/2));
        es::simd<uint32_t,group_values/2> wide=bytes;
        es::simd<uint32_t,group_values> codes;
        codes.template select<group_values/2,2>(0)=wide&15u;
        codes.template select<group_values/2,2>(1)=wide>>4;
        return fp4_values<group_values>(codes);
    }
}

// The four position scales of one group for a channel column.
template<int Format>
inline es::simd<float,group> tile_scales(const uint8_t *group_base, unsigned column) {
    if constexpr (Format==kv::fp8) {
        es::simd<float,16> all=es::block_load<float,16>(reinterpret_cast<const float*>(group_base+columns_bytes(Format)));
        return all.template select<group,1>(0);
    } else {
        es::simd<uint8_t,64> all=es::block_load<uint8_t,64>(group_base+columns_bytes(Format));
        es::simd<uint32_t,group> codes=all.template select<group,1>(column*group);
        return fp8_values<group>(codes);
    }
}

// Key tiles hold position j at elements (i/2)%4 == j; value tiles at
// 2*(i/32) + i%2 == j.
inline es::simd<float,group_values> key_pattern(es::simd<float,group> scale) {
    es::simd<float,group_values> pattern;
    #pragma unroll
    for (unsigned j=0;j<group;++j) {
        pattern.template select<8,8>(2*j)=float(scale[j]);
        pattern.template select<8,8>(2*j+1)=float(scale[j]);
    }
    return pattern;
}

inline es::simd<float,group_values> value_pattern(es::simd<float,group> scale) {
    es::simd<float,group_values> pattern;
    #pragma unroll
    for (unsigned j=0;j<group;++j)
        pattern.template select<width,2>((j/2)*2*width+j%2)=float(scale[j]);
    return pattern;
}

template<int Format>
void dot_rows(sycl::queue &queue, const bf16 *query, const uint8_t *packed_keys, const int64_t *indices,
              bf16 *scores, size_t rows, size_t groups, float scale) {
    constexpr unsigned group_bytes=packed_group_bytes(Format);
    queue.parallel_for(sycl::range<1>(rows*kv_heads*tiles),[=](sycl::id<1> index) SYCL_ESIMD_KERNEL {
        const unsigned job=index[0], tile=job%tiles, kv_head=(job/tiles)%kv_heads, row=job/(tiles*kv_heads);
        const unsigned offset=tile*width;
        const int64_t *selected=indices+row*slots;
        int physical[width/group];
        #pragma unroll
        for (unsigned k=0;k<width/group;++k) {
            const unsigned pick=offset+k*group;
            int64_t position=pick<slots ? selected[pick] : -1;
            physical[k]=position>=0 ? position/group : -1;
        }
        es::simd<float,width*per_kv> accum=0.f;
        for (unsigned column=0;column<channels;++column) {
            es::simd<bf16,width*width> key_tile=bf16(0.f);
            #pragma unroll
            for (unsigned k=0;k<width/group;++k) {
                if (physical[k]>=0) {
                    const uint8_t *base=packed_keys+size_t(kv_head*groups+physical[k])*group_bytes;
                    es::simd<float,group_values> values=tile_codes<Format>(base,column);
                    values*=key_pattern(tile_scales<Format>(base,column));
                    es::simd<bf16,group_values> part=values;
                    key_tile.template bit_cast_view<uint32_t,width/2,width>()
                        .template select<width/2,1,group,1>(0,k*group)=
                        part.template bit_cast_view<uint32_t,width/2,group>();
                }
            }
            es::simd<bf16,width*per_kv> queries;
            #pragma unroll
            for (unsigned h=0;h<per_kv;++h) {
                const auto *src=query+((kv_head*per_kv+h)*rows+row)*dim+column*width;
                queries.template select<width,1>(h*width)=es::block_load<bf16,width>(src);
            }
            accum=es::xmx::dpas<8,per_kv,float>(accum,key_tile,queries);
        }
        #pragma unroll
        for (unsigned h=0;h<per_kv;++h) {
            es::simd<bf16,width> raw=accum.template select<width,1>(h*width);
            es::simd<float,width> rounded=raw;
            es::simd<bf16,width> scaled=rounded*scale;
            es::block_store(scores+(row*heads+kv_head*per_kv+h)*pitch+offset,scaled);
        }
    });
}

template<int Format>
void aggregate_rows(sycl::queue &queue, const uint8_t *packed_values, const int64_t *indices,
                    const uint16_t *gate, const uint16_t *sigmoid, const bf16 *weights, bf16 *out,
                    size_t context, size_t rows, size_t groups) {
    constexpr unsigned parts=agg_parts, C=agg_columns, accumulator=agg_accumulator, blocks=agg_blocks;
    constexpr unsigned group_bytes=packed_group_bytes(Format);
    queue.parallel_for(sycl::nd_range<1>(rows*kv_heads*blocks*parts,parts),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            es::slm_init<parts*C*accumulator*sizeof(float)>();
            const unsigned job=it.get_group_linear_id(), part=it.get_local_linear_id();
            const unsigned block=job%blocks, kv_head=(job/blocks)%kv_heads, row=job/(blocks*kv_heads);
            const unsigned length=selected_count(context,rows,row);
            const int64_t *selected=indices+row*slots;
            const bf16 *prob=weights+(row*heads+kv_head*per_kv)*pitch;
            es::simd<float,C*accumulator> sum=0.f;
            for (unsigned tile=part*width;tile<length;tile+=parts*width) {
                es::simd<bf16,accumulator> attention;
                #pragma unroll
                for (unsigned h=0;h<per_kv;++h)
                    attention.template select<width,1>(h*width)=es::block_load<bf16,width>(prob+h*pitch+tile);
                unsigned physical[width/group];
                #pragma unroll
                for (unsigned k=0;k<width/group;++k) {
                    const unsigned pick=tile+k*group;
                    physical[k]=pick<length ? unsigned(selected[pick]/group) : ~0u;
                }
                #pragma unroll
                for (unsigned c=0;c<C;++c) {
                    const unsigned column=block*C+c;
                    es::simd<bf16,width*width> value_tile=bf16(0.f);
                    #pragma unroll
                    for (unsigned k=0;k<width/group;++k) {
                        if (physical[k]!=~0u) {
                            const uint8_t *base=packed_values+size_t(kv_head*groups+physical[k])*group_bytes;
                            es::simd<float,group_values> values=tile_codes<Format>(base,column);
                            values*=value_pattern(tile_scales<Format>(base,column));
                            es::simd<bf16,group_values> part_tile=values;
                            value_tile.template select<group_values,1>(k*group_values)=part_tile;
                        }
                    }
                    es::simd<float,accumulator> acc=sum.template select<accumulator,1>(c*accumulator);
                    sum.template select<accumulator,1>(c*accumulator)=
                        es::xmx::dpas<8,per_kv,float>(acc,value_tile,attention);
                }
            }
            aggregate_finish(sum,part,block,row,kv_head,gate,sigmoid,out);
        });
}
} // namespace

// Sparse prompt attention over quantized cache rows, with a persistent packed
// workspace as in qwen4_sparse_prompt_attention_packed. `stride` counts rows
// per KV head; `group_stride` counts packed groups per KV head.
extern "C" int qwen4_sparse_prompt_attention_rows(sycl::queue *queue, const bf16 *query,
        const uint8_t *keys, const uint8_t *values, const int64_t *indices, const uint16_t *gate,
        const uint16_t *sigmoid, uint8_t *packed_keys, uint8_t *packed_values, bf16 *scores, bf16 *out,
        size_t context, size_t rows, size_t stride, size_t group_stride, size_t begin, int format,
        float scale, char *error, size_t bytes) {
    try {
        const size_t groups=(context+group-1)/group;
        if (!kv::valid(format))
            throw std::invalid_argument("unknown KV cache format");
        if (!rows || rows>1024 || context<rows || context-rows<budget || context>(size_t(1)<<24) || stride<context
            || group_stride<groups || begin>(context-rows)/group
            || !queue->has_property<sycl::property::queue::in_order>())
            throw std::invalid_argument("sparse prompt needs unpadded rows following a full key budget");
        pack_rows(*queue,keys,values,packed_keys,packed_values,context,stride,group_stride,begin,groups,format);
        if (format==kv::fp8) dot_rows<kv::fp8>(*queue,query,packed_keys,indices,scores,rows,group_stride,scale);
        else dot_rows<kv::nvfp4>(*queue,query,packed_keys,indices,scores,rows,group_stride,scale);
        normalize(*queue,scores,context,rows);
        if (format==kv::fp8)
            aggregate_rows<kv::fp8>(*queue,packed_values,indices,gate,sigmoid,scores,out,context,rows,group_stride);
        else
            aggregate_rows<kv::nvfp4>(*queue,packed_values,indices,gate,sigmoid,scores,out,context,rows,group_stride);
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(error,bytes,"%s",ex.what());
        return 1;
    }
}

extern "C" int qwen4_sparse_prompt_attention_packed(sycl::queue *queue, const bf16 *query,
        const bf16 *keys, const bf16 *values, const int64_t *indices, const uint16_t *gate,
        const uint16_t *sigmoid, bf16 *packed_keys, bf16 *packed_values, bf16 *scores, bf16 *out,
        size_t context, size_t rows, size_t stride, size_t group_stride, size_t begin,
        float scale, char *error, size_t bytes) {
    try {
        const size_t groups=(context+group-1)/group;
        if (!rows || rows>1024 || context<rows || context-rows<budget || context>(size_t(1)<<24) || stride<context
            || group_stride<groups || begin>(context-rows)/group
            || !queue->has_property<sycl::property::queue::in_order>())
            throw std::invalid_argument("sparse prompt needs unpadded rows following a full key budget");
        pack(*queue,keys,values,packed_keys,packed_values,context,stride,group_stride,begin,groups);
        dot(*queue,query,packed_keys,indices,scores,rows,group_stride,scale);
        normalize(*queue,scores,context,rows);
        aggregate(*queue,packed_values,indices,gate,sigmoid,scores,out,context,rows,group_stride);
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(error,bytes,"%s",ex.what());
        return 1;
    }
}


extern "C" int qwen4_sparse_prompt_attention_strided(sycl::queue *queue, const bf16 *query,
        const bf16 *keys, const bf16 *values, const int64_t *indices, const uint16_t *gate,
        const uint16_t *sigmoid, bf16 *packed_keys, bf16 *packed_values, bf16 *scores, bf16 *out,
        size_t context, size_t rows, size_t stride, float scale, char *error, size_t bytes) {
    return qwen4_sparse_prompt_attention_packed(queue,query,keys,values,indices,gate,sigmoid,
            packed_keys,packed_values,scores,out,context,rows,stride,(context+group-1)/group,0,scale,error,bytes);
}

extern "C" int qwen4_sparse_prompt_attention(sycl::queue *queue, const bf16 *query,
        const bf16 *keys, const bf16 *values, const int64_t *indices, const uint16_t *gate,
        const uint16_t *sigmoid, bf16 *packed_keys, bf16 *packed_values, bf16 *scores, bf16 *out,
        size_t context, size_t rows, float scale, char *error, size_t bytes) {
    return qwen4_sparse_prompt_attention_strided(queue,query,keys,values,indices,gate,sigmoid,
            packed_keys,packed_values,scores,out,context,rows,context,scale,error,bytes);
}

// Dense prompt attention weights in place, from BF16 dot products [16 heads][rows][keys]: scale with BF16
// rounding, causal mask (row r sees keys 0..offset+r), FP32 softmax, BF16 weights and zeros past the mask.
// This is the reference sequence of scale, masked_fill and softmax(dtype=float32) in one pass.
extern "C" int qwen4_prompt_causal_softmax(sycl::queue *queue, bf16 *scores, size_t rows, size_t keys,
        size_t offset, float scale, char *error, size_t bytes) {
    constexpr unsigned lanes=256, per_lane=8;
    try {
        if (!rows || keys>lanes*per_lane || offset+rows!=keys)
            throw std::invalid_argument("causal softmax needs rows ending at the last of at most 2048 keys");
        queue->parallel_for(sycl::nd_range<1>(heads*rows*lanes,lanes),[=](sycl::nd_item<1> it) {
            const size_t job=it.get_group_linear_id();
            const unsigned lane=it.get_local_linear_id();
            const unsigned length=offset+job%rows+1;
            bf16 *p=scores+job*keys;
            float x[per_lane];
            float local=-std::numeric_limits<float>::infinity();
            #pragma unroll
            for (unsigned j=0;j<per_lane;++j) {
                const unsigned i=j*lanes+lane;
                x[j]=i<length ? float(bf16(float(p[i])*scale)) : -std::numeric_limits<float>::infinity();
                local=sycl::max(local,x[j]);
            }
            const float largest=sycl::reduce_over_group(it.get_group(),local,sycl::maximum<float>());
            local=0.f;
            #pragma unroll
            for (unsigned j=0;j<per_lane;++j) {
                const unsigned i=j*lanes+lane;
                x[j]=i<length ? sycl::exp(x[j]-largest) : 0.f;
                local+=x[j];
            }
            const float total=sycl::reduce_over_group(it.get_group(),local,sycl::plus<float>());
            #pragma unroll
            for (unsigned j=0;j<per_lane;++j) {
                const unsigned i=j*lanes+lane;
                if (i<keys) p[i]=bf16(x[j]/total);
            }
        });
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(error,bytes,"%s",ex.what());
        return 1;
    }
}
