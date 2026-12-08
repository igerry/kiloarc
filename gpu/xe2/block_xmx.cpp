// BF16 VNNI tiles for one-token DeltaNet. Match the native B70 projection's
// eight contiguous K partitions, DPAS accumulation, and ordered FP32 merge.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <cstdio>
#include <cstdint>
#include <type_traits>

namespace es = sycl::ext::intel::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;

// One workgroup owns 16 hidden channels across all four residual streams.
// The BF16 lookup index and product rounding follow the unfused path.
template<unsigned Group = 128, unsigned Tokens = 1, typename Weight>
static int hc_up_mix(sycl::queue *q, const bf16 *low, const Weight *weight, const bf16 *scales,
        const bf16 *norm, const uint16_t *sigmoid_lut, bf16 *out, char *err, size_t n) {
    try {
        constexpr unsigned width = 16, streams = 4, hidden = 2048, rank = 256;
        q->parallel_for(sycl::nd_range<1>(Tokens * hidden / width * streams, streams),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                es::slm_init<streams * width * sizeof(float)>();
                constexpr unsigned tiles = hidden / width;
                unsigned tile = it.get_group_linear_id(), stream = it.get_local_linear_id();
                unsigned token = 0;
                if constexpr (Tokens > 1) {
                    token = tile / tiles;
                    tile %= tiles;
                }
                const bf16 *token_low = low + token * rank;
                const bf16 *token_norm = norm + token * streams * hidden;
                bf16 *token_out = out + token * hidden;
                es::simd<float, width> accum = 0;
                if constexpr (std::is_same_v<Weight, bf16>) {
                    const bf16 *w = weight + (tile * streams + stream) * width * rank;
                    #pragma unroll
                    for (unsigned k = 0; k < rank; k += width) {
                        auto b = es::block_load<bf16, width * width>(w + k * width);
                        auto a = es::block_load<bf16, width>(token_low + k);
                        accum = es::xmx::dpas<8, 1, float>(accum, b, a);
                    }
                } else {
                    unsigned row_tile = stream * (hidden / width) + tile;
                    for (unsigned g = 0; g < rank / Group; ++g) {
                        const auto *w = weight + (row_tile * rank + g * Group) * width;
                        es::simd<float, width> dot = 0;
                        #pragma unroll
                        for (unsigned k = 0; k < Group; k += width) {
                            es::simd<int16_t, 256> ints = es::block_load<int8_t, 256>(w + k * width);
                            es::simd<float, 256> values = ints;
                            es::simd<bf16, 256> b = values;
                            auto a = es::block_load<bf16, width>(token_low + g * Group + k);
                            dot = es::xmx::dpas<8, 1, float>(dot, b, a);
                        }
                        es::simd<float, width> scale = es::block_load<bf16, width>(scales + (row_tile * (rank / Group) + g) * width);
                        accum += dot * scale;
                    }
                }
                es::simd<bf16, width> projected = accum;
                es::simd<uint32_t, width> offsets = projected.bit_cast_view<uint16_t>().read();
                offsets *= sizeof(uint16_t);
                auto bits = es::gather<uint16_t, width>(sigmoid_lut, offsets);
                es::simd<float, width> gate = bits.bit_cast_view<bf16>().read();
                es::simd<float, width> input = es::block_load<bf16, width>(token_norm + stream * hidden + tile * width);
                es::simd<bf16, width> rounded = input * gate;
                es::simd<float, width> product = rounded;
                es::slm_block_store<float, width>(stream * width * sizeof(float), product);
                es::barrier();
                if (stream == 0) {
                    for (unsigned s = 1; s < streams; ++s)
                        product += es::slm_block_load<float, width>(s * width * sizeof(float));
                    es::simd<bf16, width> result = product * .25f;
                    es::block_store(token_out + tile * width, result);
                }
            });
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(err, n, "%s", ex.what());
        return 1;
    }
}

extern "C" int qwen4_hc_up_mix(sycl::queue *q, const bf16 *low, const bf16 *weight,
        const bf16 *norm, const uint16_t *lut, bf16 *out, char *err, size_t n) {
    return hc_up_mix(q, low, weight, nullptr, norm, lut, out, err, n);
}

extern "C" int qwen4_w8_hc_up_mix(sycl::queue *q, const bf16 *low, const int8_t *weight,
        const bf16 *scales, const bf16 *norm, const uint16_t *lut, bf16 *out, char *err, size_t n) {
    return hc_up_mix(q, low, weight, scales, norm, lut, out, err, n);
}

extern "C" int qwen4_w8_hc_up_mix_g32(sycl::queue *q, const bf16 *low, const int8_t *weight,
        const bf16 *scales, const bf16 *norm, const uint16_t *lut, bf16 *out, char *err, size_t n) {
    return hc_up_mix<32>(q, low, weight, scales, norm, lut, out, err, n);
}

extern "C" int qwen4_w8_hc_up_mix_g32_pair(sycl::queue *q, const bf16 *low, const int8_t *weight,
        const bf16 *scales, const bf16 *norm, const uint16_t *lut, bf16 *out, char *err, size_t n) {
    return hc_up_mix<32,2>(q, low, weight, scales, norm, lut, out, err, n);
}

extern "C" int qwen4_w8_hc_up_mix_g32_three(sycl::queue *q, const bf16 *low, const int8_t *weight,
        const bf16 *scales, const bf16 *norm, const uint16_t *lut, bf16 *out, char *err, size_t n) {
    return hc_up_mix<32,3>(q,low,weight,scales,norm,lut,out,err,n);
}

extern "C" int qwen4_w8_hc_up_mix_g32_four(sycl::queue *q, const bf16 *low, const int8_t *weight,
        const bf16 *scales, const bf16 *norm, const uint16_t *lut, bf16 *out, char *err, size_t n) {
    return hc_up_mix<32,4>(q,low,weight,scales,norm,lut,out,err,n);
}

extern "C" int qwen4_hc_final_batch(sycl::queue *q, const bf16 *low, const bf16 *weight,
        const bf16 *norm, const uint16_t *lut, bf16 *out, size_t rows, char *err, size_t n) {
    if (rows==2) return hc_up_mix<128,2,bf16>(q,low,weight,nullptr,norm,lut,out,err,n);
    if (rows==3) return hc_up_mix<128,3,bf16>(q,low,weight,nullptr,norm,lut,out,err,n);
    if (rows==4) return hc_up_mix<128,4,bf16>(q,low,weight,nullptr,norm,lut,out,err,n);
    std::snprintf(err,n,"final HC accepts two to four rows");
    return 1;
}

template<unsigned count>
ESIMD_INLINE es::simd<float, 16> fixed_partial(const uint32_t *header, const uint32_t *data,
        const bf16 *x, size_t tiles, size_t first, unsigned k_start) {
    constexpr unsigned width = 16;
    const auto descriptors = es::block_load<uint32_t, count>(header + first);
    es::simd<float, width> sum = 0;
    for (unsigned j = 0; j < count; ++j) {
        const uint32_t *p = data + (first + j) * 96;
        auto first_lines = es::block_load<uint32_t, 64>(p);
        auto third = es::block_load<uint32_t, 32>(p + 64);
        const uint32_t descriptor = descriptors[j], base = descriptor & 255;
        es::simd<uint32_t, 128> words;
        if (base == 255) {
            words.template select<64, 1>(0) = first_lines;
            words.template select<32, 1>(64) = third;
            const size_t spill = 3 * tiles + (descriptor >> 8);
            words.template select<32, 1>(96) = es::block_load<uint32_t, 32>(data + spill * 32);
        } else {
            es::simd<uint32_t, 128> low = first_lines.template bit_cast_view<uint16_t>().read();
            es::simd<uint32_t, 128> hi = third.template bit_cast_view<uint8_t>().read();
            words = ((low & 255u) | ((low & 0xff00u) << 8) | ((hi & 8u) << 12)
                  | ((hi & 128u) << 24) | ((hi & 7u) << 8) | ((hi & 112u) << 20))
                  + ((base << 8) | (base << 24));
        }
        es::simd<bf16, 256> weights = words.bit_cast_view<bf16>();
        auto activation = es::block_load<bf16, width>(x + (k_start + j) * width);
        sum = es::xmx::dpas<8, 1, float>(sum, weights, activation);
    }
    return sum;
}

template<unsigned Cols, bool MergedQKV=false, bool SplitRouter=false>
static void submit_fixed(sycl::queue &q, const uint32_t *header, const uint32_t *data,
                         const bf16 *x, bf16 *out, size_t rows, float *router=nullptr) {
    constexpr unsigned width = 16, parts = 8, count = Cols / (width * parts);
    const size_t tiles = (rows / width) * (Cols / width);
    // K and V each use four K partitions. Pair their corresponding rows
    // into one eight-thread group, retaining the native FP32 merge order.
    const size_t row_groups = MergedQKV ? (8192 + 512) / width : rows / width;
    q.parallel_for(sycl::nd_range<1>(row_groups * parts, parts),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            es::slm_init<parts * width * sizeof(float)>();
            const unsigned group = it.get_group_linear_id(), part = it.get_local_linear_id();
            const bool kv = MergedQKV && group >= 8192 / width;
            const unsigned row = group + (kv && part >= 4 ? 512 / width : 0);
            const unsigned lane = kv ? part % 4 : part;
            const unsigned k_start = lane * (kv ? 2 * count : count);
            const size_t first = size_t(row) * (Cols / width) + k_start;
            auto sum = kv ? fixed_partial<2*count>(header, data, x, tiles, first, k_start)
                          : fixed_partial<count>(header, data, x, tiles, first, k_start);
            es::slm_block_store<float, width>(part * width * sizeof(float), sum);
            es::barrier();
            if (lane == 0) {
                for (unsigned i = 1; i < (kv ? 4 : parts); ++i)
                    sum += es::slm_block_load<float, width>((part + i) * width * sizeof(float));
                if constexpr (SplitRouter) {
                    if (row < 256 / width) {
                        es::block_store(router + row * width, sum);
                        return;
                    }
                }
                es::simd<bf16, width> result = sum;
                es::block_store(out + (row - (SplitRouter ? 256 / width : 0)) * width, result);
            }
        });
}

extern "C" int qwen4_fixed_xmx(sycl::queue *q, const uint32_t *header, const uint32_t *data,
        const bf16 *x, bf16 *out, size_t rows, size_t cols, char *err, size_t n) {
    try {
        if ((rows == 12352 || rows == 8192 || rows == 1296) && cols == 2048)
            submit_fixed<2048>(*q, header, data, x, out, rows);
        else if (rows == 9216 && cols == 2048) submit_fixed<2048,true>(*q, header, data, x, out, rows);
        else if (rows == 2048 && cols == 4096) submit_fixed<4096>(*q, header, data, x, out, rows);
        else if (rows == 2048 && cols == 512) submit_fixed<512>(*q, header, data, x, out, rows);
        else throw std::invalid_argument("unsupported fixed-stride projection shape");
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(err, n, "%s", ex.what());
        return 1;
    }
}

extern "C" int qwen4_fidelity_route_shared(sycl::queue *q, const uint32_t *header, const uint32_t *data,
                                           const bf16 *x, float *router, bf16 *shared, char *err, size_t n) {
    try {
        submit_fixed<2048,false,true>(*q,header,data,x,shared,1296,router);
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(err,n,"%s",ex.what());
        return 1;
    }
}

static int block_xmx(sycl::queue *q, const uint32_t *header, const uint32_t *data,
        const bf16 *x, bf16 *out, size_t rows, size_t cols, char *err, size_t n, bool reverse_merge) {
    try {
        constexpr int width = 16;
        const uint32_t parts = rows == 256 && cols == 8192 ? 16 :
                               rows == 8192 && cols == 256 ? 1 :
                               rows == 512 && cols == 2048 ? 4 : 8;
        if (rows%width || cols%(width*parts) || !rows || !cols)
            throw std::invalid_argument("invalid BF16 XMX projection");
        q->parallel_for(sycl::nd_range<1>(rows/width*parts, parts),
                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            es::slm_init<16*width*sizeof(float)>();
            const uint32_t row_tile = it.get_group_linear_id(), part = it.get_local_linear_id();
            const uint32_t count = cols/(width*parts);
            es::simd<float, width> sum = 0;
            for (uint32_t j = 0; j < count; ++j) {
                uint32_t t = part*count+j;
                const uint32_t descriptor = header[row_tile*(cols/width)+t];
                const uint32_t base = descriptor & 255;
                const uint32_t *p = data+size_t(descriptor >> 8)*32;
                es::simd<uint32_t,128> words;
                if (base == 255) {
                    words = es::block_load<uint32_t,128>(p);
                } else {
                    es::simd<uint32_t,128> low = es::block_load<uint16_t,128>(reinterpret_cast<const uint16_t*>(p));
                    es::simd<uint32_t,128> hi = es::block_load<uint8_t,128>(reinterpret_cast<const uint8_t*>(p+64));
                    const uint32_t bias = (base<<8) | (base<<24);
                    words = ((low&255u) | ((low&0xff00u)<<8) | ((hi&8u)<<12) | ((hi&128u)<<24))
                          | (bias + ((hi&7u)<<8) + ((hi&112u)<<20));
                }
                es::simd<bf16,256> b = words.bit_cast_view<bf16>();
                auto a = es::block_load<bf16,width>(x+t*width);
                sum = es::xmx::dpas<8,1,float>(sum, b, a);
            }
            if (parts != 1) {
                es::slm_block_store<float,width>(part*width*sizeof(float), sum);
                es::barrier();
            }
            if (part == 0) {
                for (uint32_t j = 1; j < parts; ++j) {
                    const uint32_t part_index = reverse_merge ? parts-j : j;
                    sum += es::slm_block_load<float,width>(part_index*width*sizeof(float));
                }
                es::simd<bf16,width> result = sum;
                es::block_store(out+row_tile*width, result);
            }
        });
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(err, n, "%s", ex.what());
        return 1;
    }
}

extern "C" int qwen4_block_xmx(sycl::queue *q, const uint32_t *header, const uint32_t *data,
        const bf16 *x, bf16 *out, size_t rows, size_t cols, char *err, size_t n) {
    return block_xmx(q,header,data,x,out,rows,cols,err,n,false);
}

extern "C" int qwen4_block_xmx_reverse(sycl::queue *q, const uint32_t *header, const uint32_t *data,
        const bf16 *x, bf16 *out, size_t rows, size_t cols, char *err, size_t n) {
    return block_xmx(q,header,data,x,out,rows,cols,err,n,true);
}

template<unsigned M>
static void submit_fp32_router(sycl::queue &q, const bf16 *weight, const bf16 *x,
                               float *out, size_t tokens) {
    constexpr unsigned width=16, cols=2048, rows=256, parts=8;
    constexpr unsigned part_tiles=cols/(parts*width);
    const size_t tiles=(tokens+M-1)/M;
    q.parallel_for(sycl::nd_range<1>(tiles*(rows/width)*parts,parts),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            es::slm_init<parts*M*width*sizeof(float)>();
            const unsigned group=it.get_group_linear_id(), part=it.get_local_linear_id();
            const unsigned row=group%(rows/width), token=(group/(rows/width))*M;
            es::simd<float,M*width> sum=0.f;
            for (unsigned j=0; j<part_tiles; ++j) {
                const unsigned k=(part*part_tiles+j)*width;
                auto b=es::block_load<bf16,width*width>(weight+(row*cols+k)*width);
                es::simd<bf16,M*width> a=bf16(0.f);
                #pragma unroll
                for (unsigned i=0; i<M; ++i) {
                    if (token+i<tokens)
                        a.template select<width,1>(i*width)=es::block_load<bf16,width>(x+(token+i)*cols+k);
                }
                sum=es::xmx::dpas<8,M,float>(sum,b,a);
            }
            es::slm_block_store<float,M*width>(part*M*width*sizeof(float),sum);
            es::barrier();
            if (part==0) {
                for (unsigned i=1; i<parts; ++i)
                    sum+=es::slm_block_load<float,M*width>(i*M*width*sizeof(float));
                #pragma unroll
                for (unsigned i=0; i<M; ++i)
                    if (token+i<tokens)
                        es::block_store(out+(token+i)*rows+row*width,
                                        sum.template select<width,1>(i*width).read());
            }
        });
}

extern "C" int qwen4_bf16_router_fp32(sycl::queue *q, const bf16 *weight, const bf16 *x,
                                    float *out, size_t tokens, char *error, size_t n) {
    try {
        if (tokens==1) submit_fp32_router<1>(*q,weight,x,out,tokens);
        else submit_fp32_router<8>(*q,weight,x,out,tokens);
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(error,n,"%s",ex.what());
        return 1;
    }
}
