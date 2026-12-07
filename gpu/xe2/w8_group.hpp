#pragma once
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>

namespace w8 {
namespace es = sycl::ext::intel::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;

// One group of 32 inputs for 16 output channels, in the packed VNNI order.
ESIMD_INLINE es::simd<float,16> group_dot(const int8_t *weight, const bf16 *x) {
    auto codes = es::block_load<int8_t,512>(weight);
    auto activation = es::block_load<bf16,32>(x);
    es::simd<float,16> sum = 0;
    #pragma unroll
    for (unsigned k=0; k<2; ++k) {
        es::simd<int16_t,256> integers = codes.select<256,1>(k*256).read();
        es::simd<float,256> values = integers;
        es::simd<bf16,256> b = values;
        auto a = activation.select<16,1>(k*16).read();
        sum = es::xmx::dpas<8,1,float>(sum,b,a);
    }
    return sum;
}
}
