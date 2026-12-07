// W4A8 routed experts. Each group has 32 signed nibble weights, a BF16
// weight scale and a runtime FP32 activation scale. One DPAS yields 16 dots.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdint>
#include <cstdio>

namespace es = sycl::ext::intel::esimd;
using P = es::xmx::dpas_argument_type;
using bf16 = sycl::ext::oneapi::bfloat16;

template<class T>
static void quantize(sycl::queue &q, const T *input, uint8_t *bytes, float *scales, size_t count) {
    q.parallel_for(sycl::nd_range<1>(count,32), [=](sycl::nd_item<1> it) {
        const size_t i = it.get_global_linear_id(), g = it.get_group_linear_id();
        float x = float(input[i]);
        const float amax = sycl::reduce_over_group(it.get_group(), sycl::fabs(x), sycl::maximum<float>());
        const float scale = amax ? amax / 127.f : 1.f;
        // Resolve half steps from products. Dividing by an already-rounded
        // scale can put half the group maximum on different sides of 63.5.
        const float numerator = sycl::fabs(x)*127.f;
        int lower = amax ? sycl::min(127, int(numerator/amax)) : 0;
        const float twice = numerator*2.f, midpoint = float(2*lower+1)*amax;
        if (twice > midpoint || (twice == midpoint && (lower & 1))) ++lower;
        bytes[i] = uint8_t(int8_t(x < 0 ? -lower : lower));
        if (!it.get_local_linear_id()) scales[g] = scale;
    });
}

ESIMD_INLINE es::simd<float,16> group_dot(const uint16_t *w, const bf16 *scales,
        es::simd<uint32_t,8> a, float activation_scale) {
    auto b = es::block_load<uint32_t,64>(reinterpret_cast<const uint32_t*>(w));
    es::simd<int,16> zero=0;
    es::simd<float,16> vals=es::xmx::dpas<8,1,int,int,uint32_t,uint32_t,P::s4,P::s8>(zero,b,a);
    es::simd<float,16> ws=es::block_load<bf16,16>(scales);
    return vals*(ws*activation_scale);
}

extern "C" int qwen4_w4a8(sycl::queue *q, const bf16 *x, const int64_t *ids, const float *prob,
        const uint16_t *gate_up, const uint16_t *down, uint8_t *qx, float *sx, float *act,
        uint8_t *qa, float *sa, bf16 *out, const bf16 *shared, const uint16_t *gate,
        const bf16 *sigmoid_lut, size_t tokens, char *err, size_t n) {
    try {
        constexpr unsigned hidden=2048, inner=512, routes=8, width=16, parts=8;
        if (!tokens || !q->has_property<sycl::property::queue::in_order>())
            throw std::invalid_argument("W4A8 requires an ordered queue and input tokens");
        quantize(*q,x,qx,sx,tokens*hidden);
        q->parallel_for(sycl::nd_range<1>(tokens*routes*(inner/width)*parts,parts),
                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            es::slm_init<parts*width*2*sizeof(float)>();
            const unsigned tile=it.get_group_linear_id(), part=it.get_local_linear_id();
            const unsigned slot=tile/(inner/width), t=slot/routes;
            const size_t tile_base=(size_t(ids[slot])*(inner/width)+tile%(inner/width))*(hidden/32);
            es::simd<float,width> gsum=0, usum=0;
            for (unsigned g=part; g<hidden/32; g+=parts) {
                const uint16_t *p=gate_up+(tile_base+g)*288;
                const uint32_t *src=reinterpret_cast<const uint32_t*>(qx+t*hidden+g*32);
                auto a=es::block_load<uint32_t,8>(src);
                float scale=sx[t*(hidden/32)+g];
                gsum+=group_dot(p,reinterpret_cast<const bf16*>(p+256),a,scale);
                usum+=group_dot(p+128,reinterpret_cast<const bf16*>(p+272),a,scale);
            }
            es::slm_block_store<float,width>(part*128,gsum);
            es::slm_block_store<float,width>(part*128+64,usum);
            es::barrier();
            if (!part) {
                for (unsigned j=1;j<parts;++j) {
                    gsum+=es::slm_block_load<float,width>(j*128);
                    usum+=es::slm_block_load<float,width>(j*128+64);
                }
                es::block_store(act+tile*width,gsum*usum/(1.f+es::exp(-gsum)));
            }
        });
        quantize(*q,act,qa,sa,tokens*routes*inner);
        q->parallel_for(sycl::nd_range<1>(tokens*(hidden/width)*routes,routes),
                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            es::slm_init<routes*width*sizeof(float)>();
            const unsigned tile=it.get_group_linear_id(), k=it.get_local_linear_id();
            const unsigned t=tile/(hidden/width), slot=t*routes+k;
            const size_t base=(size_t(ids[slot])*(hidden/width)+tile%(hidden/width))*(inner/32);
            es::simd<float,width> sum=0;
            for (unsigned g=0;g<inner/32;++g) {
                const uint16_t *p=down+(base+g)*144;
                auto a=es::block_load<uint32_t,8>(reinterpret_cast<const uint32_t*>(qa+slot*inner+32*g));
                sum+=group_dot(p,reinterpret_cast<const bf16*>(p+128),a,sa[slot*(inner/32)+g]);
            }
            sum*=prob[slot];
            es::slm_block_store<float,width>(k*64,sum);
            es::barrier();
            if (!k) {
                for (unsigned j=1;j<routes;++j) sum+=es::slm_block_load<float,width>(j*64);
                es::simd<bf16,width> result=sum;
                if (shared) {
                    float scalar=float(sigmoid_lut[gate[t]]);
                    es::simd<float,width> v=es::block_load<bf16,width>(shared+tile*width);
                    es::simd<bf16,width> scaled=v*scalar;
                    es::simd<float,width> r=result, s=scaled;
                    result=r+s;
                }
                es::block_store(out+tile*width,result);
            }
        });
        return 0;
    } catch (const std::exception &ex) {
        std::snprintf(err,n,"%s",ex.what());
        return 1;
    }
}
