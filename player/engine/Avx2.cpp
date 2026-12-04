#include "Simd.h"
#include <immintrin.h>
namespace silver {
float avx2Dot(const float* a,const float* b,std::size_t n) noexcept {
    __m256 sum=_mm256_setzero_ps();
    std::size_t i=0;
    for(;i+8<=n;i+=8)
        sum=_mm256_add_ps(sum,_mm256_mul_ps(_mm256_loadu_ps(a+i),_mm256_loadu_ps(b+i)));
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes,sum);
    float result=0;
    for(float lane:lanes)result+=lane;
    for(;i<n;++i)result+=a[i]*b[i];
    return result;
}
}
