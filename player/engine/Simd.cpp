#include "Simd.h"
#if defined(SILVER_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace silver {
float scalarDot(const float* a,const float* b,std::size_t n) noexcept {
    float sum=0;
    for(std::size_t i=0;i<n;++i) sum+=a[i]*b[i];
    return sum;
}
#if defined(SILVER_HAS_AVX2)
float avx2Dot(const float*,const float*,std::size_t) noexcept;
#endif
bool avx2Available() noexcept {
#if defined(SILVER_HAS_AVX2) && defined(_MSC_VER)
    int r[4]{};
    __cpuid(r,0);
    if(r[0]<7)return false;
    __cpuidex(r,1,0);
    if((r[2]&((1<<12)|(1<<27)|(1<<28)))!=((1<<12)|(1<<27)|(1<<28)))return false;
    if((_xgetbv(0)&6)!=6)return false;
    __cpuidex(r,7,0);
    return (r[1]&(1<<5))!=0;
#elif defined(SILVER_HAS_AVX2) && (defined(__GNUC__) || defined(__clang__))
    return __builtin_cpu_supports("avx2");
#else
    return false;
#endif
}
Dot selectDot(bool preferAvx2) noexcept {
#if defined(SILVER_HAS_AVX2)
    if(preferAvx2 && avx2Available())return avx2Dot;
#else
    (void)preferAvx2;
#endif
    return scalarDot;
}
}
