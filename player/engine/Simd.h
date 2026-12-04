#pragma once
#include <cstddef>
namespace silver {
using Dot = float(*)(const float*,const float*,std::size_t) noexcept;
float scalarDot(const float*,const float*,std::size_t) noexcept;
bool avx2Available() noexcept;
Dot selectDot(bool preferAvx2=true) noexcept;
}
