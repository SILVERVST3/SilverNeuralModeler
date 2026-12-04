#include "EmbeddedModel.h"
#include "NeuralEngine.h"
#include <cmath>
int main() {
    silver::Model m;
    if(!silver::decode(embedded::bytes.data(),embedded::bytes.size(),m)||m.arch!=embedded::architecture)return 1;
    silver::Channel a,b;a.reset(m);b.reset(m);
    for(int i=0;i<8192;++i) {
        float x=.3f*std::sin(float(i)*.017f);
        float y=a.process(x,m,.5f),z=b.process(x,m,.5f);
        if(!std::isfinite(y)||!std::isfinite(z)||std::abs(y-z)>1e-6f)return 2;
    }
    return 0;
}
