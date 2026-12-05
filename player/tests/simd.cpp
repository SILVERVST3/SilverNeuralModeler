#include "NeuralEngine.h"
#include <random>
#include <iostream>
int main() {
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-.3f,.3f);
    std::cout<<"AVX2 available: "<<silver::avx2Available()<<"\n";
    for(unsigned arch:{1u,2u,3u,4u,5u,6u,8u}) {
        silver::Model m;m.arch=arch;
        for(auto& w:m.weights)w=dist(rng);
        if(arch==8)for(int k=353;k<1377;++k)m.weights[k]*=.01f;
        silver::Channel a,b;
        a.dot=silver::selectDot(false);
        b.dot=silver::selectDot(true);
        a.reset(m);b.reset(m);
        float err=0;
        for(int i=0;i<8192;++i) {
            float x=dist(rng);
            float y=a.process(x,m),z=b.process(x,m);
            if(!std::isfinite(y)||!std::isfinite(z))return 1;
            err=std::max(err,std::abs(y-z));
        }
        std::cout<<"arch "<<arch<<" max abs error "<<err<<"\n";
        if(err>3e-5f)return 2;
    }
    return 0;
}
