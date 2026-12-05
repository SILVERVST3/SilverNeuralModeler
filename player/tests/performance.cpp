#include "NeuralEngine.h"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>
#include <string>

using namespace silver;
int main(int argc,char** argv) {
    int blocks=32;
    if(argc==2)blocks=std::stoi(argv[1]);
    if(blocks<1||blocks>4096)return 1;
    constexpr int block=128;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-.2f,.2f);
    std::array<float,block> signal{};
    for(auto& x:signal)x=dist(rng);
    std::cout<<"arch,backend,instances,channels,block_size,blocks,median_block_ms,max_block_ms,deadline_ms,overruns,checksum\n";
    for(unsigned arch:{1u,2u,3u,4u,5u,6u,7u,8u,9u}) {
        Model m;m.arch=arch;
        for(auto& w:m.weights)w=dist(rng);
        if(arch==7) {
            m.weights.fill(0.f);
            for(int k=0;k<15;k+=5){m.weights[k]=.1f;m.weights[k+1]=.1f;m.weights[k+3]=-.8f;}
        }
        for(bool fast:{false,true}) {
            if(fast&&!avx2Available())continue;
            for(int instances:{1,8,16,32}) {
                std::vector<Channel> channels(2*instances);
                for(auto& c:channels){c.dot=selectDot(fast);c.reset(m);}
                auto work=[&]() {
                    double check=0;
                    for(auto& c:channels)
                        for(float x:signal)check+=c.process(x,m);
                    return check;
                };
                for(int i=0;i<4;++i)work();
                std::vector<double> times;times.reserve(blocks);
                double checksum=0;int over=0;
                const double deadline=1000.*block/48000.;
                for(int i=0;i<blocks;++i) {
                    auto start=std::chrono::steady_clock::now();
                    checksum+=work();
                    double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
                    times.push_back(ms);if(ms>deadline)++over;
                }
                std::sort(times.begin(),times.end());
                std::cout<<(arch==1?"mlp":arch==2?"tcn":arch==3?"drive_mlp":arch==4?"lstm8":arch==5?"gru8":arch==6?"fir1024":arch==7?"iir6":arch==8?"mlp_fir":"dual_mlp")<<","<<(fast?"avx2":"scalar")<<","<<instances<<",2,"
                    <<block<<","<<blocks<<","<<std::setprecision(9)<<times[times.size()/2]<<","<<times.back()<<","
                    <<deadline<<","<<over<<","<<checksum<<"\n";
                if(!std::isfinite(checksum))return 2;
            }
        }
    }
    return 0;
}
