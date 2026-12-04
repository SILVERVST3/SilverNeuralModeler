#include "RateAdapter.h"
#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
int main() {
    using namespace silver;
    constexpr double pi=3.14159265358979323846;
    Model identity; // arch 0 gives unit response for kernel verification.
    RateConfig cfg;
    for(int rate:{44100,48000,88200,96000,192000}) {
        if(!cfg.prepare(rate))return 1;
        RateChannel c;c.reset(identity);
        const int n=rate/4;
        double error=0,power=0;
        float peak=0;
        for(int i=0;i<n;++i) {
            float x=float(.4*std::sin(2*pi*1000*i/rate));
            auto f=c.process(x,1,.5,identity,cfg);
            float expected=i>=cfg.latency?float(.4*std::sin(2*pi*1000*(i-cfg.latency)/rate)):0;
            if(std::abs(f.dry-expected)>1e-6||!std::isfinite(f.wet))return 2;
            if(i>cfg.latency+rate/20) {error+=(f.wet-expected)*(f.wet-expected);power+=expected*expected;}
            peak=std::max(peak,std::abs(f.wet));
        }
        double rms=std::sqrt(error/power);
        std::cout<<rate<<" Hz latency "<<cfg.latency<<" samples, relative error "<<rms<<"\n";
        if(rms>.005||peak>.45)return 3;
        c.reset(identity);
        for(int i=0;i<cfg.latency+100;++i) {
            auto f=c.process(i==0?1.f:0.f,1,.5,identity,cfg);
            if(f.dry!=(i==cfg.latency?1.f:0.f))return 4;
        }
        // Preserve dry timeline on model change.
        c.reset(identity);
        for(int i=0;i<cfg.latency+100;++i) {
            if(i==10)c.changeModel(identity);
            auto f=c.process(i==0?1.f:0.f,1,.5,identity,cfg);
            if(f.dry!=(i==cfg.latency?1.f:0.f))return 5;
        }
    }
    if(cfg.prepare(32000))return 6;
    RateChannel c;c.reset(identity);
    if(c.process(.2f,2,.5,identity,cfg).dry!=.2f)return 7;
    DCBlocker dc;dc.prepare(48000);
    float y=0;
    for(int i=0;i<48000;++i)y=dc.process(.25f);
    if(std::abs(y)>1e-5)return 8;
    // 30 kHz above the model Nyquist must be attenuated before inference.
    cfg.prepare(96000);c.reset(identity);
    double energy=0;
    for(int i=0;i<24000;++i) {
        auto f=c.process(float(.5*std::sin(2*pi*30000*i/96000)),1,.5,identity,cfg);
        if(i>2000)energy+=f.wet*f.wet;
    }
    if(std::sqrt(energy/21999)>.01)return 9;
    return 0;
}
