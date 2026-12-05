#pragma once
#include "NeuralEngine.h"
#include <numeric>
#include <array>
#include <cmath>
#include <cstdint>

namespace silver {
// Fixed-rate model adapter: rational clocks and symmetric windowed-sinc
// FIRs made causal by buffering. Configuration only outside audio callback.
struct RateConfig {
    static constexpr int radius=48, taps=2*radius+1, maxPhases=160;
    struct Kernel {
        int phases=1;
        std::array<std::array<float,taps>,maxPhases> coeff{};
        void prepare(int count,double cutoff) noexcept {
            phases=count;
            constexpr double pi=3.14159265358979323846;
            for(int p=0;p<phases;++p) {
                const double fraction=double(p)/phases;
                double total=0;
                for(int k=-radius;k<=radius;++k) {
                    const double x=k-fraction;
                    double v=0;
                    if(std::abs(x)<=radius) {
                        const double z=pi*cutoff*x;
                        const double sinc=std::abs(z)<1e-12?1.:std::sin(z)/z;
                        const double window=.42+.5*std::cos(pi*x/radius)+.08*std::cos(2*pi*x/radius);
                        v=cutoff*sinc*window;
                    }
                    coeff[p][k+radius]=float(v);total+=v;
                }
                for(auto& v:coeff[p])v=float(v/total);
            }
        }
    };
    Kernel in,out;
    int rate=48000, up=1,down=1,latency=0;
    bool valid=true;
    bool prepare(double hostRate) noexcept {
        valid=false;latency=0;
        for(int r:{44100,48000,88200,96000,192000})
            if(std::abs(hostRate-r)<.01){rate=r;valid=true;break;}
        if(!valid)return false;
        const int g=std::gcd(rate,48000);
        up=48000/g;down=rate/g;
        if(rate==48000)return true;
        // Enough future samples for both kernels, including integer phase rounding.
        latency=radius+int(std::ceil(double(radius+2)*rate/48000.))+2;
        in.prepare(up,.90*std::min(1.,48000./rate));
        out.prepare(down,.90*std::min(1.,rate/48000.));
        return true;
    }
};
struct RateChannel {
    static constexpr int capacity=1024;
    struct Ring {
        std::array<float,capacity> data{};
        void clear() noexcept {data.fill(0.f);}
        void put(int64_t i,float x) noexcept {data[std::size_t(i)%capacity]=x;}
        float get(int64_t i) const noexcept {return i<0?0.f:data[std::size_t(i)%capacity];}
        float interpolate(int64_t numerator,int denominator,const RateConfig::Kernel& kernel) const noexcept {
            const int64_t whole=numerator/denominator;
            const int phase=int(numerator%denominator);
            float sum=0;
            const auto& c=kernel.coeff[phase];
            for(int k=-RateConfig::radius;k<=RateConfig::radius;++k)
                sum+=c[k+RateConfig::radius]*get(whole+k);
            return sum;
        }
    };
    struct Frame {float dry,wet;};
    Ring raw,driven,control,controlB,neural;
    Channel engine;
    int64_t hostIndex=0,nextModel=0;
    void reset(const Model& m) noexcept {
        raw.clear();driven.clear();control.clear();controlB.clear();neural.clear();
        hostIndex=nextModel=0;engine.reset(m);
    }
    // A model change preserves the host clock and dry delay. Reset wet history only.
    void changeModel(const Model& m) noexcept {neural.clear();engine.reset(m);}
    Frame process(float x,float gain,float drive,const Model& m,const RateConfig& cfg,float b=.5f) noexcept {
        if(!std::isfinite(x))x=0;
        if(!cfg.valid)return {x,x};
        if(cfg.rate==48000)return {x,engine.process(x*gain,m,drive,b)};
        const auto n=hostIndex++;
        raw.put(n,x);driven.put(n,x*gain);control.put(n,drive);controlB.put(n,b);
        while((nextModel*cfg.down)/cfg.up+RateConfig::radius<=n) {
            const auto pos=nextModel*cfg.down;
            const auto i=pos/cfg.up;
            const float f=float(pos%cfg.up)/cfg.up;
            const float d=control.get(i)*(1-f)+control.get(i+1)*f;
            const float v=driven.interpolate(pos,cfg.up,cfg.in);
            const float cb=controlB.get(i)*(1-f)+controlB.get(i+1)*f;
            float y=engine.process(v,m,d,cb);
            if(!std::isfinite(y))y=0;
            neural.put(nextModel++,y);
        }
        const auto delayed=n-cfg.latency;
        if(delayed<0)return {0,0};
        const auto pos=delayed*cfg.up;
        return {raw.get(delayed),neural.interpolate(pos,cfg.down,cfg.out)};
    }
};
struct DCBlocker {
    float previousX=0,previousY=0,r=.999f;
    void prepare(double rate) noexcept {
        r=float(std::exp(-2*3.14159265358979323846*10/std::max(1.,rate)));
        reset();
    }
    void reset() noexcept {previousX=previousY=0;}
    float process(float x) noexcept {
        if(!std::isfinite(x)){reset();return 0;}
        float y=x-previousX+r*previousY;
        if(!std::isfinite(y)){reset();return 0;}
        previousX=x;previousY=std::abs(y)<1e-20f?0.f:y;
        return y;
    }
};
}
