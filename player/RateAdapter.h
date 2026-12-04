#pragma once
#include "NeuralEngine.h"
#include <numeric>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace silver {
// Fixed-rate model adapter: rational clocks and symmetric windowed-sinc
// FIRs made causal by buffering. Configuration only outside audio callback.
struct RateConfig {
    static constexpr int maxRadius=128, taps=2*maxRadius+1;
    struct Kernel {
        int phases=1, radius=48;
        std::vector<std::array<float,taps>> coeff;
        void prepare(int count,double cutoff,int halfWidth) {
            phases=count;radius=halfWidth;
            coeff.assign(count,{});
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
    int rate=48000, modelRate=48000, up=1,down=1,latency=0, radius=48;
    bool valid=true;
    bool prepare(double hostRate,int nativeRate=48000) {
        valid=false;latency=0;
        if(nativeRate!=48000 && nativeRate!=96000 && nativeRate!=192000)return false;
        modelRate=nativeRate;radius=modelRate==48000?48:128;
        for(int r:{44100,48000,88200,96000,192000})
            if(std::abs(hostRate-r)<.01){rate=r;valid=true;break;}
        if(!valid)return false;
        const int g=std::gcd(rate,modelRate);
        up=modelRate/g;down=rate/g;
        if(rate==modelRate)return true;
        // Enough future samples for both kernels, including integer phase rounding.
        latency=radius+int(std::ceil(double(radius+2)*rate/modelRate))+2;
        in.prepare(up,.90*std::min(1.,double(modelRate)/rate),radius);
        out.prepare(down,.90*std::min(1.,double(rate)/modelRate),radius);
        return true;
    }
};
// Prepare every supported native rate before audio starts. Common delay avoids
// host latency renegotiation or coefficient generation during model swaps.
struct RateBank {
    std::array<RateConfig,3> configs;
    int latency=0,rate=48000;
    bool valid=false;
    bool prepare(double hostRate) {
        latency=0;valid=false;
        for(int i=0;i<3;++i) {
            if(!configs[i].prepare(hostRate,48000<<i))return false;
            latency=std::max(latency,configs[i].latency);
        }
        rate=configs[0].rate;
        for(auto& c:configs)c.latency=latency;
        valid=true;return true;
    }
    const RateConfig& get(const Model& m) const noexcept {
        return configs[m.sampleRate==192000?2:m.sampleRate==96000?1:0];
    }
};
struct RateChannel {
    static constexpr int capacity=4096;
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
            for(int k=-kernel.radius;k<=kernel.radius;++k)
                sum+=c[k+kernel.radius]*get(whole+k);
            return sum;
        }
    };
    struct Frame {float dry,wet;};
    Ring raw,driven,control,neural;
    std::array<Ring,4> multiControls;
    Channel engine;
    int64_t hostIndex=0,nextModel=0;
    void reset(const Model& m) noexcept {
        raw.clear();driven.clear();control.clear();neural.clear();
        for(auto& r:multiControls)r.clear();
        hostIndex=nextModel=0;engine.reset(m);
    }
    // A model change preserves the host clock and dry delay. Reset wet history only.
    void changeModel(const Model& m) noexcept {neural.clear();engine.reset(m);}
    void changeModel(const Model& m,const RateConfig& cfg) noexcept {
        changeModel(m);
        // Skip old input on a rate change; wet settles from reset state.
        nextModel=(hostIndex*cfg.up+cfg.down-1)/cfg.down;
    }
    Frame process(float x,float gain,float drive,const Model& m,const RateConfig& cfg,const Controls& values=defaultControls) noexcept {
        if(!std::isfinite(x))x=0;
        if(!cfg.valid)return {x,x};
        const auto n=hostIndex++;
        raw.put(n,x);driven.put(n,x*gain);control.put(n,drive);
        if(m.controlCount>0)for(unsigned k=0;k<m.controlCount&&k<4;++k)multiControls[k].put(n,values[k]);
        if(cfg.rate==cfg.modelRate) {
            const float y=engine.process(x*gain,m,drive,values);
            neural.put(n,std::isfinite(y)?y:0.f);
            const auto delayed=n-cfg.latency;
            return delayed<0?Frame{0,0}:Frame{raw.get(delayed),neural.get(delayed)};
        }
        while((nextModel*cfg.down)/cfg.up+cfg.radius<=n) {
            const auto pos=nextModel*cfg.down;
            const auto i=pos/cfg.up;
            const float f=float(pos%cfg.up)/cfg.up;
            const float d=control.get(i)*(1-f)+control.get(i+1)*f;
            const float v=driven.interpolate(pos,cfg.up,cfg.in);
            Controls c=defaultControls;
            if(m.controlCount>0)for(unsigned k=0;k<m.controlCount&&k<4;++k)
                c[k]=multiControls[k].get(i)*(1-f)+multiControls[k].get(i+1)*f;
            float y=engine.process(v,m,d,c);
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
