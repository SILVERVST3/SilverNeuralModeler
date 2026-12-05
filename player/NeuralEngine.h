#pragma once
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstddef>
#include <limits>
#include "engine/Simd.h"

namespace silver {
constexpr std::size_t maxWeights=1409, maxBytes=20+4*maxWeights, firTaps=1024;
static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559,"IEEE float32 required");
struct Model {
    uint32_t arch=0;
    std::array<float,maxWeights> weights{};
};
inline uint32_t u32(const uint8_t* p) noexcept {
    return uint32_t(p[0]) | uint32_t(p[1])<<8 | uint32_t(p[2])<<16 | uint32_t(p[3])<<24;
}
inline bool decode(const void* bytes,std::size_t size,Model& out) noexcept {
    if (!bytes || size<20 || size>maxBytes) return false;
    const auto* p=static_cast<const uint8_t*>(bytes);
    if (std::memcmp(p,"SILVERN1",8)!=0 || u32(p+12)!=48000) return false;
    const auto arch=u32(p+8), count=u32(p+16);
    if (!((arch==1 && count==353)||(arch==2 && count==1409)||(arch==3 && count==385)||(arch==4 && count==361)||(arch==5 && count==273)||(arch==6 && count==firTaps)||(arch==7 && count==15)||(arch==8 && count==1377)||(arch==9 && count==417)) || size!=20+4*count) return false;
    Model candidate; candidate.arch=arch;
    for (uint32_t i=0;i<count;++i) {
        auto bits=u32(p+20+4*i);
        float v; std::memcpy(&v,&bits,4);
        if (!std::isfinite(v)||std::abs(v)>1000.f) return false;
        candidate.weights[i]=v;
    }
    if(arch==8) {
        double sum=0.;for(int k=353;k<1377;++k)sum+=std::abs(double(candidate.weights[k]));
        if(sum>256.)return false;
    }
    if(arch==7) {
        constexpr double limit=.9999;
        for(int k=0;k<15;k+=5) {
            const double a=candidate.weights[k+3]/limit,b=candidate.weights[k+4]/(limit*limit);
            if(std::abs(b)>=1. || 1.+a+b<=0. || 1.-a+b<=0.)return false;
        }
    }
    out=candidate; return true;
}

// No heap allocation, locks or file access in sample processing.
// TCN caches first convolution outputs; initialize negative-time features
// with tanh(bias) to match PyTorch's zero-padded raw input.
struct Channel {
    // Construct/configure outside the real-time callback.
    Dot dot=selectDot();
    std::array<float,9> input{};
    std::array<double,6> iirState{};
    std::array<float,2*firTaps> firHistory{};
    std::size_t firHead=0,firLength=firTaps;
    std::array<float,8> hidden{},cell{};
    static float sigmoid(float x) noexcept {
        return 1.f/(1.f+std::exp(-std::clamp(x,-80.f,80.f)));
    }
    std::array<std::array<float,16>,5> first{};
    void reset(const Model& m) noexcept {
        input.fill(0.f);hidden.fill(0.f);cell.fill(0.f);
        iirState.fill(0.);
        firHistory.fill(0.f);firHead=0;firLength=firTaps;
        if(m.arch==6||m.arch==8) {
            const auto offset=m.arch==8?353:0;
            while(firLength>1&&m.weights[offset+firLength-1]==0.f)--firLength;
        }
        for(auto& frame:first) {
            frame.fill(0.f);
            if(m.arch==2)
                for(int j=0;j<16;++j) frame[j]=std::tanh(m.weights[80+j]);
        }
    }
    float recurrent(float x,const Model& m) noexcept {
        // PyTorch gate order LSTM i,f,g,o; GRU r,z,n (reset-after).
        const int n=m.arch==4?32:24;
        const auto* w=m.weights.data();
        std::array<float,32> a{},b{};
        for(int j=0;j<n;++j) {
            a[j]=w[j]*x+w[9*n+j];
            b[j]=dot(w+n+j*8,hidden.data(),8)+w[10*n+j];
        }
        std::array<float,8> next{};
        for(int j=0;j<8;++j) {
            if(m.arch==4) {
                const float i=sigmoid(a[j]+b[j]), f=sigmoid(a[j+8]+b[j+8]);
                const float g=std::tanh(a[j+16]+b[j+16]), o=sigmoid(a[j+24]+b[j+24]);
                cell[j]=f*cell[j]+i*g;
                next[j]=o*std::tanh(cell[j]);
            } else {
                const float r=sigmoid(a[j]+b[j]), z=sigmoid(a[j+8]+b[j+8]);
                const float candidate=std::tanh(a[j+16]+r*b[j+16]);
                next[j]=(1-z)*candidate+z*hidden[j];
            }
            if(!std::isfinite(next[j])||!std::isfinite(cell[j])) {
                hidden.fill(0.f);cell.fill(0.f);return 0.f;
            }
        }
        hidden=next;
        float y=dot(w+11*n,hidden.data(),8)+w[11*n+8];
        return std::isfinite(y)?y:0.f;
    }
    float filter(float x,const float* weights) noexcept {
        firHead=(firHead+firTaps-1)%firTaps;
        firHistory[firHead]=firHistory[firHead+firTaps]=std::isfinite(x)?x:0.f;
        const float y=dot(weights,firHistory.data()+firHead,firLength);
        return std::isfinite(y)?y:0.f;
    }
    float process(float x,const Model& m,float drive=.5f,float controlB=.5f) noexcept {
        if(!std::isfinite(x)) x=0.f;
        if(m.arch==0) return x;
        if(m.arch==7) {
            double y=x;
            for(int k=0;k<3;++k) {
                const auto* w=m.weights.data()+5*k;
                const double v=w[0]*y+iirState[2*k];
                const double s1=w[1]*y-w[3]*v+iirState[2*k+1];
                const double s2=w[2]*y-w[4]*v;
                if(!std::isfinite(v)||!std::isfinite(s1)||!std::isfinite(s2)||std::abs(v)>1e6||std::abs(s1)>1e6||std::abs(s2)>1e6) {
                    iirState.fill(0.);return 0.f;
                }
                iirState[2*k]=std::abs(s1)<1e-30?0.:s1;
                iirState[2*k+1]=std::abs(s2)<1e-30?0.:s2;
                y=v;
            }
            return float(y);
        }
        if(m.arch==6)return filter(x,m.weights.data());
        if(m.arch==4||m.arch==5)return recurrent(x,m);
        for(int i=0;i<8;++i) input[i]=input[i+1];
        input[8]=x;
        const auto* w=m.weights.data();
        if(m.arch==9) {
            drive=std::isfinite(drive)?std::clamp(drive,0.f,1.f):.5f;
            controlB=std::isfinite(controlB)?std::clamp(controlB,0.f,1.f):.5f;
            float out=w[416];
            for(int j=0;j<32;++j) {
                float v=w[352+j];
                for(int k=0;k<9;++k)v+=w[j*11+k]*input[k];
                v+=w[j*11+9]*drive+w[j*11+10]*controlB;
                out+=w[384+j]*std::tanh(v);
            }
            return std::isfinite(out)?out:0.f;
        }
        if(m.arch==3) {
            drive=std::isfinite(drive)?std::clamp(drive,0.f,1.f):.5f;
            float out=w[384];
            for(int j=0;j<32;++j) {
                float v=w[320+j];
                for(int k=0;k<9;++k)v+=w[j*10+k]*input[k];
                v+=w[j*10+9]*drive;
                out+=w[352+j]*std::tanh(v);
            }
            return out;
        }
        if(m.arch==1||m.arch==8) {
            float out=w[352];
            for(int j=0;j<32;++j) {
                float v=w[288+j];
                for(int k=0;k<9;++k) v+=w[j*9+k]*input[k];
                out+=w[320+j]*std::tanh(v);
            }
            return m.arch==8?filter(out,w+353):out;
        }
        for(int k=0;k<4;++k) first[k]=first[k+1];
        for(int j=0;j<16;++j) {
            float v=w[80+j];
            for(int k=0;k<5;++k) v+=w[j*5+k]*input[4+k];
            first[4][j]=std::tanh(v);
        }
        std::array<float,80> features;
        for(int c=0;c<16;++c)
            for(int k=0;k<5;++k) features[c*5+k]=first[k][c];
        float out=w[1408];
        for(int j=0;j<16;++j) {
            float v=w[1376+j];
            v+=dot(w+96+j*80,features.data(),features.size());
            out+=w[1392+j]*std::tanh(v);
        }
        return out;
    }
};
}
