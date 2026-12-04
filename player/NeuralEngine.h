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
constexpr std::size_t maxWeights=1409, maxBytes=20+4*maxWeights;
static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559,"IEEE float32 required");
using Controls=std::array<float,4>;
inline constexpr Controls defaultControls{{.5f,.5f,.5f,.5f}};
struct Model {
    uint32_t arch=0, sampleRate=48000, controlCount=0;
    std::array<std::array<char,257>,4> controlNames{};
    std::array<float,maxWeights> weights{};
};
inline uint32_t u32(const uint8_t* p) noexcept {
    return uint32_t(p[0]) | uint32_t(p[1])<<8 | uint32_t(p[2])<<16 | uint32_t(p[3])<<24;
}
// Validate UTF-8, excluding control characters and overlong/surrogate encodings.
inline bool validLabel(const uint8_t* p,std::size_t n) noexcept {
    if(!n||n>256)return false;
    std::size_t i=0,characters=0;
    while(i<n) {
        uint32_t c=p[i++];int more=0;uint32_t minimum=0;
        if(c<0x80){}
        else if(c>=0xc2&&c<=0xdf){c&=31;more=1;minimum=0x80;}
        else if(c>=0xe0&&c<=0xef){c&=15;more=2;minimum=0x800;}
        else if(c>=0xf0&&c<=0xf4){c&=7;more=3;minimum=0x10000;}
        else return false;
        for(int j=0;j<more;++j){
            if(i>=n||(p[i]&0xc0)!=0x80)return false;
            c=(c<<6)|(p[i++]&63);
        }
        if(c<minimum||c<32||(c>=127&&c<160)||(c>=0xd800&&c<=0xdfff)||c>0x10ffff)return false;
        if(++characters>64)return false;
    }
    return true;
}
inline bool decode(const void* bytes,std::size_t size,Model& out) noexcept {
    if (!bytes || size<20 || size>maxBytes) return false;
    const auto* p=static_cast<const uint8_t*>(bytes);
    const bool multi=std::memcmp(p,"SILVERN2",8)==0;
    if (!multi && std::memcmp(p,"SILVERN1",8)!=0) return false;
    const auto rate=u32(p+12);
    if (rate!=48000 && rate!=96000 && rate!=192000) return false;
    const auto arch=u32(p+8), count=u32(p+16);
    Model candidate; candidate.arch=arch; candidate.sampleRate=rate;
    std::size_t offset=20;
    if(multi) {
        constexpr std::size_t header=24+4*257;
        if(size<header||(arch!=6&&arch!=7&&arch!=8))return false;
        const auto n=u32(p+20);
        if(n<2||n>4)return false;
        const auto expected=arch==6?353+32*n:arch==7?393+32*n:297+24*n;
        if(count!=expected||size!=header+4*count||(arch!=6&&rate!=48000))return false;
        candidate.controlCount=n;offset=header;
        for(unsigned j=0;j<4;++j) {
            const auto* label=p+24+j*257;
            std::size_t len=0;while(len<257&&label[len]!=0)++len;
            if(len==257||(j<n?!validLabel(label,len):len!=0))return false;
            for(std::size_t k=len;k<257;++k)if(label[k]!=0)return false;
            if(j<n) {
                std::memcpy(candidate.controlNames[j].data(),label,len);
                for(unsigned k=0;k<j;++k)
                    if(candidate.controlNames[k]==candidate.controlNames[j])return false;
            }
        }
    } else {
        if (!((arch==1 && count==353)||(arch==2 && count==1409)||(arch==3 && count==385)||(arch==4 && count==361)||(arch==5 && count==273)) || size!=20+4*count) return false;
        if (rate!=48000 && arch!=1 && arch!=2) return false;
    }
    for (uint32_t i=0;i<count;++i) {
        auto bits=u32(p+offset+4*i);
        float v; std::memcpy(&v,&bits,4);
        if (!std::isfinite(v)||std::abs(v)>1000.f) return false;
        candidate.weights[i]=v;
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
    std::array<float,8> hidden{},cell{};
    static float sigmoid(float x) noexcept {
        return 1.f/(1.f+std::exp(-std::clamp(x,-80.f,80.f)));
    }
    std::array<std::array<float,16>,5> first{};
    void reset(const Model& m) noexcept {
        input.fill(0.f);hidden.fill(0.f);cell.fill(0.f);
        for(auto& frame:first) {
            frame.fill(0.f);
            if(m.arch==2)
                for(int j=0;j<16;++j) frame[j]=std::tanh(m.weights[80+j]);
        }
    }
    float recurrent(float x,const Model& m,const Controls& controls=defaultControls) noexcept {
        // PyTorch gate order LSTM i,f,g,o; GRU r,z,n (reset-after).
        const bool conditioned=m.arch==7||m.arch==8;
        const bool lstm=m.arch==4||m.arch==7;
        if(conditioned&&(m.controlCount<2||m.controlCount>4))return 0.f;
        const int n=lstm?32:24;
        const int stride=conditioned?2+int(m.controlCount):1;
        const int hh=n*stride,bi=hh+8*n,bh=bi+n,head=bh+n;
        const auto* w=m.weights.data();
        std::array<float,6> features{};
        features[0]=x;
        if(conditioned) {
            features[1]=std::abs(x);
            for(unsigned k=0;k<m.controlCount;++k)
                features[2+k]=std::isfinite(controls[k])?std::clamp(controls[k],0.f,1.f):.5f;
        }
        std::array<float,32> a{},b{};
        for(int j=0;j<n;++j) {
            a[j]=(conditioned?dot(w+j*stride,features.data(),stride):w[j]*x)+w[bi+j];
            b[j]=dot(w+hh+j*8,hidden.data(),8)+w[bh+j];
        }
        std::array<float,8> next{};
        for(int j=0;j<8;++j) {
            if(lstm) {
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
        float y=dot(w+head,hidden.data(),8)+w[head+8];
        if(conditioned)y=x*(2.f*sigmoid(y));
        return std::isfinite(y)?y:0.f;
    }
    float process(float x,const Model& m,float drive=.5f,const Controls& controls=defaultControls) noexcept {
        if(!std::isfinite(x)) x=0.f;
        if(m.arch==0) return x;
        if(m.arch==4||m.arch==5||m.arch==7||m.arch==8)return recurrent(x,m,controls);
        for(int i=0;i<8;++i) input[i]=input[i+1];
        input[8]=x;
        const auto* w=m.weights.data();
        if(m.arch==6) {
            const unsigned n=m.controlCount;
            if(n<2||n>4)return 0.f;
            std::array<float,13> features{};
            std::copy(input.begin(),input.end(),features.begin());
            for(unsigned k=0;k<n;++k)
                features[9+k]=std::isfinite(controls[k])?std::clamp(controls[k],0.f,1.f):.5f;
            const unsigned stride=9+n,bias=32*stride,head=bias+32;
            float out=w[head+32];
            for(unsigned j=0;j<32;++j)
                out+=w[head+j]*std::tanh(w[bias+j]+dot(w+j*stride,features.data(),stride));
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
        if(m.arch==1) {
            float out=w[352];
            for(int j=0;j<32;++j) {
                float v=w[288+j];
                for(int k=0;k<9;++k) v+=w[j*9+k]*input[k];
                out+=w[320+j]*std::tanh(v);
            }
            return out;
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
