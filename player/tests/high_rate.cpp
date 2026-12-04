#include "RateAdapter.h"
#include <chrono>
#include <iostream>
#include <string>
#include <vector>
#include <limits>
using namespace silver;
constexpr double pi=3.14159265358979323846;
constexpr int host=48000;

Model saturation(int rate) {
    Model m;m.arch=1;m.sampleRate=rate;
    m.weights[8]=3.f;m.weights[320]=1.f; // exact tanh(3*x)
    return m;
}
double spur(const RateConfig& cfg,const Model& m) {
    RateChannel c;c.reset(m);
    // Coherent one-second window. Fit DC, fundamental and third harmonic
    // in double precision, then measure residual directly instead of
    // subtracting nearly equal energies. N*N overflows signed int at 48 kHz.
    constexpr int N=48000;
    constexpr double invN=1.0/double(N);
    double s1=0,c1=0,s3=0,c3=0,dc=0;
    std::vector<double> samples(N);
    for(int i=0;i<2*N;++i) {
        const float x=float(std::sin(2*pi*7000*i/host));
        const float y=c.process(x,1,.5,m,cfg).wet;
        if(!std::isfinite(y))return std::numeric_limits<double>::quiet_NaN();
        if(i<N)continue;
        samples[i-N]=y;
        const double t=2*pi*7000*(i-cfg.latency)/host;
        dc+=y;
        s1+=y*std::sin(t);c1+=y*std::cos(t);
        s3+=y*std::sin(3*t);c3+=y*std::cos(3*t);
    }
    dc*=invN;s1*=2*invN;c1*=2*invN;s3*=2*invN;c3*=2*invN;
    const double fundamental=.5*(s1*s1+c1*c1);
    if(!std::isfinite(fundamental)||fundamental<1e-12)
        return std::numeric_limits<double>::quiet_NaN();
    double energy=0;
    for(int j=0;j<N;++j) {
        const double t=2*pi*7000*(j+N-cfg.latency)/host;
        const double err=samples[j]-dc-s1*std::sin(t)-c1*std::cos(t)
                         -s3*std::sin(3*t)-c3*std::cos(3*t);
        energy+=err*err;
    }
    const double residual=std::max(1e-15,energy*invN);
    return 10*std::log10(residual/fundamental);
}
int benchmark() {
    RateBank bank;if(!bank.prepare(host))return 1;
    std::cout<<"model_rate,arch,channels,block,mean_ms,max_ms,deadline_ms,overruns,checksum\n";
    for(int rate:{48000,96000,192000})for(unsigned arch:{1u,2u,6u,7u,8u}) {
        if(rate!=48000&&(arch==7||arch==8))continue;
        Model m;m.arch=arch;m.sampleRate=rate;m.controlCount=arch>=6?4:0;
        for(size_t i=0;i<m.weights.size();++i)m.weights[i]=float(.04*std::sin(double(i)));
        RateChannel left,right;left.reset(m);right.reset(m);
        const auto& cfg=bank.get(m);
        constexpr int block=128,blocks=128;
        double total=0,peak=0,checksum=0;
        int over=0;
        for(int b=-4;b<blocks;++b) {
            const auto start=std::chrono::steady_clock::now();
            for(int i=0;i<block;++i) {
                const float x=float(.3*std::sin(.1*(b*block+i)));
                checksum+=left.process(x,1,.5,m,cfg).wet;
                checksum+=right.process(x,1,.5,m,cfg).wet;
            }
            const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
            if(b>=0){total+=ms;peak=std::max(peak,ms);if(ms>1000.*block/host)++over;}
        }
        if(!std::isfinite(checksum))return 2;
        std::cout<<rate<<','<<arch<<",2,"<<block<<','<<total/blocks<<','<<peak<<','<<1000.*block/host<<','<<over<<','<<checksum<<"\n";
    }
    return 0;
}
int main(int argc,char** argv) {
    if(argc==2 && std::string(argv[1])=="--benchmark")return benchmark();
    // Every host/native pair: aligned dry/wet identity, stable shared latency.
    RateBank bank;
    for(int rate:{44100,48000,88200,96000,192000}) {
        if(!bank.prepare(rate))return 1;
        for(int native:{48000,96000,192000}) {
            Model identity;identity.sampleRate=native;
            RateChannel c;c.reset(identity);
            const auto& cfg=bank.get(identity);
            if(cfg.latency!=bank.latency||cfg.modelRate!=native)return 2;
            double error=0,power=0;
            for(int n=0;n<rate/10;++n) {
                const float x=float(.4*std::sin(2*pi*1000*n/rate));
                auto f=c.process(x,1,.5,identity,cfg);
                const float expected=n>=bank.latency?float(.4*std::sin(2*pi*1000*(n-bank.latency)/rate)):0.f;
                if(std::abs(f.dry-expected)>1e-6||!std::isfinite(f.wet))return 3;
                if(n>bank.latency+rate/50){error+=(f.wet-expected)*(f.wet-expected);power+=expected*expected;}
            }
            if(std::sqrt(error/power)>.005)return 4;
        }
    }
    if(bank.prepare(32000))return 5;
    bank.prepare(host);
    // Swap model rates mid-stream. Dry delay must not move, even on reset.
    RateChannel c;Model m;c.reset(m);
    for(int n=0;n<6000;++n) {
        if(n==50||n==1600||n==3000) {
            m=saturation(n==50?192000:n==1600?96000:48000);
            c.changeModel(m,bank.get(m));
        }
        float x=n==1?.5f:0.f;
        auto f=c.process(x,1,.5,m,bank.get(m));
        if(f.dry!=(n==1+bank.latency?.5f:0.f)||!std::isfinite(f.wet))return 6;
    }
    // Control 1 drives candidate gate, with all other weights zero.
    // Verify transport through equal-rate and rational conversion paths.
    for(unsigned arch:{7u,8u}) {
        Model dyn;dyn.arch=arch;dyn.controlCount=4;
        const int gates=arch==7?32:24;
        dyn.weights[16*6+2]=2.f;
        dyn.weights[16*gates]=1.f; // first head weight, input stride=6
        for(int rate:{48000,96000,44100}) {
            if(!bank.prepare(rate))return 9;
            RateChannel lo,hi;lo.reset(dyn);hi.reset(dyn);
            double difference=0.;
            for(int n=0;n<rate/10;++n) {
                auto a=lo.process(.2f,1,.5f,dyn,bank.get(dyn),Controls{{0,0,0,0}});
                auto b=hi.process(.2f,1,.5f,dyn,bank.get(dyn),Controls{{1,0,0,0}});
                if(!std::isfinite(a.wet)||!std::isfinite(b.wet))return 10;
                if(n>rate/20) {
                    if(a.wet<0.f||a.wet>.4001f||b.wet<0.f||b.wet>.4001f)return 11;
                    difference+=std::abs(a.wet-b.wet);
                }
            }
            if(difference<1e-3)return 12;
        }
    }
    bank.prepare(host);
    double s[3]{};
    for(int i=0;i<3;++i) {
        const auto m=saturation(48000<<i);
        s[i]=spur(bank.get(m),m);
        std::cout<<"native "<<m.sampleRate<<" spurs dBc "<<s[i]<<"\n";
        if(!std::isfinite(s[i]))return 7;
    }
    if(s[1]>s[0]-10||s[2]>s[0]-15)return 8;
    return 0;
}
