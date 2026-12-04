#pragma once
#include <algorithm>
#include <cmath>

namespace silver {
// Linked stereo RMS estimator; no lookahead, allocation or locks.
// Input powers are averaged over the active channel count by the caller.
struct LevelMatch {
    double dry=0,wet=0,correction=1,target=1,energyAlpha=0,gainAlpha=0;
    unsigned counter=0;
    void reset() noexcept {dry=wet=0;correction=target=1;counter=0;}
    void prepare(double rate) noexcept {
        const double safe=std::isfinite(rate)&&rate>0?rate:48000.;
        energyAlpha=-std::expm1(-1./(safe*.75));
        gainAlpha=-std::expm1(-1./(safe*1.5));
        reset();
    }
    float process(float dryPower,float wetPower) noexcept {
        if(!std::isfinite(dryPower)||!std::isfinite(wetPower))return static_cast<float>(correction);
        dry+=energyAlpha*(std::clamp(dryPower,0.f,1024.f)-dry);
        wet+=energyAlpha*(std::clamp(wetPower,0.f,1024.f)-wet);
        if(++counter==128) {
            counter=0;
            // Both sides must exceed -60 dBFS RMS; otherwise hold the last estimate.
            if(dry>1e-6f&&wet>1e-6f)
                target=std::clamp(std::sqrt(dry/wet),.2511886432,3.981071706);
        }
        correction+=gainAlpha*(target-correction);
        return static_cast<float>(correction);
    }
};
}
