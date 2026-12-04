#include "LevelMatch.h"
#include <cmath>
#include <iostream>
int main() {
    silver::LevelMatch m;
    for(double rate:{44100.,48000.,96000.,192000.}) {
        m.prepare(rate);
        float g=1;
        for(int i=0;i<int(rate*12);++i)g=m.process(.04f,.01f);
        if(std::abs(g-2.f)>.015f)return 1;
        for(int i=0;i<int(rate*12);++i)g=m.process(.04f,4.f);
        if(g<.251f||g>.26f)return 2;
        m.reset();
        for(int i=0;i<int(rate*2);++i)g=m.process(0,0);
        if(g!=1.f)return 3;
        if(m.process(NAN,1)!=1.f)return 4;
        for(int i=0;i<int(rate*12);++i)g=m.process(1.f,.0001f);
        if(g>3.982f||g<3.95f)return 5;
        std::cout<<rate<<" Hz correction bounds verified\n";
    }
    return 0;
}
