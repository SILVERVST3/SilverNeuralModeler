#include "NeuralEngine.h"
#include <fstream>
#include <iostream>
#include <vector>
#include <iterator>

int main(int argc,char** argv) {
    using namespace silver;
    if(argc==1) {
        Model m; Channel c; c.reset(m);
        if(c.process(.5f,m)!=.5f || decode(nullptr,0,m)) return 1;
        std::array<uint8_t,20> bad{};
        if(decode(bad.data(),bad.size(),m)) return 2;
        return 0;
    }
    if(argc!=3) return 3;
    std::ifstream file(argv[1],std::ios::binary);
    std::vector<char> data((std::istreambuf_iterator<char>(file)),{});
    Model m;
    if(!decode(data.data(),data.size(),m)) return 4;
    std::ifstream fixture(argv[2]);
    Channel c;c.reset(m);
    float x,y,d=.5f; std::size_t n=0; double maxError=0;
    while(fixture>>x>>y) {
        if(m.arch==3 && !(fixture>>d))return 8;
        Controls controls=defaultControls;
        if(m.controlCount>0)for(unsigned k=0;k<m.controlCount;++k)if(!(fixture>>controls[k]))return 9;
        float actual=c.process(x,m,d,controls);
        if(!std::isfinite(actual)) return 5;
        maxError=std::max(maxError,std::abs(double(actual)-y));
        ++n;
    }
    std::cout<<"samples="<<n<<" max_error="<<maxError<<"\n";
    if(!fixture.eof()||n<1000||maxError>3e-5) return 6;
    // Invalid model must not mutate the current model.
    auto copy=m;data[0]=0;
    if(decode(data.data(),data.size(),m)||m.arch!=copy.arch||m.sampleRate!=copy.sampleRate||m.weights!=copy.weights||m.controlCount!=copy.controlCount||m.controlNames!=copy.controlNames) return 7;
    return 0;
}
