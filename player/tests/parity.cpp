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
    float x,y,d=.5f,b=.5f; std::size_t n=0; double maxError=0;
    while(fixture>>x>>y) {
        if(m.arch==3 && !(fixture>>d))return 8;
        if(m.arch==9 && !(fixture>>d>>b))return 8;
        float actual=c.process(x,m,d,b);
        if(!std::isfinite(actual)) return 5;
        maxError=std::max(maxError,std::abs(double(actual)-y));
        ++n;
    }
    std::cout<<"samples="<<n<<" max_error="<<maxError<<"\n";
    if(!fixture.eof()||n<1000||maxError>3e-5) return 6;
    if(m.arch==7) {
        auto invalid=data;auto saved=m;
        // First denominator a2 = 1.0f, little endian: poles violate stability margin.
        invalid[36]=0;invalid[37]=0;invalid[38]=char(0x80);invalid[39]=char(0x3f);
        if(decode(invalid.data(),invalid.size(),m)||m.arch!=saved.arch||m.weights!=saved.weights)return 9;
    }
    // Invalid model must not mutate the current model.
    auto copy=m;data[0]=0;
    if(decode(data.data(),data.size(),m)||m.arch!=copy.arch||m.weights!=copy.weights) return 7;
    return 0;
}
