// ResidualCollapse writes the words that Residual and then Collapse write.
#include <cassert>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <random>
using U=uint32_t;
#define DECL(x) extern "C" void x(U,U,U,U,U,U,U=0,U=0,U=0,U=0,U=0)
DECL(Residual);DECL(Collapse);DECL(ResidualCollapse);
alignas(64) float h[2][8*20480],x[2][8*5120],s[2][8*1280],g[8*32],y[8*5120];
U p(float* f) {assert(uintptr_t(f)<UINT32_MAX);return uintptr_t(f);}
int main() {
    std::mt19937 rng(1214);std::normal_distribution<float> rand;
    for(int b:{1,6,8}) for(int test=0;test<4;test++) {
        for(auto& a:h[0]) a=rand(rng);
        for(auto& a:g) a=rand(rng);
        for(auto& a:y) a=rand(rng);
        if(test==1) {for(auto& a:h[0]) a=-0.f;for(auto& a:y) a=0.f;}
        if(test==2) {h[0][0]=NAN;y[b*5120-1]=INFINITY;}
        if(test==3) for(auto& a:h[0]) a*=1.e-16f;
        memcpy(h[1],h[0],sizeof h[0]);
        memset(x[0],0x55,sizeof x[0]);memset(x[1],0xaa,sizeof x[1]);
        memset(s[0],0x55,sizeof s[0]);memset(s[1],0xaa,sizeof s[1]);
        Residual(b,p(h[0]),p(g),p(y),0,0);
        Collapse(b,p(h[0]),p(g),0,p(x[0]),p(s[0]));
        ResidualCollapse(b,p(h[1]),p(g),p(y),p(x[1]),p(s[1]));
        assert(!memcmp(h[0],h[1],b*20480*4)); assert(!memcmp(x[0],x[1],b*5120*4));
        assert(!memcmp(s[0],s[1],b*1280*4));
        if(!test) for(int i=0;i<b*5120;i++) assert(std::isfinite(x[1][i]));
        printf("B%d case %d: %d H/X/partial words identical\n",b,test,b*(20480+5120+1280));
    }
}
