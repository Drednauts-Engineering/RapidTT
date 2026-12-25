// With EP_FOLD the reader adds up the outputs of the experts itself. The words are those of the sum that is given to it.
#include <cstdio>
#include <cassert>
#include <cstring>
#include <cmath>
#include <random>
using U=uint32_t;
extern "C" void fused(U,U,U,U,U,U,U,U,U,U,U), staged(U,U,U,U,U,U,U,U,U,U,U);
U route[8][32],map0[8][16],header[512];
float h[2][8*20480],g[8*32],y[8][5120],x[2][8*5120],sq[2][8*1280],local[48][5120],remote[8][5120];
struct Packet{U map[32][16];float slots[8][7][5120];} packet;
U p(void* a){assert(uintptr_t(a)<UINT32_MAX);return uintptr_t(a);}
int main(){
 std::mt19937 rng(1214);std::normal_distribution<float> val;
 for(U b:{1,6,8})for(U rank=0;rank<2;++rank)for(U test=0;test<13;++test){
    for(auto& a:h[0])a=val(rng); memcpy(h[1],h[0],sizeof h[0]);
    for(auto& a:g)a=val(rng);
    memset(x[0],0x55,sizeof x[0]);memset(x[1],0xaa,sizeof x[1]);
    memset(sq[0],0x55,sizeof sq[0]);memset(sq[1],0xaa,sizeof sq[1]);
    memset(map0,0xff,sizeof map0);memset(&packet,0xff,sizeof packet);
    for(U r=0;r<b;r++) {
      U count=(r+test)%7;
      route[r][12]=test==7;
      for(U s=0;s<6;++s){
         route[r][s]=s*2+(rank^(s>=count));
         if(s<count)(s%2 ? map0 : packet.map)[r][s]=r*6+s;
      }
      if(test==8)route[r][0]=384;
      if(test==9){count=1;route[r][0]=rank;map0[r][0]=0;packet.map[r][0]=0;}
      if(test==10){count=1;route[r][0]=rank;map0[r][0]=packet.map[r][0]=~0u;}
      for(U c=0;c<5120;++c){
         float sum=0;
         for(U s=0;s<count;++s)sum+=((s%2 ? local[r*6+s] : packet.slots[r][s])[c]=val(rng));
         if(count!=6)sum+=(remote[r][c]=val(rng));
         sum+=(packet.slots[r][6][c]=test==11 ? INFINITY : val(rng));
         y[r][c]=((test>=7&&test<=11)?NAN:sum);
      }
    }
    staged(b,p(h[0]),p(g),p(y),p(x[0]),p(sq[0]),0,0,0,0,0);
    fused(b,p(h[1]),p(g),p(route),p(x[1]),p(sq[1]),p(map0),p(&packet),p(local),p(remote),rank);
    assert(!memcmp(h[0],h[1],b*20480*4));assert(!memcmp(x[0],x[1],b*5120*4));assert(!memcmp(sq[0],sq[1],b*1280*4));
    if(test==12)printf("rank %d B%d fold+FG006: 13 cases all H/X/partials identical\n",rank,b);
 }
}
