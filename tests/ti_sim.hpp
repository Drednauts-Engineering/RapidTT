// SFPU instruction emulation from codec_bench/sim.cpp (32 lanes, exact shifts and bit operations).
using U = uint32_t;
U lane, dst[4096], reg[16];
namespace sfpi {
U &vConstIntPrgm0=reg[12], &vConstIntPrgm1=reg[13], &vConstIntPrgm2=reg[14];
constexpr int SFPLOAD_MOD0_FMT_INT32=4, SFPSTORE_MOD0_FMT_INT32=4, SFPIADD_MOD1_CC_NONE=4;
constexpr int SFPENCC_IMM12_BOTH=0, SFPENCC_MOD1_EI_RI=0, SFPLOADI_MOD0_UPPER=1, SFPLOADI_MOD0_LOWER=2;
}
constexpr int ADDR_MOD_7=7;
#define sfpi_inline inline
enum class SfpuType {unused};
template<SfpuType> void _llk_math_eltwise_unary_sfpu_init_(){}
void _llk_math_eltwise_sfpu_start_(int){}
void _llk_math_eltwise_sfpu_done_(){}
U &word(int a){assert((a&1)==0 && a<256);U vec=a/2;return dst[64*(vec/2)+2*lane+vec%2];}
void TTI_SFPENCC(int,int,int,int){}
void TTI_SFPLOAD(int r,int,int,int a){reg[r]=word(a);}
void TTI_SFPSTORE(int r,int,int,int a){word(a)=reg[r];}
void TTI_SFPLOADI(int r,int m,U x){reg[r]=m==1?x<<16:(reg[r]&0xffff0000u)|x;}
void TTI_SFPOR(int,int a,int b,int){reg[b]|=reg[a];}
void TTI_SFPAND(int,int a,int b,int){reg[b]&=reg[a];}
void TTI_SFPXOR(int,int a,int b,int){reg[b]^=reg[a];}
void TTI_SFPMOV(int,int a,int b,int){reg[b]=reg[a];}
void TTI_SFPIADD(int,int a,int b,int){reg[b]+=reg[a];}
void TTI_SFPSHFT(int n,int a,int b,int){reg[b]=n>=2048?reg[a]>>(4096-n):reg[a]<<n;}
void copy_init(U i){assert(i==20);}
template<bool> void pack_reconfig_data_format(U){}
void copy_tile(U i,U k,U d) {
    assert(i==20 && !d && k<BLOCKS && srcA==32);
    memcpy(dst,host(get_read_ptr(i)+4096*k,4096),4096);
}
#undef MATH
#define MATH(v) do { for(lane=0;lane<32;lane++) v; } while(false)
#define TRISC_MATH 1
#include "v41_packet_sfpu.hpp"
#undef TRISC_MATH
#undef MATH
#define MATH(v) v

// Counter-based TI input; decode the reference with plain base conversion,
// independently of the kernel's shifts/adds and the host encoder.
U bank_index(U p) {
    U s=p/BLOCKS, k=p%BLOCKS;
    return k*STRIPES + 8*(s/8) + (s+3*k+5)%8;
}
U off(U v,U j) { return 256*(v/2) + 8*(j/4) + 4*(v%2) + j%4; }
uint8_t encoded(U tag,U i) { return ((tag*131u ^ (i*761u+31u)) % (i<1536 ? 243 : 256)); }
U table_word(U job,U op,U index) { return page_tag(job,op,index*3); }
// TB1920 (EXPERT_WARM == 2, fixed GDDR homes). Counter-based native mantissa fields (00 / 01 / 11) and index
// bytes; this host encoder follows rapidtt/v41/trits.py field by field and shares nothing with the kernel's
// bitwise program.
U tb_field(U tag,U v,U l,U i) { U h=(tag*2654435761u)^(v*40503u+l*9973u+i*131u+7u); h^=h>>13; h*=0x5bd1e995u; h^=h>>15; h%=9; return h<4?0:h<7?1:3; }
uint8_t tb_index(U tag,U j) { return uint8_t((tag*197u)^(j*59u+11u)); }
U tb_word(U tag,U v,U l) {
    if (v==15) return (tag*0x9e3779b1u)^(l*0x85ebca6bu+0x1234567u);   // literal vector: any bytes
    U w=0; for (U i=0;i<16;i++) w|=tb_field(tag,v,l,i)<<(2*i); return w;
}
template<typename Field> void tb_rounds(Field field,U *p) {
    static const U W1[5]={0,3,5,8,10}, W2[5]={1,4,6,9,11}, FV[5]={2,2,7,7,12};
    auto at=[&](U v,U l)->U& { return p[64*(v/2)+2*l+v%2]; };
    for (U r=0;r<5;r++) for (U l=0;l<32;l++) for (U i=0;i<16;i++) {
        U c0=field(3*r,l,i), c1=field(3*r+1,l,i), c2=field(3*r+2,l,i), a=c0, b=c1, f=c2==1;
        if (c2==3) { if (c0) { a=2; f=c0==3; } else { a=c1; b=2; f=0; } }
        at(W1[r],l)|=a<<(2*i); at(W2[r],l)|=b<<(2*i); at(FV[r],l)|=f<<(2*i+r%2);
    }
}
void tb_encode(U tag,uint8_t *packet) {
    memset(packet,0,1920);
    tb_rounds([&](U v,U l,U i) { return tb_field(tag,v,l,i); },(U*)packet);
    for (U l=0;l<32;l++) ((U*)packet)[385+2*l]=tb_word(tag,15,l);
    for (U j=0;j<128;j++) packet[1792+j]=tb_index(tag,j);
}
void check_tb(const uint8_t *page,U job,U op,U p) {
    U tag=page_tag(job,op,p);
    for (U t=0;t<8;t++) {
        for (U i=0;i<16;i++) assert(((const U*)(page+320*t))[i]==table_word(job,op,tb_index(tag,t*16+i)));
        for (U w=0;w<64;w++) assert(((const U*)(page+320*t+64))[w]==tb_word(tag,2*t+w%2,w/2));
    }
}
void check_ti(const uint8_t *page,U job,U op,U p) {
    U tag=page_tag(job,op,p);
    for (U t=0;t<8;t++) {
        for (U i=0;i<16;i++) assert(((const U*)(page+320*t))[i]==table_word(job,op,encoded(tag,off(13,t*16+i))));
    }
    uint8_t data[2048]={};
    for (U j=0;j<128;j++) {
        for (U v=0;v<12;v++) {
            U n=encoded(tag,off(v,j));
            for (U d=0;d<5;d++,n/=3) {
                U code=n%3; if (code==2) code=3;
                data[off(d==4?12+v/4:v,j)] |= code<<(2*(d==4?v%4:d));
            }
        }
        data[off(15,j)]=encoded(tag,off(12,j));
    }
    for (U t=0;t<8;t++) assert(!memcmp(data+256*t,page+320*t+64,256));
}
// A page of a compact home that was filled from host RAM (EXPERT_FILL_TB): the TB1920 packet of the weights that encoded() stands for.
void check_filled(const uint8_t *page,U job,U op,U p) {
    U tag=page_tag(job,op,p);
    uint8_t want[1920]={};
    tb_rounds([&](U v,U l,U i) {
        const U j=4*l+i/4, d=i%4;       // field d of byte j. The fifth weight of four bytes makes one of the vectors 12, 13, 14
        U n=v<12 ? encoded(tag,off(v,j)) : encoded(tag,off(4*(v-12)+d,j));
        for (U k=v<12 ? d : 4;k;k--) n/=3;
        return n%3==2 ? 3u : n%3;
    },(U*)want);
    for (U j=0;j<128;j++) { want[256*6+8*(j/4)+4+j%4]=encoded(tag,off(12,j)); want[1792+j]=encoded(tag,off(13,j)); }
    assert(!memcmp(want,page,1920));
}
