// hyper_streams on the host: the real reader, math and writer of a mix tile, with the SFPU as 32 lanes of FP32. Built once for
// every RAPIDTT_STATE_MODE that is compared, with ENTRY as its name (state_split.py, state_fold.py).
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
using U = uint32_t;
namespace {
U args[16];
alignas(64) U tile[4096];
template<typename T> T get_arg_val(U i) {return args[i];}
U get_write_ptr(U) {return uintptr_t(tile);}
U get_read_ptr(U) {
#ifdef RAPIDTT_STATE_WIDE
    return uintptr_t(tile+2048);
#else
    return uintptr_t(tile);
#endif
}
U read_tile_value(U,U t,U i){return tile[1024*t+i];}
void cb_wait_front(U,U) {}
void cb_push_back(U,U) {}
void cb_reserve_back(U,U) {}
void cb_pop_front(U,U) {}
void noc_async_read_barrier() {}
void noc_async_write_barrier() {}
void noc_async_read(U a,U b,U n) {std::memcpy((void*)uintptr_t(b),(void*)uintptr_t(a),n);}
void noc_async_write(U a,U b,U n) {noc_async_read(a,b,n);}
template<int> struct TensorAccessorArgs {};
struct TensorAccessor {
    TensorAccessorArgs<0> cfg; U addr,pitch;
    U get_noc_addr(U i,U off=0) const {assert(off<pitch); return addr+i*pitch+off;}
};
#define sfpi_inline inline
#define TRISC_MATH
#define MATH(x) x
namespace sfpi {
enum class DataLayout { F32 };
U mask=~0u;
struct vFloat {
    float v[32];
    vFloat(float a=0) {std::fill_n(v,32,a);}
    template<DataLayout> vFloat& mode() {return *this;}
    void operator=(float a) {for(int j=0;j<32;j++) if(mask>>j&1) v[j]=a;}
    void operator+=(vFloat a) {for(int j=0;j<32;j++) v[j]+=a.v[j];}
};
vFloat operator+(vFloat a,vFloat b) {a+=b;return a;}
vFloat operator*(vFloat a,vFloat b) {for(int j=0;j<32;j++) a.v[j]*=b.v[j]; return a;}
struct vInt {
    U operator!=(int n) const {U m=0;for(int i=0;i<32;i++) if((2*i&14)!=n) m|=1u<<i;return m;}
};
struct {vInt operator&(int n) const {assert(n==14);return {};}} vConstTileId;
#define v_if(cond) sfpi::mask=(cond);
#define v_endif sfpi::mask=~0u
vFloat subvec_shflror1(vFloat a) {
    for(int i=0;i<32;i+=8) std::rotate(a.v+i,a.v+i+7,a.v+i+8);
    return a;
}
void subvec_transp(vFloat& a,vFloat& b,vFloat& c,vFloat& d,vFloat&,vFloat&,vFloat&,vFloat&) {
    vFloat* v[]={&a,&b,&c,&d};
    for(int i=0;i<4;i++) for(int j=0;j<i;j++) for(int k=0;k<8;k++)
        std::swap(v[i]->v[j*8+k],v[j]->v[i*8+k]);
}
vFloat dst_reg[128];
struct Check{U m;U operator!(){return m;}};
Check is_finite(vFloat a){U m=0;for(int j=0;j<32;++j)if(!std::isfinite(a.v[j]))m|=1u<<j;return {m};}
}
namespace ckernel::sfpu {
template<bool,bool> sfpi::vFloat _calculate_sqrt_body_(sfpi::vFloat x) {std::abort();} // no Normalize here
}
void _llk_math_eltwise_sfpu_start_(int) {}
void _llk_math_eltwise_sfpu_done_() {}
void compute_kernel_hw_startup(int,int) {}
void copy_init(int) {}
void tile_regs_acquire() {}
void tile_regs_commit() {}
void tile_regs_wait() {}
void tile_regs_release() {}
void rsqrt_tile_init() {std::abort();}
void mul_binary_tile_init() {}
void transfer(bool pack, U index) {
    for(int j=0;j<1024;j++) {
        float& lane=sfpi::dst_reg[index*32+j/64*2+j%2].v[j%64/2];
        if(pack) std::memcpy(tile+index*1024+j,&lane,4); else std::memcpy(&lane,tile+index*1024+j,4);
    }
}
void copy_tile(U,U i,U) {transfer(false,i);}
void pack_tile(U i,U) {transfer(true,i);}
#define RAPIDTT_STATE_BANDS 80
#define RAPIDTT_STATE_NORM_BANDS 16
#define GRAPH_SIDE 0
#include "v41_graph.hpp"
#include "v41_hyper_streams.hpp"
namespace rd {
namespace reader_state { using namespace hyper_streams; }
#define hyper_streams reader_state
#include "v41_hyper_streams_io.cpp"
#undef hyper_streams
}
#undef GRAPH_SIDE
#define GRAPH_SIDE 1
namespace wr {
namespace writer_state { using namespace hyper_streams; }
#define hyper_streams writer_state
#include "v41_hyper_streams_io.cpp"
#undef hyper_streams
}
#include "v41_hyper_streams_compute.cpp"
}
extern "C" void ENTRY(U rows,U h,U g,U y,U x,U sums,U map,U packet,U local,U remote,U rank) {
    args[1]=args[2]=rows*hyper_streams::mix_bands;args[3]=h;args[4]=g;
    args[5]=hyper_streams::update?y:x;args[6]=hyper_streams::update?x:sums;args[7]=sums;
    args[8]=map;args[9]=packet;args[10]=local;args[11]=remote;args[12]=rank;args[13]=rows;
    for(U i=0;i<rows*hyper_streams::mix_bands;++i) {
        std::fill_n(tile,4096,0x7fc0dead);args[0]=i;rd::kernel_main();
        args[0]=1;kernel_main();args[0]=i;wr::kernel_main();
    }
}
