// What hyper_streams and expert_fold write for the other host: activations and requests, and the FP32 reply in pages of 2 KiB.
// A transfer across a page is refused.
#include <cassert>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <algorithm>
using U=uint32_t;
constexpr U batch=8,width=5120;
alignas(64) U args[16],word[4096],half[512],x[batch*width],act[batch*width/2],request[batch*width/2],
               route[32*batch],map0[16*batch],packet[512*(1+batch*7*10)],reply[batch*width];
U ptr(U* p){assert(uintptr_t(p)<UINT32_MAX);return uintptr_t(p);}
template<typename T> T get_arg_val(U i) {return args[i];}
U get_write_ptr(U) {return ptr(word);}
U get_read_ptr(U id) {return id==17?ptr(half):ptr(word);}
void cb_wait_front(U,U) {}
void cb_push_back(U,U) {}
void cb_reserve_back(U,U) {}
void cb_pop_front(U,U) {}
void noc_async_read_barrier() {}
void noc_async_write_barrier() {}
struct Addr{U src,room;};
void noc_async_read(Addr a,U b,U n){assert(n<=a.room && (a.src%64)==(b%64)); memcpy((void*)uintptr_t(b),(void*)uintptr_t(a.src),n);}
void noc_async_write(U a,Addr b,U n){assert(n<=b.room && !(a%16) && !(b.src%16)); memcpy((void*)uintptr_t(b.src),(void*)uintptr_t(a),n);}
template<int> struct TensorAccessorArgs {};
struct TensorAccessor {
    TensorAccessorArgs<0> cfg; U addr,pitch;
    Addr get_noc_addr(U i,U off=0) const {assert(off<pitch); return {addr+i*pitch+off,pitch-off};}
};
#define GRAPH_SIDE 1
#include "v41_graph.hpp"
#define RAPIDTT_STATE_MODE Normalize
#define RAPIDTT_STATE_BANDS 80
#define RAPIDTT_STATE_NORM_BANDS 16
#define RAPIDTT_STATE_ACTIVATION 1
#define RAPIDTT_STATE_REQUEST 1
namespace state {
#include "v41_hyper_streams.hpp"
#include "v41_hyper_streams_io.cpp"
}
#define RAPIDTT_COMBINE_OWNER 0
#define RAPIDTT_COMBINE_LANES 256
#define RAPIDTT_COMBINE_TILES 2
#define RAPIDTT_REPLY_PAGES 1
namespace tx {
#include "v41_expert_fold_io.cpp"
}
#undef GRAPH_SIDE
#define GRAPH_SIDE 0
#undef RAPIDTT_COMBINE_OWNER
#define RAPIDTT_COMBINE_OWNER 1
namespace rx {
// Include separately for the owner layout.
#include "layout.h"
#include "v41_expert_fold_io.cpp"
}
int main(){
    for(U b=1;b<=8;++b){
        memset(request,0xa5,sizeof request);memset(act,0x7f,sizeof act);
        args[3]=ptr(x);args[6]=ptr(act);args[7]=ptr(request);
        args[1]=args[2]=16*b;
        for(U j=0;j<args[2];++j){
            args[0]=j;
            for(U i=0;i<160;++i) half[i]=1214+j*160+i;
            state::kernel_main();
        }
        for(U i=0;i<b*width/2;++i) assert(act[i]==request[i] && act[i]==1214+i);
        memset(reply,0xa5,sizeof reply);
        args[1]=args[2]=b*width/256;
        args[3]=ptr(route);args[4]=ptr(map0);args[5]=ptr(packet);args[6]=ptr(x);args[7]=ptr(reply);
        for(U j=0;j<args[2];++j){
            args[0]=j;
            for(U i=0;i<256;++i)word[i]=1214+j*256+i;
            tx::kernel_main();
        }
        std::fill_n(map0,16*batch,~0u);std::fill_n(packet,16*batch,~0u);
        for(U j=0;j<args[2];++j){
            args[0]=j;args[8]=ptr(x);args[9]=b;args[10]=1;
            for(U i=0;i<256;++i) word[i]=0x7fc0dead;
            rx::kernel_main();
            for(U i=0;i<256;++i) assert(word[i]==1214+j*256+i);
        }
    }
    puts("B1..8: activation/request and remote FP32 TX/RX, all bands, exact bytes and page bounds");
}
