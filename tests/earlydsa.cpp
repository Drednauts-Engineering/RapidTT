// Run the real DMA and compute prologues. Stop at the first data-plane
// reservation / wait / compute initialization; no host SFPU emulation.
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>

alignas(64) uint32_t ctrl[32][256], cb[10][16];
uint32_t data[16], math[16], expected, batch, edge, side, count[10], reads;
struct { uintptr_t from; unsigned to; } pending;
struct Payload {};
void start() { assert(expected && !pending.from); throw Payload{}; }

template<class T> T get_arg_val(unsigned i) { assert(i<16); return side==2 ? math[i] : data[i]; }
template<int> struct TensorAccessorArgs {};
struct TensorAccessor {
    unsigned base, pitch;
    template<int I> TensorAccessor(TensorAccessorArgs<I>,unsigned b,unsigned p) : base(b),pitch(p) {}
    uintptr_t get_noc_addr(unsigned row, unsigned off=0) const {
        if (base!=edge) start();
        assert(pitch==1024 && (row+1==batch || !row) && off==0);
        return uintptr_t(ctrl[row]);
    }
};
void cb_reserve_back(unsigned n,unsigned size) {
    if (n!=8 && n!=9) start();
    assert(side==0 && size==1 && !count[n]); count[n]=1;
}
uint32_t get_write_ptr(unsigned n) { assert(n<=9 && count[n]==1); return uintptr_t(cb[n]); }
void cb_push_back(unsigned n,unsigned size) {
    assert(!pending.from && n<=9 && count[n]==1 && size==1 && cb[n][0]==expected); count[n]=2;
}
void cb_wait_front(unsigned n,unsigned size) {
    if (n!=8 && n!=9) start();
    assert(n==side+7 && size==1 && count[n]==2); count[n]=3;
}
uint32_t get_read_ptr(unsigned n) { assert(n<=9 && count[n]==3); return uintptr_t(cb[n]); }
void cb_pop_front(unsigned n,unsigned size) { assert(n<=9 && size==1 && count[n]==3); count[n]=0; }
void noc_async_read(uintptr_t src,unsigned dst,unsigned bytes) {
    // the last row, and then the first one if it has to be the same sequence
    assert(!pending.from && reads<2 && bytes==64 && dst==get_write_ptr(8+reads) && src==uintptr_t(ctrl[reads ? 0 : batch-1]));
    pending={src,dst}; ++reads;
}
void noc_async_read_barrier() { assert(pending.from); std::memcpy((void*)uintptr_t(pending.to),(void*)pending.from,64); pending={}; }
void noc_async_write(unsigned,uintptr_t,unsigned) { assert(false); }
void noc_async_write_barrier() { assert(false); }
#define MATH(x)
void compute_kernel_hw_startup(int,int) {}
unsigned read_tile_value(unsigned n,unsigned a,unsigned b) {
    assert(n==9 && count[n]==3 && !a && !b); return cb[n][0];
}
void copy_init(int) { start(); }
void mul_binary_tile_init() { assert(false); }
void tile_regs_acquire() { assert(false); }
void tile_regs_commit() { assert(false); }
void tile_regs_wait() { assert(false); }
void tile_regs_release() { assert(false); }
void pack_tile(int,int) { assert(false); }
void copy_tile(int,int,int) { assert(false); }

#ifdef RAPIDTT_DSA_Q_HEADS
#define GRAPH_SIDE 0
#define kernel_main reader
#include "v41_index_query_io.cpp"
#undef GRAPH_SIDE
#undef kernel_main
#define GRAPH_SIDE 1
#define kernel_main writer
#include "v41_index_query_io.cpp"
#undef kernel_main
#define kernel_main compute
#include "v41_index_query_compute.cpp"
#else
// The kernels of the products (sfpu_products.py) all ask the gate before anything else. tests/test_v41_sfpu_rows.py runs them.
#include "v41_index_gate.hpp"
void reader() { if (index_query_live<false>(TensorAccessor(TensorAccessorArgs<1>(), edge, 1024), batch)) start(); }
void writer() { if (index_query_live<true>(TensorAccessor(TensorAccessorArgs<1>(), edge, 1024), batch)) start(); }
void compute() {
    cb_wait_front(9, 1);
    const unsigned live = read_tile_value(9, 0, 0);
    cb_pop_front(9, 1);
    if (live) start();
}
#endif

int main() {
    assert(uintptr_t(cb)<0xffffffff);
    unsigned workers;
    while (std::fread(&workers,4,1,stdin)==1) {
        assert(std::fread(&batch,4,1,stdin)==1 && batch>=1 && batch<=32);
        assert(std::fread(&expected,4,1,stdin)==1 && expected<=1);
        assert(std::fread(&edge,4,1,stdin)==1 && edge);
        assert(std::fread(ctrl,1024,batch,stdin)==batch);
        while (workers--) {
            assert(std::fread(data,4,16,stdin)==16 && std::fread(math,4,16,stdin)==16);
            reads=0;
            for (side=0;side<3;++side) {
                try {
                    (side==0 ? reader : side==1 ? writer : compute)();
#ifdef RAPIDTT_DSA_Q_HEADS
                    assert(!expected || (side!=2 && data[0]>=data[2]));     // a core without work
#else
                    assert(!expected);
#endif
                } catch (Payload&) {}
            }
#if defined(RAPIDTT_SLOTS)
            assert(reads==(ctrl[batch-1][6] ? 1 : 2));
#else
            assert(reads==1);
#endif
            assert(!pending.from && !count[8] && !count[9]);
        }
    }
}
