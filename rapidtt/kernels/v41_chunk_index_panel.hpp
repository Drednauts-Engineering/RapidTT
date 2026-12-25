#pragma once
#include "v41_chunk_io_fence.hpp"
#include "v41_attention_rope.hpp"

// All rows of a native panel belong to one slot. Derive the same layout
// from all controls on every worker, including a masked last panel.
// The scratch capacity is 8M 32-bit scores. Reuse it after each pass.
#if INDEX_WIDE
// A panel spans two adjacent sets of 32 queries. Part is a K window,
// independent of the Q axis. Even the last partial window sees all 64 rows.
struct W14Panel {
    static constexpr uint32_t rows=64, pages=64, scale=1, first=0, span=pages*2048;
    const volatile uint32_t* ctrl;
    bool linear=false;
    uint32_t base,end=0,slot=RAPIDTT_SLOTS;
    W14Panel(uint32_t addr,uint32_t pass):base(pass*span) {
        // U7 emits consecutive positions within a single slot and masks
        // only a suffix. Check both ends. Masked and repeated-row test
        // panels take the full path.
        ctrl=reinterpret_cast<const volatile uint32_t*>(addr);
        const auto mem=graph_mem(0,1024);
        noc_async_read(mem.get_noc_addr(0),addr,64);
        noc_async_read(mem.get_noc_addr(63),addr+63*64,64);
        noc_async_read_barrier();
        invalidate_l1_cache();
        if(ctrl[1]<RAPIDTT_SLOTS && ctrl[1]==ctrl[16*63+1] &&
           ctrl[16*63]<RAPIDTT_SLOT_CONTEXT && ctrl[0]+63==ctrl[16*63]) {
            linear=true;
            end=visible(63);
            slot=ctrl[1];
            return;
        }
        for(uint32_t r=1;r<63;++r)
            noc_async_read(mem.get_noc_addr(r),addr+64*r,64);
        noc_async_read_barrier();
        invalidate_l1_cache();
        ctrl=reinterpret_cast<const volatile uint32_t*>(addr);
        for(uint32_t r=0;r<rows;++r) {
            const uint32_t n=visible(r);
            if(n>end) {end=n;slot=ctrl[16*r+1];}
        }
    }
    uint32_t total(uint32_t r) const {
        if(linear) return r<rows?attn::visible(ctrl[0]+r):0;
        if(r>=rows || ctrl[16*r]>=RAPIDTT_SLOT_CONTEXT || ctrl[16*r+1]>=RAPIDTT_SLOTS) return 0;
        return attn::visible(ctrl[16*r]);
    }
    uint32_t visible(uint32_t r) const {
        const uint32_t n=total(r);
        return n<=512 || n<=base ? 0 : n-base<span?n-base:span;
    }
};
#else
struct W14Panel {
    const volatile uint32_t* ctrl;
    uint32_t end=0, slot=RAPIDTT_SLOTS, scale, rows, first, pages;
    W14Panel(uint32_t addr,uint32_t pass) {
        for(uint32_t r=0;r<32;++r)
            noc_async_read(graph_mem(0,1024).get_noc_addr(r),addr+64*r,64);
        noc_async_read_barrier();
        invalidate_l1_cache();
        ctrl=reinterpret_cast<const volatile uint32_t*>(addr);
        for(uint32_t r=0;r<32;++r) {
            const uint32_t n=visible(r);
            if(n>end) {end=n;slot=ctrl[16*r+1];}
        }
        scale=end>524288?4:end>262144?2:1;
        rows=32/scale;
        first=pass*rows;
        pages=128*scale;
    }
    uint32_t visible(uint32_t r) const {
        if(r>=32 || ctrl[16*r]>=RAPIDTT_SLOT_CONTEXT || ctrl[16*r+1]>=RAPIDTT_SLOTS) return 0;
        const uint32_t n=attn::visible(ctrl[16*r]);
        return n>512?n:0;
    }
};
#endif
