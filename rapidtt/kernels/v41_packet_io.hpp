#pragma once
// T1792-I from codec_bench. DMs only transport encoded bytes, copy dictionary
// words by index. PACK writes mantissas directly. No trit arithmetic on RISC-V.
// Group independent reads before their consumers: still only indexed 32-bit copies.
// TI's exponent indices are every other U32, i.e. vector 13 (odd lanes).
inline void ti_header(uint32_t lut, uint32_t indices, uint32_t dst) {
    auto table = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(lut);
    auto id = reinterpret_cast<const volatile tt_l1_ptr uint8_t*>(indices);
    auto h = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    constexpr uint32_t step = 8;
    #pragma GCC unroll 2
    for (uint32_t j = 0; j < 2; ++j) {
        const auto p = id+j*2*step;
        const uint32_t i0 = p[0], i1 = p[1], i2 = p[2], i3 = p[3];
        const uint32_t i4 = p[step], i5 = p[step+1], i6 = p[step+2], i7 = p[step+3];
        const uint32_t w0 = table[i0], w1 = table[i1], w2 = table[i2], w3 = table[i3];
        const uint32_t w4 = table[i4], w5 = table[i5], w6 = table[i6], w7 = table[i7];
        h[j*8] = w0; h[j*8+1] = w1; h[j*8+2] = w2; h[j*8+3] = w3;
        h[j*8+4] = w4; h[j*8+5] = w5; h[j*8+6] = w6; h[j*8+7] = w7;
    }
}

#if EXPERT_WARM == 2
#include "v41_home_io.hpp"   // fixed GDDR homes: TB1920 packets
#endif

namespace tep {
struct XPoll;
#if defined(EP_W4) && (EP_W4 & 2)
struct XPoll {
    uint32_t mailbox, xt;
    bool assigned, pushed;
    inline void operator()() {
        if (!pushed) {
            invalidate_l1_cache();
            auto* r0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mailbox + 64u);
            auto* r1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mailbox + 96u);
            if (*r0 && *r1) {
                noc_semaphore_set(r0, 0);
                noc_semaphore_set(r1, 0);
                if (assigned) cb_push_back(0u, xt);
                pushed = true;
            }
        }
    }
};
#endif
inline bool known(uint32_t fmt) { return fmt == 1 || fmt == 2 || fmt == 4; }
inline uint32_t physical(uint32_t s, uint32_t k) {
#if EXPERT_SWIZZLED
    return k * RAPIDTT_STRIPES + (s & ~7u) + ((s + 3*k + 5) & 7u);
#else
    return s * ((1440 / RAPIDTT_STRIPES) | 1u) + k;
#endif
}

// The bytes of a native page that a mover brings, and where they begin.
template<uint32_t blocks, uint32_t side>
inline uint32_t native_share(uint32_t pitch, uint32_t& offset) {
#if defined(EP_FAST) && (EP_FAST & 131072)
#if defined(EP_W8) && (EP_W8 & 1)
    // EP_W8 & 1: BRISC has 55 % of a native Gate page and NCRISC 45 %, in steps of 64 B (1408 and 1152 B in BFP2, 2560 and 2048 B in BFP4): so both end at the
    // same time.
    const uint32_t dm0 = (blocks == 9)
        ? (pitch == 2560u ? 1664u : 2944u)
        : (pitch == 2560u ? 1408u : 2560u);
#elif defined(EP_W8) && (EP_W8 & 4)
    // EP_W8 & 4: shift native Gate (blocks == 20) to 60%/40% (64B-aligned: 1536/1024 BFP2, 2816/1792 BFP4).
    const uint32_t dm0 = (blocks == 9)
        ? (pitch == 2560u ? 1664u : 2944u)
        : (pitch == 2560u ? 1536u : 2816u);
#elif defined(EP_W4) && (EP_W4 & 8)
    // EP_W3 & 32: shift Down (blocks == 9) to ~65%/35% (64B-aligned: 1664/896 BFP2, 2944/1664 BFP4).
    const uint32_t dm0 = (blocks == 9) ? (pitch == 2560u ? 1664u : 2944u) : (pitch / 2);
#else
    // EP_FAST & 131072: Down (blocks == 9) shifts 60% of weight bytes to DM0 (BRISC) so DM1 (NCRISC)
    // balances its L1 mid gathers + DRAM/reply output writes (64B-aligned: 1536/1024 BFP2, 2816/1792 BFP4).
    const uint32_t dm0 = (blocks == 9) ? (pitch == 2560u ? 1536u : 2816u) : (pitch / 2);
#endif
#else
    const uint32_t dm0 = pitch/2;
#endif
    offset = side ? dm0 : 0u;
    return side ? pitch - dm0 : dm0;
}

#ifdef EP_SOON
// Tags 1..4 are for ordinary reads, 5 for the queue, 7 for a half-window. The first projection
// has up to four bursts. Neither mover has a previous resident read in flight or needs CB credit.
constexpr uint32_t SOON = 8;

template<uint32_t blocks, uint32_t side, typename XA>
inline void ask_native(const XA& xa, uint32_t stripe, uint32_t base, uint32_t cb, uint32_t pitch, bool valid) {
    constexpr uint32_t chunk = RAPIDTT_BURST;
    static_assert(blocks % chunk == 0 && blocks / chunk <= 4);
    if (!valid) return;
    uint32_t offset;
    const uint32_t len = native_share<blocks,side>(pitch,offset), dst = get_write_ptr(cb) + offset;
    const auto w = TensorAccessor(xa,base,pitch);
    for (uint32_t k = 0; k < blocks; ++k) {
        if (k % chunk == 0) noc_async_read_set_trid(SOON+k/chunk);
        noc_async_read_one_packet(w.get_noc_addr(physical(stripe,k),offset),dst+k*pitch,len);
    }
    noc_async_read_set_trid(0);
}
#endif

// One tag/burst on each mover. Split *every* resident page, including LRU
// hits on waves with PCIe traffic. Each projection is exactly one half of
// the CB; dst always starts at 0 or blocks*pitch, so k never crosses its end.
// At most one older burst is unpublished at issue; if we need its credit, we
// first publish it. Never wait for the untagged PCIe DMA on this hot path.
// asked: the first projection is already on its way (EP_SOON).
template<uint32_t blocks, uint32_t side, typename Weight>
inline void read_native(const Weight& w, uint32_t stripe, uint32_t cb, uint32_t pitch, bool valid,
                        [[maybe_unused]] XPoll* xpoll = nullptr, [[maybe_unused]] bool asked = false) {
    constexpr uint32_t chunk = RAPIDTT_BURST, bursts = blocks/chunk, tiles = chunk*8;
    static_assert(blocks%chunk == 0 && EXPERT_HOT_SLOTS == 2*bursts);
    uint32_t offset;
    const uint32_t len = native_share<blocks,side>(pitch,offset);
    cb_reserve_back(cb, tiles);
#ifdef EP_SOON
    if (asked) {                                        // ask_native() has: the bursts are there one after the other
        for (uint32_t b = 0; b < bursts; ++b) {
            noc_async_read_barrier_with_trid(SOON+b);
            cb_push_back(cb, tiles);
#if defined(EP_W4) && (EP_W4 & 2)
            if (xpoll) (*xpoll)();
#endif
            if (b+1 < bursts) cb_reserve_back(cb, tiles);
        }
        return;
    }
#endif
    const uint32_t dst = get_write_ptr(cb) + offset;
    for (uint32_t b = 0; b < bursts; ++b) {
        bool pending = b != 0;
        if (pending && !cb_pages_reservable_at_back(cb, 2*tiles)) {
            noc_async_read_barrier_with_trid(1+((b-1)&1));
            cb_push_back(cb, tiles);
#if defined(EP_W4) && (EP_W4 & 2)
            if (xpoll) (*xpoll)();
#endif
            pending = false;
        }
        if (b) cb_reserve_back(cb, pending ? 2*tiles : tiles);
        noc_async_read_set_trid(1+(b&1));
        if (valid) {
            for (uint32_t k = b*chunk; k < (b+1)*chunk; ++k)
                noc_async_read_one_packet(w.get_noc_addr(physical(stripe,k),offset),dst+k*pitch,len);
        }
        if (pending) {
            noc_async_read_barrier_with_trid(1+((b-1)&1));
            cb_push_back(cb, tiles);
#if defined(EP_W4) && (EP_W4 & 2)
            if (xpoll) (*xpoll)();
#endif
        }
    }
    noc_async_read_barrier_with_trid(1+((bursts-1)&1));
    cb_push_back(cb, tiles);
#if defined(EP_W4) && (EP_W4 & 2)
    if (xpoll) (*xpoll)();
#endif
    noc_async_read_set_trid(0);
}

#if EXPERT_WARM == 2 && RAPIDTT_ROWS > 1 && RAPIDTT_JOB_SLOTS <= 48
// Alternate whole packets in each burst: 5:4 in Down, rather than leaving six sets of dictionary lookups to one mover.
#define EP_BALANCED_TB 1
#endif
#if EXPERT_WARM
#ifdef EXPERT_SPLIT_HEADERS
// Gate: 12 of 20 packets. Down: 6 of 9. The other mover is also copying the packets and writing the compact home.
constexpr uint32_t first_packets = (RAPIDTT_BURST+1)/2;
#endif
// Publication in chunks, not projection barriers. Both movers take whole
// packets (including index vectors) on alternating pages. Each owns its
// header credit and part of a common U32 input. Tag 0 stays with PCIe.
// Issue all the tags before copying any dictionary words. The unused tail
// of page 0 carries a private LUT for each mover. The next native stripe
// can enter the independent hot CBs without waiting for PACK or matmul.
#if EXPERT_WARM == 2
constexpr uint32_t warm_packet = tbio::packet;
#else
constexpr uint32_t warm_packet = 1792;
#endif
// The first packet of burst b that a mover brings. It takes every other one.
template<uint32_t blocks, uint32_t side>
inline uint32_t warm_first(uint32_t b, [[maybe_unused]] uint32_t stripe) {
    // Stripe parity is worker parity (worker and stripe counts even).
    // No other mover overwrites indices after UNPACK returns credit.
#if defined(EP_W5) && (EP_W5 & 1)
    // EXPERT_WORKPLAN contiguous stripes step by +1 (flipping stripe&1); hold mover k-parity
    // constant (`side`) so neither mover can overwrite the other's live tbio::index slots.
    constexpr uint32_t parity = side;
#else
    const uint32_t parity = side^(stripe&1);
#endif
#if EXPERT_WARM == 2 && defined(EP_W8) && (EP_W8 & 2)
    // EP_W8 & 2: 11:9 DM0:DM1 TB1920 Gate packet split (55%/45%: flip b==3 so DM0 takes 3,3,3,2 = 11, DM1 takes 2,2,2,3 = 9).
    if constexpr (blocks == 20) return b * RAPIDTT_BURST + ((b == 3u ? 1u : 0u) ^ parity);
#endif
    return b * RAPIDTT_BURST + ((b & 1u) ^ parity);
}
// Ask for the dictionary, if the mover does not have it, and for its packets. Nobody waits here. tag: of the dictionary and of the first burst.
template<uint32_t blocks, uint32_t side, typename XA>
inline void ask_warm(const XA& xa, uint32_t stripe, uint32_t base, bool valid, uint32_t lut, uint32_t& cached_base, uint32_t scratch, uint32_t tag) {
    constexpr uint32_t packet = warm_packet, chunk = RAPIDTT_BURST;
    const auto w = TensorAccessor(xa,base,packet);
    if (!valid || cached_base != base) {
        noc_async_read_set_trid(tag);
        if (valid) noc_async_read_one_packet(w.get_noc_addr(1440+((stripe+side*4)&7)),lut,1024);
        else for (uint32_t j=0; j<1024; j+=256)
            noc_async_read_one_packet(get_noc_addr(MEM_ZEROS_BASE),lut+j,256);
        cached_base = valid ? base : 0u;
    }
    for (uint32_t b=0; b<blocks/chunk; ++b) {
        noc_async_read_set_trid(tag+b);
#if defined(EP_FAST) && (EP_FAST & 131072) && !EP_BALANCED_TB
        if constexpr (blocks == 9) {
            for (uint32_t k=b*chunk+(side ? 2u : 0u); k<b*chunk+(side ? 3u : 2u); ++k) {
                if (valid) noc_async_read_one_packet(w.get_noc_addr(physical(stripe,k)),scratch+k*4096,packet);
                else for (uint32_t j=0; j<packet; j+=256)
                    noc_async_read_one_packet(get_noc_addr(MEM_ZEROS_BASE),scratch+k*4096+j,256);
            }
        } else
#endif
        for (uint32_t k=warm_first<blocks,side>(b,stripe); k<(b+1)*chunk; k+=2) {
            if (valid) noc_async_read_one_packet(w.get_noc_addr(physical(stripe,k)),scratch+k*4096,packet);
            else for (uint32_t j=0; j<packet; j+=256)
                noc_async_read_one_packet(get_noc_addr(MEM_ZEROS_BASE),scratch+k*4096+j,256);
        }
    }
    noc_async_read_set_trid(0);
}
// asked: ask_warm() has already issued this projection (EP_SOON).
#if defined(EP_FAST) && (EP_FAST & 2097152)
template<uint32_t blocks, uint32_t side, typename XA>
inline void warm(const XA& xa, uint32_t stripe, uint32_t base, bool valid, uint32_t lut, uint32_t& cached_base,
                 [[maybe_unused]] XPoll* xpoll = nullptr, [[maybe_unused]] bool asked = false) {
#else
template<uint32_t blocks, uint32_t side, typename XA>
#if defined(EP_W4) && (EP_W4 & 2)
inline void warm(const XA& xa, uint32_t stripe, uint32_t base, bool valid, XPoll* xpoll = nullptr) {
#else
inline void warm(const XA& xa, uint32_t stripe, uint32_t base, bool valid) {
#endif
#endif
    constexpr uint32_t chunk = RAPIDTT_BURST;
    constexpr uint32_t input = 21-side, headers = 18+side;
    static_assert(blocks%chunk == 0 && blocks/chunk <= 4);
    cb_reserve_back(input, blocks);
    const uint32_t scratch = get_write_ptr(input);
#if !(defined(EP_FAST) && (EP_FAST & 2097152))
    const uint32_t lut = scratch+2048+1024*side;
    uint32_t cached_base = 0;
#endif
#ifdef EP_SOON
    const uint32_t tag = asked ? SOON : 1u;
    if (!asked) ask_warm<blocks,side>(xa,stripe,base,valid,lut,cached_base,scratch,tag);
#else
    constexpr uint32_t tag = 1;
    ask_warm<blocks,side>(xa,stripe,base,valid,lut,cached_base,scratch,tag);
#endif
    cb_reserve_back(headers,blocks*8);
    const uint32_t dst = get_write_ptr(headers);
    for (uint32_t b=0; b<blocks/chunk; ++b) {
        noc_async_read_barrier_with_trid(tag+b);
        cb_push_back(input,chunk);
#if defined(EP_W4) && (EP_W4 & 2)
        if (xpoll) (*xpoll)();
#endif
        invalidate_l1_cache();
#if !(defined(EP_KNOCK) && (EP_KNOCK & 1))
#if defined(EP_FAST) && (EP_FAST & 131072) && !EP_BALANCED_TB
        if constexpr (blocks == 9) {
            for (uint32_t k=b*chunk+(side ? 2u : 0u); k<b*chunk+(side ? 3u : 2u); ++k)
                for (uint32_t t=0; t<8; ++t)
#if EXPERT_WARM == 2
                    tbio::header(lut,scratch+k*4096+tbio::index+t*16,dst+k*2560+t*320);
#else
                    ti_header(lut,scratch+k*4096+1540+t*32,dst+k*2560+t*320);
#endif
        } else
#endif
        for (uint32_t k=warm_first<blocks,side>(b,stripe); k<(b+1)*chunk; k+=2)
            for (uint32_t t=0; t<8; ++t)
#if EXPERT_WARM == 2
                tbio::header(lut,scratch+k*4096+tbio::index+t*16,dst+k*2560+t*320);
#else
                ti_header(lut,scratch+k*4096+1540+t*32,dst+k*2560+t*320);
#endif
#endif
#if defined(EP_W4) && (EP_W4 & 8)
        cb_push_back(headers, chunk*8);
#endif
    }
#if !(defined(EP_W4) && (EP_W4 & 8))
    cb_push_back(headers,blocks*8);
#endif
}
#endif

#if EXPERT_COLD
// PCIe payload and LUT stay immutable in CB15 until both the U32 DMA
// and the header copies have completed. CB23 is one completion token from
// PACK per projection.
// EXPERT_FILL_TB: `target` is a compact home for the expert, if it is one. PACK leaves the TB1920 packet of a page behind its T1792-I packet in CB20
// (tb_pack), and this mover adds the indices. Matmul does not wait for that fill, and this mover comes to the pages again only behind its barrier.
template<uint32_t blocks, typename XA>
inline void decode(const XA& xa, uint32_t stripe, uint32_t target) {
    constexpr uint32_t packet = 1792, chunk = RAPIDTT_BURST;
    cb_wait_front(15,1);
    invalidate_l1_cache();
    const uint32_t src = get_read_ptr(15), lut = src+blocks*packet;
    const bool valid = *reinterpret_cast<const volatile uint32_t*>(lut+1024);
#if EXPERT_FILL_TB
    constexpr uint32_t behind = 2048;
    const bool fill = valid && target && !(target & 63);
    const auto home = TensorAccessor(xa,target,tbio::packet);
    uint32_t packets[blocks/chunk];
    // Eight stripes bring the dictionary along, one for each DRAM bank.
    if (fill && stripe < 8) noc_async_write(lut,home.get_noc_addr(1440+stripe),1024);
#endif
    cb_reserve_back(19,blocks*8);
    const uint32_t dst = get_write_ptr(19);
    for (uint32_t start=0; start<blocks; start+=chunk) {
        cb_reserve_back(20,chunk);
        const uint32_t scratch = get_write_ptr(20);
        for (uint32_t i=0; i<chunk; ++i)
            noc_async_read_one_packet(get_noc_addr(src+(start+i)*packet),scratch+i*4096,packet);
        noc_async_read_barrier();
        cb_push_back(20,chunk);
#ifdef EXPERT_SPLIT_HEADERS
        for (uint32_t k=start+first_packets; k<start+chunk; ++k)
#else
        for (uint32_t k=start; k<start+chunk; ++k)
#endif
            for (uint32_t t=0; t<8; ++t)
                ti_header(lut,src+k*packet+1540+t*32,dst+k*2560+t*320);
#if EXPERT_FILL_TB
        packets[start/chunk] = scratch+behind;
        if (fill) for (uint32_t i=0; i<chunk; ++i) tbio::indices(src+(start+i)*packet,scratch+behind+i*4096);
#endif
    }
#if EXPERT_FILL_TB
    if (fill && stripe < 8) noc_async_writes_flushed();
#endif
    cb_pop_front(15,1);
    cb_push_back(19,blocks*8);
    cb_wait_front(23,1);
    cb_pop_front(23,1);
#if EXPERT_FILL_TB
    if (fill) {
        for (uint32_t k=0; k<blocks; ++k)
            noc_async_write_one_packet(packets[k/chunk]+k%chunk*4096,home.get_noc_addr(physical(stripe,k)),tbio::packet);
        noc_async_write_barrier();
    }
#endif
}
#endif
} // namespace tep
