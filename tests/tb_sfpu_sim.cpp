// Instruction-exact host model of the SFPU page programs (32 lanes x 32 bits, integer lanes), in the style of
// tests/ti_sim.hpp. Runs kernels/v41_home_sfpu.hpp (both store layouts) and the frozen T1792-I program on the same
// emulator and counts the SFPU instructions each page executes.
//   stdin : u32 mode (0 TB slots, 1 TB contiguous, 2 T1792-I slots, 3 contiguous), u32 pages, then pages x 4096 B (one CB20 page each)
//   stdout: pages x 2048 B decoded mantissas (8 tiles x 256 B), then u64 instructions per page. With EXPERT_FILL_TB, where the
//           T1792-I program packs the page as well, 1792 B of its TB1920 packet follow the mantissas of every page.
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
using U = uint32_t;
U lane, dst[4096], reg[16];
unsigned long icount;
static inline void tick() { icount += lane == 0; }
struct Prgm {       // a programmable constant costs SFPLOADI x2 + SFPCONFIG on the device
    U* r;
    Prgm& operator=(U v) { *r = v; icount += 3*(lane == 0); return *this; }
};
namespace sfpi {
Prgm vConstIntPrgm0{&reg[12]}, vConstIntPrgm1{&reg[13]}, vConstIntPrgm2{&reg[14]};
constexpr int SFPLOAD_MOD0_FMT_INT32 = 4, SFPSTORE_MOD0_FMT_INT32 = 4, SFPIADD_MOD1_CC_NONE = 4;
constexpr int SFPENCC_IMM12_BOTH = 0, SFPENCC_MOD1_EI_RI = 0, SFPLOADI_MOD0_UPPER = 1, SFPLOADI_MOD0_LOWER = 2;
}
constexpr int ADDR_MOD_7 = 7;
#define sfpi_inline inline
void _llk_math_eltwise_sfpu_start_(int) {}
void _llk_math_eltwise_sfpu_done_() {}
U& word(int a) { assert((a & 1) == 0 && a >= 0 && a < 256); U vec = a/2; return dst[64*(vec/2) + 2*lane + vec%2]; }
void TTI_SFPENCC(int, int, int, int) { tick(); }
void TTI_SFPLOAD(int r, int f, int m, int a) { assert(r < 8 && f == 4 && m == 7); tick(); reg[r] = word(a); }
void TTI_SFPSTORE(int r, int f, int m, int a) { assert(r < 8 && f == 4 && m == 7); tick(); word(a) = reg[r]; }
void TTI_SFPLOADI(int r, int m, U x) { assert(r < 8); tick(); reg[r] = m == 1 ? x << 16 : (reg[r] & 0xffff0000u) | x; }
void TTI_SFPOR(int i, int a, int b, int m) { assert(!i && !m && a < 16 && b < 8); tick(); reg[b] |= reg[a]; }
void TTI_SFPAND(int i, int a, int b, int m) { assert(!i && !m && a < 16 && b < 8); tick(); reg[b] &= reg[a]; }
void TTI_SFPXOR(int i, int a, int b, int m) { assert(!i && !m && a < 16 && b < 8); tick(); reg[b] ^= reg[a]; }
void TTI_SFPMOV(int i, int a, int b, int m) { assert(!i && !m && a < 16 && b < 8); tick(); reg[b] = reg[a]; }
void TTI_SFPIADD(int i, int a, int b, int m) { assert(!i && m == 4 && b < 8); tick(); reg[b] += reg[a]; }
#ifndef SHIFT_ARITHMETIC
#define SHIFT_ARITHMETIC 0
#endif
void TTI_SFPSHFT(int n, int a, int b, int m) {
    assert(m == 5 && n >= 0 && n < 4096 && a < 16 && b < 8); tick();
    if (n < 2048) reg[b] = reg[a] << n;
    else reg[b] = SHIFT_ARITHMETIC ? U(int32_t(reg[a]) >> (4096-n)) : reg[a] >> (4096-n);
}
#define TRISC_MATH 1
#include "v41_home_sfpu.hpp"
#include "trits_only.hpp"

int main() {
    U mode, pages;
    assert(std::fread(&mode, 4, 1, stdin) == 1 && std::fread(&pages, 4, 1, stdin) == 1 && mode < 4);
    std::vector<uint8_t> in(4096), out(2048);
    unsigned long total = 0;
    for (U p = 0; p < pages; ++p) {
        assert(std::fread(in.data(), 4096, 1, stdin) == 1);
        std::memset(dst, 0xa5, sizeof dst);           // stale DST contents must not matter
        std::memcpy(dst, in.data(), 4096);            // copy_tile: one CB20 page -> DST tile 0
        std::memset(reg, 0x5a, sizeof reg);
        icount = 0;
        for (lane = 0; lane < 32; ++lane) {
            if (mode == 0) home_trits::page<true>();
            else if (mode == 1) home_trits::page<false>();
            else trits::page();
        }
        total += icount;
        for (U t = 0; t < 8; ++t)                     // slots: short PACK of tile t reads DST words 512t..512t+63
            std::memcpy(out.data() + 256*t, mode % 2 ? dst + 64*t : dst + 512*t, 256);
        assert(std::fwrite(out.data(), 2048, 1, stdout) == 1);
#if EXPERT_FILL_TB
        assert(std::fwrite(dst + 64, 1792, 1, stdout) == 1);        // tb_pack(): the rows 4..31
#endif
    }
    const unsigned long per = pages ? total/pages : 0;
    assert(!pages || per*pages == total);             // every page runs the same instruction count
    assert(std::fwrite(&per, 8, 1, stdout) == 1);
    return 0;
}
