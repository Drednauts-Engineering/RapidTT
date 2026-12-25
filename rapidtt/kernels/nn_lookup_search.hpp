#pragma once
// How the threshold of every row is found (nn_lookup_pick.hpp), on the SFPU. Include behind nn_lookup_prepare.hpp and nn_lookup_pick.hpp.
//
// A row of a tile of scores is a group, and a column a row of the block. So a vector has eight rows of the block, and four groups. They
// are the columns k: 0 and 1 are the even and the odd ones on the left, 2 and 3 those on the right.
#ifdef TRISC_MATH
namespace search {
using namespace lookup;
using sfpi::vInt;
constexpr float absent = -3e38f, lowest = -1e38f;           // the score of a group that a row does not see, and a mark below all others
constexpr uint32_t fp32 = 3, int32 = 4;

// Where quantity q of the rows k stands in a half of a tile: nn_lookup_pick.hpp, quantity()
constexpr uint32_t of(uint32_t half, uint32_t q, uint32_t k) { return 16*half+8*(k/2)+2*q+k%2; }
constexpr uint32_t address(uint32_t tile, uint32_t i) { return 2*(32*tile+i); }

sfpi_inline vInt load_bits(uint32_t tile, uint32_t i) { return sfpi::dst_reg[32*tile+i].mode<sfpi::DataLayout::I32>(); }
sfpi_inline void store_bits(uint32_t tile, uint32_t i, vInt x) { sfpi::dst_reg[32*tile+i].mode<sfpi::DataLayout::I32>() = x; }
// The number of each column of a vector among the 32 of a tile, and of its row among the four
sfpi_inline vInt column(uint32_t k) { return (sfpi::vConstTileId & 14)+int32_t(16*(k/2)+k%2); }
sfpi_inline vInt line() { return sfpi::vConstTileId >> 4; }

// ---- through all vectors of the rows k ----
// `recorded` is what happens to a vector: no more than 32 instructions, one of which goes on to the next four groups with ADDR_MOD_6.
inline void set_step() { addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 4}}.set(ADDR_MOD_6); }
inline void home() { TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D); }
inline void forward() { TTI_INCRWC(0, 8, 0, 0); TTI_INCRWC(0, 8, 0, 0); }                   // the other half of 16 rows
inline void to_rows(uint32_t k) {
    if (k%2) TTI_INCRWC(0, 2, 0, 0);
    if (k/2) forward();
}
template <uint32_t length, typename F> inline void through(bool& known, F recorded) {
#pragma GCC unroll 2
    for (uint32_t half = 0; half < 2; ++half) {
        if (known) {
            TTI_REPLAY(0, length, 0, 0);
        } else {
            TTI_REPLAY(0, length, 1, 1);
            recorded();
            known = true;
        }
        TTI_REPLAY(0, length, 0, 0);
        TTI_REPLAY(0, length, 0, 0);
        TTI_REPLAY(0, length, 0, 0);
        forward();
    }
}

// ---- scores ----
// DST tiles 4j..4j+3, for j < n: the products of four heads with a page. Tile 4j gets their sum, without those that are less than 0. Tile 7
// gets the sum of the scores of the n pages in every column, that of their squares and that of their cubes, each in four parts.
inline void add_heads(uint32_t n) {
    begin();
    set_step();
    bool known = false;
#pragma GCC unroll 1
    for (uint32_t k = 0; k < 4; ++k) {
#pragma GCC unroll 3
        for (uint32_t q = 0; q < 3; ++q) TTI_SFPMOV(0, p_sfpu::LCONST_0, p_sfpu::LREG4+q, 0);
        to_rows(k);
#pragma GCC unroll 1
        for (uint32_t j = 0; j < n; ++j) {
            through<16>(known, [] {
                TTI_SFPLOAD(p_sfpu::LREG0, fp32, ADDR_MOD_7, address(0, 0));
                TTI_SFPLOAD(p_sfpu::LREG1, fp32, ADDR_MOD_7, address(1, 0));
                TTI_SFPLOAD(p_sfpu::LREG2, fp32, ADDR_MOD_7, address(2, 0));
                TTI_SFPLOAD(p_sfpu::LREG3, fp32, ADDR_MOD_7, address(3, 0));
                TTI_SFPSWAP(0, p_sfpu::LCONST_0, p_sfpu::LREG0, sfpi::SFPSWAP_MOD1_VEC_MAX_MIN);
                TTI_SFPSWAP(0, p_sfpu::LCONST_0, p_sfpu::LREG1, sfpi::SFPSWAP_MOD1_VEC_MAX_MIN);
                TTI_SFPSWAP(0, p_sfpu::LCONST_0, p_sfpu::LREG2, sfpi::SFPSWAP_MOD1_VEC_MAX_MIN);
                TTI_SFPSWAP(0, p_sfpu::LCONST_0, p_sfpu::LREG3, sfpi::SFPSWAP_MOD1_VEC_MAX_MIN);
                TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG1, p_sfpu::LREG0, 0);
                TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LCONST_1, p_sfpu::LREG3, p_sfpu::LREG2, 0);
                TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG2, p_sfpu::LREG0, 0);
                TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG0, p_sfpu::LCONST_0, p_sfpu::LREG7, 0);
                TTI_SFPSTORE(p_sfpu::LREG0, fp32, ADDR_MOD_6, address(0, 0));
                TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG4, p_sfpu::LREG4, 0);
                TTI_SFPMAD(p_sfpu::LREG7, p_sfpu::LCONST_1, p_sfpu::LREG5, p_sfpu::LREG5, 0);
                TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG7, p_sfpu::LREG6, p_sfpu::LREG6, 0);
            });
            if (n > 1)                                      // the next page: three tiles further on
#pragma GCC unroll 12
                for (uint32_t i = 0; i < 12; ++i) forward();
        }
        home();
#pragma GCC unroll 3
        for (uint32_t q = 0; q < 3; ++q) TT_SFPSTORE(p_sfpu::LREG4+q, fp32, ADDR_MOD_7, address(7, of(0, q, k)));
    }
    end();
}

// DST tile 0: the scores of a page with groups that some rows do not see. Row r sees those that end within `there`+r positions of the page.
// It gets `absent` for the others.
inline void hide(int32_t there) {
    begin();
#pragma GCC unroll 1
    for (uint32_t i = 0; i < 32; ++i) {
        const uint32_t g = i/16*16+i%8/2*4;                 // the first group of the vector
        vFloat x = load(0, i);
        v_if (column(i/8%2*2+i%2)-(line() << (every == 4 ? 2 : 0)) < int32_t(every*(g+1))-there) { x = absent; }
        v_endif;
        store(0, i, x);
    }
    end();
}

// The sums of add_heads() for tile 0, without those that are absent
inline void add_seen() {
    begin();
#pragma GCC unroll 1
    for (uint32_t k = 0; k < 4; ++k) {
        to_rows(k);                                        // The scores and their sums move by the same offset.
        vFloat sum = 0.f, squares = 0.f, cubes = 0.f;
#pragma GCC unroll 8
        for (uint32_t g = 0; g < 8; ++g) {
            vFloat x = load(0, at(g, 0));
            v_if (x < lowest) { x = 0.f; }
            v_endif;
            const vFloat y = x*x;
            sum += x, squares += y;
            cubes = x*y+cubes;
        }
        store(7, of(0, 0, 0), sum), store(7, of(0, 1, 0), squares), store(7, of(0, 2, 0), cubes);
        home();
    }
    end();
}

// ---- records ----
// In a half of tile 7 are quantities of all rows, each in four parts below each other. Tile 0 gets a record of them in its first rows.
inline void to_record(uint32_t half) {
#pragma GCC unroll 1
    for (uint32_t odd = 0; odd < 2; ++odd) {
        vFloat a = load(7, of(half, 0, odd)), b = load(7, of(half, 0, 2+odd));
        vFloat c = load(7, of(half, 1, odd)), d = load(7, of(half, 1, 2+odd));
        vFloat e = load(7, of(half, 2, odd)), f = load(7, of(half, 2, 2+odd)), g = 0.f, h = 0.f;
        sfpi::subvec_transp(a, b, c, d, e, f, g, h);
        a += b, a += c, a += d;
        store(0, odd, a);
        e += f, e += g, e += h;
        store(0, 2+odd, e);
    }
}
inline void sums_to_record() {
    begin();
    to_record(0);
    end();
}

// DST tiles 0..n-1: scores, 7: marks. Tile 0 gets the record: how many scores are as large as each of the three marks.
inline void count(uint32_t n) {
    begin();
    set_step();
    bool known = false;
#pragma GCC unroll 1
    for (uint32_t k = 0; k < 4; ++k) {
#pragma GCC unroll 3
        for (uint32_t q = 0; q < 3; ++q) {
            TT_SFPLOAD(p_sfpu::LREG2+q, fp32, ADDR_MOD_7, address(7, of(0, q, k)));
            TTI_SFPMOV(0, p_sfpu::LCONST_0, p_sfpu::LREG5+q, 0);
        }
        to_rows(k);
#pragma GCC unroll 1
        for (uint32_t t = 0; t < n; ++t)
            through<10>(known, [] {                         // A comparison gives -1 or 0.
                TTI_SFPLOAD(p_sfpu::LREG0, fp32, ADDR_MOD_6, 0);
                TTI_SFPMOV(0, p_sfpu::LREG2, p_sfpu::LREG1, 0);
                TTI_SFPLE(0, p_sfpu::LREG0, p_sfpu::LREG1, 8);
                TTI_SFPIADD(0, p_sfpu::LREG1, p_sfpu::LREG5, sfpi::SFPIADD_MOD1_CC_NONE);
                TTI_SFPMOV(0, p_sfpu::LREG3, p_sfpu::LREG1, 0);
                TTI_SFPLE(0, p_sfpu::LREG0, p_sfpu::LREG1, 8);
                TTI_SFPIADD(0, p_sfpu::LREG1, p_sfpu::LREG6, sfpi::SFPIADD_MOD1_CC_NONE);
                TTI_SFPMOV(0, p_sfpu::LREG4, p_sfpu::LREG1, 0);
                TTI_SFPLE(0, p_sfpu::LREG0, p_sfpu::LREG1, 8);
                TTI_SFPIADD(0, p_sfpu::LREG1, p_sfpu::LREG7, sfpi::SFPIADD_MOD1_CC_NONE);
            });
        home();
#pragma GCC unroll 3
        for (uint32_t q = 0; q < 3; ++q) TT_SFPSTORE(p_sfpu::LREG5+q, int32, ADDR_MOD_7, address(7, of(1, q, k)));
    }
#pragma GCC unroll 1
    for (uint32_t q = 0; q < 3; ++q)
#pragma GCC unroll 1
        for (uint32_t k = 0; k < 4; ++k)
            store(7, of(1, q, k), sfpi::convert<vFloat>(-load_bits(7, of(1, q, k)), sfpi::RoundMode::Nearest));
    to_record(1);
    end();
}

// DST tiles 0..n-1, no more than 6: scores, 7: marks. Tile 6 gets a word for each row and page, bit i for group i, that says which scores
// are as large as the upper one of the two marks around the threshold, in vector 2p, and as the lower one, in vector 2p+1. In lane 8k+l is
// the word of row l of the rows k.
inline void words(uint32_t n) {
    constexpr uint32_t aside = 16, bit = 24;                // vectors of tile 6: what the rows k have so far, and 1 << line
    begin();
    set_step();
    store_bits(6, bit, sfpi::as<vInt>(sfpi::shft(sfpi::as<sfpi::vUInt>(vInt(1)), line(), sfpi::ShiftMode::Logical)));
    bool known = false;
#pragma GCC unroll 1
    for (uint32_t p = 0; p < n; ++p) {
#pragma GCC unroll 1
        for (uint32_t k = 0; k < 4; ++k) {
            TT_SFPLOAD(p_sfpu::LREG5, fp32, ADDR_MOD_7, address(7, of(1, 1, k)));
            TT_SFPLOAD(p_sfpu::LREG6, fp32, ADDR_MOD_7, address(7, of(1, 0, k)));
            TTI_SFPLOAD(p_sfpu::LREG4, int32, ADDR_MOD_7, address(6, bit));
            TTI_SFPMOV(0, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
            TTI_SFPMOV(0, p_sfpu::LCONST_0, p_sfpu::LREG1, 0);
            to_rows(k);
#pragma GCC unroll 1
            for (uint32_t i = 0; i < 2*p; ++i) forward(), forward();
            through<10>(known, [] {
                TTI_SFPLOAD(p_sfpu::LREG2, fp32, ADDR_MOD_6, 0);
                TTI_SFPMOV(0, p_sfpu::LREG5, p_sfpu::LREG3, 0);
                TTI_SFPLE(0, p_sfpu::LREG2, p_sfpu::LREG3, 8);
                TTI_SFPAND(0, p_sfpu::LREG4, p_sfpu::LREG3, 0);
                TTI_SFPOR(0, p_sfpu::LREG3, p_sfpu::LREG0, 0);
                TTI_SFPMOV(0, p_sfpu::LREG6, p_sfpu::LREG3, 0);
                TTI_SFPLE(0, p_sfpu::LREG2, p_sfpu::LREG3, 8);
                TTI_SFPAND(0, p_sfpu::LREG4, p_sfpu::LREG3, 0);
                TTI_SFPOR(0, p_sfpu::LREG3, p_sfpu::LREG1, 0);
                TTI_SFPSHFT(4, 0, p_sfpu::LREG4, 1);
            });
            home();
            TT_SFPSTORE(p_sfpu::LREG0, int32, ADDR_MOD_7, address(6, aside+k));
            TT_SFPSTORE(p_sfpu::LREG1, int32, ADDR_MOD_7, address(6, aside+4+k));
        }
        // Each lane of the four vectors has the bits of its own groups. The words of the rows k go to the k-th line.
#pragma GCC unroll 8
        for (uint32_t i = 0; i < 8; ++i) TT_SFPLOAD(p_sfpu::LREG0+i, int32, ADDR_MOD_7, address(6, aside+i));
        TTI_SFPTRANSP(0, 0, 0, 0);
        TTI_SFPOR(0, p_sfpu::LREG1, p_sfpu::LREG0, 0);
        TTI_SFPOR(0, p_sfpu::LREG5, p_sfpu::LREG4, 0);
        TTI_SFPOR(0, p_sfpu::LREG2, p_sfpu::LREG0, 0);
        TTI_SFPOR(0, p_sfpu::LREG6, p_sfpu::LREG4, 0);
        TTI_SFPOR(0, p_sfpu::LREG3, p_sfpu::LREG0, 0);
        TTI_SFPOR(0, p_sfpu::LREG7, p_sfpu::LREG4, 0);
        TT_SFPSTORE(p_sfpu::LREG0, int32, ADDR_MOD_7, address(6, 2*p));
        TT_SFPSTORE(p_sfpu::LREG4, int32, ADDR_MOD_7, address(6, 2*p+1));
    }
    end();
}

// ---- the leader ----
// DST tiles 0..n-1: the records of the team. Tile 6 gets their sum, in the first half, every number in four rows.
inline void add_records(uint32_t n) {
    begin();
#pragma GCC unroll 1
    for (uint32_t odd = 0; odd < 2; ++odd) {
        vFloat a = 0.f, e = 0.f;
#pragma GCC unroll 1
        for (uint32_t i = 0; i < 8*n; ++i) a += load(i/8, 4*(i%8)+odd), e += load(i/8, 4*(i%8)+2+odd);
        vFloat b = a, c = a, d = a, f = e, g = e, h = e;
        sfpi::subvec_transp(a, b, c, d, e, f, g, h);
        store(6, of(0, 0, odd), a), store(6, of(0, 0, 2+odd), b), store(6, of(0, 1, odd), c), store(6, of(0, 1, 2+odd), d);
        store(6, of(0, 2, odd), e), store(6, of(0, 2, 2+odd), f);
    }
    end();
}

// Tile 6 gets what tile 0 has, too, that comes from here.
inline void add_sums() {
    begin();
#pragma GCC unroll 1
    for (uint32_t q = 0; q < 3; ++q)
#pragma GCC unroll 1
        for (uint32_t k = 0; k < 4; ++k) store(6, of(0, q, k), load(6, of(0, q, k))+load(0, of(0, q, k)));
    end();
}

// The first marks, around the threshold of a distribution with this mean, deviation and skewness: deviations from the guess to the others
constexpr float beside = .2f;

// Where the upper p of a normal distribution begins, in deviations from its mean, less than 5e-4 off (Abramowitz and Stegun, 26.2.23)
constexpr float quantile(double p) {
    const double t = __builtin_sqrt(-2*__builtin_log(p < .5 ? p : 1-p));
    const double z = t-(2.515517+t*(.802853+t*.010328))/(1+t*(1.432788+t*(.189269+t*.001308)));
    return p < .5 ? z : -z;
}
// The same for the best ones of 2^e (8+f+1/2)/8 times as many
struct Quantiles {
    float z[8*11];
    constexpr Quantiles() : z() {
        for (uint32_t i = 0; i < 8*11; ++i) z[i] = quantile(8/((1 << i/8)*(8.5+i%8)));
    }
};
inline float threshold(uint32_t groups) {
    static constexpr Quantiles quantiles;
    const uint32_t eighths = greatest<uint32_t>(8*groups/best, 8), e = 28-__builtin_clz(eighths);
    return quantiles.z[8*e+(eighths >> e)%8];
}

// DST tile 6: the sums of the scores that a row sees, of their squares and their cubes. Tile 7 gets the first marks. there: the positions
// that row 0 sees. rows: of the block. The others can have any numbers, and want nothing.
inline void guess(uint32_t there, uint32_t rows) {
    const float z = threshold((there+16)/every);
    begin();
#pragma GCC unroll 1
    for (uint32_t k = 0; k < 4; ++k) {
        const vFloat n = sfpi::convert<vFloat>((column(k)+int32_t(there)) >> (every == 4 ? 2 : 0), sfpi::RoundMode::Nearest);
        store(7, of(1, 2, k), n);
        const vFloat root = inverse_root(n);
        store(5, 0, root*root);                             // tile 5: 1/n, the mean, 1/deviation
        store(5, 1, load(6, of(0, 0, k))*load(5, 0));
        {
            const vFloat mean = load(5, 1), square = load(6, of(0, 1, k))*load(5, 0);
            store(5, 3, square);
            store(5, 2, inverse_root(sfpi::max(square-mean*mean, square*1e-5f)+1e-30f));
        }
        vFloat skew = load(6, of(0, 2, k))*load(5, 0);
        {
            const vFloat mean = load(5, 1);
            skew = skew-mean*load(5, 3)*3.f;
            skew = mean*mean*mean*2.f+skew;
            const vFloat r = load(5, 2);
            skew = skew*r*r*r;
        }
        const vFloat r = load(5, 2), deviation = sfpi::max(load(5, 3)-load(5, 1)*load(5, 1), load(5, 3)*1e-5f)*r;
        const vFloat guessed = load(5, 1)+(skew*((z*z-1)/6)+z)*deviation;
        store(7, of(0, 0, k), guessed-deviation*beside), store(7, of(0, 1, k), guessed), store(7, of(0, 2, k), guessed+deviation*beside);
    }
#pragma GCC unroll 1
    for (uint32_t k = 0; k < 4; ++k) {                      // A row that sees no more than the best ones takes them all.
        const vFloat n = load(7, of(1, 2, k));
        vFloat low = lowest, high = -lowest, more = n-float(best), less = -float(best);
        v_if (column(k) >= int32_t(rows)) { more = 0.f; }
        v_endif;
        v_if (more <= 0.f) {
            store(7, of(0, 0, k), low), store(7, of(0, 1, k), low), store(7, of(0, 2, k), low);
            high = low, less = -n;
        }
        v_endif;
        store(7, of(0, 3, k), less);                        // what is added to a count
        v_if (more <= 0.f) { more = 0.f, less = 0.f; }
        v_endif;
        store(7, of(1, 0, k), low), store(7, of(1, 1, k), high), store(7, of(1, 2, k), more), store(7, of(1, 3, k), less);
    }
    end();
}

// DST tile 5: the marks, 6: how many scores of the whole team are as large. Tile 7 gets the next marks. rows: of the block.
inline void narrow(uint32_t round, bool try_tail, uint32_t rows) {
    constexpr uint32_t rounds_most = 12;                    // Equal scores can be more than there is room for.
    const bool tail = try_tail && round <= trials;
    begin();
#pragma GCC unroll 1
    for (uint32_t k = 0; k < 4; ++k) {
        store(4, 0, first_row(load(5, of(0, 3, k))));       // without the flag
#pragma GCC unroll 3
        for (uint32_t q = 0; q < 3; ++q) store(6, of(0, q, k), load(6, of(0, q, k))+load(4, 0));
        {
            vFloat low = load(5, of(1, 0, k)), more = load(5, of(1, 2, k));
#pragma GCC unroll 3
            for (uint32_t q = 0; q < 3; ++q) {
                const vFloat n = load(6, of(0, q, k));
                v_if (n >= 0.f) { low = load(5, of(0, q, k)), more = n; }
                v_endif;
            }
            store(7, of(1, 0, k), low), store(7, of(1, 2, k), more);
        }
        {
            vFloat high = load(5, of(1, 1, k)), less = load(5, of(1, 3, k));
#pragma GCC unroll 3
            for (uint32_t i = 0; i < 3; ++i) {
                const uint32_t q = 2-i;
                const vFloat n = load(6, of(0, q, k));
                v_if (n < 0.f) { high = load(5, of(0, q, k)), less = n; }
                v_endif;
            }
            store(7, of(1, 1, k), high), store(7, of(1, 3, k), less);
        }
        // Interpolate by rank. In the upper tail more scores lie near the lower mark. The quadratic correction for a normal
        // distribution has coefficient z P(X >= z)/(2 density(z)), about .4 here. It only moves the next guess, not the bounds.
        store(4, 1, inverse_root(load(7, of(1, 2, k))-load(7, of(1, 3, k))));               // of 1/those between them
        {
            const vFloat low = load(7, of(1, 0, k)), width = load(7, of(1, 1, k))-low, root = load(4, 1);
            vFloat part = (load(7, of(1, 2, k))+.5f)*root*root;
            if (tail) part *= 1.f+load(7, of(1, 3, k))*(.4f/best);
            store(4, 3, width*part+low);
            store(4, 5, width*sfpi::min(root*1.5f, .25f));
        }
        {
            const vFloat middle = load(4, 3), step = load(4, 5);
            store(4, 2, sfpi::max(middle-step, (load(7, of(1, 0, k))+middle)*.5f));
            store(4, 4, sfpi::min(middle+step, (load(7, of(1, 1, k))+middle)*.5f));
        }
        {                                                   // If that has not helped much, they are not spread evenly.
            const vFloat now = load(7, of(1, 2, k))-load(7, of(1, 3, k)), before = load(5, of(1, 2, k))-load(5, of(1, 3, k));
            v_if (now*4.f > before) {
                const vFloat low = load(7, of(1, 0, k)), quarter = (load(7, of(1, 1, k))-low)*.25f;
                store(4, 2, low+quarter), store(4, 3, quarter*2.f+low), store(4, 4, quarter*3.f+low);
            }
            v_endif;
        }
        {
            const vFloat low = load(7, of(1, 0, k)), high = load(7, of(1, 1, k)), wide = load(5, of(0, 2, k))-load(5, of(0, 0, k));
            v_if (low <= lowest) { store(4, 2, high-wide*2.f), store(4, 3, high-wide*.75f), store(4, 4, high-wide*.25f); }
            v_endif;
            // The positive scores of weighted heads can be crowded just above zero. If even the lowest guess was too high,
            // try fractions of it, smaller still if it found almost nothing. On a second miss reach below zero too.
            if (tail && round <= 2) {
                v_if (low <= lowest && high > 0.f) {
                    store(4, 2, -wide), store(4, 3, high*.125f), store(4, 4, high*.375f);
                    if (round == 1) {
                        store(4, 2, high*(1.f/64));
                        v_if (load(7, of(1, 3, k)) >= -.875f*best) {
                            store(4, 2, high*.375f), store(4, 3, high*.6875f), store(4, 4, high*.9375f);
                        }
                        v_endif;
                    }
                }
                v_endif;
            }
            v_if (high >= -lowest) { store(4, 2, low+wide*.25f), store(4, 3, low+wide*.75f), store(4, 4, low+wide*2.f); }
            v_endif;
            v_if (load(7, of(1, 2, k)) == 0.f) { store(4, 2, low), store(4, 3, low), store(4, 4, low); }
            v_endif;
        }
#pragma GCC unroll 3
        for (uint32_t q = 0; q < 3; ++q) store(7, of(0, q, k), load(4, 2+q));
        store(7, of(0, 3, k), load(4, 0));
        const vFloat more = load(7, of(1, 2, k));           // how many scores are between the marks, if the threshold is not known yet
        vFloat between = more-load(7, of(1, 3, k));
        v_if (more == 0.f || column(k) >= int32_t(rows)) { between = 0.f; }
        v_endif;
        store(4, 8+k, across(between));
    }
    const vFloat all = (load(4, 8)+load(4, 9))+(load(4, 10)+load(4, 11));
    vFloat done = round == rounds_most+(try_tail ? trials : 0) ? 1.f : 0.f;
    v_if (all <= float(few_most)) { done = 1.f; }
    v_endif;
    store(4, 12, done);
#pragma GCC unroll 1
    for (uint32_t k = 0; k < 4; ++k) {
        vFloat add = load(7, of(0, 3, k));
        v_if (line() == 1) { add = load(4, 12); }
        v_endif;
        store(7, of(0, 3, k), add);
    }
    end();
}
}  // namespace search
#endif
