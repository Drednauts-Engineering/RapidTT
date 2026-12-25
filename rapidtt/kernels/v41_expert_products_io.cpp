// Native EP: two DM/NoC paths for every resident or LRU stripe. DM0 issues
// untagged x16 prefetches beside tagged hot reads. DM1 retires the previous
// output behind the next fetch, shares TI reads with DM0, and writes native fills.
// Gate/Down communicate through disjoint pre-trace L1 shards (optional).
#include "api/dataflow/dataflow_api.h"
#if EXPERT_L1_MID
#include "internal/firmware_common.h"
#endif
#include "host_read.hpp"
#include "v41_stripes.hpp"
#include "v41_hadamard.hpp"
#if EXPERT_ASIDE
#include "v41_expert_fetch.hpp"
#endif
#if defined(EXPERT_XCAST) || defined(EXPERT_XONE)
#include "v41_expert_input_cast.hpp"
#include "mcast.hpp"  // one: worker 0 on NoC 0, the last worker on NoC 1
#endif

#ifndef EXPERT_COLD
#define EXPERT_COLD 0
#endif
#ifndef EXPERT_COLD_DEPTH
#define EXPERT_COLD_DEPTH 4
#endif

// Helpers are shared by both movers when a host model compiles this file twice.
#ifndef EXPERT_EP_HELPERS
#define EXPERT_EP_HELPERS
#include "v41_packet_io.hpp"
#if defined(EP_FAST) && (EP_FAST & 128) && EXPERT_COLD
#define EXPERT_PACE 1
#else
#define EXPERT_PACE 0
#endif
namespace tep {
constexpr uint32_t WORDS = 80, JOB = WORDS*4;
constexpr uint32_t CB_X = 0, CB_H4A = 1, CB_STAGE = 2, CB_SCRATCH = 3, CB_H4B = 4, CB_VALID = 5, CB_H2A = 6,
                   CB_META1 = 7, CB_LINE1 = 8, CB_LINE2 = 9, CB_META2 = 10, CB_META0 = 11, CB_C4 = 12, CB_C2 = 13,
                   CB_H2B = 14, CB_OUT = 16, CB_H32 = 24, CB_XIN = 25, CB_XOUT = 27, CB_HALF = 28;
// One 64-byte segment row per execution index, plus failure and XROT staging.
constexpr uint32_t FLAG = RAPIDTT_JOB_SLOTS*64, XSTAGE = FLAG+64;
constexpr uint32_t HALF = 7;                            // tag of the half of a window that DM0 brings
#if EXPERT_ASIDE
constexpr uint32_t ARRIVED = XSTAGE+1024;       // what the borrowed cores have done (v41_expert_fetch.hpp)
constexpr uint32_t ASIDE_ARG = 13;              // the place of the first of them, x | y << 16, and the address of Box::done there
#endif
#if EXPERT_L1_MID
// Window ids are base row numbers in [0,47]. 2 stripes/shard, 3 groups of 36 workers: distinct shards and nonoverlapping L1 intervals per window. The
// workers of a group lie three apart, in all rows and columns: those who read a window do it on both NoCs (read_window).
#if defined(EP_W4) && (EP_W4 & 16)
inline uint64_t mid_addr_fast(uint32_t addr, uint32_t id) {
    static constexpr uint8_t MID_LX[108] = {
         0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10, 0, 1, 2, 3, 4, 5, 6,
         7, 8, 9,10, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10, 0, 1, 2,
         3, 4, 5, 6, 7, 8, 9,10, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
        10, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10, 0, 1, 2, 3, 4, 5,
         6, 7, 8, 9,10, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10, 0, 1,
         2, 3, 4, 5, 6, 7, 8, 9,10, 0, 1, 2, 3, 4, 5, 6, 7, 8,
    };
    static constexpr uint8_t MID_LY[108] = {
         0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1,
         1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3,
         3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
         4, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6,
         6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 8, 8,
         8, 8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9, 9,
    };
    const auto c = get_virtual_coord_from_worker_logical_coord(MID_LX[id], MID_LY[id]);
    return get_noc_addr(c.x, c.y, addr);
}
inline uint64_t mid_addr(uint32_t base, uint32_t window, uint32_t shard) {
    const uint32_t wq = (window * 21846u) >> 16;
    const uint32_t wr = window - 3u * wq;
    return mid_addr_fast(base + wq * 1024u, 3u * shard + wr);
}
// Ask for every step-th shard of a window, from shard `first` on; each worker begins at another one. All 110 workers want 36 KiB at the same time: on one
// NoC that took 9 to 19 us, and with half of it on each 3 us.
template<uint32_t step>
inline void read_window(uint32_t base, uint32_t window, uint32_t dst, uint32_t worker, uint32_t first = 0) {
    constexpr uint32_t bytes = RAPIDTT_ROWS * 128u;
    const uint32_t wq = (window * 21846u) >> 16, wr = window - 3u * wq;
    uint32_t s = worker;
    while (s >= 36u) s -= 36u;
    if constexpr (step == 2) s = (s & ~1u) + first;
    for (uint32_t t = 0u; t < 36u / step; ++t) {
        noc_async_read_one_packet(mid_addr_fast(base + wq * 1024u, 3u * s + wr), dst + s * bytes, bytes);
        s += step;
        if (s >= 36u) s -= 36u;
    }
}
#else
inline uint64_t mid_addr(uint32_t base, uint32_t window, uint32_t shard) {
    const uint32_t id = 3*shard+window%3;
    const auto c = get_virtual_coord_from_worker_logical_coord(id%11,id/11);
    return get_noc_addr(c.x,c.y,base+(window/3)*1024);
}
#endif
#endif
#if defined(EP_W4) && (EP_W4 & 16)
// Workers beside each other begin with another one of their stripes. If they have equally many (20 workers with 8 stripes of a BFP4 Down) they would all ask
// the same bank.
inline uint32_t stripe_off(uint32_t worker, uint32_t cnt) {
    return cnt >= 8u ? (worker & 7u) : (cnt >= 4u ? (worker & 3u) : (cnt >= 2u ? (worker & 1u) : 0u));
}
#endif

inline uint32_t pitch_of(uint32_t fmt) { return fmt == 1 ? 1792u : fmt == 2 ? 2560u : 4608u; }
inline uint32_t fmt_of(uint32_t word) { return word == 1 ? 1u : word == 2 ? 2u : 4u; }

// A GDDR matrix of the job is usable if it is a nonzero 64-byte aligned home (Up only for Gate).
template<bool gate>
inline bool hot_valid(const volatile uint32_t* info) {
    const uint32_t w = info[gate ? 0 : 2], up = gate ? info[1] : w;
    const uint32_t f = info[gate ? 69 : 70];
    return ((EXPERT_WARM && f == 1) || f == 2 || f == 4) && !info[71] && w && up && !((w | up) & 63);
}

#if defined(EP_FAST) && (EP_FAST & 524288) && RAPIDTT_ROWS > 1
#define EXPERT_WORKPLAN 1
#else
#define EXPERT_WORKPLAN 0
#endif
#if EXPERT_WORKPLAN && EXPERT_L1_MID && defined(EP_W4) && (EP_W4 & 32)
#define EXPERT_HALVES 1
#else
#define EXPERT_HALVES 0
#endif

#if EXPERT_WORKPLAN
// EP_FAST & 524288 (M > 1): DM0 divides the stripes by their cost once, into d[e*80+25] = s_lo | (s_hi << 16), d[26] = any_work | (split << 16) and d[27] = q |
// (r<<8) | (m<<16). DM1 and the compute cores read that from L1.
#if defined(EP_W5) && (EP_W5 & 1)
inline void minimax_assign(const uint32_t* s_arr, const uint32_t* c_arr, uint32_t n, uint32_t W, uint32_t* w_out) {
    uint32_t lo = 1u, hi = 1u;
    for (uint32_t i = 0u; i < n; ++i) {
        if (c_arr[i] > lo) lo = c_arr[i];
        const uint32_t prod = s_arr[i] * c_arr[i];
        if (prod > hi) hi = prod;
    }
    while (lo < hi) {
        const uint32_t mid = (lo + hi) >> 1;
        uint32_t need = 0u;
        for (uint32_t i = 0u; i < n; ++i) {
            const uint32_t k = mid / c_arr[i];
            if (!k) { need = W + 1u; break; }
            need += (s_arr[i] + k - 1u) / k;
            if (need > W) break;
        }
        if (need <= W) hi = mid;
        else lo = mid + 1u;
    }
    uint32_t used = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        const uint32_t k = lo / c_arr[i];
        w_out[i] = (s_arr[i] + k - 1u) / k;
        used += w_out[i];
    }
    while (used < W) {
        uint32_t best = 0u;
        uint32_t best_ceil = ((s_arr[0] + w_out[0] - 1u) / w_out[0]) * c_arr[0];
        for (uint32_t i = 1u; i < n; ++i) {
            const uint32_t cur_ceil = ((s_arr[i] + w_out[i] - 1u) / w_out[i]) * c_arr[i];
            if (cur_ceil > best_ceil ||
                (cur_ceil == best_ceil && s_arr[i] * c_arr[i] * w_out[best] > s_arr[best] * c_arr[best] * w_out[i])) {
                best = i;
                best_ceil = cur_ceil;
            }
        }
        ++w_out[best];
        ++used;
    }
}
#endif

// Down: a worker has stripes of one job only, so that it needs one window. How many workers each job gets, for the smallest load of the busiest one. All
// jobs have as many stripes, and there are no more than six costs.
inline void assign_jobs(const uint32_t* c_arr, uint32_t n, uint32_t W, uint32_t* w_out) {
    constexpr uint32_t S = RAPIDTT_STRIPES;
    uint32_t cost[6] = {}, many[6] = {}, fit[6] = {}, each[6] = {}, kinds = 0u, total = 0u, used;
    for (uint32_t i = 0u; i < n; ++i) {
        uint32_t k = 0u;
        while (k < kinds && cost[k] != c_arr[i]) ++k;
        if (k == kinds) cost[kinds++] = c_arr[i];
        ++many[k];
        total += c_arr[i];
        w_out[i] = k;
    }
    // The load that all would have if they had the same, and from there on to the next one at which a worker can have a stripe more.
    const uint32_t least = (S * total + W - 1u) / W;
    for (uint32_t k = 0u; k < kinds; ++k) fit[k] = least < cost[k] ? 1u : least / cost[k];
    while (true) {
        used = 0u;
        for (uint32_t k = 0u; k < kinds; ++k) used += (each[k] = (S + fit[k] - 1u) / fit[k]) * many[k];
        if (used <= W) break;
        uint32_t next = 0xffffffffu;
        for (uint32_t k = 0u; k < kinds; ++k) if ((fit[k] + 1u) * cost[k] < next) next = (fit[k] + 1u) * cost[k];
        for (uint32_t k = 0u; k < kinds; ++k) if ((fit[k] + 1u) * cost[k] == next) ++fit[k];
    }
    for (uint32_t i = 0u; i < n; ++i) w_out[i] = each[w_out[i]];
    for (uint32_t i = 0u; used < W; ++used) {
        ++w_out[i];
        if (++i == n) i = 0u;
    }
}

template<bool gate>
__attribute__((noinline))
static bool fill_plan_seg(volatile uint32_t* d, uint32_t e_lo, uint32_t e_hi,
                          uint32_t hot, uint32_t worker, bool store_cold_meta) {
    constexpr uint32_t W = RAPIDTT_WORKERS, S = RAPIDTT_STRIPES;
    if (e_lo >= e_hi) return false;
    const uint32_t hot_end = hot < e_lo ? e_lo : (hot > e_hi ? e_hi : hot);
#if RAPIDTT_JOB_SLOTS > 48 && !defined(EP_EARLY)
    // The tail of a pair (task bit 14) is left out: the two are planned once, and the tail gets rng=0.
    uint32_t hot_e[RAPIDTT_JOB_SLOTS], n_hi = 0u;
    uint32_t cold_e[RAPIDTT_JOB_SLOTS], n_ci = 0u;
    for (uint32_t e = e_lo; e < hot_end; ++e) {
        if (d[e * WORDS + 16] & (1u << 14)) d[e * WORDS + 25] = 0u;
        else hot_e[n_hi++] = e;
    }
    for (uint32_t e = hot_end; e < e_hi; ++e) {
        if (d[e * WORDS + 16] & (1u << 14)) d[e * WORDS + 25] = 0u;
        else cold_e[n_ci++] = e;
    }
    const uint32_t N_cold = S * n_ci;
#else
    const uint32_t N_cold = S * (e_hi - hot_end);
#endif
    const uint32_t q = N_cold / W, r = N_cold % W, m = W - r;
    if (store_cold_meta) d[27] = q | (r << 8) | (m << 16);
    // What a stripe costs, as measured on 110 cores:
#if defined(EP_W5) && (EP_W5 & 1)
    auto hot_w = [](uint32_t task) -> uint32_t {
        const uint32_t wire = (task >> 8) & 15u;
#if RAPIDTT_JOB_SLOTS > 48 && !defined(EP_EARLY)
        if (task & (1u << 13)) {
            if constexpr (gate) return wire == 1 ? 24u : wire == 2 ? 12u : 15u;
            else                return wire == 1 ? 17u : wire == 2 ? 12u : 15u;
        }
#endif
        if constexpr (gate) return wire == 1 ? 12u : wire == 2 ? 10u : 13u;
        else                return wire == 1 ? 14u : wire == 2 ? 10u : 13u;
    };
    // Ranges of stripes for waves without experts of host RAM (N_cold == 0), so that the slowest worker is as fast as possible:
    // - Gate: groups of the same format, so that nobody changes it. BFP4:BFP2 = 13:10, limited by the GDDR. With packets of compact homes BFP4:BFP2:TB1920 =
    //   11:10:12, limited by the SFPU.
    // - Down: every worker has stripes of one job. BFP4:BFP2:TB1920 = 13:10:14, for 110 workers and for the 108 of EP_EARLY and of the receiving card.
#if RAPIDTT_JOB_SLOTS > 48 && !defined(EP_EARLY)
    if (!N_cold && n_hi) {
        if constexpr (gate) {
            uint32_t b_lo[3], b_hi[3], s_arr[3], c_arr[3], w_out[3];
            uint32_t nb = 0u;
            uint32_t cur_wire = 0xffffffffu;
            bool has_tb = false;
            for (uint32_t idx = 0u; idx < n_hi; ++idx) {
                const uint32_t task = d[hot_e[idx] * WORDS + 16];
                const uint32_t wire = (task >> 8) & 15u;
                if (wire == 1u) has_tb = true;
                if (nb == 0u || wire != cur_wire) {
                    if (nb < 3u) {
                        b_lo[nb] = idx; b_hi[nb] = idx + 1u; c_arr[nb] = wire;
                        cur_wire = wire; ++nb;
                    } else {
                        b_hi[nb - 1u] = idx + 1u;
                    }
                } else {
                    b_hi[nb - 1u] = idx + 1u;
                }
            }
            if (has_tb && nb >= 2u && nb <= W) {
                for (uint32_t b = 0u; b < nb; ++b) {
                    s_arr[b] = (b_hi[b] - b_lo[b]) * S;
                    c_arr[b] = c_arr[b] == 1u ? 12u : c_arr[b] == 2u ? 10u : 11u;
                }
                minimax_assign(s_arr, c_arr, nb, W, w_out);
                for (uint32_t idx = 0u; idx < n_hi; ++idx) d[hot_e[idx] * WORDS + 25] = 0u;
                bool any = false;
                uint32_t w_cur = 0u;
                for (uint32_t b = 0u; b < nb; ++b) {
                    const uint32_t wb = w_out[b];
                    if (worker >= w_cur && worker < w_cur + wb) {
                        const uint32_t u = worker - w_cur;
                        const uint32_t g_lo = (u * s_arr[b]) / wb;
                        const uint32_t g_hi = ((u + 1u) * s_arr[b]) / wb;
                        for (uint32_t idx = b_lo[b]; idx < b_hi[b]; ++idx) {
                            const uint32_t j_lo = (idx - b_lo[b]) * S;
                            const uint32_t s_lo = g_lo > j_lo ? (g_lo - j_lo < S ? g_lo - j_lo : S) : 0u;
                            const uint32_t s_hi = g_hi > j_lo ? (g_hi - j_lo < S ? g_hi - j_lo : S) : 0u;
                            d[hot_e[idx] * WORDS + 25] = s_lo | (s_hi << 16);
                            if (s_lo < s_hi) any = true;
                        }
                        break;
                    }
                    w_cur += wb;
                }
                return any;
            }
        } else {
            const uint32_t G = n_hi;
            if (G <= W && G <= RAPIDTT_JOB_SLOTS) {
                uint32_t c_arr[RAPIDTT_JOB_SLOTS], w_out[RAPIDTT_JOB_SLOTS];
                for (uint32_t j = 0u; j < G; ++j) c_arr[j] = hot_w(d[hot_e[j] * WORDS + 16]);
                assign_jobs(c_arr, G, W, w_out);
                bool any = false;
                uint32_t w_cur = 0u;
                for (uint32_t j = 0u; j < G; ++j) {
                    const uint32_t wj = w_out[j];
                    if (worker >= w_cur && worker < w_cur + wj) {
                        const uint32_t u = worker - w_cur;
                        const uint32_t s_lo = (u * S) / wj;
                        const uint32_t s_hi = ((u + 1u) * S) / wj;
                        d[hot_e[j] * WORDS + 25] = s_lo | (s_hi << 16);
                        if (s_lo < s_hi) any = true;
                    } else {
                        d[hot_e[j] * WORDS + 25] = 0u;
                    }
                    w_cur += wj;
                }
                return any;
            }
        }
    }
#else
    if (!N_cold && hot_end > e_lo) {
        if constexpr (gate) {
            uint32_t b_lo[3], b_hi[3], s_arr[3], c_arr[3], w_out[3];
            uint32_t nb = 0u;
            uint32_t cur_wire = 0xffffffffu;
            bool has_tb = false;
            for (uint32_t e = e_lo; e < hot_end; ++e) {
                const uint32_t task = d[e * WORDS + 16];
                const uint32_t wire = (task >> 8) & 15u;
                if (wire == 1u) has_tb = true;
                if (nb == 0u || wire != cur_wire) {
                    if (nb < 3u) {
                        b_lo[nb] = e; b_hi[nb] = e + 1u; c_arr[nb] = wire;
                        cur_wire = wire; ++nb;
                    } else {
                        b_hi[nb - 1u] = e + 1u;
                    }
                } else {
                    b_hi[nb - 1u] = e + 1u;
                }
            }
            if (has_tb && nb >= 2u && nb <= W) {
                for (uint32_t b = 0u; b < nb; ++b) {
                    s_arr[b] = (b_hi[b] - b_lo[b]) * S;
                    c_arr[b] = c_arr[b] == 1u ? 12u : c_arr[b] == 2u ? 10u : 11u;
                }
                minimax_assign(s_arr, c_arr, nb, W, w_out);
                for (uint32_t e = e_lo; e < hot_end; ++e) d[e * WORDS + 25] = 0u;
                bool any = false;
                uint32_t w_cur = 0u;
                for (uint32_t b = 0u; b < nb; ++b) {
                    const uint32_t wb = w_out[b];
                    if (worker >= w_cur && worker < w_cur + wb) {
                        const uint32_t u = worker - w_cur;
                        const uint32_t g_lo = (u * s_arr[b]) / wb;
                        const uint32_t g_hi = ((u + 1u) * s_arr[b]) / wb;
                        for (uint32_t e = b_lo[b]; e < b_hi[b]; ++e) {
                            const uint32_t j_lo = (e - b_lo[b]) * S;
                            const uint32_t s_lo = g_lo > j_lo ? (g_lo - j_lo < S ? g_lo - j_lo : S) : 0u;
                            const uint32_t s_hi = g_hi > j_lo ? (g_hi - j_lo < S ? g_hi - j_lo : S) : 0u;
                            d[e * WORDS + 25] = s_lo | (s_hi << 16);
                            if (s_lo < s_hi) any = true;
                        }
                        break;
                    }
                    w_cur += wb;
                }
                return any;
            }
        } else {
            const uint32_t G = hot_end - e_lo;
            if (G <= W && G <= RAPIDTT_JOB_SLOTS) {
                uint32_t c_arr[RAPIDTT_JOB_SLOTS], w_out[RAPIDTT_JOB_SLOTS];
                for (uint32_t j = 0u; j < G; ++j) c_arr[j] = hot_w(d[(e_lo + j) * WORDS + 16]);
                assign_jobs(c_arr, G, W, w_out);
                bool any = false;
                uint32_t w_cur = 0u;
                for (uint32_t j = 0u; j < G; ++j) {
                    const uint32_t wj = w_out[j];
                    if (worker >= w_cur && worker < w_cur + wj) {
                        const uint32_t u = worker - w_cur;
                        const uint32_t s_lo = (u * S) / wj;
                        const uint32_t s_hi = ((u + 1u) * S) / wj;
                        d[(e_lo + j) * WORDS + 25] = s_lo | (s_hi << 16);
                        if (s_lo < s_hi) any = true;
                    } else {
                        d[(e_lo + j) * WORDS + 25] = 0u;
                    }
                    w_cur += wj;
                }
                return any;
            }
        }
    }
#endif
#if defined(EP_W6) && (EP_W6 & 1)
    if constexpr (gate) {
#if RAPIDTT_JOB_SLOTS > 48 && !defined(EP_EARLY)
        if (N_cold && q == 0u && r > 0u && m > 0u && n_hi) {
            auto c_w0 = [](uint32_t task) -> uint32_t {
                const uint32_t wire = (task >> 8) & 15u;
                return wire == 1 ? 50u : wire == 2 ? 40u : 56u;
            };
            uint32_t H0 = 0u, C0 = 0u;
            for (uint32_t idx = 0u; idx < n_hi; ++idx) H0 += hot_w(d[hot_e[idx] * WORDS + 16]);
            for (uint32_t idx = 0u; idx < n_ci; ++idx) C0 += c_w0(d[cold_e[idx] * WORDS + 16]);
            const uint32_t W_hot0 = S * H0, W_cold0 = S * C0, W_all0 = W_hot0 + W_cold0;
            const uint32_t w_c0 = W_cold0 / N_cold;
            const uint32_t b1 = W_all0 > W * w_c0 ? (W_all0 - W * w_c0) : 0u;
            const uint32_t hot_for_cold_cost = (b1 * r) / W;
            const uint32_t hot_stripes = n_hi * S;
            uint32_t s_cold = 0u, acc_tail = 0u;
            for (uint32_t ei = n_hi; ei > 0u && acc_tail < hot_for_cold_cost; --ei) {
                const uint32_t we = hot_w(d[hot_e[ei - 1u] * WORDS + 16]);
                const uint32_t job_cost = S * we;
                if (acc_tail + job_cost <= hot_for_cold_cost) {
                    s_cold += S;
                    acc_tail += job_cost;
                } else {
                    const uint32_t rem = hot_for_cold_cost - acc_tail;
                    uint32_t take_s = (rem + we / 2u) / we;
                    if (take_s > S) take_s = S;
                    s_cold += take_s;
                    break;
                }
            }
            if (s_cold >= hot_stripes) s_cold = hot_stripes > m ? hot_stripes - m : 0u;
            const uint32_t s_hot_only = hot_stripes - s_cold;
            uint32_t b_lo[3], b_hi[3], s_arr[3], c_arr[3], w_out[3];
            uint32_t nb = 0u, cur_wire = 0xffffffffu;
            for (uint32_t idx = 0u; idx < n_hi; ++idx) {
                const uint32_t j_lo = idx * S;
                if (j_lo >= s_hot_only) break;
                const uint32_t j_hi = j_lo + S < s_hot_only ? j_lo + S : s_hot_only;
                const uint32_t wire = (d[hot_e[idx] * WORDS + 16] >> 8) & 15u;
                if (!nb || wire != cur_wire) {
                    if (nb < 3u) {
                        b_lo[nb] = j_lo; b_hi[nb] = j_hi; c_arr[nb] = wire;
                        cur_wire = wire; ++nb;
                    } else {
                        b_hi[nb - 1u] = j_hi;
                    }
                } else {
                    b_hi[nb - 1u] = j_hi;
                }
            }
            if (nb && nb <= m && s_hot_only >= m) {
                for (uint32_t b = 0u; b < nb; ++b) {
                    s_arr[b] = b_hi[b] - b_lo[b];
                    c_arr[b] = c_arr[b] == 1u ? 12u : c_arr[b] == 2u ? 10u : 13u;
                }
                minimax_assign(s_arr, c_arr, nb, m, w_out);
                uint32_t g_lo = 0u, g_hi = 0u;
                if (worker < m) {
                    uint32_t w_cur = 0u;
                    for (uint32_t b = 0u; b < nb; ++b) {
                        const uint32_t wb = w_out[b];
                        if (worker >= w_cur && worker < w_cur + wb) {
                            const uint32_t u = worker - w_cur;
                            g_lo = b_lo[b] + (u * s_arr[b]) / wb;
                            g_hi = b_lo[b] + ((u + 1u) * s_arr[b]) / wb;
                            break;
                        }
                        w_cur += wb;
                    }
                } else if (s_cold) {
                    const uint32_t u = worker - m;
                    g_lo = s_hot_only + (u * s_cold) / r;
                    g_hi = s_hot_only + ((u + 1u) * s_cold) / r;
                }
                bool any = false;
                for (uint32_t idx = 0u; idx < n_hi; ++idx) {
                    const uint32_t j_lo = idx * S;
                    const uint32_t s_lo = g_lo > j_lo ? (g_lo - j_lo < S ? g_lo - j_lo : S) : 0u;
                    const uint32_t s_hi = g_hi > j_lo ? (g_hi - j_lo < S ? g_hi - j_lo : S) : 0u;
                    d[hot_e[idx] * WORDS + 25] = s_lo | (s_hi << 16);
                    if (s_lo < s_hi) any = true;
                }
                const uint32_t c_lo = worker * q + (worker > m ? worker - m : 0u);
                const uint32_t c_hi = (worker + 1u) * q + (worker + 1u > m ? worker + 1u - m : 0u);
                for (uint32_t idx = 0u; idx < n_ci; ++idx) {
                    const uint32_t j_lo = idx * S;
                    const uint32_t s_lo = c_lo > j_lo ? (c_lo - j_lo < S ? c_lo - j_lo : S) : 0u;
                    const uint32_t s_hi = c_hi > j_lo ? (c_hi - j_lo < S ? c_hi - j_lo : S) : 0u;
                    d[cold_e[idx] * WORDS + 25] = s_lo | (s_hi << 16);
                    if (s_lo < s_hi) any = true;
                }
                return any;
            }
        }
#else
        if (N_cold && q == 0u && r > 0u && m > 0u && hot_end > e_lo) {
            auto c_w0 = [](uint32_t task) -> uint32_t {
                const uint32_t wire = (task >> 8) & 15u;
                return wire == 1 ? 50u : wire == 2 ? 40u : 56u;
            };
            uint32_t H0 = 0u, C0 = 0u;
            for (uint32_t e = e_lo; e < hot_end; ++e) H0 += hot_w(d[e * WORDS + 16]);
            for (uint32_t e = hot_end; e < e_hi; ++e) C0 += c_w0(d[e * WORDS + 16]);
            const uint32_t W_hot0 = S * H0, W_cold0 = S * C0, W_all0 = W_hot0 + W_cold0;
            const uint32_t w_c0 = W_cold0 / N_cold;
            const uint32_t b1 = W_all0 > W * w_c0 ? (W_all0 - W * w_c0) : 0u;
            const uint32_t hot_for_cold_cost = (b1 * r) / W;
            const uint32_t hot_stripes = (hot_end - e_lo) * S;
            uint32_t s_cold = 0u, acc_tail = 0u;
            for (uint32_t ei = hot_end; ei > e_lo && acc_tail < hot_for_cold_cost; --ei) {
                const uint32_t we = hot_w(d[(ei - 1u) * WORDS + 16]);
                const uint32_t job_cost = S * we;
                if (acc_tail + job_cost <= hot_for_cold_cost) {
                    s_cold += S;
                    acc_tail += job_cost;
                } else {
                    const uint32_t rem = hot_for_cold_cost - acc_tail;
                    uint32_t take_s = (rem + we / 2u) / we;
                    if (take_s > S) take_s = S;
                    s_cold += take_s;
                    break;
                }
            }
            if (s_cold >= hot_stripes) s_cold = hot_stripes > m ? hot_stripes - m : 0u;
            const uint32_t s_hot_only = hot_stripes - s_cold;
            uint32_t b_lo[3], b_hi[3], s_arr[3], c_arr[3], w_out[3];
            uint32_t nb = 0u, cur_wire = 0xffffffffu;
            for (uint32_t e = e_lo; e < hot_end; ++e) {
                const uint32_t j_lo = (e - e_lo) * S;
                if (j_lo >= s_hot_only) break;
                const uint32_t j_hi = j_lo + S < s_hot_only ? j_lo + S : s_hot_only;
                const uint32_t wire = (d[e * WORDS + 16] >> 8) & 15u;
                if (!nb || wire != cur_wire) {
                    if (nb < 3u) {
                        b_lo[nb] = j_lo; b_hi[nb] = j_hi; c_arr[nb] = wire;
                        cur_wire = wire; ++nb;
                    } else {
                        b_hi[nb - 1u] = j_hi;
                    }
                } else {
                    b_hi[nb - 1u] = j_hi;
                }
            }
            if (nb && nb <= m && s_hot_only >= m) {
                for (uint32_t b = 0u; b < nb; ++b) {
                    s_arr[b] = b_hi[b] - b_lo[b];
                    c_arr[b] = c_arr[b] == 1u ? 12u : c_arr[b] == 2u ? 10u : 13u;
                }
                minimax_assign(s_arr, c_arr, nb, m, w_out);
                uint32_t g_lo = 0u, g_hi = 0u;
                if (worker < m) {
                    uint32_t w_cur = 0u;
                    for (uint32_t b = 0u; b < nb; ++b) {
                        const uint32_t wb = w_out[b];
                        if (worker >= w_cur && worker < w_cur + wb) {
                            const uint32_t u = worker - w_cur;
                            g_lo = b_lo[b] + (u * s_arr[b]) / wb;
                            g_hi = b_lo[b] + ((u + 1u) * s_arr[b]) / wb;
                            break;
                        }
                        w_cur += wb;
                    }
                } else if (s_cold) {
                    const uint32_t u = worker - m;
                    g_lo = s_hot_only + (u * s_cold) / r;
                    g_hi = s_hot_only + ((u + 1u) * s_cold) / r;
                }
                bool any = false;
                for (uint32_t e = e_lo; e < hot_end; ++e) {
                    const uint32_t j_lo = (e - e_lo) * S;
                    const uint32_t s_lo = g_lo > j_lo ? (g_lo - j_lo < S ? g_lo - j_lo : S) : 0u;
                    const uint32_t s_hi = g_hi > j_lo ? (g_hi - j_lo < S ? g_hi - j_lo : S) : 0u;
                    d[e * WORDS + 25] = s_lo | (s_hi << 16);
                    if (s_lo < s_hi) any = true;
                }
                const uint32_t c_lo = worker * q + (worker > m ? worker - m : 0u);
                const uint32_t c_hi = (worker + 1u) * q + (worker + 1u > m ? worker + 1u - m : 0u);
                for (uint32_t e = hot_end; e < e_hi; ++e) {
                    const uint32_t j_lo = (e - hot_end) * S;
                    const uint32_t s_lo = c_lo > j_lo ? (c_lo - j_lo < S ? c_lo - j_lo : S) : 0u;
                    const uint32_t s_hi = c_hi > j_lo ? (c_hi - j_lo < S ? c_hi - j_lo : S) : 0u;
                    d[e * WORDS + 25] = s_lo | (s_hi << 16);
                    if (s_lo < s_hi) any = true;
                }
                return any;
            }
        }
#endif
    }
#endif
#else
    auto hot_w = [](uint32_t task) -> uint32_t {
        const uint32_t wire = (task >> 8) & 15u;
        return wire == 1 ? 12u : wire == 2 ? 10u : (gate ? 13u : 14u);
    };
#endif
    // q == 0 (N_cold < W): the workers 0..m-1 read nothing from host RAM and take 2.4 times as much of the other work.
    // q >= 1: all of them read from it, and the lower rows (w >= m), which are nearer to PCIe on NoC 0, are twice as fast.
    auto cold_w = [&](uint32_t task) -> uint32_t {
        const uint32_t wire = (task >> 8) & 15u;
        if (q >= 1u) return wire == 1 ? 12u : wire == 2 ? 10u : 14u;
        return wire == 1 ? 50u : wire == 2 ? 40u : 56u;
    };
    uint32_t H = 0, C = 0;
#if RAPIDTT_JOB_SLOTS > 48 && !defined(EP_EARLY)
    for (uint32_t idx = 0u; idx < n_hi; ++idx) H += hot_w(d[hot_e[idx] * WORDS + 16]);
    for (uint32_t idx = 0u; idx < n_ci; ++idx) C += cold_w(d[cold_e[idx] * WORDS + 16]);
#else
    for (uint32_t e = e_lo; e < hot_end; ++e) H += hot_w(d[e * WORDS + 16]);
    for (uint32_t e = hot_end; e < e_hi; ++e) C += cold_w(d[e * WORDS + 16]);
#endif
    const uint32_t W_hot = S * H, W_cold = S * C;
    const uint32_t c_lo = worker * q + (worker > m ? worker - m : 0u);
    const uint32_t c_hi = (worker + 1u) * q + (worker + 1u > m ? worker + 1u - m : 0u);
    uint32_t T_lo = 0, T_hi = 0;
    if (W_hot) {
        if (!N_cold) {
            T_lo = worker ? (2u * worker * W_hot + W - 1u) / W : 0u;
            T_hi = (worker + 1u < W) ? (2u * (worker + 1u) * W_hot + W - 1u) / W : 2u * W_hot;
        } else {
            const uint32_t W_all = W_hot + W_cold, w_c = W_cold / N_cold;
            uint32_t b0 = W_all > q * W * w_c ? (W_all - q * W * w_c) : 1u;
            uint32_t b1 = W_all > (q + 1u) * W * w_c ? (W_all - (q + 1u) * W * w_c) : 0u;
            while (b0 >= 64u) { b0 >>= 1; b1 >>= 1; }
            if (!b0) b0 = 1u;
            const uint32_t S_tot = m * b0 + r * b1;
            const auto cum = [&](uint32_t k) { return k <= m ? k * b0 : m * b0 + (k - m) * b1; };
            T_lo = worker ? (2u * cum(worker) * W_hot + S_tot - 1u) / S_tot : 0u;
            T_hi = (worker + 1u < W) ? (2u * cum(worker + 1u) * W_hot + S_tot - 1u) / S_tot : 2u * W_hot;
        }
    }
    auto bound_s = [](uint32_t T, uint32_t acc, uint32_t we) -> uint32_t {
        if (T <= 2u * acc + we) return 0u;
        if (T > 2u * acc + (2u * S - 1u) * we) return S;
        return (T - 2u * acc + we - 1u) / (2u * we);
    };
    bool any = false;
    uint32_t acc = 0;
#if RAPIDTT_JOB_SLOTS > 48 && !defined(EP_EARLY)
    for (uint32_t idx = 0u; idx < n_hi; ++idx) {
        const uint32_t e = hot_e[idx];
        const uint32_t we = hot_w(d[e * WORDS + 16]);
        const uint32_t s_lo = bound_s(T_lo, acc, we);
        const uint32_t s_hi = bound_s(T_hi, acc, we);
        acc += S * we;
        d[e * WORDS + 25] = s_lo | (s_hi << 16);
        if (s_lo < s_hi) any = true;
    }
    for (uint32_t idx = 0u; idx < n_ci; ++idx) {
        const uint32_t e = cold_e[idx];
        const uint32_t j_lo = idx * S;
        const uint32_t s_lo = c_lo > j_lo ? (c_lo - j_lo < S ? c_lo - j_lo : S) : 0u;
        const uint32_t s_hi = c_hi > j_lo ? (c_hi - j_lo < S ? c_hi - j_lo : S) : 0u;
        d[e * WORDS + 25] = s_lo | (s_hi << 16);
        if (s_lo < s_hi) any = true;
    }
#else
    for (uint32_t e = e_lo; e < hot_end; ++e) {
        const uint32_t we = hot_w(d[e * WORDS + 16]);
        const uint32_t s_lo = bound_s(T_lo, acc, we);
        const uint32_t s_hi = bound_s(T_hi, acc, we);
        acc += S * we;
        d[e * WORDS + 25] = s_lo | (s_hi << 16);
        if (s_lo < s_hi) any = true;
    }
    for (uint32_t e = hot_end; e < e_hi; ++e) {
        const uint32_t j_lo = (e - hot_end) * S;
        const uint32_t s_lo = c_lo > j_lo ? (c_lo - j_lo < S ? c_lo - j_lo : S) : 0u;
        const uint32_t s_hi = c_hi > j_lo ? (c_hi - j_lo < S ? c_hi - j_lo : S) : 0u;
        d[e * WORDS + 25] = s_lo | (s_hi << 16);
        if (s_lo < s_hi) any = true;
    }
#endif
    return any;
}

#if EXPERT_ASIDE
// The experts [e, end) come from host RAM one after the other. Each gets as many workers as it has stripes, or all of them, and the next one begins
// with the workers behind those that have more to do: then the last to come is not the work of a few.
inline bool plan_turns(volatile uint32_t* d, uint32_t e, uint32_t end, uint32_t worker) {
    constexpr uint32_t W = RAPIDTT_WORKERS, S = RAPIDTT_STRIPES, twice = S > W ? S - W : 0u, step = twice ? twice : S;
    static_assert(twice <= W && step <= W);
    bool any = false;
    for (uint32_t at = worker; e < end; ++e) {
        const uint32_t lo = at < twice ? 2u * at : at + twice, n = at < twice ? 2u : lo < S ? 1u : 0u;
        d[e * WORDS + 25] = n ? lo | ((lo + n) << 16) : 0u;
        if (n) any = true;
        at = at >= step ? at - step : at + W - step;
    }
    return any;
}
#endif
#endif
}  // namespace tep

template<uint32_t blocks, bool gate>
struct Geometry {
    static constexpr uint32_t stride = EXPERT_SWIZZLED ? blocks : (blocks | 1u), ops = gate ? 2u : 1u;
    static constexpr uint32_t tiles = blocks*8;
    static_assert(blocks % RAPIDTT_BURST == 0);
};

#if EXPERT_PACE
// EP_FAST & 128: pace cold PCIe bursts at 53.2 GB/s turn slots so resident NoC0 reads do not stall behind PCIe.
#ifdef EP_PACE_TICK
inline uint32_t pace_tick() { return EP_PACE_TICK(); }
#else
inline __attribute__((always_inline)) uint32_t pace_tick() {
    asm volatile("" ::: "memory");
    const uint32_t lo = *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    asm volatile("" ::: "memory");
    return lo;
}
#endif
#endif

#if EXPERT_COLD
// DM0 in cold mode: this worker's cold (RAM) bursts in execution order, up to EXPERT_COLD_DEPTH in flight,
// published oldest first. It never blocks on a reservation while it holds an unpublished burst.
template<uint32_t blocks, bool gate, typename XA>
struct ColdStream {
    using G = Geometry<blocks, gate>;
    static constexpr uint32_t depth = EXPERT_COLD_DEPTH;
    const XA& xa;
    uint32_t table, count, scratch, pages_table, segments;
#if EXPERT_WORKPLAN
    uint32_t s_end = 0, local_idx = 0;
    uint32_t q_c = 0, r_c = 0, m_c = RAPIDTT_WORKERS, worker_id = 0;
#else
    StripeCursor cursor;
#endif
    uint32_t e = 0, stripe = 0, burst = 0;   // one projection per reservation
    bool live = false;
    uint32_t mapped = 0xffffffffu, fmt = 4, cb = tep::CB_C4;
    bool job_ok = false, stripe_ok = true;
    struct Burst { uint32_t cb, e, stripe, burst, dst; bool valid; };
    Burst ring[depth];
    uint32_t size = 0;
    uint32_t pending[3] = {}, issued[3] = {}, base[3] = {};
#if EXPERT_ASIDE
    // An expert that the borrowed cores bring is there when all of them have done its record. This mover asks the first of them, and goes on.
    uint64_t arrivals = 0;
    uint32_t record = 0, done = 0;
    bool brought = false, asked = false, told = false, refused = false;
    static constexpr uint32_t ASK = 5;          // transaction ID: the resident pages have 1 to 4
    inline bool here(uint32_t n) {
        const uint32_t line = scratch+tep::ARRIVED;
        if (asked && ncrisc_noc_read_with_transaction_id_flushed(noc_index, ASK)) {
            invalidate_l1_cache();
            const auto* d = reinterpret_cast<const volatile uint32_t*>(line);
            static_assert(EXPERT_ASIDE <= aside::CORES && aside::CORES == 3);
            refused = d[3];
            uint32_t least = d[0];
            for (uint32_t k = 1; k < EXPERT_ASIDE; ++k) if (static_cast<int32_t>(d[k]-least) < 0) least = d[k];
            done = least;
            asked = false;
            told = true;
        }
        if (refused) job_ok = false;
        if (refused || (told && static_cast<int32_t>(done-n) > 0)) return true;
        if (!asked) {
            noc_async_read_set_trid(ASK);
            noc_async_read_one_packet(arrivals, line, 16);
            noc_async_read_set_trid(0);
            asked = true;
        }
        return false;
    }
    inline bool due() { return !brought || !job_ok || here(record+burst); }     // the others do not wait for their turns
#elif EXPERT_PACE
    uint32_t epoch = 0, first_cold = 0;
    inline bool due() const {
        const uint32_t bytes = blocks*tep::pitch_of(fmt) + (fmt == 1 ? 1024u : 0u);
#if EXPERT_WORKPLAN
#if defined(EP_W4) && (EP_W4 & 1)
        // EP_W4 & 2: cores with one or no burst (q <= 1) take turns in the order of their numbers, those with more in rounds, 12 us apart for Gate (57.6 GB/s)
        // and 11 us for Down (62.8 GB/s). The first burst is handed on early.
        const bool extra = worker_id >= m_c;
        const uint32_t turn = (extra && local_idx == 0u)
            ? burst * r_c + (worker_id - m_c)
            : r_c * G::ops + ((local_idx - (extra ? 1u : 0u)) * G::ops + burst) * RAPIDTT_WORKERS
              + (q_c >= 2u ? worker_id : (extra ? (worker_id - m_c) : (worker_id + r_c)));
#else
        // Heavy-cold workers (worker_id >= m_c, carrying q+1 cold stripes) take the earliest PCIe
        // turns so their extra cold work overlaps behind the hot-heavy workers' GDDR traffic.
        const bool extra = worker_id >= m_c;
        const uint32_t turn = (extra && local_idx == 0u)
            ? burst * r_c + (worker_id - m_c)
            : r_c * G::ops + ((local_idx - (extra ? 1u : 0u)) * G::ops + burst) * RAPIDTT_WORKERS
              + (extra ? (worker_id - m_c) : (worker_id + r_c));
#endif
#else
        const uint32_t turn = ((e - first_cold)*G::ops + burst)*RAPIDTT_STRIPES + stripe;
#endif
#if defined(EP_W6) && (EP_W6 & 2) && EXPERT_WORKPLAN
        const uint32_t pace_m = (q_c == 0u) ? (gate ? 16u : 15u) : (gate ? 12u : 11u);
        return int32_t(pace_tick() - (epoch + turn*((bytes*pace_m) >> 9))) >= 0;
#elif defined(EP_W4) && (EP_W4 & 1)
        constexpr uint32_t pace_m = gate ? 12u : 11u;
        return int32_t(pace_tick() - (epoch + turn*((bytes*pace_m) >> 9))) >= 0;
#else
        return int32_t(pace_tick() - (epoch + turn*((bytes*13u) >> 9))) >= 0;
#endif
    }
#endif

    static constexpr uint32_t slots(uint32_t which) { return which == 2 ? EXPERT_TI_SLOTS : which ? RAPIDTT_COLD_SLOTS2 : RAPIDTT_COLD_SLOTS4; }
    inline const volatile uint32_t* page(uint32_t x) const {
        const auto* d = reinterpret_cast<const volatile uint32_t*>(table);
        return reinterpret_cast<const volatile uint32_t*>(table + (d[x*tep::WORDS+16]&255u)*tep::JOB);
    }

    inline void next_item(bool first) {
#if EXPERT_WORKPLAN
        if (!first) {
            ++local_idx;
            if (++stripe < s_end) return;
            ++e;
        }
        live = false;
        const auto* d = reinterpret_cast<const volatile uint32_t*>(table);
        for (; e < count; ++e) {
            const uint32_t rng = d[e * tep::WORDS + 25];
            const uint32_t lo = rng & 0xffffu, hi = rng >> 16;
            if (lo < hi) {
                stripe = lo;
                s_end = hi;
                live = true;
                return;
            }
        }
#else
        if (!first) {
            stripe += RAPIDTT_WORKERS;
            if (stripe < RAPIDTT_STRIPES) return;
            ++e;
        }
        live = false;
        for (; e < count; ++e) {
            const uint32_t s = cursor.next();
            if (s < RAPIDTT_STRIPES) {
                stripe = s;
                live = true;
                return;
            }
        }
#endif
    }

    // Segment rows were all collected before the first PCIe request.
    inline void map_job() {
        const auto* info = page(e);
        mapped = e;
        fmt = tep::fmt_of(info[gate ? 69 : 70]);
        cb = fmt == 1 ? 15 : fmt == 2 ? tep::CB_C2 : tep::CB_C4;
        const uint32_t segment = info[71];
#if EXPERT_ASIDE
        brought = segment == aside::BROUGHT;
        if (brought) {
            const uint32_t w = info[gate ? 0 : 2], up = gate ? info[1] : w;
            record = info[gate ? aside::GATE_RECORD : aside::DOWN_RECORD];
            job_ok = info[gate ? 69 : 70] == 1 && w && up && !((w | up) & 63);
            return;
        }
#endif
        job_ok = tep::known(info[gate ? 69 : 70]) && segment && segment <= segments && pages_table && !(pages_table & 63);
        if (!job_ok) return;
        const auto* row = reinterpret_cast<const volatile uint32_t*>(scratch+64*e);
        const uint64_t at = (uint64_t(row[1]) << 32) | row[0];
        const uint32_t length = row[3];
        const uint64_t bytes = uint64_t(RAPIDTT_STRIPES)*G::stride*tep::pitch_of(fmt) + (fmt == 1 ? 1024 : 0);
        const uint32_t w = info[gate ? 0 : 2], up = gate ? info[1] : w;
        job_ok = !((at | length) & 63) && at+length >= at && length >= bytes &&
                 !((w | up) & 63) && w <= length-bytes && up <= length-bytes;
    }

    inline void start(uint32_t table_, uint32_t count_, uint32_t hot, uint32_t worker, uint32_t scratch_,
                      uint32_t pages_table_, uint32_t segments_) {
        table = table_; count = count_; scratch = scratch_; pages_table = pages_table_; segments = segments_;
#if EXPERT_WORKPLAN
        const uint32_t cm = reinterpret_cast<const volatile uint32_t*>(table)[27];
        q_c = cm & 255u; r_c = (cm >> 8) & 255u; m_c = (cm >> 16) & 255u;
        worker_id = worker; local_idx = 0; s_end = 0;
        e = hot;
        next_item(true);
#else
        cursor = StripeCursor{worker};
        for (uint32_t j = 0; j < hot; ++j) cursor.next();
        e = hot;
        next_item(true);
#endif
        if (live && pages_table && !(pages_table & 63)) {
            const auto rows = TensorAccessor(xa, pages_table, 64);
            for (uint32_t j = e; j < count; ++j) {
                const uint32_t seg = page(j)[71];
                if (seg && seg <= segments)
                    noc_async_read(rows.get_noc_addr(seg-1),scratch+64*j,64);
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
        }
#if EXPERT_ASIDE
        const uint32_t core = get_arg_val<uint32_t>(tep::ASIDE_ARG);
        arrivals = get_noc_addr(core & 0xffffu, core >> 16, get_arg_val<uint32_t>(tep::ASIDE_ARG+1));
#elif EXPERT_PACE
        first_cold = hot;
        epoch = pace_tick();
#endif
    }

    // Issue the next burst if it fits beside the unpublished ones (never blocks).
    inline bool issue([[maybe_unused]] bool draining = false) {
#if defined(EP_W4) && (EP_W4 & 1)
        if (!live) return false;
        if (mapped != e) {
            map_job();
        }
#if EXPERT_PACE
        if (!due()) return false;
#endif
        // Early-publish completed b=0 before issuing b=1 so b=0 is never held hostage behind b=1 in flight.
        if constexpr (G::ops > 1u) {
#ifdef EXPERT_SPLIT_HEADERS
            // The resident projections must go to CB18 first. Until drain, leave the new headers in the queue.
            if (draining && burst == 1u && size) publish_all();
#else
            if (burst == 1u && size) publish_all();
#endif
        }
        if (size == depth) return false;
#else
        if (!live || size == depth) return false;
        if (mapped != e) {
            map_job();
        }
#if EXPERT_PACE
        if (!due()) return false;
#endif
#endif
        const uint32_t which = cb == 15 ? 2 : cb == tep::CB_C2;
        const uint32_t credits = cb == 15 ? 1 : G::tiles;
        if (!cb_pages_reservable_at_back(cb, (pending[which]+1)*credits)) return false;
        cb_reserve_back(cb, (pending[which]+1)*credits);
        if (!issued[which]) base[which] = get_write_ptr(cb);
        const uint32_t pitch = tep::pitch_of(fmt), bytes = blocks*pitch + (fmt == 1 ? 1024 : 0);
        const uint32_t dst = base[which] + (issued[which] % slots(which))*(bytes + (fmt==1 ? 64u : 0u));
        const auto* info = page(e);
        const auto* row = reinterpret_cast<const volatile uint32_t*>(scratch+64*e);
        const uint32_t address = info[gate ? burst : 2];
#if EXPERT_ASIDE
        bool valid = job_ok;
        if (valid && brought) {                 // the packets as host RAM has them, each in its place in the home
            const auto home = TensorAccessor(xa, address, tbio::packet);
            for (uint32_t k = 0; k < blocks; ++k)
                noc_async_read_one_packet(home.get_noc_addr(tep::physical(stripe,k)), dst+k*1792, 1792);
            noc_async_read_one_packet(home.get_noc_addr(1440+(stripe&7)), dst+blocks*1792, 1024);
        } else if (valid) {
            valid = weight_read(row, address + stripe*G::stride*pitch, dst, blocks*pitch);
            if (valid && fmt == 1) valid = weight_read(row, address + 1440*1792, dst+blocks*1792, 1024);
        }
#else
        bool valid = job_ok && weight_read(row, address + stripe*G::stride*pitch, dst, blocks*pitch);
        if (valid && fmt == 1)
            valid = weight_read(row, address + 1440*1792, dst+blocks*1792, 1024);
#endif
        if (!valid) {
            static_assert(MEM_ZEROS_SIZE >= 256);
            for (uint32_t i = 0; i < bytes; i += 256) {
                if ((i & 16383) == 0) noc_async_read_barrier();
                noc_async_read_one_packet(get_noc_addr(MEM_ZEROS_BASE), dst+i, 256);
            }
        }
        ring[size++] = {cb, e, stripe, burst, dst, valid};
        ++pending[which]; ++issued[which];
        if (++burst == G::ops) {
            burst = 0;
            next_item(false);
        }
        return true;
    }

    // Copy a landed fill burst to its GDDR slot (same page indices), or raise the cache failure flag.
    inline void fill(const Burst& r) {
        const auto* info = page(r.e);
        const uint32_t flag = info[78];
        if (!flag) return;
        const uint32_t op = r.burst;
        const uint32_t target = gate ? info[72+op] : info[79];
        const uint32_t pitch = tep::pitch_of(tep::fmt_of(info[gate ? 69 : 70]));
        if (r.valid && target && !(target & 63) && !(flag & 63)) {
            if (r.cb == 15) return;  // DM1 writes only after exact reconstruction
            const auto out = TensorAccessor(xa, target, pitch);
            for (uint32_t j = 0; j < blocks; ++j)
                noc_async_write(r.dst + j*pitch, out.get_noc_addr(tep::physical(r.stripe,j)), pitch);
        } else if (!(flag & 63)) {
            *reinterpret_cast<volatile uint32_t*>(scratch+tep::FLAG) = 1;
            noc_async_write_one_packet(scratch+tep::FLAG, TensorAccessor(xa, flag, 64).get_noc_addr(0), 4);
        }
        // Keep the CB pages until the copies have left L1, before compute may see (and free) them.
        noc_async_write_barrier();
    }

    inline void publish_all() {
        noc_async_read_barrier();
        for (uint32_t i = 0; i < size; ++i) {
            const Burst& r = ring[i];
            fill(r);
            if (r.cb == 15)
                *reinterpret_cast<volatile uint32_t*>(r.dst + blocks*1792 + 1024) = r.valid;
            cb_push_back(r.cb, r.cb == 15 ? 1 : G::tiles);
#ifdef EXPERT_SPLIT_HEADERS
            if (r.cb == 15) {
                // DM1 may return CB15 immediately: only this mover reuses it. CB18 and CB19 now advance together for cold stripes too.
                cb_reserve_back(18, G::tiles);
                const uint32_t dst = get_write_ptr(18), lut = r.dst + blocks*1792;
                invalidate_l1_cache();
                for (uint32_t b = 0; b < blocks; b += RAPIDTT_BURST)
                    for (uint32_t k = b; k < b + tep::first_packets; ++k)
                        for (uint32_t t = 0; t < 8; ++t)
                            ti_header(lut, r.dst+k*1792+1540+t*32, dst+k*2560+t*320);
                cb_push_back(18, G::tiles);
            }
#endif
            --pending[r.cb == 15 ? 2 : r.cb == tep::CB_C2];
            stripe_ok = stripe_ok && r.valid;
            if (r.burst + 1 == G::ops) {
                // The writer poisons this stripe's output if any of its bursts failed.
                cb_reserve_back(tep::CB_VALID, 1);
                *reinterpret_cast<volatile uint32_t*>(get_write_ptr(tep::CB_VALID)) = stripe_ok;
                cb_push_back(tep::CB_VALID, 1);
                stripe_ok = true;
            }
        }
        size = 0;
    }

    inline void drain() {
        while (live || size) {
#if defined(EP_W4) && (EP_W4 & 1)
            // EP_W4 & 2: publish already-in-flight b=0 before waiting/issuing b=1 so DM1+TRISC1 overlap decode.
            if (size) publish_all();
#endif
            while (issue(true)) {}
            if (size) {
                publish_all();
            } else if (live) {
                // Nothing unpublished: waiting for compute to free one burst cannot deadlock.
                if (mapped != e) map_job();
                cb_reserve_back(cb, cb == 15 ? 1 : G::tiles);
            }
        }
    }
};
#endif

namespace {
// Short Down windows: full windows land in CB0, short ones stage in CB2 and expand their face stride.
template<typename T>
inline void read_mid(const T& x, uint32_t window, uint32_t rows, uint32_t dst, uint32_t staging) {
    constexpr uint32_t m = RAPIDTT_ROWS, faces = 144, bytes = faces*32;
    const uint32_t target = rows == m ? dst : staging;
    for (uint32_t i = 0; i < rows; ++i) noc_async_read_page(window+i, x, target+i*bytes);
    noc_async_read_barrier();
    if (rows == m) return;
    const uint32_t stride = rows*32;
    noc_async_read_one_packet_set_state(get_noc_addr(staging), stride);
#pragma GCC unroll 4
    for (uint32_t f = 0; f < faces; ++f)
        noc_async_read_one_packet_with_state<false>(staging+f*stride, dst+f*m*32);
    noc_async_read_inc_num_issued(faces);
    noc_async_read_barrier();
}

#ifdef EXPERT_XONE
// EP_FAST & 16384 (single-row Gate): root reads the 10 KiB row once and multicasts to all workers.
inline void xone_publish(uint32_t mailbox, uint32_t cb0) {
    using namespace xcast;
    constexpr uint32_t image = 160*64, chunk = 8192;
    for (uint32_t at = 0; at < image; at += chunk)
        mcast::write(cb0 + at, grid(cb0 + at), image - at < chunk ? image - at : chunk, workers-1);
    noc_async_write_barrier();
    mcast::flag(mailbox + X_ONE, grid(mailbox + X_READY), workers-1);
    noc_async_write_barrier();
    noc_semaphore_set(word(mailbox, X_ONE), 0);
    noc_semaphore_set(word(mailbox, X_READY), 1);
}
#endif

// All live X rows into CB0's M lanes (no XCAST): one DRAM page per row, then 32-byte face rows.
template<typename T>
inline void stage_x(const T& x, uint32_t mask, uint32_t dst, uint32_t staging) {
    constexpr uint32_t m = RAPIDTT_ROWS, xt = 160, faces = 2*xt;
    if constexpr (m == 1) {
        // A one-row tile is already in row order.
        if (mask & 1u) noc_async_read_page(0, x, dst);
        noc_async_read_barrier();
        return;
    }
    for (uint32_t r = 0; r < m; ++r)
        if (mask & (1u << r)) noc_async_read_page(r, x, staging+r*xt*64);
    noc_async_read_barrier();
    noc_async_read_one_packet_set_state(get_noc_addr(staging), 32);
    uint32_t issued = 0;
    for (uint32_t r = 0; r < m; ++r) {
        if (!(mask & (1u << r))) continue;
        const uint32_t in = staging+r*xt*64;
#pragma GCC unroll 4
        for (uint32_t f = 0; f < faces; ++f)
            noc_async_read_one_packet_with_state<false>(in+f*32, dst+(f*m+r)*32);
        issued += faces;
    }
    noc_async_read_inc_num_issued(issued);
    noc_async_read_barrier();
}
#if RAPIDTT_JOB_SLOTS > 48
// Gate for 9 to 16 rows: two rows wait in CB_STAGE (20 KiB). While one is read the other one is turned into faces by copies within L1.
template<typename T>
inline void stage_x_job(const T& x, const volatile uint32_t* info, uint32_t dst, uint32_t staging) {
    constexpr uint32_t m = RAPIDTT_ROWS, xt = 160, faces = 2*xt, row_bytes = xt*64;
    const uint32_t rows = info[4];
    if (!rows) return;
    noc_async_read_set_trid(1u);
    noc_async_read_page(info[37], x, staging);
    for (uint32_t r = 0; r < rows; ++r) {
        if (r + 1u < rows) {
            noc_async_read_set_trid(1u + ((r + 1u) & 1u));
            noc_async_read_page(info[37 + r + 1u], x, staging + ((r + 1u) & 1u) * row_bytes);
        }
        noc_async_read_barrier_with_trid(1u + (r & 1u));
        invalidate_l1_cache();
        const auto* s_base = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(staging + (r & 1u) * row_bytes);
        auto* d_base = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + r * 32u);
#pragma GCC unroll 4
        for (uint32_t f = 0; f < faces; ++f) {
            const uint32_t s0 = s_base[f * 8u + 0u], s1 = s_base[f * 8u + 1u];
            const uint32_t s2 = s_base[f * 8u + 2u], s3 = s_base[f * 8u + 3u];
            const uint32_t s4 = s_base[f * 8u + 4u], s5 = s_base[f * 8u + 5u];
            const uint32_t s6 = s_base[f * 8u + 6u], s7 = s_base[f * 8u + 7u];
            auto* df = d_base + f * (m * 8u);
            df[0] = s0; df[1] = s1; df[2] = s2; df[3] = s3;
            df[4] = s4; df[5] = s5; df[6] = s6; df[7] = s7;
        }
    }
    noc_async_read_set_trid(0u);
}
#endif

#if defined(EXPERT_XCAST) && defined(EXPERT_XROT)
// XCAST sender with the expert-input rotation: worker w < 80 stages the live rows' 128-byte K slice
// (two 32-column H32 blocks) as two M=8 tiles in CB25, compute writes x.blockdiag(H32) to CB27, and that
// rotated 1 KiB slice goes to this core's CB0 and to the root (v41_expert_input_cast.hpp protocol unchanged).
#if (defined(EP_FAST) && (EP_FAST & 1)) || (defined(EP_W3) && (EP_W3 & 1))
// EP_FAST & 1 / EP_W3 & 1: issued before the check-in; the caller's barrier covers it.
template<typename X>
inline void xslice_issue(uint32_t w, const X& x, uint32_t mask, uint32_t stage) {
    using namespace xcast;
    if (w >= senders) return;
    constexpr uint32_t bytes = faces*32;
    for (uint32_t r = 0; r < 8; ++r)
        if (mask & (1u << r)) noc_async_read(x.get_noc_addr(r, bytes*w), stage + bytes*r, bytes);
}
#endif
#if defined(EP_W3) && (EP_W3 & 1)
// EP_W3 & 1: overlapped H32 + CPU L1 transpose + Dual-NoC 2-Root XCAST.
// ROOT0 = 0 (NoC0, lo->hi) gathers slices 0..39 (40 KiB) and multicasts on NoC0.
// ROOT1 = workers-1 (NoC1, hi->lo) gathers slices 40..79 (40 KiB) and multicasts on NoC1.
// All mailbox offsets (0..112) are 16-byte aligned and strictly restored to 0 before exit.
namespace expert_input_cast {
constexpr uint32_t root1 = xcast::workers - 1u;
constexpr uint32_t half = xcast::senders / 2u;
constexpr bool root1_sends = root1 < xcast::senders;
constexpr uint32_t X_ARRIVE1 = 80u, X_READY1 = 96u, X_ONE1 = 112u;
static_assert(xcast::senders == 80u && half == 40u && root1 >= half);
static_assert((X_ARRIVE1 | X_READY1 | X_ONE1) % 16u == 0u);

inline uint64_t at_root1(uint32_t addr) {
    const auto c = get_virtual_coord_from_worker_logical_coord(root1 % xcast::gx, root1 / xcast::gx);
    return get_noc_addr(c.x, c.y, addr);
}

inline uint64_t grid_noc1(uint32_t addr) {
    const auto lo = get_virtual_coord_from_worker_logical_coord(0, 0);
    const auto hi = get_virtual_coord_from_worker_logical_coord(xcast::gx - 1u, xcast::gy - 1u);
    return get_noc_multicast_addr(hi.x, hi.y, lo.x, lo.y, addr);
}

inline void copy_l1_u32(uint32_t dst_addr, uint32_t src_addr, uint32_t words) {
    auto* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_addr);
    const auto* s = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(src_addr);
    for (uint32_t i = 0; i < words; i += 4u) {
        const uint32_t v0 = s[i], v1 = s[i + 1u], v2 = s[i + 2u], v3 = s[i + 3u];
        d[i] = v0; d[i + 1u] = v1; d[i + 2u] = v2; d[i + 3u] = v3;
    }
}

inline void stage_xin(uint32_t mask, uint32_t stage) {
    invalidate_l1_cache();
    cb_reserve_back(tep::CB_XIN, 2);
    auto* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(tep::CB_XIN));
    const auto* src = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(stage);
    for (uint32_t r = 0; r < 8u; ++r) {
        if (!(mask & (1u << r))) continue;
        const auto* srow = src + r * 32u;
        for (uint32_t f = 0; f < 4u; ++f) {
            auto* d = dst + (8u * f + r) * 8u;
            const auto* s = srow + f * 8u;
            d[0] = s[0]; d[1] = s[1]; d[2] = s[2]; d[3] = s[3];
            d[4] = s[4]; d[5] = s[5]; d[6] = s[6]; d[7] = s[7];
        }
    }
    invalidate_l1_cache();
    cb_push_back(tep::CB_XIN, 2);
}

inline void send_half(uint32_t mailbox, uint32_t w, uint32_t cb0) {
    using namespace xcast;
    if (w < senders) {
        cb_wait_front(tep::CB_XOUT, 2);
        const uint32_t xout = get_read_ptr(tep::CB_XOUT);
        const uint32_t base = cb0 + slice * w;
        if (w == 0u) {
            invalidate_l1_cache();
            copy_l1_u32(base, xout, slice / 4u);
            invalidate_l1_cache();
            cb_pop_front(tep::CB_XOUT, 2);
        } else if (root1_sends && w == root1) {
            invalidate_l1_cache();
            copy_l1_u32(base, xout, slice / 4u);
            invalidate_l1_cache();
            cb_pop_front(tep::CB_XOUT, 2);
            noc_semaphore_set(word(mailbox, X_ONE1), 1);
        } else if (w < half) {
            noc_async_write_one_packet(xout, root(base), slice);
            noc_async_write_barrier();
            cb_pop_front(tep::CB_XOUT, 2);
            noc_semaphore_inc(root(mailbox + X_ARRIVE), 1);
#if !(defined(EP_W4) && (EP_W4 & 2))
            noc_async_atomic_barrier();
#endif
        } else {
            noc_async_write_one_packet(xout, at_root1(base), slice);
            noc_async_write_barrier();
            cb_pop_front(tep::CB_XOUT, 2);
            noc_semaphore_inc(at_root1(mailbox + X_ARRIVE1), 1);
#if !(defined(EP_W4) && (EP_W4 & 2))
            noc_async_atomic_barrier();
#endif
        }
    }
    if (w == 0u) {
        noc_semaphore_wait(word(mailbox, X_ARRIVE), half - 1u);
        noc_semaphore_set(word(mailbox, X_ARRIVE), 0);
#if defined(EP_W4) && (EP_W4 & 2)
        constexpr uint32_t total = half * slice, chunk = 16384u;
        for (uint32_t at = 0u; at < total; at += chunk) {
            const uint32_t len = total - at < chunk ? total - at : chunk;
            mcast::write(cb0 + at, grid(cb0 + at), len, workers - 1u);
        }
#else
        constexpr uint32_t chunk = 8192u;
        static_assert((half * slice) % chunk == 0u);
        for (uint32_t at = 0u; at < half * slice; at += chunk)
            mcast::write(cb0 + at, grid(cb0 + at), chunk, workers - 1u);
#endif
        noc_async_write_barrier();
        mcast::flag(mailbox + X_ONE, grid(mailbox + X_READY), workers - 1u);
        noc_async_write_barrier();
        noc_semaphore_set(word(mailbox, X_ONE), 0);
        noc_semaphore_set(word(mailbox, X_READY), 1);
    }
}

inline void root1_publish(uint32_t mailbox, uint32_t cb0) {
    using namespace xcast;
    if constexpr (root1_sends) {
        noc_semaphore_wait(word(mailbox, X_ONE1), 1);
        noc_semaphore_wait(word(mailbox, X_ARRIVE1), half - 1u);
        noc_semaphore_set(word(mailbox, X_ARRIVE1), 0);
    } else {
        noc_semaphore_wait(word(mailbox, X_ARRIVE1), half);
        noc_semaphore_set(word(mailbox, X_ARRIVE1), 0);
        noc_semaphore_set(word(mailbox, X_ONE1), 1);
    }
#if defined(EP_W4) && (EP_W4 & 2)
    constexpr uint32_t start = half * slice, end = senders * slice, chunk = 16384u;
    for (uint32_t at = start; at < end; at += chunk) {
        const uint32_t len = end - at < chunk ? end - at : chunk;
        mcast::write(cb0 + at, grid_noc1(cb0 + at), len, workers - 1u);
    }
#else
    constexpr uint32_t start = half * slice, end = senders * slice, chunk = 8192u;
    static_assert((end - start) % chunk == 0u);
    for (uint32_t at = start; at < end; at += chunk)
        mcast::write(cb0 + at, grid_noc1(cb0 + at), chunk, workers - 1u);
#endif
    noc_async_write_barrier();
    mcast::flag(mailbox + X_ONE1, grid_noc1(mailbox + X_READY1), workers - 1u);
    noc_async_write_barrier();
    noc_semaphore_set(word(mailbox, X_ONE1), 0);
    noc_semaphore_set(word(mailbox, X_READY1), 1);
}

inline void collect_both(uint32_t mailbox) {
    using namespace xcast;
    noc_semaphore_wait(word(mailbox, X_READY), 1);
    noc_semaphore_set(word(mailbox, X_READY), 0);
    noc_semaphore_wait(word(mailbox, X_READY1), 1);
    noc_semaphore_set(word(mailbox, X_READY1), 0);
}
}  // namespace expert_input_cast
#else
template<typename X>
inline void send_rotated(uint32_t mailbox, uint32_t w, const X& x, uint32_t mask, uint32_t cb0, uint32_t stage) {
    using namespace xcast;
    if (w < senders) {
        constexpr uint32_t bytes = faces*32;
        uint32_t live = 0;
        for (uint32_t r = 0; r < 8; ++r) {
            if (!(mask & (1u << r))) continue;
#if !(defined(EP_FAST) && (EP_FAST & 1))
            noc_async_read(x.get_noc_addr(r, bytes*w), stage + bytes*r, bytes);
#endif
            ++live;
        }
#if defined(EP_FAST) && (EP_FAST & 1)
        (void)x;                            // read by xslice_issue before the check-in
#else
        noc_async_read_barrier();
#endif
        cb_reserve_back(tep::CB_XIN, 2);
        const uint32_t in = get_write_ptr(tep::CB_XIN);
        noc_async_read_one_packet_set_state(get_noc_addr(stage), 32);
        for (uint32_t r = 0; r < 8; ++r) {
            if (!(mask & (1u << r))) continue;
#pragma GCC unroll 4
            for (uint32_t f = 0; f < faces; ++f)
                noc_async_read_one_packet_with_state<false>(stage + bytes*r + 32*f, in + (8*f + r)*32);
        }
        noc_async_read_inc_num_issued(faces*live);
        noc_async_read_barrier();
        cb_push_back(tep::CB_XIN, 2);
        cb_wait_front(tep::CB_XOUT, 2);
        const uint32_t base = cb0 + slice*w;
        noc_async_read(get_noc_addr(get_read_ptr(tep::CB_XOUT)), base, slice);
        noc_async_read_barrier();
        cb_pop_front(tep::CB_XOUT, 2);
        if (w) {
            noc_async_write(base, root(base), slice);
            noc_async_write_barrier();
            noc_semaphore_inc(root(mailbox + X_ARRIVE), 1);
            noc_async_atomic_barrier();
        }
    }
    if (w == 0) {
        noc_semaphore_wait(word(mailbox, X_ARRIVE), senders-1);
        noc_semaphore_set(word(mailbox, X_ARRIVE), 0);
        constexpr uint32_t image = senders*slice, chunk = 8192;
        static_assert(image % chunk == 0);
        for (uint32_t at = 0; at < image; at += chunk)
            mcast::write(cb0 + at, grid(cb0 + at), chunk, workers-1);
        noc_async_write_barrier();
        mcast::flag(mailbox + X_ONE, grid(mailbox + X_READY), workers-1);
        noc_async_write_barrier();
        noc_semaphore_set(word(mailbox, X_ONE), 0);
        noc_semaphore_set(word(mailbox, X_READY), 1);
    }
}
#endif
#endif
}  // namespace
#endif  // EXPERT_EP_HELPERS

void kernel_main() {
    constexpr uint32_t side = get_compile_time_arg_val(0);
    constexpr uint32_t blocks = get_compile_time_arg_val(1);
    constexpr uint32_t mode = get_compile_time_arg_val(2);
    constexpr bool gate = mode == 1;
    static_assert(mode == 1 || mode == 2);
    using G = Geometry<blocks, gate>;
    constexpr uint32_t xt = blocks*8, m = RAPIDTT_ROWS, slots = RAPIDTT_JOB_SLOTS;
    static_assert(m && m <= 8 && (m & (m-1)) == 0);
    static_assert(gate ? (RAPIDTT_STRIPES == 72 && blocks == 20) : (RAPIDTT_STRIPES == 160 && blocks == 9));
    constexpr auto xa = TensorAccessorArgs<3>();
    constexpr auto ya = TensorAccessorArgs<decltype(xa)::next_compile_time_args_offset()>();
    constexpr auto ja = TensorAccessorArgs<decltype(ya)::next_compile_time_args_offset()>();
    const auto jobs = TensorAccessor(ja, get_arg_val<uint32_t>(2));
    const uint32_t worker = get_arg_val<uint32_t>(3);

#if EXPERT_REPLY
    static_assert(!gate && !EXPERT_COLD);
    // Pre-stage row maps and shared rows even on the empty queue. The former
    // hw_combine_return producer is folded into Down, preserving packet ABI.
    const auto packet = TensorAccessor(xa,get_arg_val<uint32_t>(9),2048);
#ifdef EP_EARLY
    auto publish = [](uint32_t wave) {
#if defined(EP_FAST) && (EP_FAST & 4)
        noc_async_write_barrier();          // the rows of this wave are in the packet
#endif
        for (uint32_t x=0;x<=5;x+=5) {
            const auto c=get_virtual_coord_from_worker_logical_coord(x,1);
            noc_semaphore_inc(get_noc_addr(c.x,c.y,get_arg_val<uint32_t>(7)+16*wave),1);
        }
        noc_async_atomic_barrier();
    };
#else
    if constexpr (side == 1) {
        cb_reserve_back(tep::CB_STAGE,RAPIDTT_STAGE_PAGES);
        const uint32_t tmp = get_write_ptr(tep::CB_STAGE);
        const uint32_t batch = get_arg_val<uint32_t>(12), common = get_arg_val<uint32_t>(11);
        if (worker < batch)
            noc_async_read(TensorAccessor(xa,get_arg_val<uint32_t>(10),64).get_noc_addr(worker),tmp,64);
        if (common && worker < 10*batch)
            noc_async_read(TensorAccessor(xa,common,20480).get_noc_addr(worker/10,2048*(worker%10)),tmp+64,2048);
        noc_async_read_barrier();
        if (worker < batch) noc_async_write(tmp,packet.get_noc_addr(0,worker*64),64);
        if (common && worker < 10*batch)
            noc_async_write(tmp+64,packet.get_noc_addr(1+(worker/10)*70+60+worker%10),2048);
        for (uint32_t w = worker + RAPIDTT_WORKERS; common && w < 10u * batch; w += RAPIDTT_WORKERS) {
            noc_async_write_barrier();
            noc_async_read(TensorAccessor(xa,common,20480).get_noc_addr(w/10,2048*(w%10)),tmp+64,2048);
            noc_async_read_barrier();
            noc_async_write(tmp+64,packet.get_noc_addr(1+(w/10)*70+60+w%10),2048);
        }
        noc_async_write_barrier();
    }
#endif
#endif  // EP_EARLY or dense
    // Header and job snapshot: DM0 writes them once, DM1 and compute read their own CB views.
    uint32_t count, hot;
    if constexpr (side == 0) {
        cb_reserve_back(tep::CB_LINE1, 1);
        cb_reserve_back(tep::CB_LINE2, 1);
        const uint32_t line = get_write_ptr(tep::CB_LINE2);
        auto* header = reinterpret_cast<volatile uint32_t*>(line);
#ifdef EP_TABLE_THERE
        // Gate and Up of this layer have left the line and the table here: in both programs these are the first circular buffers. Only the words of the plan (16, 25, 26, 27) are other ones.
        invalidate_l1_cache();
        count = header[13] & 0xffff;
#else
        noc_async_read(jobs.get_noc_addr(0, 256), line, 64);
        noc_async_read_barrier();
        invalidate_l1_cache();
        count = header[13] < slots ? header[13] : slots;
#endif
        hot = 0;
        if (count) {
            cb_reserve_back(tep::CB_META1, slots);
            cb_reserve_back(tep::CB_META0, slots);
            cb_reserve_back(tep::CB_META2, slots);
            const uint32_t table = get_write_ptr(tep::CB_META0);
#ifndef EP_TABLE_THERE
            for (uint32_t j = 0; j < count; ++j) noc_async_read_page(j, jobs, table+j*tep::JOB);
            noc_async_read_barrier();
            invalidate_l1_cache();
#endif
            auto* d = reinterpret_cast<volatile uint32_t*>(table);
            // Without RAM pages on this card a segment is an invalid (poisoned) hot job.
            for (uint32_t j = 0; j < count; ++j) hot += !(EXPERT_COLD && d[j*tep::WORDS+71]);
            // One mailbox broadcast per job carries encounter index, wire,
            // H32 decision and compact window. Output order never changes.
#if EXPERT_WORKPLAN
#if RAPIDTT_JOB_SLOTS > 48 && !defined(EP_EARLY)
            {
                // Pair same-expert continuation jobs (9..16 rows split by v41_expert_jobs) inside each
                // format/cold bucket so DM0/DM1 read weights once and TRISC reuses them on DST[0..3]/DST[0..1].
                // task bit 13 = PAIRED_HEAD, bit 14 = PAIRED_TAIL (tail receives rng=0).
                auto emit_bucket = [&](uint32_t* q, uint32_t n, uint32_t& out_idx) {
                    uint8_t used[slots];
                    for (uint32_t i = 0; i < n; ++i) used[i] = 0u;
                    auto match = [&](uint32_t pa, uint32_t pb) {
                        const auto* a = d + (pa & 255u) * tep::WORDS;
                        const auto* b = d + (pb & 255u) * tep::WORDS;
                        if (a[71] != b[71] || (a[78] && b[78])) return false;
                        if (tep::hot_valid<gate>(a) != tep::hot_valid<gate>(b)) return false;
                        if constexpr (gate) {
                            return (a[71] || (a[0] && a[1])) && a[0] == b[0] && a[1] == b[1] &&
                                   a[69] == b[69] && ((a[70] != 4u) == (b[70] != 4u)) &&
                                   a[74] == b[74] && a[75] == b[75];
                        } else {
                            return (a[71] || a[2]) && a[2] == b[2] && a[70] == b[70] &&
                                   a[75] == b[75] && a[76] == b[76];
                        }
                    };
                    for (uint32_t i = 0; i < n; ++i) {
                        if (used[i]) continue;
                        for (uint32_t k = i + 1u; k < n; ++k) {
                            if (used[k] || !match(q[i], q[k])) continue;
                            uint32_t head_p = q[i], tail_p = q[k];
                            if (!d[(head_p & 255u) * tep::WORDS + 78] && d[(tail_p & 255u) * tep::WORDS + 78]) {
                                head_p = q[k];
                                tail_p = q[i];
                            }
                            d[(out_idx++) * tep::WORDS + 16] = head_p | (1u << 13);
                            d[(out_idx++) * tep::WORDS + 16] = tail_p | (1u << 14);
                            used[i] = 1u;
                            used[k] = 1u;
                            break;
                        }
                    }
                    for (uint32_t i = 0; i < n; ++i) {
                        if (!used[i]) d[(out_idx++) * tep::WORDS + 16] = q[i];
                    }
                };
                uint32_t q4[slots], q2[slots], q1[slots], qc[slots];
                uint32_t n4 = 0, n2 = 0, n1 = 0, nc = 0;
                for (uint32_t j = 0; j < count; ++j) {
                    const auto* info = d + j * tep::WORDS;
                    const bool cold = EXPERT_COLD && info[71];
                    const uint32_t f = tep::fmt_of(info[gate ? 69 : 70]);
                    const uint32_t fmt = !EXPERT_WARM && !cold && f == 1 ? 4u : f;
                    const uint32_t packed = j | (fmt << 8) | ((info[70] != 4) << 12) | (info[14] << 16);
                    if (cold) qc[nc++] = packed;
                    else if (fmt == 4u) q4[n4++] = packed;
                    else if (fmt == 2u) q2[n2++] = packed;
                    else q1[n1++] = packed;
                }
                uint32_t local = 0, ram = hot;
                emit_bucket(q4, n4, local);
                emit_bucket(q2, n2, local);
                emit_bucket(q1, n1, local);
                // Keep cold RAM jobs unpaired (PanelCache miss fill + cont safety).
                for (uint32_t i = 0; i < nc; ++i) d[(ram++) * tep::WORDS + 16] = qc[i];
            }
#else
            if constexpr (gate) {
                // Sort hot Gate jobs by format (BFP4 -> BFP2 -> TB1920) so <= 2/110 workers ever switch format.
                uint32_t q4[slots], q2[slots], q1[slots], n4 = 0, n2 = 0, n1 = 0, ram = hot;
                for (uint32_t j = 0; j < count; ++j) {
                    const auto* info = d + j*tep::WORDS;
                    const bool cold = EXPERT_COLD && info[71];
                    const uint32_t f = tep::fmt_of(info[69]);
                    const uint32_t fmt = !EXPERT_WARM && !cold && f==1 ? 4u : f;
                    const uint32_t packed = j | (fmt<<8) | ((info[70]!=4)<<12) | (info[14]<<16);
                    if (cold) d[(ram++)*tep::WORDS+16] = packed;
                    else if (fmt == 4u) q4[n4++] = packed;
                    else if (fmt == 2u) q2[n2++] = packed;
                    else q1[n1++] = packed;
                }
                uint32_t local = 0;
                for (uint32_t i = 0; i < n4; ++i) d[(local++)*tep::WORDS+16] = q4[i];
                for (uint32_t i = 0; i < n2; ++i) d[(local++)*tep::WORDS+16] = q2[i];
                for (uint32_t i = 0; i < n1; ++i) d[(local++)*tep::WORDS+16] = q1[i];
            } else {
#if defined(EP_W5) && (EP_W5 & 1) && !defined(EP_EARLY)
                // Sort non-EP_EARLY hot Down jobs by format (BFP4 -> BFP2 -> TB1920) to minimize format switches on cold waves.
                uint32_t q4[slots], q2[slots], q1[slots], n4 = 0, n2 = 0, n1 = 0, ram = hot;
                for (uint32_t j = 0; j < count; ++j) {
                    const auto* info = d + j*tep::WORDS;
                    const bool cold = EXPERT_COLD && info[71];
                    const uint32_t f = tep::fmt_of(info[70]);
                    const uint32_t fmt = !EXPERT_WARM && !cold && f==1 ? 4u : f;
                    const uint32_t packed = j | (fmt<<8) | ((info[70]!=4)<<12) | (info[14]<<16);
                    if (cold) d[(ram++)*tep::WORDS+16] = packed;
                    else if (fmt == 4u) q4[n4++] = packed;
                    else if (fmt == 2u) q2[n2++] = packed;
                    else q1[n1++] = packed;
                }
                uint32_t local = 0;
                for (uint32_t i = 0; i < n4; ++i) d[(local++)*tep::WORDS+16] = q4[i];
                for (uint32_t i = 0; i < n2; ++i) d[(local++)*tep::WORDS+16] = q2[i];
                for (uint32_t i = 0; i < n1; ++i) d[(local++)*tep::WORDS+16] = q1[i];
#else
                uint32_t local = 0, ram = hot;
                for (uint32_t j = 0; j < count; ++j) {
                    const auto* info = d + j*tep::WORDS;
                    const bool cold = EXPERT_COLD && info[71];
                    const uint32_t f = tep::fmt_of(info[70]);
                    const uint32_t fmt = !EXPERT_WARM && !cold && f==1 ? 4u : f;
                    d[(cold ? ram++ : local++)*tep::WORDS+16] =
                        j | (fmt<<8) | ((info[70]!=4)<<12) | (info[14]<<16);
                }
#endif
            }
#endif
#ifdef EP_EARLY
            {
                const auto* last = d + (d[(count - 1u) * tep::WORDS + 16] & 255u) * tep::WORDS;
                const uint32_t cut = (last[3] + last[4] + 1u) / 2u;
                uint32_t split = count;
                for (uint32_t e = 0; e < count; ++e) {
                    const auto* info = d + (d[e * tep::WORDS + 16] & 255u) * tep::WORDS;
                    if (info[3] >= cut) { split = e; break; }
                }
                const bool a0 = tep::fill_plan_seg<gate>(d, 0u, split, split, worker, false);
                const bool a1 = tep::fill_plan_seg<gate>(d, split, count, count, worker, false);
                d[26] = ((a0 || a1) ? 1u : 0u) | (split << 16);
            }
#else
            {
#if EXPERT_ASIDE
                const bool here = tep::fill_plan_seg<gate>(d, 0u, hot, hot, worker, true);
                const bool any = tep::plan_turns(d, hot, count, worker) || here;
#else
                const bool any = tep::fill_plan_seg<gate>(d, 0u, count, hot, worker, true);
#endif
                d[26] = (any ? 1u : 0u) | (count << 16);
            }
#endif
#else
            uint32_t local = 0, ram = hot;
            for (uint32_t j = 0; j < count; ++j) {
                const auto* info = d + j*tep::WORDS;
                const bool cold = EXPERT_COLD && info[71];
                const uint32_t f = tep::fmt_of(info[gate ? 69 : 70]);
                const uint32_t fmt = !EXPERT_WARM && !cold && f==1 ? 4u : f;
                d[(cold ? ram++ : local++)*tep::WORDS+16] =
                    j | (fmt<<8) | ((info[70]!=4)<<12) | (info[14]<<16);
            }
#endif
            cb_push_back(tep::CB_META1, slots);
            cb_push_back(tep::CB_META0, slots);
            cb_push_back(tep::CB_META2, slots);
        }
        header[13] = count | (hot << 16);
        // A push writes a register, which can overtake words on their way to the L1. The others look at the line first: once this word can be read, it is there, and the plan before it.
        [[maybe_unused]] const uint32_t there = header[13];
#ifdef __riscv
        asm volatile("and x0, x0, %0" : : "r"(there) : "memory");
#endif
        cb_push_back(tep::CB_LINE1, 1);
        cb_push_back(tep::CB_LINE2, 1);
    } else {
        if constexpr (gate) {                               // the rotation tile, while the other mover gets the table
            cb_reserve_back(tep::CB_H32, 1);
            hadamard(reinterpret_cast<volatile uint32_t*>(get_write_ptr(tep::CB_H32)));
            cb_push_back(tep::CB_H32, 1);
        }
        cb_wait_front(tep::CB_LINE1, 1);
        invalidate_l1_cache();
        const uint32_t header = reinterpret_cast<const volatile uint32_t*>(get_read_ptr(tep::CB_LINE1))[13];
        cb_pop_front(tep::CB_LINE1, 1);
        count = header & 0xffff;
        hot = header >> 16;
    }
    if (!count) {
#ifdef EP_EARLY
        if constexpr (side==1) { publish(0); publish(1); }
#endif
        return;
    }
    constexpr uint32_t meta_cb = side ? tep::CB_META1 : tep::CB_META0;
    cb_wait_front(meta_cb, slots);
    invalidate_l1_cache();
    const uint32_t table = get_read_ptr(meta_cb);
    const auto page = [&](uint32_t e) {
        const auto* d = reinterpret_cast<const volatile uint32_t*>(table);
        return reinterpret_cast<const volatile uint32_t*>(table + (d[e*tep::WORDS+16]&255u)*tep::JOB);
    };
#if EXPERT_WORKPLAN
    const auto* tbl = reinterpret_cast<const volatile uint32_t*>(table);
    const uint32_t plan_meta = tbl[26];
    [[maybe_unused]] const bool assigned = (plan_meta & 1u) != 0u;
    [[maybe_unused]] const uint32_t split = plan_meta >> 16;
#else
    [[maybe_unused]] const bool assigned = worker < count*RAPIDTT_STRIPES;   // compute's idle test
#endif
#ifdef EP_SOON
    // DM1 of Gate already reads early. Start the draft's DM0 before X is sent, and both
    // movers during the first window of Down. The usual loop visits the same stripe first
    // and publishes the bursts of this projection in the usual order.
    static_assert(EXPERT_WORKPLAN && RAPIDTT_JOB_SLOTS <= 48 && (EP_W4 & 16) && !(EP_FAST & 8));
    bool issued = false;
    [[maybe_unused]] const auto ask_first = [&](uint32_t e, [[maybe_unused]] uint32_t lut, [[maybe_unused]] uint32_t& cached) {
        if (e >= hot) return;
        const uint32_t range = tbl[e * tep::WORDS + 25], lo = range & 0xffffu;
        const uint32_t stripe = lo + tep::stripe_off(worker, (range >> 16) - lo);
        const auto* info = page(e);
        const uint32_t base = info[gate ? 0 : 2], wire = info[gate ? 69 : 70];
        const bool valid = tep::hot_valid<gate>(info);
        issued = true;
#if EXPERT_WARM
        if (wire == 1) {
            tep::ask_warm<blocks,side>(xa, stripe, base, valid, lut, cached, get_write_ptr(21 - side), tep::SOON);
            return;
        }
#endif
        const uint32_t cb = wire == 2 ? (side ? tep::CB_H2B : tep::CB_H2A) : (side ? tep::CB_H4B : tep::CB_H4A);
        tep::ask_native<blocks,side>(xa, stripe, base, cb, tep::pitch_of(wire), valid);
    };
    const auto asked = [&] {
        const bool pending = issued;
        issued = false;
        return pending;
    };
#else
    [[maybe_unused]] const auto asked = [] { return false; };
#endif
    const auto* head = page(0);
    [[maybe_unused]] const auto x = TensorAccessor(xa, head[gate ? 74 : 75], xt*64);
    [[maybe_unused]] const auto y = TensorAccessor(ya, head[gate ? 75 : 76], RAPIDTT_STRIPES*(gate ? 64 : 128));

    if constexpr (side == 0) {
        cb_reserve_back(tep::CB_SCRATCH, RAPIDTT_SCRATCH_PAGES);
        const uint32_t scratch = get_write_ptr(tep::CB_SCRATCH);
#if (EXPERT_WARM && defined(EP_FAST) && (EP_FAST & 2097152)) || defined(EP_SOON)
        const uint32_t lut_buf = scratch + RAPIDTT_SCRATCH_PAGES * 64u - 2048u;
        uint32_t lut_base[2] = {0u, 0u};
#endif
        if constexpr (gate) {
#if defined(EP_W3) && (EP_W3 & 1) && defined(EXPERT_XCAST) && defined(EXPERT_XROT)
            // Overlap X slice DRAM read + CPU L1 transpose + TRISC H32 matmul behind X_COUNT/X_GO.
            const uint32_t mailbox = get_arg_val<uint32_t>(7);
            xslice_issue(worker, x, head[13], scratch+tep::XSTAGE);
            if (worker) noc_semaphore_inc(xcast::root(mailbox + xcast::X_COUNT), 1);
            noc_async_read_barrier();
            if (worker < xcast::senders) expert_input_cast::stage_xin(head[13], scratch+tep::XSTAGE);
            if (worker) {
                noc_async_atomic_barrier();
                noc_semaphore_wait(xcast::word(mailbox, xcast::X_GO), 1);
                noc_semaphore_set(xcast::word(mailbox, xcast::X_GO), 0);
            } else {
                noc_semaphore_wait(xcast::word(mailbox, xcast::X_COUNT), xcast::workers - 1u);
                noc_semaphore_set(xcast::word(mailbox, xcast::X_COUNT), 0);
                noc_semaphore_set(xcast::word(mailbox, xcast::X_ONE), 1);
                mcast::flag(mailbox + xcast::X_ONE, xcast::grid(mailbox + xcast::X_GO), xcast::workers - 1u);
                noc_async_write_barrier();
            }
            expert_input_cast::send_half(mailbox, worker, get_write_ptr(tep::CB_X));
#else
#if defined(EP_SOON) && defined(EXPERT_XCAST)
            noc_async_read_set_trid(xcast::INPUT);
#endif
#if defined(EP_FAST) && (EP_FAST & 1) && defined(EXPERT_XROT)
            // This sender's slice of X lands while the workers check in.
            xslice_issue(worker, x, head[13], scratch+tep::XSTAGE);
            xcast::begin(get_arg_val<uint32_t>(7), worker);
#endif
#ifdef EXPERT_XONE
            // EP_FAST & 16384: the root's one read of the X row lands while the workers check in.
            if (!worker && (head[13] & 1u)) noc_async_read_page(0, x, get_write_ptr(tep::CB_X));
            xcast::begin(get_arg_val<uint32_t>(7), worker);
#endif
#if defined(EP_SOON) && defined(EXPERT_XCAST)
            for (uint32_t e = 0; e < hot; ++e) {
                const uint32_t range = tbl[e * tep::WORDS + 25];
                if ((range & 0xffffu) < (range >> 16)) {
                    ask_first(e, lut_buf, lut_base[0]);
                    break;
                }
            }
            noc_async_read_set_trid(0);
            xcast::own_reads();
#else
            noc_async_read_barrier();
#endif
#ifdef EXPERT_XONE
            if (!worker) xone_publish(get_arg_val<uint32_t>(7), get_write_ptr(tep::CB_X));
#endif
#ifdef EXPERT_XCAST
            {
                const uint32_t mailbox = get_arg_val<uint32_t>(7);
#if !(defined(EP_FAST) && (EP_FAST & 1) && defined(EXPERT_XROT))
                xcast::begin(mailbox, worker);
#endif
#ifdef EXPERT_XROT
                send_rotated(mailbox, worker, x, head[13], get_write_ptr(tep::CB_X), scratch+tep::XSTAGE);
#else
                xcast::send(mailbox, worker, x, head[13], get_write_ptr(tep::CB_X), scratch+tep::XSTAGE);
#endif
            }
#endif
#endif
        }
#if EXPERT_COLD
        ColdStream<blocks, gate, decltype(xa)> cold{xa};
        cold.start(table, count, hot, worker, scratch, get_arg_val<uint32_t>(4), get_arg_val<uint32_t>(5));
        while (cold.issue()) {}  // tag zero; weight_read clears the PCIe state
#endif
#if EXPERT_HALVES
        // Half of the first window. The other mover brings the rest and publishes it.
        uint32_t first = 0;
        const auto none = [&](uint32_t e) { return (tbl[e * tep::WORDS + 25] & 0xffffu) >= (tbl[e * tep::WORDS + 25] >> 16); };
        while (first < count && none(first)) ++first;
        const bool half = !gate && first < count;
        if (half) {
            const uint32_t dst = get_write_ptr(tep::CB_X), base = get_arg_val<uint32_t>(8);
            noc_async_read_set_trid(tep::HALF);
            tep::read_window<2>(base, page(first)[14], dst, worker, 1u);
#if RAPIDTT_JOB_SLOTS > 48 && !defined(EP_EARLY)
            if (tbl[first * tep::WORDS + 16] & (1u << 13)) tep::read_window<2>(base, page(first + 1u)[14], dst + xt * m * 64u, worker, 1u);
#endif
            noc_async_read_set_trid(0);
#ifdef EP_SOON
            ask_first(first, lut_buf, lut_base[0]);
#endif
#if EXPERT_COLD
            while (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, tep::HALF)) cold.issue();
#endif
            noc_async_read_barrier_with_trid(tep::HALF);
            cb_reserve_back(tep::CB_HALF, 1);
            cb_push_back(tep::CB_HALF, 1);
        }
#endif
#if EXPERT_WORKPLAN
        for (uint32_t e = 0; e < hot; ++e) {
            const uint32_t rng = tbl[e * tep::WORDS + 25];
            const uint32_t s_lo = rng & 0xffffu, s_hi = rng >> 16;
            if (s_lo >= s_hi) continue;
            const auto* info = page(e);
#if defined(EP_W4) && (EP_W4 & 16)
            const uint32_t cnt = s_hi - s_lo;
            uint32_t stripe = s_lo + tep::stripe_off(worker, cnt);
#endif
#if EXPERT_WARM
            if (info[gate ? 69 : 70]==1) {
                const bool valid = tep::hot_valid<gate>(info);
#if defined(EP_W4) && (EP_W4 & 16)
                for (uint32_t si = 0u; si < cnt; ++si) {
                    for (uint32_t op=0; op<G::ops; ++op) {
#if EXPERT_PACE
                        cold.issue();
#endif
#if defined(EP_FAST) && (EP_FAST & 2097152)
                        tep::warm<blocks,0>(xa,stripe,info[gate ? op : 2],valid,lut_buf+op*1024u,lut_base[op],nullptr,asked());
#else
                        tep::warm<blocks,0>(xa,stripe,info[gate ? op : 2],valid);
#endif
                    }
                    if (++stripe == s_hi) stripe = s_lo;
                }
#else
                for (uint32_t stripe = s_lo; stripe < s_hi; ++stripe)
                    for (uint32_t op=0; op<G::ops; ++op) {
#if EXPERT_PACE
                        cold.issue();
#endif
#if defined(EP_FAST) && (EP_FAST & 2097152)
                        tep::warm<blocks,0>(xa,stripe,info[gate ? op : 2],valid,lut_buf+op*1024u,lut_base[op]);
#else
                        tep::warm<blocks,0>(xa,stripe,info[gate ? op : 2],valid);
#endif
                    }
#endif
                continue;
            }
#endif
            const uint32_t fmt = info[gate ? 69 : 70] == 2 ? 2u : 4u;
            const uint32_t pitch = tep::pitch_of(fmt), cb = fmt==2 ? tep::CB_H2A : tep::CB_H4A;
            const bool valid = tep::hot_valid<gate>(info);
#if defined(EP_W4) && (EP_W4 & 16)
            for (uint32_t si = 0u; si < cnt; ++si) {
                for (uint32_t op = 0; op < G::ops; ++op) {
                    const auto weight = TensorAccessor(xa, info[gate ? op : 2], pitch);
#if EXPERT_PACE
                    do { cold.issue(); } while (!cb_pages_reservable_at_back(cb, RAPIDTT_BURST*8));
#endif
                    tep::read_native<blocks,0>(weight,stripe,cb,pitch,valid,nullptr,asked());
                }
                if (++stripe == s_hi) stripe = s_lo;
            }
#else
            for (uint32_t stripe = s_lo; stripe < s_hi; ++stripe) {
                for (uint32_t op = 0; op < G::ops; ++op) {
                    const auto weight = TensorAccessor(xa, info[gate ? op : 2], pitch);
#if EXPERT_PACE
                    do { cold.issue(); } while (!cb_pages_reservable_at_back(cb, RAPIDTT_BURST*8));
#endif
                    tep::read_native<blocks,0>(weight,stripe,cb,pitch,valid);
                }
            }
#endif
        }
#else
        StripeCursor cursor{worker};
        for (uint32_t e = 0; e < hot; ++e) {
            const uint32_t first = cursor.next();
            if (first >= RAPIDTT_STRIPES) continue;
            const auto* info = page(e);
#if EXPERT_WARM
            if (info[gate ? 69 : 70]==1) {
                const bool valid = tep::hot_valid<gate>(info);
                for (uint32_t stripe = first; stripe < RAPIDTT_STRIPES; stripe += RAPIDTT_WORKERS)
                    for (uint32_t op=0; op<G::ops; ++op)
#if EXPERT_PACE
                    {
                        cold.issue();
#if defined(EP_FAST) && (EP_FAST & 2097152)
                        tep::warm<blocks,0>(xa,stripe,info[gate ? op : 2],valid,lut_buf+op*1024u,lut_base[op]);
#else
                        tep::warm<blocks,0>(xa,stripe,info[gate ? op : 2],valid);
#endif
                    }
#else
#if defined(EP_FAST) && (EP_FAST & 2097152)
                        tep::warm<blocks,0>(xa,stripe,info[gate ? op : 2],valid,lut_buf+op*1024u,lut_base[op]);
#else
                        tep::warm<blocks,0>(xa,stripe,info[gate ? op : 2],valid);
#endif
#endif
                continue;
            }
#endif
            const uint32_t fmt = info[gate ? 69 : 70] == 2 ? 2u : 4u;
            const uint32_t pitch = tep::pitch_of(fmt), cb = fmt==2 ? tep::CB_H2A : tep::CB_H4A;
            const bool valid = tep::hot_valid<gate>(info);
            for (uint32_t stripe = first; stripe < RAPIDTT_STRIPES; stripe += RAPIDTT_WORKERS) {
                for (uint32_t op = 0; op < G::ops; ++op) {
                    const auto weight = TensorAccessor(xa, info[gate ? op : 2], pitch);
#if EXPERT_PACE
                    do { cold.issue(); } while (!cb_pages_reservable_at_back(cb, RAPIDTT_BURST*8));
#endif
                    tep::read_native<blocks,0>(weight,stripe,cb,pitch,valid);
                }
            }
        }
#endif
#if EXPERT_COLD
        cold.drain();
#endif
#if defined(EP_W3) && (EP_W3 & 1) && defined(EP_W4) && (EP_W4 & 2) && defined(EXPERT_XCAST) && defined(EXPERT_XROT)
        if constexpr (gate) {
            if (worker > 0u && worker < xcast::senders && !(expert_input_cast::root1_sends && worker == expert_input_cast::root1))
                noc_async_atomic_barrier();
        }
#endif
        cb_push_back(tep::CB_SCRATCH, RAPIDTT_SCRATCH_PAGES);
        cb_wait_front(tep::CB_SCRATCH, RAPIDTT_SCRATCH_PAGES);
        cb_pop_front(tep::CB_SCRATCH, RAPIDTT_SCRATCH_PAGES);
        cb_pop_front(meta_cb, slots);
        (void)y; (void)assigned;
    } else {
#if !EXPERT_REPLY || defined(EP_EARLY)
        cb_reserve_back(tep::CB_STAGE, RAPIDTT_STAGE_PAGES);
#endif
        [[maybe_unused]] const uint32_t staging = get_write_ptr(tep::CB_STAGE);
#if (EXPERT_WARM && defined(EP_FAST) && (EP_FAST & 2097152)) || defined(EP_SOON)
        const uint32_t lut_buf = staging + RAPIDTT_STAGE_PAGES * 64u - 2048u;
        uint32_t lut_base[2] = {0u, 0u};
#endif
#if defined(EP_FAST) && (EP_FAST & 10)
        // Projections [lo, hi) of one resident stripe of this mover, as the loop below reads them.
#if defined(EP_W4) && (EP_W4 & 2)
        const auto read_stripe = [&](const volatile uint32_t* info, uint32_t stripe, uint32_t lo, uint32_t hi,
                                     tep::XPoll* xpoll = nullptr) {
            const uint32_t wire = tep::fmt_of(info[gate ? 69 : 70]);
            const bool valid = tep::hot_valid<gate>(info);
#if EXPERT_WARM
            if (wire==1) {
                for (uint32_t op=lo; op<hi; ++op)
#if defined(EP_FAST) && (EP_FAST & 2097152)
                    tep::warm<blocks,1>(xa,stripe,info[gate ? op : 2],valid,lut_buf+op*1024u,lut_base[op],xpoll);
#else
                    tep::warm<blocks,1>(xa,stripe,info[gate ? op : 2],valid,xpoll);
#endif
                return;
            }
#endif
            const uint32_t fmt = wire == 2 ? 2u : 4u, pitch = tep::pitch_of(fmt);
            const uint32_t cb = fmt == 2 ? tep::CB_H2B : tep::CB_H4B;
            for (uint32_t op=lo; op<hi; ++op) {
                const auto weight = TensorAccessor(xa,info[gate ? op : 2],pitch);
                tep::read_native<blocks,1>(weight,stripe,cb,pitch,valid,xpoll);
            }
        };
#else
        const auto read_stripe = [&](const volatile uint32_t* info, uint32_t stripe, uint32_t lo, uint32_t hi) {
            const uint32_t wire = tep::fmt_of(info[gate ? 69 : 70]);
            const bool valid = tep::hot_valid<gate>(info);
#if EXPERT_WARM
            if (wire==1) {
                for (uint32_t op=lo; op<hi; ++op)
#if defined(EP_FAST) && (EP_FAST & 2097152)
                    tep::warm<blocks,1>(xa,stripe,info[gate ? op : 2],valid,lut_buf+op*1024u,lut_base[op]);
#else
                    tep::warm<blocks,1>(xa,stripe,info[gate ? op : 2],valid);
#endif
                return;
            }
#endif
            const uint32_t fmt = wire == 2 ? 2u : 4u, pitch = tep::pitch_of(fmt);
            const uint32_t cb = fmt == 2 ? tep::CB_H2B : tep::CB_H4B;
            for (uint32_t op=lo; op<hi; ++op) {
                const auto weight = TensorAccessor(xa,info[gate ? op : 2],pitch);
                tep::read_native<blocks,1>(weight,stripe,cb,pitch,valid);
            }
        };
#endif
        // The stripe that was read ahead (none) and how many of its projections.
        uint32_t pre_job = 0xffffffffu, pre_stripe = 0, pre_ops = 0;
#endif
        if constexpr (gate) {
#if defined(EXPERT_XCAST) || defined(EXPERT_XONE)
            // Every worker restores its zero mailbox line, assigned or not.
            if (assigned) cb_reserve_back(tep::CB_X, xt);
#if defined(EP_W3) && (EP_W3 & 1) && defined(EXPERT_XCAST) && defined(EXPERT_XROT)
            {
                const uint32_t mailbox = get_arg_val<uint32_t>(7);
#if defined(EP_W4) && (EP_W4 & 2)
                static_assert(xcast::X_READY == 64u && expert_input_cast::X_READY1 == 96u && tep::CB_X == 0u);
                tep::XPoll xpoll{mailbox, xt, assigned, false};
#endif
                if (worker == expert_input_cast::root1) {
                    expert_input_cast::root1_publish(mailbox, get_write_ptr(tep::CB_X));
                }
#if defined(EP_FAST) && (EP_FAST & 2)
                else {
#if EXPERT_WORKPLAN
                    for (uint32_t e = 0; e < hot; ++e) {
                        const uint32_t rng = tbl[e * tep::WORDS + 25];
                        const uint32_t s_lo = rng & 0xffffu, s_hi = rng >> 16;
                        if (s_lo >= s_hi) continue;
                        pre_ops = (EP_FAST & 16) ? 1u : G::ops;
#if defined(EP_W4) && (EP_W4 & 16)
                        const uint32_t s_first = s_lo + tep::stripe_off(worker, s_hi - s_lo);
#else
                        const uint32_t s_first = s_lo;
#endif
#if defined(EP_W4) && (EP_W4 & 2)
                        read_stripe(page(e), s_first, 0, pre_ops, &xpoll);
#else
                        read_stripe(page(e), s_first, 0, pre_ops);
#endif
                        pre_job = e;
                        pre_stripe = s_first;
                        break;
                    }
#else
                    StripeCursor ahead{worker};
                    for (uint32_t e = 0; e < hot; ++e) {
                        const uint32_t first = ahead.next();
                        if (first >= RAPIDTT_STRIPES) continue;
                        pre_ops = (EP_FAST & 16) ? 1u : G::ops;
#if defined(EP_W4) && (EP_W4 & 2)
                        read_stripe(page(e), first, 0, pre_ops, &xpoll);
#else
                        read_stripe(page(e), first, 0, pre_ops);
#endif
                        pre_job = e;
                        pre_stripe = first;
                        break;
                    }
#endif
                }
#endif
#if defined(EP_W4) && (EP_W4 & 2)
                if (!xpoll.pushed) {
                    expert_input_cast::collect_both(mailbox);
                    if (assigned) cb_push_back(tep::CB_X, xt);
                }
#else
                expert_input_cast::collect_both(mailbox);
                if (assigned) cb_push_back(tep::CB_X, xt);
#endif
            }
#else
#if defined(EP_FAST) && (EP_FAST & 2)
            {
                // The weights do not depend on X: read the first resident stripe while X is on its way.
#if EXPERT_WORKPLAN
                for (uint32_t e = 0; e < hot; ++e) {
                    const uint32_t rng = tbl[e * tep::WORDS + 25];
                    const uint32_t s_lo = rng & 0xffffu, s_hi = rng >> 16;
                    if (s_lo >= s_hi) continue;
                    pre_ops = (EP_FAST & 16) ? 1u : G::ops;
#if defined(EP_W4) && (EP_W4 & 16)
                    const uint32_t s_first = s_lo + tep::stripe_off(worker, s_hi - s_lo);
#else
                    const uint32_t s_first = s_lo;
#endif
                    read_stripe(page(e), s_first, 0, pre_ops);
                    pre_job = e;
                    pre_stripe = s_first;
                    break;
                }
#else
                StripeCursor ahead{worker};
                for (uint32_t e = 0; e < hot; ++e) {
                    const uint32_t first = ahead.next();
                    if (first >= RAPIDTT_STRIPES) continue;
                    // EP_FAST & 16: only the first projection, so that X is published when it arrives.
                    pre_ops = (EP_FAST & 16) ? 1u : G::ops;
                    read_stripe(page(e), first, 0, pre_ops);
                    pre_job = e;
                    pre_stripe = first;
                    break;
                }
#endif
            }
#endif
            xcast::collect(get_arg_val<uint32_t>(7));
            if (assigned) cb_push_back(tep::CB_X, xt);
#endif
#else
#if RAPIDTT_JOB_SLOTS <= 48
            if (assigned) {
                cb_reserve_back(tep::CB_X, xt);
                stage_x(x, head[13], get_write_ptr(tep::CB_X), staging);
                cb_push_back(tep::CB_X, xt);
            }
#endif
#endif
        }
        const auto commit = [&](const volatile uint32_t* info, uint32_t stripe, bool ok) {
            [[maybe_unused]] const uint32_t window = info[14], span = info[15], first_row = info[3], rows = info[4];
            cb_wait_front(tep::CB_OUT, 1);
            const uint32_t src = get_read_ptr(tep::CB_OUT);
            if (!ok) {
                // Poison after PACK: a quiet NaN in both FP32 and paired BF16.
                auto* out = reinterpret_cast<volatile uint32_t*>(src);
                for (uint32_t i = 0; i < m*(gate ? 16 : 32); ++i) out[i] = 0x7fc17fc1u;
            }
#if EXPERT_L1_MID && defined(EP_W4) && (EP_W4 & 16)
            [[maybe_unused]] const uint64_t mid_stripe_base = gate
                ? tep::mid_addr(get_arg_val<uint32_t>(8), window, stripe >> 1) + ((stripe & 1u) * 2u * m) * 32u
                : 0ull;
#endif
            for (uint32_t r = 0; r < rows; ++r) {
                const uint32_t lane = (RAPIDTT_JOB_SLOTS > 48) ? (first_row - info[45] + r) : (first_row - window + r);   // compact position in the window
                if constexpr (gate) {
                    // Source lane in the packed BF16 tile -> two 32-byte face rows of the dense window.
                    const uint32_t row = (RAPIDTT_JOB_SLOTS > 48) ? r : info[37+r];
#if EXPERT_L1_MID
#if defined(EP_W4) && (EP_W4 & 16)
                    const uint64_t dest = mid_stripe_base + lane * 32u;
#else
                    const uint64_t base = tep::mid_addr(get_arg_val<uint32_t>(8),window,stripe/2);
                    const uint64_t dest = base + ((stripe%2)*2*m+lane)*32;
#endif
#if defined(EP_W3) && (EP_W3 & 1)
                    noc_async_write_one_packet(src+row*32,dest,32);
                    noc_async_write_one_packet(src+(m+row)*32,dest+m*32,32);
#else
                    noc_async_write(src+row*32,dest,32);
                    noc_async_write(src+(m+row)*32,dest+m*32,32);
#endif
#else
                    const uint32_t off0 = (2*stripe)*span + lane, off1 = off0 + span;
                    noc_async_write(src + row*32, y.get_noc_addr(window + off0/144, (off0%144)*32), 32);
                    noc_async_write(src + (m+row)*32, y.get_noc_addr(window + off1/144, (off1%144)*32), 32);
#endif
                } else {
                    const uint32_t line = src + lane*64;
#if EXPERT_REPLY
                    const uint32_t slot = info[37+r]*(get_arg_val<uint32_t>(11) ? 7 : 6) + info[17+r];
                    const auto dest = packet.get_noc_addr(1 + slot*10 + stripe/16,(stripe%16)*128);
#else
                    const auto dest = y.get_noc_addr(first_row+r, stripe*128);
#endif
#if defined(EP_FAST) && (EP_FAST & 4194304)
                    noc_async_write_one_packet(line, dest, 64);
                    noc_async_write_one_packet(line + m*64, dest + 64, 64);
#else
                    noc_async_write(line, dest, 64);
                    noc_async_write(line + m*64, dest + 64, 64);
#endif
                }
            }
#if defined(EP_FAST) && (EP_FAST & 4)
            noc_async_writes_flushed();
#else
            noc_async_write_barrier();
#endif
            cb_pop_front(tep::CB_OUT, 1);
        };
        const volatile uint32_t* pending = nullptr;
        [[maybe_unused]] const volatile uint32_t* pending1 = nullptr;
        uint32_t prev = 0;
        [[maybe_unused]] bool half = EXPERT_HALVES;                           // of the first window comes with the other mover
        [[maybe_unused]] uint32_t window_slot = 0, resident[2] = {0xffffffffu,0xffffffffu};
        bool prev_ok = false;
#if EXPERT_WORKPLAN
        [[maybe_unused]] uint32_t cur_window = 0xffffffffu;
        [[maybe_unused]] bool x_phase = false;
#ifdef EP_EARLY
        bool released = false;
#endif
        for (uint32_t e = 0; e < count; ++e) {
#ifdef EP_EARLY
            if (!released && e >= split) {
                if (pending) commit(pending, prev, prev_ok);
                pending = nullptr;
                publish(0);
                released = true;
            }
#endif
            const uint32_t rng = tbl[e * tep::WORDS + 25];
            const uint32_t s_lo = rng & 0xffffu, s_hi = rng >> 16;
            if (s_lo >= s_hi) continue;
            const auto* info = page(e);
#if RAPIDTT_JOB_SLOTS > 48 && !defined(EP_EARLY)
            const bool pair_next = (tbl[e * tep::WORDS + 16] & (1u << 13)) != 0u;
            const auto* info1 = pair_next ? page(e + 1u) : nullptr;
#else
            [[maybe_unused]] constexpr bool pair_next = false;
            [[maybe_unused]] const volatile uint32_t* info1 = nullptr;
#endif
            const bool hot_job = e < hot;
            const uint32_t wire = tep::fmt_of(info[gate ? 69 : 70]);
            const uint32_t fmt = wire == 2 ? 2u : 4u, pitch = tep::pitch_of(fmt);
            const uint32_t cb = fmt == 2 ? tep::CB_H2B : tep::CB_H4B;
            const bool valid = tep::hot_valid<gate>(info);
#if RAPIDTT_JOB_SLOTS > 48
            if constexpr (gate) {
#if !defined(EP_EARLY)
                if (pair_next) {
                    if (x_phase) { cb_reserve_back(tep::CB_X, xt); cb_push_back(tep::CB_X, xt); x_phase = false; }
                    cb_reserve_back(tep::CB_X, 2u * xt);
                    const uint32_t dst_x = get_write_ptr(tep::CB_X);
                    stage_x_job(x, info, dst_x, staging);
                    stage_x_job(x, info1, dst_x + xt * m * 64u, staging);
                    cb_push_back(tep::CB_X, 2u * xt);
                } else
#endif
                {
                    cb_reserve_back(tep::CB_X, xt);
                    stage_x_job(x, info, get_write_ptr(tep::CB_X), staging);
                    cb_push_back(tep::CB_X, xt);
                    x_phase = !x_phase;
                }
            }
#endif
            if constexpr (!gate) {
#if EXPERT_L1_MID
                auto issue_mid_win = [&](uint32_t win, uint32_t dst) {
#if EXPERT_HALVES
                    if (half) {
#ifdef EP_SOON
                        noc_async_read_set_trid(tep::HALF);
#endif
                        tep::read_window<2>(get_arg_val<uint32_t>(8), win, dst, worker);
#ifdef EP_SOON
                        noc_async_read_set_trid(0);
                        ask_first(e, lut_buf, lut_base[0]);
#endif
                        return;
                    }
#endif
#if defined(EP_W4) && (EP_W4 & 16)
                    tep::read_window<1>(get_arg_val<uint32_t>(8), win, dst, worker);
#else
                    for (uint32_t t=0; t<36; ++t) {
                        const uint32_t s = (worker+t)%36;
                        noc_async_read_one_packet(tep::mid_addr(get_arg_val<uint32_t>(8),win,s),
                                                  dst+s*m*128,m*128);
                    }
#endif
                };
                const auto here = [&] {
#ifdef EP_SOON
                    if (half) noc_async_read_barrier_with_trid(tep::HALF);
                    else
#endif
                        noc_async_read_barrier();
                    if (half) {
                        cb_wait_front(tep::CB_HALF, 1);
                        cb_pop_front(tep::CB_HALF, 1);
                        half = false;
                    }
                };
#endif
#if RAPIDTT_JOB_SLOTS > 48 && !defined(EP_EARLY)
                if (pair_next) {
                    cur_window = 0xffffffffu;
                    if (x_phase) { cb_reserve_back(tep::CB_X, xt); cb_push_back(tep::CB_X, xt); x_phase = false; }
                    cb_reserve_back(tep::CB_X, 2u * xt);
                    const uint32_t dst_x = get_write_ptr(tep::CB_X);
#if EXPERT_L1_MID
                    issue_mid_win(info[14], dst_x);
                    issue_mid_win(info1[14], dst_x + xt * m * 64u);
#if defined(EP_FAST) && (EP_FAST & 8)
                    if (pre_job == 0xffffffffu && hot_job) {
#if defined(EP_W4) && (EP_W4 & 16)
                        const uint32_t s_first = s_lo + tep::stripe_off(worker, s_hi - s_lo);
#else
                        const uint32_t s_first = s_lo;
#endif
                        read_stripe(info, s_first, 0, G::ops);
                        pre_job = e;
                        pre_stripe = s_first;
                        pre_ops = G::ops;
                    }
#endif
                    here();
#else
                    read_mid(x, info[14], info[15], dst_x, staging);
                    read_mid(x, info1[14], info1[15], dst_x + xt * m * 64u, staging);
#endif
                    cb_push_back(tep::CB_X, 2u * xt);
                } else
#endif
                {
                    const uint32_t window = info[14];
                    if (window != cur_window) {
                        cb_reserve_back(tep::CB_X, xt);
#if EXPERT_L1_MID
                        issue_mid_win(window, get_write_ptr(tep::CB_X));
#if defined(EP_FAST) && (EP_FAST & 8)
                        if (pre_job == 0xffffffffu && hot_job) {
#if defined(EP_W4) && (EP_W4 & 16)
                            const uint32_t s_first = s_lo + tep::stripe_off(worker, s_hi - s_lo);
#else
                            const uint32_t s_first = s_lo;
#endif
                            read_stripe(info, s_first, 0, G::ops);
                            pre_job = e;
                            pre_stripe = s_first;
                            pre_ops = G::ops;
                        }
#endif
                        here();
#else
                        read_mid(x,window,info[15],get_write_ptr(tep::CB_X),staging);
#endif
                        cb_push_back(tep::CB_X,xt);
                        cur_window = window;
                        x_phase = !x_phase;
                    }
                }
            }
#if defined(EP_W4) && (EP_W4 & 16)
            const uint32_t cnt = s_hi - s_lo;
            uint32_t stripe = hot_job ? (s_lo + tep::stripe_off(worker, cnt)) : s_lo;
            for (uint32_t si = 0u; si < cnt; ++si) {
#else
            for (uint32_t stripe=s_lo; stripe<s_hi; ++stripe) {
#endif
                bool ok = valid;
#if defined(EP_FAST) && (EP_FAST & 10)
                if (e == pre_job && stripe == pre_stripe) {             // read ahead
                    if (pre_ops < G::ops) read_stripe(info, stripe, pre_ops, G::ops);
                } else
#endif
#if EXPERT_WARM
                if (hot_job && wire==1) {
                    for (uint32_t op=0; op<G::ops; ++op)
#if defined(EP_FAST) && (EP_FAST & 2097152)
                        tep::warm<blocks,1>(xa,stripe,info[gate ? op : 2],valid,lut_buf+op*1024u,lut_base[op],nullptr,asked());
#else
                        tep::warm<blocks,1>(xa,stripe,info[gate ? op : 2],valid);
#endif
                } else
#endif
                if (hot_job) {
                    for (uint32_t op=0; op<G::ops; ++op) {
                        const auto weight = TensorAccessor(xa,info[gate ? op : 2],pitch);
                        tep::read_native<blocks,1>(weight,stripe,cb,pitch,valid,nullptr,asked());
                    }
                }
#if EXPERT_COLD
                else {
                    if (wire==1) {
                        for (uint32_t op=0; op<G::ops; ++op) {
                            const uint32_t target = info[78] && !(info[78]&63) ? info[gate ? 72+op : 79] : 0;
                            tep::decode<blocks>(xa,stripe,target);
                        }
                    }
                    cb_wait_front(tep::CB_VALID,1);
                    invalidate_l1_cache();
                    ok = *reinterpret_cast<const volatile uint32_t*>(get_read_ptr(tep::CB_VALID));
                    cb_pop_front(tep::CB_VALID,1);
                }
#endif
                // CB16 has two entries. Fetch n+1 before waiting on PACK n.
                if (pending) {
                    commit(pending,prev,prev_ok);
#if RAPIDTT_JOB_SLOTS > 48 && !defined(EP_EARLY)
                    if (pending1) commit(pending1,prev,prev_ok);
#endif
                }
                pending = info;
#if RAPIDTT_JOB_SLOTS > 48 && !defined(EP_EARLY)
                pending1 = pair_next ? info1 : nullptr;
#endif
                prev = stripe;
                prev_ok = ok;
#if defined(EP_W4) && (EP_W4 & 16)
                if (++stripe == s_hi) stripe = s_lo;
#endif
            }
        }
        if (pending) {
            commit(pending,prev,prev_ok);
#if RAPIDTT_JOB_SLOTS > 48 && !defined(EP_EARLY)
            if (pending1) commit(pending1,prev,prev_ok);
#endif
        }
#if defined(EP_FAST) && (EP_FAST & 4)
        noc_async_write_barrier();
#endif
#ifdef EP_EARLY
        if (!released) publish(0);
        publish(1);
#endif
#else
#ifdef EP_EARLY
        // Card 1 has no misses, and its jobs stay in their order. A job over the middle finishes both sides of the cut before the first wave opens.
        const auto* last = page(count-1);
        const uint32_t cut=(last[3]+last[4]+1)/2;
        bool released=false;
#endif
        StripeCursor cursor{worker};
        for (uint32_t e=0; e<count; ++e) {
            const uint32_t first = cursor.next();
            if (first >= RAPIDTT_STRIPES) continue;
            const auto* info = page(e);
#ifdef EP_EARLY
            if (!released && info[3]>=cut) {
                if (pending) commit(pending,prev,prev_ok);
                pending=nullptr;
                publish(0);
                released=true;
            }
#endif
            const bool hot_job = e < hot;
            const uint32_t wire = tep::fmt_of(info[gate ? 69 : 70]);
            const uint32_t fmt = wire == 2 ? 2u : 4u, pitch = tep::pitch_of(fmt);
            const uint32_t cb = fmt == 2 ? tep::CB_H2B : tep::CB_H4B;
            const bool valid = tep::hot_valid<gate>(info);
            if constexpr (!gate) {
                const uint32_t window = info[14];
                cb_reserve_back(tep::CB_X, xt);
                if (resident[window_slot] != window) {
#if EXPERT_L1_MID
                    const uint32_t dst = get_write_ptr(tep::CB_X);
#if defined(EP_W4) && (EP_W4 & 16)
                    tep::read_window<1>(get_arg_val<uint32_t>(8), window, dst, worker);
#else
                    for (uint32_t t=0; t<36; ++t) {
                        const uint32_t s = (worker+t)%36;
                        noc_async_read_one_packet(tep::mid_addr(get_arg_val<uint32_t>(8),window,s),
                                                  dst+s*m*128,m*128);
                    }
#endif
#if defined(EP_FAST) && (EP_FAST & 8)
                    // The first stripe's weights are read while the first window is on its way.
                    if (pre_job == 0xffffffffu && hot_job) {
                        read_stripe(info, first, 0, G::ops);
                        pre_job = e;
                        pre_stripe = first;
                        pre_ops = G::ops;
                    }
#endif
                    noc_async_read_barrier();
#else
                    read_mid(x,window,info[15],get_write_ptr(tep::CB_X),staging);
#endif
                    resident[window_slot] = window;
                }
                window_slot ^= 1;
                cb_push_back(tep::CB_X,xt);
            }
            for (uint32_t stripe=first; stripe<RAPIDTT_STRIPES; stripe+=RAPIDTT_WORKERS) {
                bool ok = valid;
#if defined(EP_FAST) && (EP_FAST & 10)
                if (e == pre_job && stripe == pre_stripe) {             // read ahead
                    if (pre_ops < G::ops) read_stripe(info, stripe, pre_ops, G::ops);
                } else
#endif
#if EXPERT_WARM
                if (hot_job && wire==1) {
                    for (uint32_t op=0; op<G::ops; ++op)
#if defined(EP_FAST) && (EP_FAST & 2097152)
                        tep::warm<blocks,1>(xa,stripe,info[gate ? op : 2],valid,lut_buf+op*1024u,lut_base[op]);
#else
                        tep::warm<blocks,1>(xa,stripe,info[gate ? op : 2],valid);
#endif
                } else
#endif
                if (hot_job) {
                    for (uint32_t op=0; op<G::ops; ++op) {
                        const auto weight = TensorAccessor(xa,info[gate ? op : 2],pitch);
                        tep::read_native<blocks,1>(weight,stripe,cb,pitch,valid);
                    }
                }
#if EXPERT_COLD
                else {
                    if (wire==1) {
                        for (uint32_t op=0; op<G::ops; ++op) {
                            const uint32_t target = info[78] && !(info[78]&63) ? info[gate ? 72+op : 79] : 0;
                            tep::decode<blocks>(xa,stripe,target);
                        }
                    }
                    cb_wait_front(tep::CB_VALID,1);
                    invalidate_l1_cache();
                    ok = *reinterpret_cast<const volatile uint32_t*>(get_read_ptr(tep::CB_VALID));
                    cb_pop_front(tep::CB_VALID,1);
                }
#endif
                // CB16 has two entries. Fetch n+1 before waiting on PACK n.
                if (pending) commit(pending,prev,prev_ok);
                pending = info;
                prev = stripe;
                prev_ok = ok;
            }
        }
        if (pending) commit(pending,prev,prev_ok);
#if defined(EP_FAST) && (EP_FAST & 4)
        noc_async_write_barrier();
#endif
#ifdef EP_EARLY
        if (!released) publish(0);
        publish(1);
#endif
#endif
        cb_push_back(tep::CB_STAGE, RAPIDTT_STAGE_PAGES);
        cb_wait_front(tep::CB_STAGE, RAPIDTT_STAGE_PAGES);
        cb_pop_front(tep::CB_STAGE, RAPIDTT_STAGE_PAGES);
        cb_pop_front(meta_cb, slots);
    }
#ifdef EP_SOON
    // d_call records publication for an early read. Keep the actual issue time as first.
#endif
}
