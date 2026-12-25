#include "v41_chunk_io_fence.hpp"
#include "v41_attention_slab.hpp"
#include "v41_input_cast.hpp"
// The attention into the streams of 512 rows, and the input of the experts. One data mover reads on NoC 0, the other one writes on NoC 1.
// - Two of the four streams at a time: so neither the reads (14 at most) nor the writes (15) fill the 16 places of a NoC's queue.
// - Between two rows only the streams are waited for, which are ready first. The reads of the next row start without waiting for the norm of this one.
// - 13 or 14 cores for each bank, with at most 5 rows for a core.
namespace v41_chunk_attention_add {
constexpr uint32_t cb_in = 0, cb_sums = 1, cb_row = 2, cb_stage = 3, cb_gamma = 5;
constexpr uint32_t cb_x_in = 6, cb_gamma_t = 7;
constexpr uint32_t cb_out = 16, cb_bf = 17, cb_x = 18, cb_act = 19, cb_sq = 20;
constexpr uint32_t strips = 16, bytes = 1280, sums = 320, width = 5120, band_bytes = 256, batch = 2;
constexpr uint32_t in_tiles = 2, gates_band = 25, coeff_band = 26;
constexpr uint32_t in_bytes = in_tiles * 4096;

struct FastDram {
    static_assert(NUM_DRAM_BANKS == 8);
    uint64_t base[8];
    uint32_t stride8;
    template<typename Acc>
    inline void init(const Acc& acc) {
        for (uint32_t b = 0; b < 8; ++b) base[b] = acc.get_noc_addr(b, 0);
        stride8 = static_cast<uint32_t>(acc.get_noc_addr(8, 0) - base[0]);
    }
    inline uint64_t at(uint32_t page, uint32_t rem) const {
        return base[page & 7u] + (page >> 3) * stride8 + rem;
    }
};

inline void paged_read(const FastDram& fd, uint32_t off, uint32_t dst, uint32_t n) {
    while (n) {
        const uint32_t o = off & 2047u;
        const uint32_t m = (2048u - o < n) ? (2048u - o) : n;
        noc_async_read_one_packet(fd.at(off >> 11, o), dst, m);
        off += m; dst += m; n -= m;
    }
}
}  // namespace v41_chunk_attention_add

void kernel_main() {
    using namespace v41_chunk_attention_add;
    static_assert(noc_index == GRAPH_SIDE);
    const uint32_t me = graph_first();
    const uint32_t box = graph_arg(14), row0 = graph_arg(15), rows = graph_arg(16);
    const uint32_t j0 = graph_arg(18), n_rows = graph_arg(19);
    const uint32_t bank_id = graph_arg(20);

    auto row_j = [&](uint32_t k) -> uint32_t {
        return ((j0 + k) << 3) + bank_id;
    };

#if !GRAPH_SIDE
    const uint32_t gamma_ptr = get_write_ptr(cb_gamma);
    {
        pcast::Cast<11, 10> G{box + 1040u, 0u, 0u, me};
        if (G.root()) {
            const uint64_t ga = graph_mem(7, width * 4).get_noc_addr(0);
            noc_async_read_one_packet(ga, gamma_ptr, 8192u);
            noc_async_read_one_packet(ga + 8192u, gamma_ptr + 8192u, 8192u);
            noc_async_read_one_packet(ga + 16384u, gamma_ptr + 16384u, 4096u);
            noc_async_read_barrier();
            G.wait_peers();
            G.publish(gamma_ptr, width * 4);
        } else {
            G.announce();
            G.collect();
        }
    }
    if (!n_rows) return;

    cb_reserve_back(cb_gamma_t, 8);
    {
        const uint32_t gt = get_write_ptr(cb_gamma_t);
        for (uint32_t p = 0; p < 8; ++p)
            noc_async_read_one_packet(get_noc_addr(gamma_ptr + p * 2560u), gt + p * 4096u, 2560u);
        noc_async_read_barrier();
    }
    cb_push_back(cb_gamma_t, 8);

    FastDram h_fd, gate_fd, x_fd, sumsq_fd;
    h_fd.init(graph_mem(0, 4 * width * 4));
    gate_fd.init(graph_mem(2, 128));
    x_fd.init(graph_mem(3, width * 4));
    sumsq_fd.init(graph_mem(5, 256));
    const uint32_t slab = graph_arg(8);
    const uint32_t stage = get_write_ptr(cb_stage);
    const uint32_t coeff = stage + 3584u;
    FastDram y_fd;
    y_fd.init(graph_mem(1, width * 4));

    // Schedule previous-row drain across s0 = 0,2,4,6,8,10,12,14:
    //   - cb_bf: 2 strips every s0 (16 strips total; already ready before Normalize)
    //   - cb_x [+ cb_act]: 0 strips at s0=0,2 (no k->k+1 bubble), then [2,2,4,4,2,2] at s0=4..14 (16 total)
    //   - cb_sq: at s0=14.
    static constexpr uint8_t x_cnt[8] = {0, 0, 2, 2, 4, 4, 2, 2};
    static constexpr uint8_t x_off[8] = {0, 0, 0, 2, 4, 8, 12, 14};

    auto issue_prev_drain = [&](uint32_t prev_j, uint32_t prev_r, uint32_t s0) {
        const uint32_t idx = s0 >> 1;
        const uint32_t xc = x_cnt[idx], xo = x_off[idx];
        cb_wait_front(cb_bf, 4);
        const uint32_t q_base = get_read_ptr(cb_bf);
        for (uint32_t b = 0; b < 2; ++b) {
            const uint32_t s = s0 + b;
            {
                const uint32_t q = q_base + b * 4096u;
                for (uint32_t i = 0; i < 4; ++i) {
                    const uint32_t g0 = i * width + s * 320, t = g0 >> 9, o = g0 & 511u;
                    const uint32_t n1 = 512u - o < 320u ? 512u - o : 320u;
                    noc_async_write_one_packet(q + i * 640, dsa_l1::at(slab, 0, t * rows + prev_j, 1024) + o * 2, n1 * 2);
                    if (n1 < 320u)
                        noc_async_write_one_packet(q + i * 640 + n1 * 2, dsa_l1::at(slab, 0, (t + 1) * rows + prev_j, 1024), (320u - n1) * 2);
                }
            }
        }
        if (xc) {
            cb_wait_front(cb_x, xc);
            const uint32_t x_base = get_read_ptr(cb_x);
            for (uint32_t b = 0; b < xc; ++b) {
                const uint32_t xs = xo + b;
                noc_async_write_one_packet(x_base + b * 4096u, x_fd.at(prev_r, xs * bytes), bytes);
            }
        }
        if (s0 == 14u) {
            cb_wait_front(cb_sq, 1);
            invalidate_l1_cache();
            const auto* src = reinterpret_cast<const volatile uint32_t*>(get_read_ptr(cb_sq));
            auto* dst = reinterpret_cast<volatile uint32_t*>(stage + 3072u);
            for (uint32_t l = 0; l < 32; ++l) dst[l] = src[192 + 2 * l];
            dst[32] = src[0];
            noc_async_write_one_packet(stage + 3072u, sumsq_fd.at(prev_r, 0), 256);
        }
    };

    auto finish_prev_drain = [&](uint32_t s0) {
        const uint32_t xc = x_cnt[s0 >> 1];
        noc_async_writes_flushed();
        cb_pop_front(cb_bf, 4);
        if (xc) {
            cb_pop_front(cb_x, xc);
        }
        if (s0 == 14u) cb_pop_front(cb_sq, 1);
    };

    uint32_t prev_j = 0, prev_r = 0;
    for (uint32_t k = 0; k < n_rows; ++k) {
        const uint32_t j = row_j(k), r = row0 + j;
        uint32_t graw[32];
        for (uint32_t s0 = 0; s0 < strips; s0 += batch) {
            if (k > 0) issue_prev_drain(prev_j, prev_r, s0);
            cb_reserve_back(cb_in, in_tiles * batch);
            const uint32_t t0 = get_write_ptr(cb_in);
            if (s0 == 0) noc_async_read_one_packet(gate_fd.at(r, 0), coeff, 128);
            for (uint32_t b = 0; b < batch; ++b) {
                const uint32_t s = s0 + b, t = t0 + b * in_bytes;
                for (uint32_t i = 0; i < 4; ++i)
                    noc_async_read_one_packet(h_fd.at(r, i * width * 4 + s * bytes), t + i * bytes, bytes);
                noc_async_read_one_packet(y_fd.at(r, s * bytes), t + 4 * bytes, bytes);
            }
            noc_async_read_barrier();
            if (k > 0) finish_prev_drain(s0);
            if (s0 == 0) {
                invalidate_l1_cache();
                const auto* src = reinterpret_cast<const volatile uint32_t*>(coeff);
                for (uint32_t i = 0; i < 32; ++i) graw[i] = src[i];
            }
            for (uint32_t b = 0; b < batch; ++b) {
                const uint32_t t = t0 + b * in_bytes;
                auto* raw = reinterpret_cast<volatile uint32_t*>(t + coeff_band * band_bytes);
                for (uint32_t i = 0; i < 32; ++i) raw[i] = graw[i];
                auto* dst = reinterpret_cast<volatile uint32_t*>(t + gates_band * band_bytes);
                for (uint32_t kk = 0; kk < 6; ++kk)
                    for (uint32_t i = 0; i < 4; ++i) dst[16 * i + 2 * kk] = graw[4 * kk + i];
            }
            cb_push_back(cb_in, in_tiles * batch);
        }
        prev_j = j; prev_r = r;
    }
    for (uint32_t s0 = 0; s0 < strips; s0 += batch) {
        issue_prev_drain(prev_j, prev_r, s0);
        finish_prev_drain(s0);
    }
    noc_async_write_barrier();
#else
    if (!n_rows) return;
    FastDram hmid_fd;
    hmid_fd.init(graph_mem(6, 4 * width * 4));

    for (uint32_t k = 0; k < n_rows; ++k) {
        const uint32_t r = row0 + row_j(k);
        cb_reserve_back(cb_row, 20);
        cb_reserve_back(cb_x_in, 8);
        cb_reserve_back(cb_sums, 2);
        const uint32_t rowbuf = get_write_ptr(cb_row);
        const uint32_t xin_base = get_write_ptr(cb_x_in);
        const uint32_t sum_base = get_write_ptr(cb_sums);

        for (uint32_t s0 = 0; s0 < strips; s0 += 2) {
            cb_wait_front(cb_out, 4);
            const uint32_t p_base = get_read_ptr(cb_out);
            const uint32_t x_tile = xin_base + (s0 >> 1) * 4096u;
            for (uint32_t b = 0; b < 2; ++b) {
                const uint32_t s = s0 + b, p = p_base + b * 8192u;
                for (uint32_t i = 0; i < 4; ++i) {
                    noc_async_read_one_packet(get_noc_addr(p + i * bytes), rowbuf + i * width * 4 + s * bytes, bytes);
                    noc_async_write_one_packet(p + i * bytes, hmid_fd.at(r, i * width * 4 + s * bytes), bytes);
                }
                noc_async_read_one_packet(get_noc_addr(p + 4 * bytes), x_tile + b * bytes, bytes);
                for (uint32_t i = 0; i < 5; ++i)
                    noc_async_read_one_packet(get_noc_addr(p + (25 + i) * band_bytes), sum_base + s * sums + 64 * i, 64);
            }
            noc_async_read_barrier();
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 4);
        }
        cb_push_back(cb_sums, 2);
        cb_push_back(cb_x_in, 8);
        cb_push_back(cb_row, 20);
    }
    noc_async_write_barrier();
#endif
}
