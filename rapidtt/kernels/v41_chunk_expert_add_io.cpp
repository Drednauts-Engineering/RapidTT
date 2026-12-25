#include "v41_chunk_io_fence.hpp"
#include "v41_attention_slab.hpp"
#include "v41_input_cast.hpp"
// The results of the experts into the streams of 512 rows, and the input of the next layer.
// - NCRISC (NoC 0) reads: the scales, which stay as 8 tiles, and four pages of the streams at a time.
// - BRISC (NoC 1) writes: the streams, what the gates read from L1, the normalized rows in both formats, and the sums of the squares.
namespace v41_chunk_attention_add {
constexpr uint32_t cb_in = 0, cb_sums = 1, cb_row = 2, cb_stage = 3, cb_gamma = 5;
constexpr uint32_t cb_x_in = 6, cb_gamma_t = 7;
constexpr uint32_t cb_out = 16, cb_bf = 17, cb_x = 18, cb_act = 19, cb_sq = 20;
constexpr uint32_t strips = 16, bytes = 1280, sums = 320, width = 5120, band_bytes = 256, batch = 4;
constexpr uint32_t in_tiles = 4, gates_band = 55, coeff_band = 56, meta_word = 4048;
constexpr uint32_t slots = 6;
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

    FastDram h_fd, gate_fd;
    h_fd.init(graph_mem(0, 4 * width * 4));
    gate_fd.init(graph_mem(2, 128));
    const uint32_t coeff = get_write_ptr(cb_stage) + 3584u;
    FastDram common_fd, reply_fd;
    common_fd.init(graph_mem(12, width * 4));
    reply_fd.init(graph_mem(13, 2048));

    for (uint32_t k = 0; k < n_rows; ++k) {
        const uint32_t j = row_j(k), r = row0 + j;
        uint32_t graw[32];
        for (uint32_t s0 = 0; s0 < strips; s0 += batch) {
            cb_reserve_back(cb_in, in_tiles * batch);
            const uint32_t t0 = get_write_ptr(cb_in);
            if (s0 == 0) noc_async_read_one_packet(gate_fd.at(r, 0), coeff, 128);
            for (uint32_t b = 0; b < batch; ++b) {
                const uint32_t s = s0 + b, t = t0 + b * in_bytes;
                for (uint32_t i = 0; i < 4; ++i)
                    noc_async_read_one_packet(h_fd.at(r, i * width * 4 + s * bytes), t + i * bytes, bytes);
                paged_read(reply_fd, r * width * 4 + s * bytes, t + 4 * bytes, bytes);
                noc_async_read_one_packet(common_fd.at(r, s * bytes), t + (4 + slots) * bytes, bytes);
            }
            noc_async_read_barrier();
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
                reinterpret_cast<volatile uint32_t*>(t)[meta_word] = 1u;
            }
            cb_push_back(cb_in, in_tiles * batch);
        }
    }
#else
    if (!n_rows) return;
    FastDram x_fd, sumsq_fd;
    x_fd.init(graph_mem(3, width * 4));
    sumsq_fd.init(graph_mem(5, 256));
    FastDram hout_fd, act_fd;
    hout_fd.init(graph_mem(0, 4 * width * 4));
#ifdef ROWS_ACT_PAGED
    act_fd.init(graph_mem(4, 2048));
#else
    act_fd.init(graph_mem(4, width * 2));
#endif
    const uint32_t slab = graph_arg(8);
    const uint32_t stage = get_write_ptr(cb_stage);

    for (uint32_t k = 0; k < n_rows; ++k) {
        const uint32_t j = row_j(k), r = row0 + j;
        cb_reserve_back(cb_row, 20);
        cb_reserve_back(cb_x_in, 8);
        cb_reserve_back(cb_sums, 2);
        const uint32_t rowbuf = get_write_ptr(cb_row);
        const uint32_t xin_base = get_write_ptr(cb_x_in);
        const uint32_t sum_base = get_write_ptr(cb_sums);

        for (uint32_t s0 = 0; s0 < strips; s0 += 2) {
            cb_wait_front(cb_out, (s0 + 2u) * 2u);
            cb_wait_front(cb_bf, (s0 + 2u) * 2u);
            const uint32_t p_base = get_read_ptr(cb_out) + s0 * 8192u;
            const uint32_t q_base = get_read_ptr(cb_bf) + s0 * 4096u;
            const uint32_t x_tile = xin_base + (s0 >> 1) * 4096u;
            for (uint32_t b = 0; b < 2; ++b) {
                const uint32_t s = s0 + b, p = p_base + b * 8192u, q = q_base + b * 4096u;
                for (uint32_t i = 0; i < 4; ++i) {
                    noc_async_read_one_packet(get_noc_addr(p + i * bytes), rowbuf + i * width * 4 + s * bytes, bytes);
                    noc_async_write_one_packet(p + i * bytes, hout_fd.at(r, i * width * 4 + s * bytes), bytes);
                }
                noc_async_read_one_packet(get_noc_addr(p + 4 * bytes), x_tile + b * bytes, bytes);
                for (uint32_t i = 0; i < 5; ++i)
                    noc_async_read_one_packet(get_noc_addr(p + (25 + i) * band_bytes), sum_base + s * sums + 64 * i, 64);
                for (uint32_t i = 0; i < 4; ++i) {
                    const uint32_t g0 = i * width + s * 320, t = g0 >> 9, o = g0 & 511u;
                    const uint32_t n1 = 512u - o < 320u ? 512u - o : 320u;
                    noc_async_write_one_packet(q + i * 640, dsa_l1::at(slab, 0, t * rows + j, 1024) + o * 2, n1 * 2);
                    if (n1 < 320u)
                        noc_async_write_one_packet(q + i * 640 + n1 * 2, dsa_l1::at(slab, 0, (t + 1) * rows + j, 1024), (320u - n1) * 2);
                }
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_sums, 2);
        cb_push_back(cb_x_in, 8);
        cb_push_back(cb_row, 20);
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 32);
        cb_pop_front(cb_bf, 32);

        // Take the normalized rows (cb_x, cb_act) and the sums of the squares (cb_sq).
        for (uint32_t s0 = 0; s0 < strips; s0 += 4) {
            cb_wait_front(cb_x, s0 + 4u);
            const uint32_t x_base = get_read_ptr(cb_x) + s0 * 4096u;
            cb_wait_front(cb_act, s0 + 4u);
            const uint32_t a_base = get_read_ptr(cb_act) + s0 * 2048u;
            for (uint32_t b = 0; b < 4; ++b) {
                const uint32_t s = s0 + b;
                noc_async_write_one_packet(x_base + b * 4096u, x_fd.at(r, s * bytes), bytes);
#ifdef ROWS_ACT_PAGED
                for (uint32_t off = r * width * 2 + s * 640u, src = a_base + b * 2048u, n = 640u; n;) {
                    const uint32_t o = off & 2047u, m = 2048u - o < n ? 2048u - o : n;
                    noc_async_write_one_packet(src, act_fd.at(off >> 11, o), m);
                    off += m; src += m; n -= m;
                }
#else
                noc_async_write_one_packet(a_base + b * 2048u, act_fd.at(r, s * 640u), 640u);
#endif
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_x, 16);
        cb_pop_front(cb_act, 16);
        cb_wait_front(cb_sq, 1);
        invalidate_l1_cache();
        const auto* src = reinterpret_cast<const volatile uint32_t*>(get_read_ptr(cb_sq));
        auto* dst = reinterpret_cast<volatile uint32_t*>(stage + 3072u);
        for (uint32_t l = 0; l < 32; ++l) dst[l] = src[192 + 2 * l];
        dst[32] = src[0];
        noc_async_write_one_packet(stage + 3072u, sumsq_fd.at(r, 0), 256);
        noc_async_writes_flushed();
        cb_pop_front(cb_sq, 1);
    }
    noc_async_write_barrier();
#endif
}
