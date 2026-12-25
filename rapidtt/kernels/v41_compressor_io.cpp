#include "v41_graph.hpp"
#ifdef HOT_GAMMA
#include "v41_l1_gammas.hpp"
#endif
#include "v41_compressor.hpp"
#ifdef RAPIDTT_PAGED_KV
#include "v41_kv_pages.hpp"
#endif


inline void copy_u32_4x(uint32_t dst, uint32_t src, uint32_t words) {
    auto* d = reinterpret_cast<uint32_t*>(dst);
    const auto* s = reinterpret_cast<const uint32_t*>(src);
    for (uint32_t i = 0u; i < words; i += 4u) {
        const uint32_t a0 = s[i], a1 = s[i + 1u], a2 = s[i + 2u], a3 = s[i + 3u];
        d[i] = a0; d[i + 1u] = a1; d[i + 2u] = a2; d[i + 3u] = a3;
    }
}

void kernel_main() {
    using namespace dsa_entry;
    constexpr uint32_t bytes = width*4;
    const uint32_t first_row = graph_first();
    const uint32_t total_rows = graph_tasks();
    const uint32_t stride = graph_stride();

    if constexpr (!GRAPH_SIDE) {
        const auto ctrl = graph_mem(0, 1024);
        constexpr uint32_t norm_idx = batched_panels ? 1u : 2u;
#ifdef HOT_GAMMA
        const auto norm = hot_page<5120>(graph_arg(norm_idx));
#else
        const auto norm = graph_mem(norm_idx, bytes).get_noc_addr(0);
#endif
#ifdef RAPIDTT_PAGED_KV
#if RAPIDTT_DSA_COMPRESS_WIDTH == 512
        static_assert(RAPIDTT_PT_TENSOR_IDX == (batched_panels ? (gated ? 6u : 4u) + batched_panels
                                                               : (gated ? 7u : 5u)), "batched compress table index");
        constexpr uint32_t slots_idx = RAPIDTT_PT_TENSOR_IDX + 1u;
        const auto pt_mem = graph_mem(RAPIDTT_PT_TENSOR_IDX, 1024);
#ifdef RAPIDTT_DSA_PANELS
        uint32_t cached_slot = dsa_paged::INVALID;
        auto record_page = [&](uint32_t slot, uint32_t index) -> uint32_t {
            const auto* pt = dsa_paged::pt_cached(pt_mem, slot, get_write_ptr(12), cached_slot);
            const uint32_t pg = dsa_paged::pt_page(pt, index);
            return pg == dsa_paged::INVALID ? 0u : dsa_paged::pt_key_row(pg, index) + 1u;
        };
#endif
#else
        constexpr uint32_t slots_idx = 4u;
#endif
#else
        constexpr uint32_t slots_idx = batched_panels
            ? (gated ? (6u + batched_panels) : (latent ? (4u + batched_panels) : (3u + batched_panels)))
            : (gated ? 7u : (latent ? 5u : 4u));
#endif
        const uint32_t slots = graph_arg(slots_idx);
        const uint32_t gate_off = gated ? graph_arg(slots_idx + 1u) : 0u;

        if constexpr (batched_panels && gated) {
            // Rows in pairs (2p, 2p+1), 256 tasks: a core has the record of the even row and the scales in L1 already when it comes to the odd one. If the two
            // do not belong together (another slot or position), the odd row reads for itself. The controls of both come with the first read.
            const uint32_t total_rows_all = total_rows * 2u;
            const auto partial = graph_mem(4u, 4096);
            const auto carry_blk = graph_mem(5u, 4096);
            uint32_t iter = 0u;
            bool issued_write = false;
            auto handle_row_carry = [&](uint32_t row, uint32_t panel, uint32_t base, uint32_t s8,
                                        uint32_t pos, uint32_t slot, uint32_t index, bool pre_nm_valid) {
                const uint32_t carry = slot * 17u + index % 17u;
#ifdef RAPIDTT_PAGED_KV
                noc_async_write(base, carry_blk.get_noc_addr(panel * 24u + index % 17u), 4096);
#else
                noc_async_write(base, carry_blk.get_noc_addr(panel * 24u + carry), 4096);
#endif
                bool is_final_carry = true;
                if (row + 34u < total_rows_all) {
                    if (!pre_nm_valid) {
                        noc_async_read(ctrl.get_noc_addr(row + 34u), s8, 64);
                        noc_async_read_barrier();
                    }
                    const auto* nm = reinterpret_cast<const volatile uint32_t*>(s8);
                    if (nm[0] == pos + 34u && nm[1] == slot && nm[0] < RAPIDTT_ATTN_CONTEXT) {
                        is_final_carry = false;
                    }
                }
                if (is_final_carry) {
                    noc_async_write(base, partial.get_noc_addr(carry), 4096);
                }
                issued_write = true;
            };
            auto handle_publish_fallback = [&](uint32_t row, uint32_t panel, const auto& src,
                                               uint32_t base, uint32_t s8, uint32_t pos, uint32_t slot,
                                               uint32_t index, uint32_t prev_plus1) {
                const uint32_t carry = slot * 17u + index % 17u;
                if (prev_plus1) {
                    const uint32_t prev = prev_plus1 - 1u;
                    noc_async_read(src.get_noc_addr(prev), base + 4096u, bytes);
                    noc_async_read(src.get_noc_addr(prev + gate_off), base + 4096u + bytes, bytes);
                } else {
                    bool from_prev_panel = false;
                    if (panel > 0u) {
                        noc_async_read(ctrl.get_noc_addr(row - 1u), s8, 64);
                        noc_async_read_barrier();
                        const auto* pm = reinterpret_cast<const volatile uint32_t*>(s8);
                        from_prev_panel = (pm[0] + 1u == pos && pm[1] == slot);
                    }
                    if (from_prev_panel) {
                        const auto psrc = graph_mem(6u + panel - 1u, bytes);
                        noc_async_read(psrc.get_noc_addr(31u), base + 4096u, bytes);
                        noc_async_read(psrc.get_noc_addr(31u + gate_off), base + 4096u + bytes, bytes);
                    } else {
                        if (issued_write) noc_async_write_barrier();
                        noc_async_read(partial.get_noc_addr(carry), base + 4096u, 4096);
                    }
                }
                noc_async_read_barrier();
            };

            // Read norm (2 KB) once per core into CB 10 -> TRISC copy_tile(10, 0, 3).
            cb_reserve_back(10, 1);
            const uint32_t norm_l1 = get_write_ptr(10);
            noc_async_read(norm, norm_l1, bytes);
            noc_async_read_barrier();
            cb_push_back(10, 1);

            for (uint32_t p = first_row; p < total_rows; p += stride) {
                const uint32_t even = 2u * p;
                const uint32_t odd  = even + 1u;
                const uint32_t panel = p >> 4u;
                const uint32_t lrow_e = (p & 15u) << 1u;
                const uint32_t lrow_o = lrow_e + 1u;
                const auto src = graph_mem(6u + panel, bytes);

                if (iter >= 2u && issued_write) noc_async_writes_flushed();
                cb_reserve_back(0, 2u * tiles);
                cb_reserve_back(8, 2);
                const uint32_t base_e = get_write_ptr(0);
                const uint32_t base_o = base_e + tiles * 4096u;
                const uint32_t s8_e = get_write_ptr(8);
                const uint32_t s8_o = s8_e + 64u;
                auto* buf_e = reinterpret_cast<volatile uint32_t*>(base_e);
                auto* buf_o = reinterpret_cast<volatile uint32_t*>(base_o);
                auto* meta_e = buf_e + meta_at;
                auto* meta_o = buf_o + meta_at;

                noc_async_read(ctrl.get_noc_addr(even), base_e + meta_at * 4u, 1024);
                noc_async_read(src.get_noc_addr(lrow_e), base_e, bytes);
                noc_async_read(src.get_noc_addr(lrow_e + gate_off), base_e + bytes, bytes);
                noc_async_read(ctrl.get_noc_addr(odd), base_o + meta_at * 4u, 1024);
                noc_async_read(src.get_noc_addr(lrow_o), base_o, bytes);
                noc_async_read(src.get_noc_addr(lrow_o + gate_off), base_o + bytes, bytes);
                const bool have_nm_e = (even + 34u < total_rows_all);
                if (have_nm_e) {
                    noc_async_read(ctrl.get_noc_addr(even + 34u), s8_e, 64);
                }
                noc_async_read_barrier();

#ifdef RAPIDTT_PAGED_KV
                dsa_paged::invalidate();
#endif
                const uint32_t pos_e = meta_e[0], slot_e = meta_e[1], prev_e = meta_e[2];
                const bool valid_e = pos_e < RAPIDTT_ATTN_CONTEXT && slot_e < slots;
                const uint32_t index_e = pos_e / 2u;
                const bool publish_e = valid_e && (pos_e & 1u);
                if (publish_e) {
                    handle_publish_fallback(even, panel, src, base_e, s8_e, pos_e, slot_e, index_e, prev_e);
                } else if (valid_e) {
                    handle_row_carry(even, panel, base_e, s8_e, pos_e, slot_e, index_e, have_nm_e);
                }

                const uint32_t pos_o = meta_o[0], slot_o = meta_o[1], prev_o = meta_o[2];
                const bool valid_o = pos_o < RAPIDTT_ATTN_CONTEXT && slot_o < slots;
                const uint32_t index_o = pos_o / 2u;
                const bool publish_o = valid_o && (pos_o & 1u);
                if (publish_o) {
                    if (prev_o == lrow_e + 1u && valid_e && pos_e + 1u == pos_o && slot_e == slot_o) {
                        copy_u32_4x(base_o + 4096u, base_e, 1024u);
                    } else {
                        handle_publish_fallback(odd, panel, src, base_o, s8_o, pos_o, slot_o, index_o, prev_o);
                    }
                } else if (valid_o) {
                    handle_row_carry(odd, panel, base_o, s8_o, pos_o, slot_o, index_o, false);
                }

                interleave(buf_e + phase_at, meta_e + 144u);
                interleave(buf_o + phase_at, meta_o + 144u);
#if defined(RAPIDTT_PAGED_KV) && defined(RAPIDTT_DSA_PANELS)
                const uint32_t page_e = publish_e ? record_page(slot_e, index_e) : 0u;
                const uint32_t page_o = publish_o ? record_page(slot_o, index_o) : 0u;
#else
                const uint32_t page_e = publish_e ? slot_e * capacity + index_e + 1u : 0u;
                const uint32_t page_o = publish_o ? slot_o * capacity + index_o + 1u : 0u;
#endif
                meta_e[0] = page_e;
                meta_o[0] = page_o;
                *reinterpret_cast<volatile uint32_t*>(s8_e) = page_e;
                *reinterpret_cast<volatile uint32_t*>(s8_o) = page_o;
                asm volatile("" ::: "memory");
                settle(s8_o);
                cb_push_back(0, 2u * tiles);
                cb_push_back(8, 2);
                ++iter;
            }
            if (issued_write) noc_async_write_barrier();
        } else if constexpr (batched_panels && !latent) {
            // Two tasks are read ahead. The scales come once per core into CB 10.
            cb_reserve_back(10, 1);
            const uint32_t norm_l1 = get_write_ptr(10);
            noc_async_read(norm, norm_l1, bytes);
            bool norm_pushed = false;
            uint32_t row = first_row;
            while (row < total_rows) {
                uint32_t n = 0u;
                while (n < 2u && row + n * stride < total_rows) ++n;
                cb_reserve_back(0, n);
                cb_reserve_back(8, n);
                const uint32_t b0 = get_write_ptr(0);
                const uint32_t s8_0 = get_write_ptr(8);
                for (uint32_t i = 0u; i < n; ++i) {
                    const uint32_t r = row + i * stride;
                    const uint32_t p = r >> 5u, l = r & 31u;
                    const auto src = graph_mem(3u + p, bytes);
                    const uint32_t bi = b0 + i * 4096u;
                    noc_async_read(ctrl.get_noc_addr(r), bi + meta_at * 4u, 1024);
                    noc_async_read(src.get_noc_addr(l), bi, bytes);
                }
                noc_async_read_barrier();
                if (!norm_pushed) {
                    cb_push_back(10, 1);
                    norm_pushed = true;
                }
                for (uint32_t i = 0u; i < n; ++i) {
                    auto* buf = reinterpret_cast<volatile uint32_t*>(b0 + i * 4096u);
                    auto* meta = buf + meta_at;
                    const uint32_t pos = meta[0], slot = meta[1];
                    const bool valid = pos < RAPIDTT_ATTN_CONTEXT && slot < slots;
                    const uint32_t index = paired ? pos / 2u : pos;
                    const bool publish = valid && (!paired || (pos & 1u));
                    interleave(buf + phase_at, meta + (paired ? 144u : 80u));
#ifdef RAPIDTT_KEY_RING
                    static_assert(!latent && RAPIDTT_KEY_RING >= 64 && !(RAPIDTT_KEY_RING & (RAPIDTT_KEY_RING - 1)));
                    const uint32_t page = publish ? slot * RAPIDTT_KEY_RING + (index & (RAPIDTT_KEY_RING - 1u)) + 1u : 0u;
#else
                    const uint32_t page = publish ? slot * capacity + index + 1u : 0u;
#endif
                    meta[0] = page;
                    *reinterpret_cast<volatile uint32_t*>(s8_0 + i * 64u) = page;
                }
                asm volatile("" ::: "memory");
                settle(s8_0);
                cb_push_back(0, n);
                cb_push_back(8, n);
                row += n * stride;
            }
        } else for (uint32_t row = first_row; row < total_rows; row += stride) {
            const uint32_t panel = batched_panels ? (row >> 5u) : 0u;
            const uint32_t lrow  = batched_panels ? (row & 31u) : row;
            const uint32_t src_idx = batched_panels
                ? (gated ? (6u + panel) : (latent ? (4u + panel) : (3u + panel)))
                : 1u;
            const auto src = graph_mem(src_idx, bytes);

            cb_reserve_back(0, tiles);
            cb_reserve_back(8, 1);
            const uint32_t base = get_write_ptr(0);
            const uint32_t s8 = get_write_ptr(8);
            auto* buf = reinterpret_cast<volatile uint32_t*>(base);
            auto* meta = buf + meta_at;
            noc_async_read(ctrl.get_noc_addr(row), base + meta_at * 4u, 1024);
            noc_async_read(src.get_noc_addr(lrow), base, bytes);
            noc_async_read(norm, base + gamma_at * 4u, bytes);
            if constexpr (gated) {
                if constexpr (batched_panels) {
                    noc_async_read(src.get_noc_addr(lrow + gate_off), base + bytes, bytes);
                } else {
                    noc_async_read(graph_mem(5, bytes).get_noc_addr(row + gate_off), base + bytes, bytes);
                }
            }
            noc_async_read_barrier();
#ifdef RAPIDTT_PAGED_KV
            dsa_paged::invalidate();
#endif
            const uint32_t pos = meta[0], slot = meta[1];
#ifdef RAPIDTT_SLOT_CONTEXT
            // The positions of a slot end at RAPIDTT_SLOT_CONTEXT: a later row would reach the records of the next slot.
            const bool valid = pos < RAPIDTT_SLOT_CONTEXT && slot < slots;
#else
            const bool valid = pos < RAPIDTT_ATTN_CONTEXT && slot < slots;
#endif
            const uint32_t index = paired ? pos / 2u : pos;
            const bool publish = valid && (!paired || (pos & 1u));
            if constexpr (gated) {
                const auto partial = graph_mem(batched_panels ? 4u : 6u, 4096);
                const uint32_t carry = slot * 17u + index % 17u;
                if (publish) {
                    if (meta[2]) {
                        const uint32_t prev = meta[2] - 1u;
                        noc_async_read(src.get_noc_addr(prev), base + 4096u, bytes);
                        if constexpr (batched_panels) {
                            noc_async_read(src.get_noc_addr(prev + gate_off), base + 4096u + bytes, bytes);
                        } else {
                            noc_async_read(graph_mem(5, bytes).get_noc_addr(prev + gate_off), base + 4096u + bytes, bytes);
                        }
                    } else if constexpr (batched_panels) {
                        bool from_prev_panel = false;
                        if (panel > 0u) {
                            noc_async_read(ctrl.get_noc_addr(row - 1u), s8, 64);
                            noc_async_read_barrier();
                            const auto* pm = reinterpret_cast<const volatile uint32_t*>(s8);
                            from_prev_panel = (pm[0] + 1u == pos && pm[1] == slot);
                        }
                        if (from_prev_panel) {
                            const auto psrc = graph_mem(6u + panel - 1u, bytes);
                            noc_async_read(psrc.get_noc_addr(31u), base + 4096u, bytes);
                            noc_async_read(psrc.get_noc_addr(31u + gate_off), base + 4096u + bytes, bytes);
                        } else {
                            noc_async_read(partial.get_noc_addr(carry), base + 4096u, 4096);
                        }
                    } else {
                        noc_async_read(partial.get_noc_addr(carry), base + 4096u, 4096);
                    }
                    noc_async_read_barrier();
                } else if (valid) {
                    if constexpr (batched_panels) {
                        // Emit directly to this panel's 24-row bank-aligned slice of pf.carry.blk.
                        const auto carry_blk = graph_mem(5u, 4096);
#ifdef RAPIDTT_PAGED_KV
                        noc_async_write(base, carry_blk.get_noc_addr(panel * 24u + index % 17u), 4096);
#else
                        noc_async_write(base, carry_blk.get_noc_addr(panel * 24u + carry), 4096);
#endif
                        // Race-free attn.partial write: only the final writer to carry=index%17
                        // in this block (no valid matching even row at row + 34) updates partial.
                        bool is_final_carry = true;
                        if (row + 34u < total_rows) {
                            noc_async_read(ctrl.get_noc_addr(row + 34u), s8, 64);
                            noc_async_read_barrier();
                            const auto* nm = reinterpret_cast<const volatile uint32_t*>(s8);
                            if (nm[0] == pos + 34u && nm[1] == slot && nm[0] < RAPIDTT_ATTN_CONTEXT) {
                                is_final_carry = false;
                            }
                        }
                        if (is_final_carry) {
                            noc_async_write(base, partial.get_noc_addr(carry), 4096);
                        }
                        noc_async_write_barrier();
                    } else {
                        noc_async_write(base, partial.get_noc_addr(carry), 4096);
                        noc_async_write_barrier();
                    }
                }
            }
            interleave(buf + phase_at, meta + (paired ? 144u : 80u));
#ifdef RAPIDTT_KEY_RING
            // The FP32 keys go to a ring. Only the refresh of the tiles reads them, and only rows below the visible count.
            static_assert(!latent && RAPIDTT_KEY_RING >= 64 && !(RAPIDTT_KEY_RING & (RAPIDTT_KEY_RING - 1)));
            const uint32_t page = publish ? slot * RAPIDTT_KEY_RING + (index & (RAPIDTT_KEY_RING - 1u)) + 1u : 0u;
#elif defined(RAPIDTT_PAGED_KV) && defined(RAPIDTT_DSA_PANELS)
            const uint32_t page = publish ? record_page(slot, index) : 0u;
#elif defined(RAPIDTT_PAGED_KV)
            // CB8 is reserved but empty until the page handoff below. All live
            // control/phase words are in CB0. The lookup drains before reuse.
            const uint32_t pg = publish ? dsa_paged::pt_lookup_one(
                pt_mem, slot, index >> dsa_paged::PAGE_SHIFT, s8) : dsa_paged::INVALID;
            const uint32_t page = pg < RAPIDTT_KV_PHYS_PAGES ? dsa_paged::pt_key_row(pg, index) + 1u : 0u;
#elif defined(RAPIDTT_SLOT_CONTEXT)
            // Slot k has the entries [k*stride, (k+1)*stride) of the plane of records (stride = S/ratio).
            constexpr uint32_t stride = uint32_t(uint64_t(RAPIDTT_SLOT_CONTEXT) * capacity / RAPIDTT_ATTN_CONTEXT);
            const uint32_t page = publish ? slot * stride + index + 1u : 0u;
#else
            const uint32_t page = publish ? slot * capacity + index + 1u : 0u;
#endif
            meta[0] = page;
            *reinterpret_cast<volatile uint32_t*>(s8) = page;
            settle(s8);
            cb_push_back(0, tiles);
            cb_push_back(8, 1);
        }
    } else {
#ifdef RAPIDTT_KVFMT
        constexpr uint32_t stored = latent ? 384u : bytes;
#else
        constexpr uint32_t stored = bytes;
#endif
        constexpr uint32_t cache_idx = batched_panels ? 2u : 3u;
        constexpr uint32_t norm_out_idx = batched_panels ? 3u : 4u;
        const auto cache = graph_mem(cache_idx, stored);
        const auto norm_out = graph_mem(norm_out_idx, bytes);

        bool issued_brisc_write = false;
        const uint32_t row_step = (batched_panels && gated) ? (2u * stride) : stride;
        const uint32_t row_start = (batched_panels && gated) ? (2u * first_row) : first_row;
        const uint32_t row_end = (batched_panels && gated) ? (2u * total_rows) : total_rows;
        const uint32_t sub_cnt = (batched_panels && gated) ? 2u : 1u;
        for (uint32_t rbase = row_start; rbase < row_end; rbase += row_step) {
            for (uint32_t sub = 0u; sub < sub_cnt; ++sub) {
                const uint32_t row = rbase + sub;
                cb_wait_front(8, 1);
#ifdef RAPIDTT_PAGED_KV
                dsa_paged::invalidate();
#endif
                const uint32_t page = *reinterpret_cast<const volatile uint32_t*>(get_read_ptr(8));
                cb_pop_front(8, 1);
                cb_wait_front(16, 1);
                const uint32_t out = get_read_ptr(16);
                if constexpr (latent) {
                    noc_async_write(out, norm_out.get_noc_addr(row), bytes);
                    issued_brisc_write = true;
#ifdef RAPIDTT_KVFMT
                    cb_wait_front(17, 1);
                    cb_wait_front(18, 1);
                    if (page) {
                        noc_async_write(get_read_ptr(17), cache.get_noc_addr(page - 1u), 256);
                        noc_async_write(get_read_ptr(18) + 128u, cache.get_noc_addr(page - 1u, 256), 128);
                    }
                    if constexpr (batched_panels) noc_async_writes_flushed();
                    else noc_async_write_barrier();
                    cb_pop_front(17, 1);
                    cb_pop_front(18, 1);
#else
                    if (page) {
                        noc_async_write(out, cache.get_noc_addr(page - 1u), bytes - 256u);
                        noc_async_write(out + bytes, cache.get_noc_addr(page - 1u, bytes - 256u), 256);
                    }
                    if constexpr (batched_panels) noc_async_writes_flushed();
                    else noc_async_write_barrier();
#endif
                } else {
                    if (page) {
                        noc_async_write(out, cache.get_noc_addr(page - 1u), stored);
                        issued_brisc_write = true;
                        if constexpr (batched_panels) noc_async_writes_flushed();
                        else noc_async_write_barrier();
                    }
                }
                cb_pop_front(16, 1);
            }
        }
        if constexpr (batched_panels) {
            if (issued_brisc_write) noc_async_write_barrier();
        }
    }
}
