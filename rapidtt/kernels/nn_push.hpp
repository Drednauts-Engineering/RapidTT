// On the DRISCs. Part of the request loop of TT-Metal's tensor_prefetcher.cpp (nn/push.py).
// A step's matrices, unlike its stops, are always the same. Keep the list above the three DMA buffers in the stage.
namespace push {
constexpr uint32_t base = get_compile_time_arg_val(0), space = get_compile_time_arg_val(1), chunk = 2*8704;
using Word = volatile tt_l1_ptr uint32_t;
inline Word* words(uint32_t address) { return reinterpret_cast<Word*>(address); }

// A split between two consecutive pieces can add only one part. The last twelve bytes stay free for a report to the host.
constexpr uint32_t most = 384, pieces_max = 512, limit = most+pieces_max-1;
constexpr uint32_t table = base+3*chunk, parts = table+most*32, report = parts+limit*12;
// For a Letter: itself, and what the host has said once: bytes of a page, pages in a bank (high half: bytes of exponents behind them), and the cores in order
constexpr uint32_t mail = report+12, mail_lines = 9, facts = mail+16*mail_lines, facts_words = 2+110;
static_assert(base >= 32*1024 && space <= 128*1024-base && mail % 16 == 0 && facts+4*facts_words <= base+space);

inline void note(uint32_t error, uint32_t value) {
    words(report)[2] = value;
    words(report)[1] = (my_x[0] << 24) | (my_y[0] << 16) | error;
}
[[noreturn]] __attribute__((noinline)) void stop(uint32_t error, uint32_t value) {
    note(error, value);
    for (;;) asm volatile("nop");                  // not even a socket write: the host reads this DRISC's own L1
}

struct Ring {
    uint32_t page, at, size, dst, n, sent, taken, remote, xy[8], index, first, left, next;

    void open(uint32_t config, uint32_t slab) {
        if (config < 32*1024 || config > base-64 || (config & 15) || words(config)[0] != 1) stop(3, config);
        experimental::PipeSenderCtx ctx;
        experimental::pipe_load_sender_ctx(ctx, config);
        page = config;
        at = 0;
        size = ctx.ring_bytes;
        dst = ctx.fifo_start_addr;
        sent = ctx.local_sent_base;
        taken = ctx.local_acked_base;
        remote = ctx.remote_sent_base;
        n = ctx.num_receivers;
        index = words(base+64)[0] == dst ? 0 : 1;
        const auto host = words(base+64+32*index);
        if (index >= words(base)[4] || dst != host[0] || size != host[1] || !size || size > 1536*1024 || dst > 1536*1024-size) stop(5, dst);
        first = slab;
        next = host[4];
        left = host[5];
        const uint32_t bank = get_arg_val<uint32_t>(0), per = host[3];
        if (bank >= 8 || !n || n > 8 || per > 16 || n > per || first > per-n) stop(4, n);
        // Word 9 is a page-relative delta and is allowed to wrap. Test the resulting address, not the delta.
        const uint32_t header = (40+8*per+63) & ~63u, counters = (16*per+63) & ~63u;
        if (ctx.receiver_noc_xy_ptr != config+40 || sent != config+header || taken != sent+counters || taken > base-16*n ||
            remote != host[2]+header || remote > 1536*1024-16*n) stop(6, remote);
        auto places = words(ctx.receiver_noc_xy_ptr);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t x = places[2*i], y = places[2*i+1];
            if (x >= 64 || y >= 64 || (x | (y << 16)) != words(base+128)[bank+8*(first+i)]) stop(7, x | (y << 16));
            xy[i] = NOC_XY_ENCODING(DYNAMIC_NOC_X(noc_index, x), DYNAMIC_NOC_Y(noc_index, y));
        }
    }
};

// One matrix in the list, including any zeros behind the last one on its ring. Every step begins and ends at offset zero.
struct Matrix {
    uint32_t ring, src, stride, block, first, end, pad, visit;

    void put(Ring& r, uint32_t index, uint32_t address, volatile tt_l1_ptr TensorPrefetcherTensorLayout* g) {
        ring = index;
        stride = g->recv_stride_bytes;
        block = g->page_bytes_per_recv;
        if (!r.left || r.next >= most) stop(8, r.next);
        const auto host = words(base+1664+16*r.next++);
        --r.left;
        if (address != host[0] || stride != host[1] || !stride || g->recv_index_base != r.first ||
            stride > (0xffffffffu-address)/(r.first+r.n)) stop(9, address);
        if (!block || block > r.size || (block & 15) || block != host[3] || g->block_count != host[2] ||
            g->layout_mode != 1 || g->streaming || stride%block || stride/block != host[2]) stop(10, block);
        src = address+r.first*stride;
        visit = block > chunk ? NOC_MAX_BURST_SIZE : chunk/block*block;
        // nn/ahead.py: places(). Skip to the next multiple of block, and count the gap at the end with the last block that fits.
        end = r.size/block*block;
        first = (r.at+block-1)/block*block;
        if (first >= end) first = 0;
        pad = (first < r.at ? r.size+first-r.at : first-r.at)/16;
        r.at = (first+stride%end)%end;
    }
};
// Break at both the matrix boundaries and the host's changes of ring. A change can split at most one matrix.
struct Part { uint32_t matrix, begin, end; };
static_assert(sizeof(Matrix) == 32 && sizeof(Part) == 12);

// A slot in flight. The credit follows the posted write on the same VC, but does not fence the last bytes in the receiver's L1.
struct Slot {
    Ring* ring;
    uint32_t from, src, who, to, bytes, pad, behind, last, part;

    void read() const { experimental::dma_async_read<false>(0, from, src, bytes); }
    uint32_t units() const { return (bytes+behind)/16+pad; }
    // Whether the ring of this core has room for it
    bool room() const { return *words(ring->sent+16*who)-*words(ring->taken+16*who) <= ring->size/16-units(); }

    void send() const {
        auto& r = *ring;
        auto sent = words(r.sent+16*who);
        const uint32_t xy = r.xy[who], count = *sent, units = this->units();
        const uint64_t address = get_noc_addr_helper(xy, r.dst+to);
        if (bytes == chunk) {
            noc_async_write_one_packet_set_state<true>(address, 8704, noc_index, NOC_UNICAST_WRITE_VC);
            noc_async_write_one_packet_with_state<true>(src, r.dst+to, noc_index);
            noc_async_write_one_packet_with_state<true>(src+8704, r.dst+to+8704, noc_index);
        } else {
            noc_async_write<NOC_MAX_BURST_SIZE+1, false, true>(src, address, bytes, noc_index, NOC_UNICAST_WRITE_VC);
        }
        *sent = count+units;
        noc_semaphore_inc<false>(get_noc_addr_helper(xy, r.remote+16*who), units, noc_index, NOC_UNICAST_WRITE_VC);
        if (last) {
            sent[1] = behind || to+bytes == r.size ? 0 : to+bytes;
            words(r.page)[5] = last;
        }
    }
};

// Weights that go ahead of the matrices, because a core has asked for them: so they are in the L1 of the cores when their program begins. It writes a letter here, in
// lines of 16 bytes, for L1 does not take a packet in one piece. Each begins with the kind of the letter, and above its four bits with a number of matrices of the step:
// so many are needed earlier. They go first, as long as there is room for them. Behind that, in the first line:
//     so many pieces, where the cores want theirs, and where each counts what has come
// 1   Up to 16 experts in the GDDR (nn_letter.hpp: Experts), whose units are the first ones of the cores. For each pair two addresses, and for each of them in 16 bits the first
//     core and the number of units, a byte each. Cores between them get nothing: theirs have to come from RAM. This bank has `deep` pages of a unit, and exponents behind them: page p
//     and part p of unit u are in bank (p+u)%8. A core counts the banks.
// 2   The columns of two matrices, for a router and what is beside it (nn/early.py: Early.expect). Their addresses, and how many of them the first one has. Then the cores,
//     two in a word. The pages of a matrix are in the banks in turn, 12 for each column and one that nobody needs (nn_column.hpp). A core counts its pages.
// 3   The first blocks of a product, for the first cores of the grid, a multiple of 8 (nn_dense.hpp: NN_BROUGHT). In the first line, from the low bits on: how many matrices there are, one below the other,
//     and columns in the grid, four bits each, the number of cores, and by what the column and the row of a core are multiplied for its number among those of the experts, a byte each
//     (nn_experts_spread.hpp). Then for each matrix its address, the bytes of a block and in the high half how many rows of blocks, and how far the blocks of two cores are from each other that
//     have theirs in the same bank: as long as a block, if the blocks of a row stand side by side in the banks, or as all of a core, which stand behind each other then (matrix.py: deep). So a
//     core has all of its blocks in one bank, and one sender brings them, in their order. The two processors of a core take them in turn: it counts those of each.
struct Letter {
    struct Piece { uint32_t from, first, xy, bytes, flag; };        // first: page of an expert unit, byte of a column or product

    __attribute__((noinline)) static void push(uint32_t side) {
        const auto line = words(mail), fact = words(facts);
        const uint32_t kind = line[0]&15, count = kind == 3 ? line[1]&15 : line[1], lines = kind == 1 ? 1+(count+1)/2 : kind == 2 ? 2+(count+5)/6 : 1+count;
        if (kind > 3 || lines > mail_lines) stop(17, count);
        uint32_t said[3*mail_lines];
        for (uint32_t i = 0; i < lines; ++i) {
            while (!line[4*i]) invalidate_l1_cache();
            for (uint32_t j = 0; j < 3; ++j) said[3*i+j] = line[4*i+1+j];
        }
        for (uint32_t i = 0; i < mail_lines; ++i) line[4*i] = 0;
        experimental::dma_async_read_barrier(0);
        const uint32_t bank = get_arg_val<uint32_t>(0), to = said[1], flag = said[2];
        const uint32_t page = kind == 1 ? fact[0] : chunk/2, shape = kind == 1 ? fact[1] : 1;
        const uint32_t deep = shape & 0xffff, exps = shape >> 16, bytes = deep*page+exps;
        uint32_t k = 0, matrix = 0;
        uint32_t span = 0, own = 0, xy[8], row = 0, turn = 0, place = 0;       // of kind 3: cores with blocks in this bank, and those of them that this sender serves. The next row of blocks, and what is above it
        if (kind == 3) {
            const uint32_t wide = said[0] >> 4 & 15, across = said[0] >> 16 & 255, down = said[0] >> 24;
            span = (said[0] >> 8 & 255)/8;
            for (uint32_t j = side; j < span; j += 2) {
                const uint32_t core = 8*j+bank;
                xy[own++] = fact[2+(core%wide*across+core/wide*down)%(facts_words-2)];
            }
        }
        // What this sender, one of the two of the bank, brings next. false: that was all
        const auto next = [&](Piece& p) {
            if (kind == 1) {
                // Of 16 cores it serves 8, and in each bank it begins with another one: so no core gets pages from two of them at a time.
                while (k < 56) {
                    const uint32_t i = 2*((k & ~7u)+(k+bank)%8)+side;
                    ++k;
                    for (uint32_t e = 0; e < count; ++e) {
                        const uint32_t at = 3+3*(e/2), span = said[at+2] >> 16*(e%2) & 0xffff, u = i-(span & 255);
                        if (u >= span >> 8) continue;                                   // also if the first one is behind this core
                        if (i >= facts_words-2) stop(17, span);
                        p = {said[at+e%2]+u*bytes, (bank-u)%8, fact[2+i], bytes, flag};
                        return true;
                    }
                }
                return false;
            }
            while (kind == 3) {
                if (matrix == count) return false;
                const auto m = said+3+3*matrix;
                const uint32_t size = m[1] & 0xffff, apart = m[2], below = apart == size ? span*size : size;
                if (row == m[1] >> 16) {
                    ++matrix, row = 0;
                } else if (k == own) {
                    place += size, ++turn, ++row, k = 0;
                } else {
                    p = {m[0]+row*below+(side+2*k)*apart, place, xy[k], size, flag+4*(turn&1)};
                    ++k;
                    return true;
                }
            }
            for (;;) {
                const uint32_t first = matrix ? said[5] : 0, columns = matrix ? count-first : said[5], at = 16*k+8*side+bank, c = at/13, i = first+c;
                ++k;
                if (c >= columns) {
                    if (matrix++) return false;
                    k = 0;
                } else if (at%13 < 12) {
                    p = {said[3+matrix]+at/8*page, at%13*page, said[6+i/2] >> 16*(i%2) & 0xffff, bytes, flag};
                    return true;
                }
            }
        };
        // While a block waits for its answer, send two more and keep a DMA read going. A letter with large blocks fits only three slots.
        bool four = kind == 3;
        for (uint32_t i = 0; four && i < count; ++i) four = (said[4+3*i] & 0xffff) <= 3*chunk/4;
        if (kind == 2) four = true;                    // a column comes one 8704-byte page at a time
        const uint32_t stride = four ? 3*chunk/4 : chunk;
        const auto slot = [four](uint32_t n) { return four ? n%4 : n%3; };
        Piece of[4];
        uint32_t put = 0, sent = 0, done = 0;
        for (bool more = true; more || done != put;) {
            if (more && put-sent < 2) {
                const uint32_t i = slot(put);
                Piece& p = of[i];
                if (!(more = next(p))) continue;
                experimental::dma_async_read<false>(0, p.from, base+i*stride, p.bytes);
                ++put;
                continue;
            }
            if (sent != put) {
                experimental::dma_async_read_wait_n(0, put-sent-1);
                const uint32_t i = slot(sent++);
                const Piece& p = of[i];
                uint32_t from = base+i*stride;
                if (kind != 1) {
                    noc_async_write_one_packet_with_trid<true, false>(from, get_noc_addr_helper(p.xy, to+p.first), p.bytes, 1+i, write_cmd_buf, noc_index, NOC_UNICAST_WRITE_VC);
                    if (sent < (four ? 3u : 2u)) continue;
                } else {
                    // Experts still use posted writes: up alone takes >= 768 clocks before down needs its exponents. The longest
                    // observed tail was 233 clocks; waiting for replies cost 0.73 us to the first eight banks (docs/engine.md, 5).
                    uint32_t there = to+p.first*page;
                    noc_async_posted_writes_flushed();
                    for (uint32_t d = 0; d < deep; ++d, from += page, there += 8*page)
                        noc_async_write_one_packet<false, true>(from, get_noc_addr_helper(p.xy, there), page, noc_index, NOC_UNICAST_WRITE_VC);
                    // With sparse down, stop at its exponents. Its rows come after ALL units, and the core reads only those it needs.
                    if (exps) noc_async_write_one_packet<false, true>(from, get_noc_addr_helper(p.xy, to+8*deep*page+p.first*exps), exps, noc_index, NOC_UNICAST_WRITE_VC);
                }
            }
            const uint32_t i = slot(done++);
            if (kind != 1) {
                // A flag can overtake the last bytes. Wait in issue order: until the NoC takes the command, even a fresh write can look complete.
                while (!noc_cmd_buf_ready(noc_index, write_cmd_buf)) {}
                while (!ncrisc_noc_nonposted_write_with_transaction_id_flushed(noc_index, 1+i)) {}
            }
            const Piece& p = of[i];
            noc_semaphore_inc<false>(get_noc_addr_helper(p.xy, p.flag), 1, noc_index, NOC_UNICAST_WRITE_VC);
        }
        if (kind != 1) {
            noc_async_write_set_trid(0);
            noc_write_init_state<write_cmd_buf, CQ_NOC_mkP>(noc_index, NOC_UNICAST_WRITE_VC);  // back to posted writes for the ring
        } else noc_async_posted_writes_flushed();
        noc_async_atomic_barrier(noc_index);
    }

    // There is one, and it does not have to wait for the part `at` of the `length` of a step. The ring is less than a few matrices ahead or behind.
    static bool now(uint32_t at, uint32_t length, bool room) {
        const uint32_t said = *words(mail);
        return said && !(room && (said/16+length-at-1)%length < 4);
    }
};

struct Step {
    Ring rings[2];
    uint32_t nr = 0, count = 0, marker = 0, length = 0, pipe = 0;

    // Once, before the first read overwrites the tile at base. A sender that serves just one ring never changes rings.
    void arrange() {
        auto list = reinterpret_cast<tt_l1_ptr Matrix*>(table);
        auto order = reinterpret_cast<tt_l1_ptr Part*>(parts);
        const uint32_t pieces = words(base)[3];
        if (!nr || !count || pieces > pieces_max) stop(11, pieces);
        for (uint32_t i = 0; i < facts_words; ++i) words(facts)[i] = words(base+7808)[i];
        for (uint32_t i = 0; i < nr; ++i) {
            if (rings[i].left) stop(8, rings[i].left);
            if (rings[i].at) stop(12, rings[i].at);
        }
        if (nr != words(base)[4] && (rings[0].page != pipe || words(base+64+32*(1-rings[0].index))[3] != 1)) stop(2, nr);
        if (!pieces || nr == 1) {
            for (uint32_t i = 0; i < count; ++i) order[length++] = {i, 0, list[i].stride};
            return;
        }
        uint32_t next[2] = {}, offset[2] = {};
        while (next[1] < count && !list[next[1]].ring) ++next[1];
        const uint32_t ends[2] = {next[1], count};
        if (rings[0].index != 0 || rings[1].index != 1) stop(11, rings[0].index);
        for (uint32_t i = 0; i < pieces; ++i) {
            const uint32_t item = words(base+640)[i/2] >> (16*(i%2)), r = (item >> 15)&1;
            uint32_t left = item&0x7fff;
            if (!left) stop(11, i);
            while (left) {
                if (next[r] >= ends[r] || length == limit) stop(11, i);
                const Matrix& m = list[next[r]];
                if (m.ring != r) stop(11, i);
                const uint32_t rest = (m.stride-offset[r])/m.block, n = left < rest ? left : rest;
                order[length++] = {next[r], offset[r], offset[r]+n*m.block};
                offset[r] += n*m.block;
                if (offset[r] == m.stride) ++next[r], offset[r] = 0;
                left -= n;
            }
        }
        if (next[0] != ends[0] || next[1] != count) stop(11, length);
    }

    void run() {
        auto list = reinterpret_cast<tt_l1_ptr Matrix*>(table);
        auto order = reinterpret_cast<tt_l1_ptr Part*>(parts);
        if (!noc_cmd_bufs_mid_clear(noc_index)) stop(16, noc_index);
        Slot slots[3];
        uint32_t k = 0, offset = 0, who = 0, at = list[order[0].matrix].first, done = 0, put = 0;
        // Keep a read outstanding behind the one we wait for, even across matrices and rings. Flush before reusing the previous write's slot.
        do {
            if (put-done == 2 || k == length) {
                experimental::dma_async_read_wait_n(0, put-done-1);
                noc_async_posted_writes_flushed();
                do {
                    invalidate_l1_cache();
                    if (Letter::now(slots[done%3].part, length, slots[done%3].room())) {    // it takes the memory of the slots
                        Letter::push(rings[0].first != 0);
                        for (uint32_t i = done; i != put; ++i) slots[i%3].read();
                        experimental::dma_async_read_wait_n(0, put-done-1);
                    }
                } while (!slots[done%3].room());
                slots[done++%3].send();
                // A Blackhole credit is non-posted, even with posted=true. Keep the outstanding count below 255.
                if (!(done & 127)) noc_async_atomic_barrier(noc_index);
            }
            if (k == length) continue;
            const auto& part = order[k];
            const auto& m = list[part.matrix];
            Ring& r = rings[m.ring];
            uint32_t bytes = part.end-offset;
            if (bytes > m.visit) bytes = m.visit;
            if (bytes > m.end-at) bytes = m.end-at;
            const uint32_t i = put++%3, dst = base+i*chunk;
            if (!bytes || bytes > chunk || bytes > m.stride || offset > m.stride-bytes) stop(13, bytes);
            if (bytes > r.size || at > r.size-bytes) stop(12, at);
            const bool wrap = at+bytes == m.end, last = offset+bytes == m.stride;
            slots[i] = {&r, m.src+who*m.stride+offset, dst, who, at, bytes, offset ? 0 : m.pad, wrap ? r.size-m.end : 0, last ? m.block : 0, k};
            slots[i].read();
            if (slots[i].units() > r.size/16) stop(14, bytes);
            if (++who == r.n) {
                who = 0;
                at = wrap ? 0 : at+bytes;
                offset += bytes;
                if (offset == part.end && ++k < length) {
                    const auto& next = list[order[k].matrix];
                    offset = order[k].begin;
                    at = next.first+offset;
                    if (at >= next.end) at %= next.end;
                }
            }
        } while (done != put);
        noc_async_posted_writes_flushed();
        noc_async_atomic_barrier(noc_index);
    }

    bool take(uint32_t config, uint32_t page, volatile tt_l1_ptr TensorPrefetcherEntry* entries, uint32_t n) {
        const uint32_t entries_end = sizeof(TensorPrefetcherRequestHeader)+n*sizeof(TensorPrefetcherEntry);
        if (!n || entries_end > kRequestPageBytes) stop(1, n);
        auto layout = [&](uint32_t i) {
            const uint32_t off = entries[i].layout_offset;
            if ((off & 3) || off < entries_end || off > kRequestPageBytes-sizeof(TensorPrefetcherTensorLayout)) stop(1, off);
            return reinterpret_cast<volatile tt_l1_ptr TensorPrefetcherTensorLayout*>(page+off);
        };
        const uint32_t address = entries[0].bank_local_base;
        if (!marker) {
            if (n != 1 || layout(0)->recv_stride_bytes != 8704) return false;
            experimental::dma_async_read(0, address, base, 8704);
            experimental::dma_async_read_barrier(0);
            invalidate_l1_cache();
            if (words(base)[0] != 0x52415049 || words(base)[1] != 0x44545432) return false;
            note(0xffff, address);
            for (uint32_t i = 0; i < mail_lines; ++i) words(mail)[4*i] = 0;
            words(report)[0] = words(base)[2];
            marker = address;
            pipe = config;
            if (!marker || !words(base)[4] || words(base)[4] > 2) stop(2, words(base)[4]);
        } else if (address == marker) {
            if (n != 1 || config != pipe || layout(0)->recv_stride_bytes != 8704) stop(15, config);
            if (!length) {
                arrange();
                note(0, count);
            }
            run();
        } else {
            if (length || n > most-count) stop(8, count+n);
            uint32_t r = 0;
            while (r < nr && rings[r].page != config) ++r;
            if (r == 2) stop(2, r+1);
            if (r == nr) rings[nr++].open(config, layout(0)->recv_index_base);
            auto list = reinterpret_cast<tt_l1_ptr Matrix*>(table);
            for (uint32_t i = 0; i < n; ++i) {
                if (entries[i].num_groups != 1 || entries[i].selector_mode) stop(1, i);
                list[count++].put(rings[r], r, entries[i].bank_local_base, layout(i));
            }
        }
        return true;
    }
};
}  // namespace push
