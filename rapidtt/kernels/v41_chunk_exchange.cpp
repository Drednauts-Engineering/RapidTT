// Both directions of a link between two cards at once (chunk_exchange.py). There is a core for each of the two links between them, a lane: it sends its half of the
// pages, and takes the half that the core of the same lane on the other card sends. One worker connection per EDM channel carries these data and the
// ACKs for those of the other card.
//
//   RISCV_1 (NCRISC, NOC_1) has both ports to the GDDR:
//     - GDDR -> data_cb. As many bursts are on their way as there is room for, each with a transaction ID of its own. They are handed on in their order.
//       So the time that the GDDR needs to answer does not show, as long as the bursts before keep the link busy.
//     - FIFO -> GDDR. Then it tells RISCV_0 how much of the FIFO is free again, in a mailbox: flag_cb+64.
//   RISCV_0 (BRISC, NOC_0) sends what comes into data_cb, whatever it is, and the ACKs. Every packet is flushed before its credit: an inline write can
//   overtake other writes on Blackhole.
//
// What goes over a lane:
//   dense     every other page
//   sparse    the results of the experts for some rows, only those that are there. For every 32 rows comes the page with their words of the index, by which
//             the other card knows what follows: of each result the half of this lane, 10 KiB in one piece in the GDDR of the sender. The sender has the whole
//             index in L1 before it starts. So it asks for the next results without waiting for anything.
#include <cstddef>
#include <type_traits>
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"
#include "api/socket_api.h"
#if !RAPIDTT_WIRE_READER
static_assert(std::is_same_v<PACKET_HEADER_TYPE, tt::tt_fabric::HybridMeshPacketHeader>);
static_assert(sizeof(PACKET_HEADER_TYPE) <= 128);
#endif
#include "internal/firmware_common.h"
#ifndef EXPERTS_PIPE
#define EXPERTS_PIPE 0
#endif
#ifndef RAPIDTT_WIRE_PACK
#define RAPIDTT_WIRE_PACK 1
#endif
#ifndef RAPIDTT_WIRE_SPARSE
#define RAPIDTT_WIRE_SPARSE 0
#endif
static_assert(NUM_DRAM_BANKS == 8);
static_assert(RAPIDTT_WIRE_FIFO == 65536 || RAPIDTT_WIRE_FIFO == 131072);
static_assert(2 * MATRIX_BURST * 2048 <= RAPIDTT_WIRE_FIFO, "the FIFO must hold at least two bursts");


#if !RAPIDTT_WIRE_READER
static inline void dupx_noc_wr_edm(uint32_t src_l1, uint64_t dst_noc, uint32_t bytes) {
#if defined(__riscv)
    noc_async_write_one_packet<true, false>(src_l1, dst_noc, bytes, noc_index);
#else
    noc_async_write<NOC_MAX_BURST_SIZE + 1, true, false>(src_l1, dst_noc, bytes, noc_index);
#endif
}

static inline void dupx_fabric_send_hdr_and_data(
    tt::tt_fabric::WorkerToFabricEdmSender& fabric,
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr,
    uint32_t data_l1, uint32_t data_bytes,
    uint64_t edm_base_noc_zero, uint32_t slot_l1,
    uint64_t credit_noc_addr, uint32_t credit_val) {
    const uint64_t dst_slot = edm_base_noc_zero | slot_l1;
    dupx_noc_wr_edm(data_l1, dst_slot + sizeof(PACKET_HEADER_TYPE), data_bytes);
    dupx_noc_wr_edm(static_cast<uint32_t>(reinterpret_cast<uintptr_t>(hdr)), dst_slot, sizeof(PACKET_HEADER_TYPE));
    noc_async_writes_flushed(noc_index);
    // Payload and header have left before the credit, which is an inline write, goes.
    noc_inline_dw_write<InlineWriteDst::REG>(credit_noc_addr, credit_val, 0xF, noc_index);
    fabric.buffer_slot_write_counter.counter++;
    uint8_t _ni = fabric.buffer_slot_index.get() + 1u;
    if (_ni == fabric.num_buffers_per_channel) _ni = 0u;
    fabric.buffer_slot_index = BufferIndex{_ni};
    fabric.edm_buffer_addr = fabric.edm_buffer_base_addr + _ni * fabric.buffer_size_bytes;
}

static inline void dupx_fabric_send_hdr_only(
    tt::tt_fabric::WorkerToFabricEdmSender& fabric,
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr,
    uint64_t edm_base_noc_zero, uint32_t slot_l1,
    uint64_t credit_noc_addr, uint32_t credit_val) {
    const uint64_t dst_slot = edm_base_noc_zero | slot_l1;
    dupx_noc_wr_edm(static_cast<uint32_t>(reinterpret_cast<uintptr_t>(hdr)), dst_slot, sizeof(PACKET_HEADER_TYPE));
    noc_async_writes_flushed(noc_index);
    noc_inline_dw_write<InlineWriteDst::REG>(credit_noc_addr, credit_val, 0xF, noc_index);
    fabric.buffer_slot_write_counter.counter++;
    uint8_t _ni = fabric.buffer_slot_index.get() + 1u;
    if (_ni == fabric.num_buffers_per_channel) _ni = 0u;
    fabric.buffer_slot_index = BufferIndex{_ni};
    fabric.edm_buffer_addr = fabric.edm_buffer_base_addr + _ni * fabric.buffer_size_bytes;
}
#endif

#if RAPIDTT_WIRE_READER
constexpr uint32_t PAGE = 2048;
static_assert(MATRIX_SEATS >= 2 && MATRIX_SEATS <= 14, "each burst in data_cb has a transaction ID");

// The pages of an interleaved buffer, each 2^log2 bytes long, for the NoC of this processor.
template <uint32_t log2>
class Interleaved {
    uint64_t bank[8];

public:
    explicit Interleaved(uint32_t address) {
        const auto all = TensorAccessor(TensorAccessorArgs<0, 0>(), address, 1u << log2);
        for (uint32_t b = 0; b < 8u; ++b) bank[b] = all.get_noc_addr(b);
    }
    uint64_t operator[](uint32_t page) const { return bank[page & 7u] + ((page >> 3) << log2); }
};

// The place of the oldest page in the FIFO.
struct Front {
    const uint32_t base;
    uint32_t at;
    void next() { at = base + ((at - base + PAGE) & (RAPIDTT_WIRE_FIFO - 1u)); }
};

#if !RAPIDTT_WIRE_SPARSE
// Every other page of a buffer.
class Side {
    const Interleaved<11> pages;
    const uint32_t all;
    uint32_t at;

public:
    Side(uint32_t buffer, uint32_t all, uint32_t lane) : pages(buffer), all(all), at(lane) {}
    bool more() const { return at < all; }

    // Asks for a burst, which shall go to `to`. Returns how many pages it has.
    uint32_t bring(uint32_t to) {
        uint32_t n = 0;
        for (; n < MATRIX_BURST && at < all; ++n, at += 2u) noc_async_read_one_packet(pages[at], to + n * PAGE, PAGE);
        return n;
    }
    // Writes the pages at the front of the FIFO, `most` of them or a burst, to their places. Returns how many.
    uint32_t put(Front& front, uint32_t most) {
        uint32_t n = 0;
        for (; n < most && n < MATRIX_BURST && at < all; ++n, at += 2u, front.next()) noc_async_write_one_packet(front.at, pages[at], PAGE);
        return n;
    }
};
#else
constexpr uint32_t PANEL = 32, RESULTS = 6, HALF = 5, RESULT = 2 * HALF;       // rows with a page of the index, results of a row, pages

// Which results of a row are there, by its words of the index.
inline uint32_t present(const uint32_t* words) {
    uint32_t bits = 0;
#pragma GCC unroll 6
    for (uint32_t k = 0; k < RESULTS; ++k) bits |= uint32_t(words[k] < 32u * RESULTS && !(words[RESULTS + k] >> 31)) << k;
    return bits;
}

// Goes through the pages of a lane in the order in which they are sent.
struct Walk {
    const uint32_t rows, lane;
    uint32_t row = 0, results = 0, left = 0;            // the next row, the results of the one before it that have not begun, the pages of the one that has
    Walk(uint32_t rows, uint32_t lane) : rows(rows), lane(lane) {}
    bool more() const { return left || results || row < rows; }
    bool index() const { return !left && !results; }    // the page of the index for the next rows comes
    // The next row with results, if there is one before the next page of the index.
    template <class Of>
    void open(Of&& of) {
        do results = of(row++);
        while (!results && row % PANEL);
    }
    // The next result of this row.
    uint32_t begin() {
        const uint32_t k = __builtin_ctz(results);
        results &= results - 1u;
        left = HALF;
        return k;
    }
};

class Sender : Walk {
    const Interleaved<6> index_pages;
    const uint32_t table;
    uint64_t y_bank[8], from = 0;

    // The table has the banks one behind the other.
    const uint32_t* words(uint32_t r) const { return reinterpret_cast<const uint32_t*>(table + (r & 7u) * (rows * 8u) + ((r >> 3) << 6)); }

public:
    using Walk::more;
    Sender(uint32_t y, uint32_t index, uint32_t rows, uint32_t lane, uint32_t table) : Walk(rows, lane), index_pages(index), table(table) {
        const auto all = TensorAccessor(TensorAccessorArgs<0, 0>(), y, RESULT * PAGE);
        for (uint32_t b = 0; b < 8u; ++b) y_bank[b] = all.get_noc_addr(b);
        for (uint32_t b = 0; b < 8u; ++b) noc_async_read_one_packet(index_pages[b], table + b * (rows * 8u), rows * 8u);
        noc_async_read_barrier();
        invalidate_l1_cache();
        asm volatile("" ::: "memory");
    }

    uint32_t bring(uint32_t to) {
        const auto of = [&](uint32_t r) { return present(words(r)); };
        uint32_t n = 0;
        while (n < MATRIX_BURST && more()) {
            if (index()) {
                for (uint32_t k = 0; k < PANEL; ++k) noc_async_read_one_packet(index_pages[row + k], to + n * PAGE + (k << 6), 64);
                ++n;
                open(of);
                continue;
            }
            if (!left) {
                const uint32_t place = words(row - 1u)[RESULTS + begin()];
                from = y_bank[place & 7u] + (place >> 3) * (RESULT * PAGE) + lane * (HALF * PAGE);
            }
            const uint32_t some = left < MATRIX_BURST - n ? left : MATRIX_BURST - n;
            noc_async_read_one_packet(from, to + n * PAGE, some * PAGE);
            from += some * PAGE;
            left -= some;
            n += some;
            if (index() && row % PANEL) open(of);
        }
        return n;
    }
};

class Receiver : Walk {
    const Interleaved<11> pages;
    uint32_t page = 0;
    uint8_t known[PANEL];

public:
    using Walk::more;
    Receiver(uint32_t buffer, uint32_t rows, uint32_t lane) : Walk(rows, lane), pages(buffer) {}

    uint32_t put(Front& front, uint32_t most) {
        const auto of = [&](uint32_t r) { return uint32_t(known[r % PANEL]); };
        uint32_t n = 0;
        if (most > MATRIX_BURST) most = MATRIX_BURST;
        while (n < most && more()) {
            if (index()) {
                invalidate_l1_cache();                  // the FIFO comes round
                asm volatile("" ::: "memory");
                for (uint32_t k = 0; k < PANEL; ++k) known[k] = present(reinterpret_cast<const uint32_t*>(front.at) + 16u * k);
                page = row / PANEL * (1u + PANEL * RESULTS * RESULT);
                if (!lane) noc_async_write_one_packet(front.at, pages[page], PAGE);
                front.next();
                ++n;
                open(of);
                continue;
            }
            if (!left) {
                const uint32_t r = row - 1u;
                page = r / PANEL * (1u + PANEL * RESULTS * RESULT) + 1u + (r % PANEL * RESULTS + begin()) * RESULT + lane * HALF;
            }
            uint32_t some = left < most - n ? left : most - n;
            left -= some;
            n += some;
            for (; some; --some, front.next()) noc_async_write_one_packet(front.at, pages[page++], PAGE);
            if (index() && row % PANEL) open(of);
        }
        return n;
    }
};
#endif
#endif

// Glitch-free 64-bit wall-clock read on Blackhole:
// Avoid risc_common.h get_timestamp() (WALL_CLOCK_L + WALL_CLOCK_1_AT/0x1F8), because
// WALL_CLOCK_1_AT only latches for the core's very next load (shared across BRISC/NCRISC)
// and volatile local spills break adjacency, causing +2^32-tick (+3.18s) spurious timeouts.
static inline uint64_t dupx_timestamp() {
#if defined(RISCV_DEBUG_REG_WALL_CLOCK_0) && defined(RISCV_DEBUG_REG_WALL_CLOCK_1)
    volatile uint32_t tt_reg_ptr* lo_reg =
        reinterpret_cast<volatile uint32_t tt_reg_ptr*>(RISCV_DEBUG_REG_WALL_CLOCK_0);
    volatile uint32_t tt_reg_ptr* hi_reg =
        reinterpret_cast<volatile uint32_t tt_reg_ptr*>(RISCV_DEBUG_REG_WALL_CLOCK_1);
    for (;;) {
        const uint32_t hi1 = *hi_reg;
        const uint32_t lo = *lo_reg;
        const uint32_t hi2 = *hi_reg;
        if (hi1 == hi2) {
            return (static_cast<uint64_t>(hi1) << 32) | lo;
        }
    }
#else
    return get_timestamp();
#endif
}

void kernel_main() {
    [[maybe_unused]] constexpr uint32_t pitch = 2048;
#if EXPERTS_PIPE
    [[maybe_unused]] constexpr uint32_t data_cb = 27, header_cb = 28, flag_cb = 29, ack_cb = 30, index_cb = 26;
#else
    [[maybe_unused]] constexpr uint32_t data_cb = 0, header_cb = 31, flag_cb = 30, ack_cb = 29, index_cb = 28;
#endif
    const uint32_t out_count = get_arg_val<uint32_t>(1), in_count = get_arg_val<uint32_t>(3);
    const uint32_t lane = get_arg_val<uint32_t>(9);
    const uint64_t start = dupx_timestamp(), limit = uint64_t(get_arg_val<uint32_t>(13)) << 10;
    auto expired = [&]() { return dupx_timestamp() - start > limit; };
#if RAPIDTT_WIRE_READER
    // RISCV_1 (NCRISC, NOC_1): drives both TX DRAM reads and RX FIFO->DRAM writes on NOC_1.
    invalidate_l1_cache();  // observe previous trace replay's update_socket_config(rx) from BRISC
    auto rx = create_receiver_socket_interface(get_arg_val<uint32_t>(5));
    rx.fifo_addr = get_arg_val<uint32_t>(11);
    rx.fifo_total_size = RAPIDTT_WIRE_FIFO;
    rx.read_ptr = rx.fifo_addr + rx.bytes_acked % RAPIDTT_WIRE_FIFO;
    set_receiver_socket_page_size(rx, pitch);
    volatile tt_l1_ptr uint32_t* peer_sent = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rx.bytes_sent_addr);
    Front front{rx.fifo_addr, rx.read_ptr};
    uint32_t cached_peer_sent = *peer_sent;
    auto arrived_pages = [&]() -> uint32_t {            // in the FIFO
        if (cached_peer_sent == rx.bytes_acked) {
            invalidate_l1_cache();
            cached_peer_sent = *peer_sent;
        }
        return (cached_peer_sent - rx.bytes_acked) / pitch;
    };

    // The mailbox for BRISC: [0] the ACK, [1] its number, with bit 31 the last one, [2] how many pages this side sends, as soon as it is known.
    volatile tt_l1_ptr uint32_t* mail = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(flag_cb) + 64u);
    uint32_t mail_seq = 0u, sent = 0u;
#if RAPIDTT_WIRE_SPARSE
    Receiver in(get_arg_val<uint32_t>(2), in_count, lane);
    bool told = false;
    mail[2] = 0xffffffffu;
#else
    Side in(get_arg_val<uint32_t>(2), in_count, lane);
    bool told = true;
    mail[2] = (out_count + 1u - lane) / 2u;
#endif
    mail[0] = rx.bytes_acked;
    mail[1] = 0u;
    // It is in L1 before the CB says so: a store to L1 and one to a register can overtake each other.
    const uint32_t written = mail[1];
    asm volatile("and x0, x0, %0" : : "r"(written) : "memory");
    // 1-time CB handshake guarantees BRISC never reads stale L1 in flag_cb+64 on first launch.
    cb_reserve_back(ack_cb, 1);
    cb_push_back(ack_cb, 1);
#if RAPIDTT_WIRE_SPARSE
    Sender out(get_arg_val<uint32_t>(0), get_arg_val<uint32_t>(14), out_count, lane, get_write_ptr(index_cb));
#else
    Side out(get_arg_val<uint32_t>(0), out_count, lane);
#endif

    // Of the bursts, `asked` have been asked for, and the first `landed` of them are in data_cb. Each has the seat behind that of the one before.
    const uint32_t first_seat = get_write_ptr(data_cb);
    uint32_t asked = 0, landed = 0, seat_asked = 0, seat_landed = 0;
    uint8_t pages[MATRIX_SEATS];                           // of the burst in each seat. Its transaction ID is that of the seat, from 1 on
    // The NoC counts a request only when it has left the buffer of commands.
    auto arrived = [&](uint32_t seat) {
        return noc_cmd_buf_ready(noc_index, read_cmd_buf) && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1u + seat);
    };
    bool rx_inflight = false;
    uint32_t idle = 0;
    while (out.more() || landed != asked || !told || in.more() || rx_inflight) {
        bool progressed = false;

        // 1. What was at the front of the FIFO has left it: BRISC may tell the other card
        if (rx_inflight && ncrisc_noc_nonposted_writes_sent(noc_index)) {
            mail[0] = rx.bytes_acked;
            asm volatile("" ::: "memory");
            mail[1] = ++mail_seq;
            rx_inflight = false;
            progressed = true;
        }

        // 2. The oldest burst on its way from the GDDR has come
        if (landed != asked && arrived(seat_landed)) {
            cb_push_back(data_cb, pages[seat_landed]);
            ++landed;
            if (++seat_landed == MATRIX_SEATS) seat_landed = 0;
            progressed = true;
        }

        // 3. From the FIFO to the GDDR
        if (!rx_inflight && in.more()) {
            if (const uint32_t waiting = arrived_pages()) {
                rx.bytes_acked += in.put(front, waiting) * pitch;
                rx_inflight = true;
                progressed = true;
            }
        }

        // 4. The next burst from the GDDR
        if (out.more() && asked - landed < MATRIX_SEATS && cb_pages_reservable_at_back(data_cb, MATRIX_BURST * (asked - landed + 1u))) {
            noc_async_read_set_trid(1u + seat_asked);
            const uint32_t n = out.bring(first_seat + seat_asked * (MATRIX_BURST * pitch));
            pages[seat_asked] = n;
            sent += n;
            ++asked;
            if (++seat_asked == MATRIX_SEATS) seat_asked = 0;
            progressed = true;
        }
        if (!told && !out.more()) {
            mail[2] = sent;
            told = true;
        }

        if (progressed) {
            idle = 0;
        } else if ((++idle & 63u) == 0u && expired()) {
            noc_async_read_set_trid(0);
            return;
        }
    }
    noc_async_read_set_trid(0);

    // Ensure every RX DRAM write has ACKed at DRAM before publishing done_flag=1 to BRISC
    noc_async_write_barrier();
    mail[0] = rx.bytes_acked;
    asm volatile("" ::: "memory");
    mail[1] = 0x80000000u | (++mail_seq);

#else
    // RISCV_0 (BRISC, NOC_0): dedicated fabric TX + cumulative RX ACK engine
    const uint32_t st_addr = get_write_ptr(flag_cb);
    volatile tt_l1_ptr uint32_t* st = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(st_addr);
    std::size_t arg = 6;
    auto fabric = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(arg);
    auto* h = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(get_write_ptr(header_cb));
    fabric.open();
    invalidate_l1_cache();

    auto tx = create_sender_socket_interface(get_arg_val<uint32_t>(4));
    tx.downstream_fifo_addr = get_arg_val<uint32_t>(10);
    tx.downstream_fifo_total_size = RAPIDTT_WIRE_FIFO;
    tx.write_ptr = tx.bytes_sent % RAPIDTT_WIRE_FIFO;
    set_sender_socket_page_size(tx, pitch);
    const auto dest = get_downstream_encoding(tx, 0);
    const uint64_t tx_fifo_noc = get_noc_addr(
        dest.d2d.downstream_noc_x, dest.d2d.downstream_noc_y, tx.downstream_fifo_addr);
    const uint64_t tx_notify_noc = get_noc_addr(
        dest.d2d.downstream_noc_x, dest.d2d.downstream_noc_y, tx.downstream_bytes_sent_addr);

    auto rx = create_receiver_socket_interface(get_arg_val<uint32_t>(5));
    rx.fifo_addr = get_arg_val<uint32_t>(11);
    rx.fifo_total_size = RAPIDTT_WIRE_FIFO;
    rx.read_ptr = rx.fifo_addr + rx.bytes_acked % RAPIDTT_WIRE_FIFO;
    set_receiver_socket_page_size(rx, pitch);
    const uint64_t rx_ack_noc = get_noc_addr(
        rx.d2d.upstream_noc_x, rx.d2d.upstream_noc_y, rx.d2d.upstream_bytes_acked_addr);

    constexpr uint32_t notify_slot = 1u, ack_slot = 2u, fused_ack_slot = 3u;
    fabric_set_unicast_route(h, dest);
    fabric_set_unicast_route(h + notify_slot, dest);
    fabric_set_unicast_route(h + ack_slot, rx);
    const uint64_t tx_fifo_noc_edm = safe_get_noc_addr(
        dest.d2d.downstream_noc_x, dest.d2d.downstream_noc_y, tx.downstream_fifo_addr,
        tt::tt_fabric::edm_to_local_chip_noc);
    [[maybe_unused]] const uint64_t tx_notify_noc_edm = safe_get_noc_addr(
        dest.d2d.downstream_noc_x, dest.d2d.downstream_noc_y, tx.downstream_bytes_sent_addr,
        tt::tt_fabric::edm_to_local_chip_noc);
    [[maybe_unused]] const uint64_t rx_ack_noc_edm = safe_get_noc_addr(
        rx.d2d.upstream_noc_x, rx.d2d.upstream_noc_y, rx.d2d.upstream_bytes_acked_addr,
        tt::tt_fabric::edm_to_local_chip_noc);
    h->to_noc_unicast_write(NocUnicastCommandHeader{tx_fifo_noc}, pitch);
    (h + notify_slot)->to_noc_fused_unicast_write_atomic_inc(
        NocUnicastAtomicIncFusedCommandHeader{tx_fifo_noc, tx_notify_noc, pitch, true}, pitch);
    (h + ack_slot)->to_noc_unicast_inline_write(NocUnicastInlineWriteCommandHeader{rx_ack_noc, rx.bytes_acked});
#if RAPIDTT_WIRE_SPARSE
    fabric_set_unicast_route(h + fused_ack_slot, dest);
    (h + fused_ack_slot)->to_noc_fused_unicast_write_atomic_inc(
        NocUnicastAtomicIncFusedCommandHeader{tx_fifo_noc, rx_ack_noc, 0u, true}, pitch);
#endif
    const uint64_t edm_base_noc_zero = get_noc_addr(fabric.edm_noc_x, fabric.edm_noc_y, 0u, noc_index);
    const uint64_t credit_noc_addr = edm_base_noc_zero | fabric.edm_buffer_remote_free_slots_update_addr;
    const uint32_t credit_val = pack_value_for_inc_on_write_stream_reg_write(-1);
    uint32_t cached_free_slots = fabric.get_num_free_write_slots();
    uint32_t rx_acked_sent = rx.bytes_acked;
    bool rx_ack_pending = false;
    volatile tt_l1_ptr uint32_t* mail = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(st_addr + 64u);
    uint32_t last_mail_seq = 0u;

    volatile tt_l1_ptr uint32_t* acked = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tx.bytes_acked_base_addr);
    volatile tt_l1_ptr uint32_t* peer_sent = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rx.bytes_sent_addr);
    uint32_t cached_acked = *acked;
    uint32_t phase = 0, at = 0;
    {
        uint32_t mb_spins = 0u;
        while (!cb_pages_available_at_front(ack_cb, 1)) {
            if ((++mb_spins & 63u) == 0u && expired()) { phase |= 0x200; break; }
        }
        if (!phase) {
            cb_pop_front(ack_cb, 1);
            invalidate_l1_cache();
        }
    }

    auto room = [&](uint32_t bytes) {
        if (RAPIDTT_WIRE_FIFO - (tx.bytes_sent - cached_acked) >= bytes) return true;
        invalidate_l1_cache();
        cached_acked = *acked;
        return RAPIDTT_WIRE_FIFO - (tx.bytes_sent - cached_acked) >= bytes;
    };
    auto slot = [&]() {
        if (cached_free_slots) { --cached_free_slots; return true; }
        uint32_t spins = 0;
        while ((cached_free_slots = fabric.get_num_free_write_slots()) == 0u) {
            if ((++spins & 63u) == 0u && expired()) {
                phase |= 0x100;
                return false;
            }
        }
        --cached_free_slots;
        return true;
    };

    uint32_t sent = 0, all = 0xffffffffu;               // pages of this side
    // Of the next burst: as many as it can have, until NCRISC knows where the end is.
    auto next_pages = [&]() -> uint32_t { return all - sent < MATRIX_BURST ? all - sent : MATRIX_BURST; };
    bool rx_done = false;
    uint32_t idle = 0;

    while (!phase && (sent != all || !rx_done)) {
        bool progressed = false;

        // 1. Drain all ready RX drain notifications from NCRISC (coalesce into 1 cumulative fabric ACK)
        bool send_ack = false;
        invalidate_l1_cache();
        all = mail[2];
        const uint32_t seq_now = mail[1];
        if (seq_now != last_mail_seq) {
            asm volatile("" ::: "memory");
            const uint32_t ack_val = mail[0];
            last_mail_seq = seq_now;
            rx.bytes_acked = ack_val;
            if (seq_now & 0x80000000u) {
                rx_done = true;
                if (rx.bytes_acked != rx_acked_sent) send_ack = true;
            } else {
                if (rx.bytes_acked != rx_acked_sent) send_ack = true;
                ++at;
            }
            progressed = true;
        }
        if (send_ack) rx_ack_pending = true;
        constexpr uint32_t ack_thresh = MATRIX_BURST * pitch;
        if (rx_ack_pending && (rx_done || (!RAPIDTT_WIRE_SPARSE && (rx.bytes_acked - rx_acked_sent) >= ack_thresh))) {
            (h + ack_slot)->command_fields.unicast_inline_write.value = rx.bytes_acked;
            if (!slot()) { phase |= 6; break; }
            dupx_fabric_send_hdr_only(fabric, h + ack_slot, edm_base_noc_zero,
                                      fabric.edm_buffer_addr, credit_noc_addr, credit_val);
            rx_acked_sent = rx.bytes_acked;
            rx_ack_pending = false;
        }

        // 2. Send the burst of data_cb over the fabric. Every packet is waited for.
        if (const uint32_t n = next_pages()) {
            if (room(n * pitch) && cb_pages_available_at_front(data_cb, n)) {
                const uint32_t src_l1 = get_read_ptr(data_cb);
                for (uint32_t j = 0; j < n;) {
                    uint32_t k = 1;
                    while (k < RAPIDTT_WIRE_PACK && j + k < n &&
                           tx.write_ptr + (k + 1) * pitch <= RAPIDTT_WIRE_FIFO) ++k;
                    [[maybe_unused]] const bool is_last = (j + k >= n);
                    volatile tt_l1_ptr PACKET_HEADER_TYPE* ph;
                    if (is_last) {
                        ph = h + notify_slot;
                        ph->command_fields.unicast_seminc_fused.noc_address = tx_fifo_noc_edm + tx.write_ptr;
                        ph->command_fields.unicast_seminc_fused.val = n * pitch;
                        ph->payload_size_bytes = static_cast<uint16_t>(k * pitch);
                    } else if (RAPIDTT_WIRE_SPARSE && rx_ack_pending) {
                        ph = h + fused_ack_slot;
                        ph->command_fields.unicast_seminc_fused.noc_address = tx_fifo_noc_edm + tx.write_ptr;
                        ph->command_fields.unicast_seminc_fused.val = rx.bytes_acked - rx_acked_sent;
                        ph->payload_size_bytes = static_cast<uint16_t>(k * pitch);
                        rx_acked_sent = rx.bytes_acked;
                        rx_ack_pending = false;
                    } else {
                        ph = h;
                        ph->command_fields.unicast_write.noc_address = tx_fifo_noc_edm + tx.write_ptr;
                        ph->payload_size_bytes = static_cast<uint16_t>(k * pitch);
                    }
                    if (!slot()) { phase |= 3; break; }
                    dupx_fabric_send_hdr_and_data(fabric, ph, src_l1 + (j << 11), k * pitch,
                                                  edm_base_noc_zero, fabric.edm_buffer_addr,
                                                  credit_noc_addr, credit_val);
                    socket_push_pages(tx, k);
                    j += k;
                }
                if (phase) break;
                cb_pop_front(data_cb, n);
                sent += n;
                ++at;
                progressed = true;
            }
        }

        if (progressed) {
            idle = 0;
        } else {
            if (rx_ack_pending) {
                (h + ack_slot)->command_fields.unicast_inline_write.value = rx.bytes_acked;
                if (!slot()) { phase |= 6; break; }
                dupx_fabric_send_hdr_only(fabric, h + ack_slot, edm_base_noc_zero,
                                          fabric.edm_buffer_addr, credit_noc_addr, credit_val);
                rx_acked_sent = rx.bytes_acked;
                rx_ack_pending = false;
                idle = 0;
                continue;
            }
            if ((++idle & 63u) == 0u && expired()) {
                const uint32_t n = next_pages();
                if (n && !room(n * pitch)) phase = 1;
                else if (n && !cb_pages_available_at_front(data_cb, n)) phase = 2;
                else phase = 5;
                break;
            }
        }
    }

    noc_async_write_barrier();
    if (!phase) {
        invalidate_l1_cache();
        uint32_t spins = 0;
        while (tx.bytes_sent != *acked) {  // socket_barrier, bounded
            invalidate_l1_cache();
            if ((++spins & 63u) == 0u && expired()) { phase = 7; break; }
        }
    }
    mail[1] = 0u;
    asm volatile("" ::: "memory");
    update_socket_config(tx);
    update_socket_config(rx);
    if (!(phase & 0x100)) fabric.close();  // an EDM that stopped freeing slots may not ack teardown either
    invalidate_l1_cache();
    if (phase) {        // for chunk_exchange.overdue()
        const uint64_t now = dupx_timestamp() - start;
        st[0] = 0x55445058; st[1] = phase; st[2] = at;
        st[3] = tx.bytes_sent; st[4] = *acked; st[5] = *peer_sent; st[6] = rx.bytes_acked;
        st[7] = out_count; st[8] = in_count;
        st[9] = static_cast<uint32_t>(now); st[10] = static_cast<uint32_t>(now >> 32);
        for (uint32_t k = 11; k < 16; ++k) st[k] = 0;
        noc_async_write(st_addr,
                        TensorAccessor(TensorAccessorArgs<0, 0>(), get_arg_val<uint32_t>(12), 64).get_noc_addr(lane), 64);
        noc_async_write_barrier();
    }
#endif
}
