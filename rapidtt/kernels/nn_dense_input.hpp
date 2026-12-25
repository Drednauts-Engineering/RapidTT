#pragma once
// The input of a product (nn_dense.hpp), from the cores that have its line to all others.
//
// With NN_STAMPED each piece and its stamp are one packet: behind the tiles stands a word in each of the four streams in which L1 takes a packet (nn_sum.hpp). Who sees all four has the whole
// piece. So the root does not wait until all cores have answered before it says that a piece is there, .28 us for each of them, and it sends the pieces as soon as they come: small ones, with
// which the products begin early. Where a stamp comes there can be an old one, or anything else. So a core that waits for the input first writes zeros there and tells the root, and the root
// sends nothing before all have done so. Meanwhile it asks for the line.
#include "nn_io.hpp"
#include "nn_room.hpp"
#include "mcast.hpp"  // one: the root, on each NoC
#include "nn_tell.hpp"
#include "nn_gather.hpp"
#include "nn_dense.hpp"

namespace dense {
constexpr uint32_t side = noc_index;
constexpr uint32_t tile = NN_TILE;                      // bytes of a tile of the lines that come
constexpr uint32_t packet = 16384/tile*tile;

inline uint32_t common(uint32_t i) { return get_common_arg_val<uint32_t>(i); }

// The input comes in pieces, and the calculation begins with the first one.
constexpr uint32_t mine = arrived(side, total), pieces = (mine+portion-1)/portion;             // inputs and pieces of this NoC
constexpr uint32_t tiles_of(uint32_t p) { return mine-p*portion < portion ? mine-p*portion : portion; }    // The last one can be smaller
inline uint32_t place(uint32_t room, uint32_t p) { return room+p*(portion*tile+stamp_bytes); }

#if NN_STAMPED
inline nn::word* stamp(uint32_t room, uint32_t p) { return nn::words(place(room, p)+tiles_of(p)*tile); }
inline void write(nn::word* stamp, uint32_t value) { stamp[0] = stamp[4] = stamp[8] = stamp[12] = value; }

// A core that computes, before anything else. ready: a flag of the root, which counts them
inline void expect(uint32_t room, uint32_t ready) {
    if constexpr (pieces > 0) {
        for (uint32_t p = 0; p < pieces; ++p) write(stamp(room, p), 0);
        nn::settle(stamp(room, pieces-1));
        nn::raise(NN_ROOT, ready);
    }
}
inline bool here(uint32_t room, uint32_t, uint32_t p) {
    const auto s = stamp(room, p);
    return s[0] && s[4] && s[8] && s[12];
}
#else
// `ready` counts the pieces of this NoC that all cores have.
inline void expect(uint32_t, uint32_t) {}
inline bool here(uint32_t, uint32_t ready, uint32_t p) { return p < *nn::words(ready); }
#endif

// Asks for `count` tiles of a line with `each_` tiles on a core, from tile t on.
template <uint32_t each_> inline void take(uint32_t line, uint32_t t, uint32_t count, uint32_t to) {
    while (count) {
        const uint32_t core = t/each_, at = t%each_;
        uint32_t many = 1, some = each_-at < packet/tile ? each_-at : packet/tile;             // cores, and tiles behind each other on each of them
        if (each_*tile <= packet && some == each_ && count > each_) many = count/each_;
        else if (some > count) some = count;
        nn::gather(core, line+at*tile, some*tile, many, to);
        t += many*some, count -= many*some, to += many*some*tile;
    }
}

// The root brings each piece from the cores that have the lines, and multicasts it while the next ones come.
inline void cast(uint32_t room, uint32_t ready) {
    constexpr uint32_t dests = NN_LAST+1-(NN_ROOT <= NN_LAST), least = NN_EACH1 && NN_EACH1 < NN_EACH0 ? NN_EACH1 : NN_EACH0;         // tiles of a line on a core
    static_assert(nn::counted(portion/least*((least*tile+packet-1)/packet)+3));                         // the reads of a piece
    // Of a line with all parts of the inputs this card takes its own.
    const uint32_t card = NN_WHOLE0 || NN_WHOLE1 ? *nn::words(common(0)) : 0;
    const uint32_t skipped[2] = {card*NN_WHOLE0/NN_CARDS*rows[0], card*NN_WHOLE1/NN_CARDS*rows[1]};
    const auto ask = [&](uint32_t p) {
        const uint32_t begin = (2*p+side)*portion, end = begin+tiles_of(p), to = place(room, p);
        if constexpr (inputs == 2 && !NN_ONE_LINE) {
            const uint32_t first = begin >= rows[0] ? 0 : (end < rows[0] ? end : rows[0])-begin;        // tiles of the first line
            if (first) take<NN_EACH0>(common(1), skipped[0]+begin, first, to);
            if (begin+first < end) take<NN_EACH1>(common(2), skipped[1]+begin+first-rows[0], end-begin-first, to+first*tile);
        } else {
            for (uint32_t k = begin, stop; k < end; k = stop) {                 // a piece can have the end of a part, and the begin of the next one
                stop = (k/of_part+1)*of_part;
                if (stop > end) stop = end;
                take<NN_EACH0>(common(1), skipped[0]+when(k), stop-k, to+(k-begin)*tile);
            }
        }
    };
    const auto came = [](uint32_t id) { return noc_cmd_buf_ready(noc_index, read_cmd_buf) && ncrisc_noc_read_with_transaction_id_flushed(noc_index, id); };
#if NN_STAMPED
    static_assert(portion*tile+stamp_bytes <= NOC_MAX_BURST_SIZE);
    constexpr uint32_t ids = 15;
    const uint64_t all = nn::over(0, NN_LAST, 0);
    bool clean = false;                                 // no old stamps
    for (uint32_t asked = 0, sent = 0; sent < pieces;) {
        if (asked < pieces && asked-sent < ids) {
            noc_async_read_set_trid(1+asked%ids);
            ask(asked++);
        }
        if (!came(1+sent%ids)) continue;
        if (!clean) {
            if (sent == 0) nn::mark(4);
            nn::until(nn::words(ready), NN_WAITING);
            clean = true;
        }
        const uint32_t from = place(room, sent), bytes = tiles_of(sent)*tile;
        write(stamp(room, sent), 1);
        nn::settle(stamp(room, sent));
        mcast::write(from, all+from, bytes+stamp_bytes, dests);
        ++sent;
    }
#else
    noc_async_read_set_trid(1);
    ask(0);
    for (uint32_t p = 0; p < pieces; ++p) {
        if (p+1 < pieces) {
            noc_async_read_set_trid(1+(p+1)%2);
            ask(p+1);
        }
        while (!came(1+p%2)) {}
        if (p == 0) nn::mark(4);
        const uint32_t bytes = tiles_of(p)*tile, from = place(room, p);
        for (uint32_t at = 0; at < bytes; at += packet)
            mcast::write(from+at, nn::over(0, NN_LAST, from+at), bytes-at < packet ? bytes-at : packet, dests);
        nn::tell_all(0, NN_LAST, ready, p+1, dests);
    }
#endif
    noc_async_read_set_trid(0);
    nn::mark(5);
}
}  // namespace dense
