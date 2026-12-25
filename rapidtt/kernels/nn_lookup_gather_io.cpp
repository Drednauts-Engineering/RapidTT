#include "nn_lookup_chunk_io.hpp"
#include "nn_lookup_gather.hpp"
#include "nn_lookup_records.hpp"

// On NoC 0: the queries, K, the sums for the next core, and at the end the outputs to GDDR. On NoC 1: the turns, what the rows look at, V,
// and the gates.
using namespace lookup;

namespace {
constexpr uint32_t values = NN_VALUES;

// How long the lists are: core b%cores has that of block b.
inline uint32_t take_lengths(const Chunk& chunk) {
    const uint32_t from = get_common_arg_val<uint32_t>(8), room = get_write_ptr(cb_list+values);
    const uint32_t to = get_write_ptr(cb_lengths)+!values*4*NN_BLOCKS;
    for (uint32_t b = 0; b < chunk.blocks; ++b)             // The NoC wants 16 bytes at a time.
        if (listed(chunk, b)) noc_async_read_one_packet(nn::at(b%cores, from+b/cores*16), room+16*b, 16);
    noc_async_read_barrier();
    for (uint32_t b = 0; b < chunk.blocks; ++b) nn::words(to)[b] = listed(chunk, b) ? nn::words(room)[4*b] : tiles_of_all(chunk, b);
    return to;
}

// Batch j of a list as GDDR has it, from this byte on
inline uint64_t list_at(const Part& part, uint32_t j, uint32_t offset) {
    return nn::page(get_common_arg_val<uint32_t>(7), list_page, part.block*NN_BATCHES+j, offset);
}

// The bits of batch j of a list that nobody writes. Of the tile with the block itself row r sees the groups up to its own.
inline void all_seen(const Chunk& chunk, uint32_t block, uint32_t j, uint32_t bits) {
    for (uint32_t i = 0; i < bits_words; ++i) nn::words(bits)[i] = 0xffffffff;
    const uint32_t own = tiles_of_all(chunk, block)-1;
    if (own/chunks != j) return;
    for (uint32_t r = 0; r < 32; r += every == 4 ? 4 : 1)
        // For a group of four positions the word is that of four rows, which are all in the same one.
        nn::words(bits)[word_of(own%chunks, r)] = every == 4 ? 0x01010101*(0xff00 >> (r/4+1) & 0xff) : 0xffffffff << (31-r);
}

// Tiles in BFP8 in which every number is 1
inline void make_ones() {
    cb_reserve_back(cb_ones, ones);
    const uint32_t to = get_write_ptr(cb_ones);
    for (uint32_t t = 0; t < ones; ++t)
        for (uint32_t i = 0; i < tile_bytes/4; ++i) nn::words(to+t*tile_bytes)[i] = i < 16 ? 0x7f7f7f7f : 0x40404040;
    nn::settle(to+ones*tile_bytes-4);
    cb_push_back(cb_ones, ones);
}

// In the second pass the crew expands the bits to four tiles, one or two on each core. Behind K the FPU
// multiplies these by the identity. A 0 leaves a logit alone. With -2^96 added, a hidden one gives 0 in weights::raise():
// the shift is clamped to 512, whose bits shifted left by nine are 0. The tile stands transposed like K.
inline void make_identity() {
    cb_reserve_back(cb_identity, 1);
    const uint32_t to = get_write_ptr(cb_identity);
    for (uint32_t i = 0; i < 512; ++i) nn::words(to)[i] = 0;
    for (uint32_t i = 0; i < 32; ++i)
        nn::words(to)[half(32, i, i/16, 8)+i%16/2] = 0x3f80u << (16*(i%2));
    nn::settle(to+2044);
    cb_push_back(cb_identity, 1);
}

inline void expand(uint32_t bits, uint32_t t, uint32_t to) {
    for (uint32_t i = 0; i < 16; ++i) nn::words(to)[i] = 0xdfdfdfdf;
    for (uint32_t r = 0; r < 32; r += 4) {
        const auto read = [&](uint32_t row) { return ~nn::words(bits)[word_of(t, row)]; };
        const uint32_t a = read(r), b = read(r+1), c = read(r+2), d = read(r+3);
        // A byte for each row, its high bit first. Each group of four bits gives one word of the tile.
#pragma GCC unroll 4
        for (uint32_t i = 0; i < 4; ++i) {
            const auto byte = [&](uint32_t w) { return w >> (24-8*i) & 255; };
            const uint32_t packed = byte(a) | byte(b)<<8 | byte(c)<<16 | byte(d)<<24;
            const auto out = nn::words(to+64)+half(32, 8*i, r/16, 4)+r%16/4;
#pragma GCC unroll 8
            for (uint32_t k = 0; k < 8; ++k) out[4*k] = (packed >> (7-k) & 0x01010101)*0xc0;
        }
    }
    nn::settle(to+tile_bytes-4);
}

// f(core) for the others of this crew
template <typename F> inline void others(uint32_t me, F f) {
    for (uint32_t i = me/crew*crew, end = i+crew; i < end; ++i)
        if (i != me) f(i);
}

// Of 16 half-rows the NoC copies 12, in groups of three (nn_lookup_records.hpp). The processor takes the rest and the exponents.
template <bool v> inline void by_processor(uint32_t n, uint32_t room, uint32_t to) {
    uint32_t last = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t base = to+i/32*crew*(v ? tiles : 1)*tile_bytes;
        last = arrange<true, v ? 1 : chunks, by_hand>(room+i*record, base, i/16%2*32+i%16);
    }
    if (n) nn::settle(last/4*4);
}

// On the second pass, with only two cores to a crew, both movers are busy. Let the NoC take 15 half-rows in five rounds.
// Four positions at a time: the 4x4 transpose of bytes gives whole words of exponents to store, instead of single bytes.
inline void four_rows(uint32_t n, uint32_t room, uint32_t tile) {
    constexpr uint32_t beside = (values ? 1 : chunks)*tile_bytes;
    uint32_t last = 0;
    for (uint32_t i = 0; i < n; i += 4, room += 4*record) {
        const uint32_t to = tile+i/32*crew*(values ? tiles : 1)*tile_bytes, row = i/16%2*32+i%16;
#pragma GCC unroll 4
        for (uint32_t r = 0; r < 4; ++r) {
            const auto from = nn::words(room+r*record+64), out = nn::words(to+64+16*(row+r));
            const uint32_t a = from[0], b = from[1], c = from[2], d = from[3];
            out[0] = a, out[1] = b, out[2] = c, out[3] = d;
        }
#pragma GCC unroll 4
        for (uint32_t t = 0; t < tiles; t += 2) {
            const auto from = nn::words(room+2*t);
            const uint32_t a = from[0], b = from[record/4], c = from[2*record/4], d = from[3*record/4];
            const auto pair = [](uint32_t x, uint32_t y) { return (x & 0xff00ff) | (y & 0xff00ff) << 8; };
            const uint32_t ac = pair(a, b), bd = pair(a >> 8, b >> 8), eg = pair(c, d), fh = pair(c >> 8, d >> 8);
            const uint32_t at = to+row+t*beside;
            *nn::words(at) = (ac & 0xffff) | eg << 16;
            *nn::words(at+16) = (bd & 0xffff) | fh << 16;
            *nn::words(at+beside) = ac >> 16 | (eg & 0xffff0000);
            last = at+beside+16;
            *nn::words(last) = bd >> 16 | (fh & 0xffff0000);
        }
    }
    if (n) nn::settle(last);
}

// During the first pass over K this processor has no V to bring. Give every lane of the SFPU its row's bits once for all heads.
// In each row, vector t (the even or odd columns of a half) has the bits for tile t, shifted by the lane's even column.
inline void supply_bits(const Chunk& chunk, const Part& part) {
    const uint32_t bits = get_write_ptr(cb_list+values);
    for (uint32_t j = part.from/chunks; j*chunks < part.to; ++j) {
        if (listed(chunk, part.block)) {
            noc_async_read_one_packet(list_at(part, j, 4*in_batch), bits, 4*bits_words);
            noc_async_read_barrier();
            invalidate_l1_cache();
        } else {
            all_seen(chunk, part.block, j, bits);
        }
        cb_reserve_back(cb_masks, 1);
        const auto to = nn::words(get_write_ptr(cb_masks));
        for (uint32_t r = 0; r < 32; ++r) {
#pragma GCC unroll 2
            for (uint32_t h = 0; h < 2; ++h) {
                const uint32_t a = nn::words(bits)[word_of(2*h, r)], b = nn::words(bits)[word_of(2*h+1, r)];
                const auto row = to+half(32, r, h, 16);
#pragma GCC unroll 8
                for (uint32_t l = 0; l < 16; l += 2) row[l] = a << l, row[l+1] = b << l;
            }
        }
        nn::settle(to+1023);
        cb_push_back(cb_masks, 1);
        if (folded) {
            cb_wait_front(cb_help, 1);
            invalidate_l1_cache();
            const auto task = nn::words(get_read_ptr(cb_help));
            by_processor<false>(task[0], task[1], task[2]);
            cb_pop_front(cb_help, 1);
        }
    }
}

// K or V of a part, and with V what the rows look at. shared: how many batches the crew has had. Tile c of a batch comes from the core with the place
// c%crew. All of them go through the same batches, and nobody is more than one ahead, for each needs the tiles of all others. So a flag that
// counts for all of them together says that every one is there, and a batch has the same address on all.
//
// While the records of a batch are sorted, those of the next one are on their way, and the numbers of the one behind it: nobody waits for GDDR.
inline void supply(const Chunk& chunk, const Part& part, uint32_t& shared, bool second = false) {
    // Tiles from one with 32 positions to the next. V has all numbers of these positions in a row, and K those of the next ones between them.
    constexpr uint32_t cb = values ? cb_values : cb_keys, below = values ? tiles : 1, rows = values ? 1 : tiles;
    const uint32_t me = nn::me(), plane = get_common_arg_val<uint32_t>(values ? 6 : 4), end = (part.to+chunks-1)/chunks;
    constexpr uint32_t batch = values ? batch_tiles : keys_in_batch;
    const bool mask = folded && !values && second && listed(chunk, part.block);
    const auto mask_at = [](uint32_t j) { return get_write_ptr(cb_seen)+j%2*4*bits_words; };
    const bool wanted = listed(chunk, part.block), bits = values && wanted && !folded;         // Rows that see all need no bits for their weights.
    const auto pages = nn::words(get_common_arg_val<uint32_t>(2))+chunk.slot*256;
    const auto tiles_of = [&](uint32_t j) { return least(chunks, part.to-j*chunks); };
    const auto numbers_at = [](uint32_t j) { return get_write_ptr(cb_list+values)+j%3*4*in_batch; };
    const auto room_at = [](uint32_t j) { return get_write_ptr(cb_room+values)+j%2*brought*record; };
    const auto ask = [&](uint32_t j) {                      // for the numbers of the groups of a batch
        if (j >= end) return;
        if (wanted) noc_async_read_one_packet(list_at(part, j, 0), numbers_at(j), 4*in_batch);
        else for (uint32_t i = 0; i < in_batch; ++i) nn::words(numbers_at(j))[i] = j*in_batch+i;
    };
    const auto bring = [&](uint32_t j) -> uint32_t {        // the records of these groups, those of this core
        if (j >= end) return 0;
        if (mask) noc_async_read_one_packet(list_at(part, j, 4*in_batch), mask_at(j), 4*bits_words);
        if (bits) {
            cb_reserve_back(cb_seen, 1);
            noc_async_read_one_packet(list_at(part, j, 4*in_batch), get_write_ptr(cb_seen), 4*bits_words);
        }
        uint32_t k = 0;
        for (uint32_t c = part.place; c < tiles_of(j); c += crew)
            for (uint32_t i = c*in_tile; i < (c+1)*in_tile; ++i, ++k)
                noc_async_read_one_packet(record_at(plane, pages, nn::words(numbers_at(j))[i], part.v), room_at(j)+record*k, record);
        return k;
    };
    uint32_t j = part.from/chunks;
    ask(j);
    noc_async_read_barrier();
    invalidate_l1_cache();
    ask(j+1);
    uint32_t here = bring(j);
    noc_async_read_barrier();
    for (; j < end; ++j) {
        if (bits) cb_push_back(cb_seen, 1);
        invalidate_l1_cache();
        ask(j+2);
        const uint32_t next = bring(j+1);
        cb_reserve_back(cb, batch);
        const uint32_t to = get_write_ptr(cb), n = tiles_of(j);
        if (crew > 1) others(me, [&](uint32_t i) { nn::raise(i, get_semaphore(sem_room+values)); });
        const uint32_t tile = to+part.place*below*tile_bytes;
        const bool help = folded && !values && !second;
        if (help) {                                         // The other processor can take these while the NoC copies the rest.
            cb_reserve_back(cb_help, 1);
            const auto task = nn::words(get_write_ptr(cb_help));
            task[0] = here, task[1] = room_at(j), task[2] = tile;
            nn::settle(get_write_ptr(cb_help)+8);
            cb_push_back(cb_help, 1);
        }
        // sort waits for all that has been asked for, including the next batch.
        if (folded && crew == 2 && !help) {
            four_rows(here, room_at(j), tile);
            sort<true, crew*below, values ? 1 : chunks, true, 1>(here, room_at(j), tile);
        } else {
            if (folded && !help) by_processor<values>(here, room_at(j), tile);
            sort<true, crew*below, values ? 1 : chunks, folded>(here, room_at(j), tile);
        }
        if (help) cb_reserve_back(cb_help, 1);               // Just one page: it has been returned, and all stores are in L1.
        if (mask)
            for (uint32_t c = part.place; c < n; c += crew) expand(mask_at(j), c, to+(batch_tiles+c)*tile_bytes);
        here = next;
        if (crew > 1) {
            ++shared;
            nn::until(nn::words(get_semaphore(sem_room+values)), shared*(crew-1));
            others(me, [&](uint32_t i) {
                for (uint32_t c = part.place; c < n; c += crew)
                    for (uint32_t t = 0; t < rows+mask; ++t) {
                        const uint32_t there = to+(c*below+t*chunks)*tile_bytes;
                        noc_async_write_one_packet(there, nn::at(i, there), tiles/rows*tile_bytes);
                    }
            });
            noc_async_write_barrier();
            others(me, [&](uint32_t i) { nn::raise(i, get_semaphore(sem_there+values)); });
            nn::until(nn::words(get_semaphore(sem_there+values)), shared*(crew-1));
        }
        cb_push_back(cb, batch);
    }
}
}  // namespace

void kernel_main() {
    const Chunk chunk;
    if (!chunk.n) return;
    const uint32_t me = nn::me(), lengths = take_lengths(chunk);
    if (values) {
        nn::settle(lengths+4*(chunk.blocks-1));
        cb_push_back(cb_lengths, 1);
    }
    if (values) make_ones();
    if (values && folded) make_identity();
    if (values && NN_NORM) take_scales(cb_scale, 1);
    const Parts parts(lengths, chunk.blocks);
    uint32_t shared = 0;
    parts.each(me, [&](const Part& part) {
        // The gates of a head are behind its queries.
        const auto column = [&](uint32_t u) { return NN_AT_Q+part.head(u)*wide*tiles; };
        if (!values) {
            for (uint32_t u = 0; u < hands; ++u) take_projections(NN_NORM ? cb_raw : cb_queries, part.block, column(u), tiles);
            for (uint32_t i = 0; i < passes; ++i) supply(chunk, part, shared, i != 0);
            if (part.ends()) {
                for (uint32_t u = 0; u < hands; ++u) {
                    cb_wait_front(cb_out, tiles);
                    const uint32_t first = (part.block*heads+part.head(u))*tiles, size = get_tile_size(cb_out);
                    for (uint32_t t = 0; t < tiles; ++t)
                        noc_async_write(get_read_ptr(cb_out)+t*size, nn::page(get_common_arg_val<uint32_t>(9), size, first+t), size);
                    noc_async_writes_flushed();
                    cb_pop_front(cb_out, tiles);
                }
            } else {
                cb_wait_front(cb_full, 1);
                const uint32_t core = parts.next(me), to = get_write_ptr(cb_landing), size = get_tile_size(cb_outs);
                noc_async_write(get_write_ptr(cb_outs), nn::at(core, to), hands*tiles*size);
                noc_async_write(get_write_ptr(cb_sums), nn::at(core, to+hands*tiles*size), hands*size);
                if (!NN_NORM) noc_async_write(get_write_ptr(cb_shifts), nn::at(core, to+hands*(tiles+1)*size), hands*size);
                nn::tell(core, get_semaphore(sem_landed));
                cb_pop_front(cb_full, 1), cb_push_back(cb_sent, 1);
            }
        } else {
            if (NN_NORM) take_turns(cb_turns, cb_scratch, chunk, part.block);
            if (!NN_NORM) supply_bits(chunk, part);
            supply(chunk, part, shared);
            if (!part.begins()) {
                nn::until(nn::words(get_semaphore(sem_landed)), 1);
                cb_push_back(cb_landing, landing);
            }
            if (NN_GATE && part.ends())
                for (uint32_t u = 0; u < hands; ++u) take_projections(cb_gates, part.block, column(u)+tiles, tiles);
        }
    });
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
