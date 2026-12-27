// The rows of the n-gram table that a step needs: which of them the card has, which ones the host, and the others from the file (rapidtt/v41/engram.py).
//
// There are two caches, and in each the row goes that nobody has used for the longest time. The program v41_engram_gather fills the one on the card. The other one is in the memory of the
// host. rapid_engram_step() has the tokens: what neither cache has gets a place in the one of the host, and a thread begins to read it there, first for the first layer. Then
// rapid_engram_commands() gives the card its commands, one layer after the other, and rapid_engram_rows() what the card lacks, as soon as the rows of this layer are there. Nobody takes a
// place away that the step itself uses.
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#if defined(__x86_64__)
#include <immintrin.h>
#else
#include "avx2neon_min.h"   // AVX2/SSE shim for other hosts (aarch64 NEON)
#endif
#include <mutex>
#include <thread>
#include <vector>

namespace {
using Key = uint64_t;
constexpr int layers = 2, order = 4, heads = 24, width = 256;
constexpr int bad = -1, full = -20001, lost = -20002;
constexpr auto AWAKE = std::chrono::milliseconds(2);            // the rows of a draft are asked for so long behind those of the tokens ahead of it, and to wake up would take the thread .1 ms
// Reads the rows of so many keys from the file, each to its place in a table of them: 0, or an error below it (ngram.cpp: rapid_ngram_places).
using Read = int(int fd, const Key* keys, const int32_t* places, int64_t count, int64_t limit, uint16_t* out);

class Cache {
    struct Place { Key key; int32_t older, newer; uint32_t step; };         // the places in the order of their use, a ring: `size` is between the newest one and the oldest one
    struct Slot { Key key; int32_t place; };                                // -1: free. A key is in the first free slot from its home on
    const int32_t size;
    int32_t used = 0;
    int shift = 63;
    std::vector<Place> places;
    std::vector<Slot> slots;

    size_t home(Key k) const { return k*0x9e3779b97f4a7c15 >> shift; }
    size_t mask() const { return slots.size()-1; }

    void newest(int32_t at) {
        places[at].older = places[size].older, places[at].newer = size;
        places[places[size].older].newer = at, places[size].older = at;
    }
    void leave(int32_t at) {
        const Place p = places[at];
        places[p.older].newer = p.newer, places[p.newer].older = p.older;
    }
    void forget(Key k) {
        size_t hole = home(k);
        while (slots[hole].key != k) hole = (hole+1) & mask();
        for (size_t i = (hole+1) & mask(); slots[i].place >= 0; i = (i+1) & mask())             // who would not be found behind the hole goes into it
            if (((i-home(slots[i].key)) & mask()) >= ((i-hole) & mask())) slots[hole] = slots[i], hole = i;
        slots[hole].place = -1;
    }

public:
    int64_t taken = 0;                      // from a key that was there before

    explicit Cache(int32_t n) : size(n), places(n+1) {
        size_t many = 2;
        for (; many < 2*size_t(n); many *= 2) --shift;
        slots.resize(many);
        clear();
    }
    void clear() {
        used = 0;
        places[size].older = places[size].newer = size;
        std::fill(slots.begin(), slots.end(), Slot{0, -1});
    }
    int32_t rows() const { return used; }
    // Most of this is not in the caches of the processor. So it hears first what comes.
    void soon(Key k) const { __builtin_prefetch(&slots[home(k)]); }
    void soon_take(size_t many) const {
        int32_t at = used < size ? size : places[size].newer;
        for (; many && at != size; --many, at = places[at].newer) soon(places[at].key);
    }
    int32_t find(Key k) const {
        for (size_t i = home(k); slots[i].place >= 0; i = (i+1) & mask())
            if (slots[i].key == k) return slots[i].place;
        return -1;
    }
    // Whether the step has not used it before.
    bool use(int32_t at, uint32_t now) {
        if (places[at].step == now) return false;
        places[at].step = now;
        leave(at), newest(at);
        return true;
    }
    // A place for a key that has none. -1: the step uses them all.
    int32_t take(Key k, uint32_t now) {
        int32_t at = used;
        if (used < size) ++used;
        else {
            at = places[size].newer;
            if (places[at].step == now) return -1;
            forget(places[at].key), leave(at), ++taken;
        }
        size_t i = home(k);
        while (slots[i].place >= 0) i = (i+1) & mask();
        slots[i] = {k, at};
        places[at].key = k, places[at].step = now;
        newest(at);
        return at;
    }
};

class Engram {
    struct Layer { Key factor[order], rows[heads], first[heads]; };
    struct Upload { uint32_t address, page, step; };

    const std::vector<Key> tokens;          // compressed IDs
    const int64_t pad, limit;
    Layer layer[layers];
    Cache card, host;
    uint16_t* const table;                  // the cache of the host
    Read* const read;
    std::vector<Key> keys[layers];          // of the step
    std::vector<Upload> uploads;            // for a place on the card: where its row comes from in the step that takes it there
    uint32_t now = 0;
    // what the thread reads, one layer after the other
    std::vector<Key> cold;
    std::vector<int32_t> places;
    size_t upto[layers] = {};               // how many there are with those of each layer
    int file = -1, said[layers] = {};       // for each layer 0, or an error of it or of one before it
    std::atomic<int> there{layers};         // so many layers have their rows, or there was an error
    bool over = false;
    std::mutex mutex;
    std::condition_variable change;
    std::thread reader;

    void work() {
        std::unique_lock lock(mutex);
        while (true) {
            change.wait(lock, [&] { return over || there.load(std::memory_order_relaxed) < layers; });
            if (over) return;
            for (int l = there.load(std::memory_order_relaxed), error = 0; l < layers; ++l) {
                lock.unlock();
                const size_t first = l ? upto[l-1] : 0;
                if (!error && first < upto[l]) error = read(file, cold.data()+first, places.data()+first, int64_t(upto[l]-first), limit, table);
                said[l] = error;
                lock.lock();
                there.store(l+1, std::memory_order_release);
                change.notify_all();
            }
            lock.unlock();
            for (const auto end = std::chrono::steady_clock::now()+AWAKE; there.load(std::memory_order_relaxed) == layers && std::chrono::steady_clock::now() < end;)
                for (int i = 0; i < 32; ++i) _mm_pause();
            lock.lock();
        }
    }
    void clear() { card.clear(), host.clear(); }

public:
    int64_t hits = 0, misses = 0, again = 0;        // of the card: rows that it had, that it got, and that a step needed twice
    int64_t found = 0, reads = 0;                   // of the host: rows that the card lacked, in its memory and in the file

    Engram(const Key* ids, int64_t count, int64_t pad, const Key* numbers, int32_t on_card, int32_t on_host, uint16_t* table, int64_t limit, Read* read)
        : tokens(ids, ids+count), pad(pad), limit(limit), card(on_card), host(on_host), table(table), read(read), uploads(on_card) {
        std::memcpy(layer, numbers, sizeof layer);
        reader = std::thread([this] { work(); });
    }
    ~Engram() {
        wait();
        { std::lock_guard lock(mutex); over = true; }
        change.notify_all();
        reader.join();
    }

    // Until the thread has read everything for this layer and those before it: 0, or its error. Then neither cache can be trusted.
    int wait(int layer = layers-1) {
        for (int i = 0; i < 100000 && there.load(std::memory_order_acquire) <= layer; ++i) _mm_pause();         // some 100 us and more: to sleep and wake up would take as long again
        if (there.load(std::memory_order_acquire) <= layer) {
            std::unique_lock lock(mutex);
            change.wait(lock, [&] { return there.load(std::memory_order_relaxed) > layer; });
        }
        const int error = said[layer];
        if (error) {
            if (layer < layers-1) wait();           // the thread says the same of the layers behind it
            clear();
            for (int& e : said) e = 0;
        }
        return error;
    }

    int step(int fd, const int64_t* last, int n) {
        if (const int error = wait()) return error;
        ++now;
        for (auto& k : keys) k.resize(size_t(n)*heads);
        for (int i = 0; i < n; ++i) {
            Key id[order];
            bool image = false;             // no n-gram reaches over one
            for (int j = 0; j < order; ++j) {
                int64_t t = last[i*order+j];
                if (t < 0) return bad;
                image |= t >= int64_t(tokens.size());
                id[j] = tokens[image ? pad : t];
            }
            for (int l = 0; l < layers; ++l) {
                const auto& [factor, rows, first] = layer[l];
                Key code = id[0]*factor[0];
                for (int j = 1; j < order; ++j) {
                    code ^= id[j]*factor[j];
                    for (int h = (j-1)*heads/(order-1); h < j*heads/(order-1); ++h) keys[l][i*heads+h] = first[h]+code%rows[h];
                }
            }
        }
        for (const auto& some : keys)
            for (Key k : some) card.soon(k), host.soon(k);
        // First what is there already, so that nothing takes its place.
        cold.clear(), places.clear();
        for (int l = 0; l < layers; ++l) {
            for (Key k : keys[l]) {
                if (const int32_t at = card.find(k); at >= 0) card.use(at, now);
                else if (const int32_t row = host.find(k); row >= 0) found += host.use(row, now);
                else cold.push_back(k);
            }
            upto[l] = cold.size();
        }
        host.soon_take(cold.size()), card.soon_take(cold.size());
        size_t count = 0, from = 0;
        for (size_t& end : upto) {
            for (; from < end; ++from) {
                const Key k = cold[from];
                if (host.find(k) >= 0) continue;                // twice in this step
                const int32_t row = host.take(k, now);
                if (row < 0) return full;
                cold[count++] = k, places.push_back(row);
            }
            end = count;
        }
        cold.resize(count);
        reads += count;
        if (count) {
            file = fd;
            { std::lock_guard lock(mutex); there.store(upto[0] ? 0 : 1, std::memory_order_release); }       // without rows for the first layer nobody waits for the thread
            change.notify_all();
        }
        return int(count);
    }

    // For n rows of the step, from `begin` on, [n][heads][2] words for v41_engram_gather: a buffer, and in the lower half a page of it. In the upper half the place on the card where the row goes
    // as well, plus one. Whatever the card lacks comes in the pages of `upload`: their places in the cache of the host. Returns how many.
    int commands(int l, int begin, int n, uint32_t cache, uint32_t upload, uint32_t* words, int32_t* wanted) {
        if (l < 0 || l >= layers || begin < 0 || n < 1 || size_t(begin+n)*heads > keys[l].size()) return bad;
        const Key* k = keys[l].data()+begin*heads;
        int pages = 0;
        for (int i = 0; i < n*heads; ++i, words += 2) {
            int32_t at = card.find(k[i]);
            if (at < 0) {
                const int32_t row = host.find(k[i]);
                if (row < 0) return lost;
                if ((at = card.take(k[i], now)) < 0) return full;
                host.use(row, now);
                uploads[at] = {upload, uint32_t(pages), now};
                words[0] = upload, words[1] = uint32_t(at+1) << 16 | uint32_t(pages);
                wanted[pages++] = row;
            } else if (uploads[at].step == now) {
                words[0] = uploads[at].address, words[1] = uploads[at].page;
                ++again;
            } else {
                card.use(at, now);
                words[0] = cache, words[1] = at;
                ++hits;
            }
        }
        misses += pages;
        return pages;
    }

    int rows(int layer, const int32_t* wanted, int count, uint16_t* out) {
        if (layer < 0 || layer >= layers) return bad;
        if (const int error = wait(layer)) return error;
        for (int i = 0; i < count; ++i) std::memcpy(out+size_t(i)*width, table+size_t(wanted[i])*width, width*sizeof *out);
        return 0;
    }

    void counts(int64_t* out) const {
        const int64_t all[] = {hits, misses, again, card.taken, card.rows(), found, reads};
        std::memcpy(out, all, sizeof all);
    }
};
}  // namespace

// numbers: for each layer the factors of the tokens, the last one first, and for each head how many rows it has and the first of them. table: room for on_host rows. limit: the rows of the file.
extern "C" void* rapid_engram_new(const Key* tokens, int64_t count, int64_t pad, const Key* numbers, int32_t on_card, int32_t on_host, uint16_t* table, int64_t limit, Read* read) {
    if (!tokens || pad < 0 || pad >= count || !numbers || on_card < 1 || on_card > 65535 || on_host < 1 || !table || !read) return nullptr;
    return new Engram(tokens, count, pad, numbers, on_card, on_host, table, limit, read);
}
extern "C" void rapid_engram_delete(void* e) { delete static_cast<Engram*>(e); }
// tokens: the last four of each of n texts, the last one first. Returns how many rows the thread reads now. Errors: -1 a token below 0, -20001 more rows than a cache has places, and those of
// the read before this one.
extern "C" int rapid_engram_step(void* e, int fd, const int64_t* tokens, int n) { return static_cast<Engram*>(e)->step(fd, tokens, n); }
extern "C" int rapid_engram_commands(void* e, int layer, int begin, int n, uint32_t cache, uint32_t upload, uint32_t* words, int32_t* wanted) {
    return static_cast<Engram*>(e)->commands(layer, begin, n, cache, upload, words, wanted);
}
extern "C" int rapid_engram_rows(void* e, int layer, const int32_t* wanted, int count, uint16_t* out) { return static_cast<Engram*>(e)->rows(layer, wanted, count, out); }
extern "C" int rapid_engram_wait(void* e) { return static_cast<Engram*>(e)->wait(); }
extern "C" void rapid_engram_counts(void* e, int64_t* out) { static_cast<Engram*>(e)->counts(out); }
