// Rows of the n-gram table: 256 E4M3FN values and their 8 UE8M0 scales, 15 rows per 4 KiB page.
#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <numeric>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <vector>

namespace {
constexpr int page = 4096, per_page = 15, row = 264, width = 256;
constexpr int bounds = -2, cut = -3, inexact = -10001, nonfinite = -10002, stopped = -10003;
constexpr unsigned single_issuer = 1u << 12, defer_taskrun = 1u << 13;  // IORING_SETUP_*, of Linux 6.0 and 6.1: the headers of Ubuntu 22.04 lack them

// A nonzero product has four significant bits at most, and its smallest
// magnitude is 2^-136. Construct FP32 bits exactly even with FTZ/DAZ set.
constexpr uint32_t product(int value, int scale) {
    const uint32_t sign = uint32_t(value >> 7) << 31;
    const int mag = value & 127;
    if (mag == 127 || scale == 255) return 0x7fc00000;
    if (!mag) return sign;
    int exp = scale + std::max(1, mag >> 3) - 7; // biased FP32 exponent
    int mant = (mag & 7) + (mag >= 8 ? 8 : 0);
    while (mant < 8) { mant <<= 1; --exp; }
    if (exp >= 255) return sign | 0x7f800000;
    if (exp <= 0) return sign | (uint32_t(mant) << (19 + exp));
    return sign | (uint32_t(exp) << 23) | (uint32_t(mant - 8) << 20);
}

const auto lut = [] {
    std::array<uint32_t, 65536> t{};
    for (int i = 0; i < 65536; ++i) t[i] = product(i & 255, i >> 8);
    return t;
}();

int decode(const uint8_t* src, uint16_t* out) {
    uint32_t bad = 0, low = 0;
    for (int b = 0; b < 8; ++b) {
        const auto* table = lut.data() + 256 * src[width + b];
        for (int j = 32*b; j < 32*b + 32; ++j) {
            const uint32_t u = table[src[j]];
            bad |= (u & 0x7f800000) == 0x7f800000;
            low |= u;
            out[j] = u >> 16;
        }
    }
    return bad ? nonfinite : low & 65535 ? inexact : 0;
}

int read_all(int fd, void* data, int size, off_t offset) {
    ssize_t n;
    do { n = pread(fd, data, size, offset); } while (n < 0 && errno == EINTR);
    return n < 0 ? -errno : n != size ? cut : 0;
}

bool inside(const uint64_t* keys, int64_t count, int64_t limit) {
    for (int64_t i = 0; i < count; ++i)
        if (keys[i] >= uint64_t(limit) || keys[i]/per_page > INT64_MAX/page) return false;
    return true;
}

// Keeps many pages at a time on their way from the drive, for one system call every few of them. The thread that makes it uses it.
class Ring {
    static constexpr unsigned depth = 64;
    io_uring_params p{};
    int ring;
    void *queues = MAP_FAILED, *entries = MAP_FAILED;
    size_t queue_bytes = 0, entry_bytes = 0;
    uint8_t* room = nullptr;

    unsigned* word(unsigned offset) const { return reinterpret_cast<unsigned*>(static_cast<char*>(queues)+offset); }

public:
    Ring() {
        p.flags = single_issuer | defer_taskrun;
        ring = int(syscall(__NR_io_uring_setup, depth, &p));
        if (ring < 0) return;
        queue_bytes = std::max<size_t>(p.sq_off.array+p.sq_entries*sizeof(unsigned), p.cq_off.cqes+p.cq_entries*sizeof(io_uring_cqe));
        entry_bytes = p.sq_entries*sizeof(io_uring_sqe);
        queues = mmap(nullptr, queue_bytes, PROT_READ|PROT_WRITE, MAP_SHARED|MAP_POPULATE, ring, IORING_OFF_SQ_RING);
        entries = mmap(nullptr, entry_bytes, PROT_READ|PROT_WRITE, MAP_SHARED|MAP_POPULATE, ring, IORING_OFF_SQES);
        room = static_cast<uint8_t*>(std::aligned_alloc(page, size_t(depth)*page));
    }
    Ring(const Ring&) = delete;
    ~Ring() {
        if (queues != MAP_FAILED) munmap(queues, queue_bytes);
        if (entries != MAP_FAILED) munmap(entries, entry_bytes);
        if (ring >= 0) close(ring);
        std::free(room);
    }
    // Not where the kernel does not have it, or does not let us.
    bool open() const { return ring >= 0 && queues != MAP_FAILED && entries != MAP_FAILED && room; }

    // Reads the pages of the rows keys[wanted[0..count)] and calls done(index of the key, its page). Returns the first error, 0 if there is
    // none.
    template <class Done>
    int read(int fd, const uint64_t* keys, const int32_t* wanted, int64_t count, const int32_t* stop, Done done) {
        const unsigned mask = *word(p.sq_off.ring_mask), seen = *word(p.cq_off.ring_mask);
        auto *sqes = static_cast<io_uring_sqe*>(entries);
        auto *cqes = reinterpret_cast<const io_uring_cqe*>(word(p.cq_off.cqes));
        std::array<int32_t, depth> of;                  // what a place in `room` is for
        std::array<unsigned, depth> empty;
        unsigned places = depth, queued = 0, away = 0;  // queued: that the kernel does not know of yet
        for (unsigned i = 0; i < depth; ++i) empty[i] = i;
        int error = 0;
        int64_t next = 0;
        while (true) {
            if (!error && __atomic_load_n(stop, __ATOMIC_RELAXED)) error = stopped;
            unsigned tail = *word(p.sq_off.tail);
            while (!error && places && next < count) {
                const unsigned place = empty[--places], at = tail & mask;
                of[place] = wanted[next++];
                auto& s = sqes[at];
                std::memset(&s, 0, sizeof s);
                s.opcode = IORING_OP_READ;
                s.fd = fd;
                s.off = keys[of[place]]/per_page*page;
                s.addr = reinterpret_cast<uint64_t>(room+size_t(place)*page);
                s.len = page;
                s.user_data = place;
                word(p.sq_off.array)[at] = at;
                ++tail; ++queued; ++away;
            }
            __atomic_store_n(word(p.sq_off.tail), tail, __ATOMIC_RELEASE);
            if (!away) return error;
            const long n = syscall(__NR_io_uring_enter, ring, queued, std::min(away, depth/8), IORING_ENTER_GETEVENTS, nullptr, 0);
            if (n >= 0) queued -= unsigned(n);
            else if (errno != EINTR && errno != EAGAIN && errno != EBUSY) {
                room = nullptr;                         // what is still on its way keeps this memory
                return error ? error : -errno;
            }
            unsigned head = *word(p.cq_off.head);
            const unsigned end = __atomic_load_n(word(p.cq_off.tail), __ATOMIC_ACQUIRE);
            for (; head != end; ++head) {
                const auto& c = cqes[head & seen];
                const unsigned place = unsigned(c.user_data);
                const int said = c.res < 0 ? c.res : c.res != page ? cut : done(of[place], room+size_t(place)*page);
                if (said && !error) error = said;
                empty[places++] = place;
                --away;
            }
            __atomic_store_n(word(p.cq_off.head), head, __ATOMIC_RELEASE);
        }
    }
};

// Reads the pages of the rows keys[wanted[0..count)] and calls place(index of the key, its page). Four rings of 64 get all that the drive gives, 765,000 pages a second. More of them
// on their way would only let a step wait longer for its rows. 64 threads got 600,000, for more of the CPU, and 230 rows in 630 us, not in 600. The rings stay with the threads.
template <class Place>
int read_pages(int fd, const uint64_t* keys, const int32_t* wanted, int64_t count, const int32_t* stop, const Place& place) {
    constexpr int rings = 4;
    int error = 0, none = 0;
    #pragma omp parallel for schedule(static, 1) num_threads(rings) reduction(min:error) reduction(+:none)
    for (int r = 0; r < rings; ++r) {
        static thread_local Ring ring;
        const int64_t first = count*r/rings, end = count*(r+1)/rings;
        if (!ring.open()) none = 1;
        else if (first < end) error = ring.read(fd, keys, wanted+first, end-first, stop, place);
    }
    if (none && !error) {
        #pragma omp parallel for schedule(dynamic, 1) num_threads(int(std::min<int64_t>(64, count))) reduction(min:error)
        for (int64_t k = 0; k < count; ++k) {
            alignas(page) uint8_t data[page];
            const int said = __atomic_load_n(stop, __ATOMIC_RELAXED) ? stopped : read_all(fd, data, page, keys[wanted[k]]/per_page*page);
            error = std::min(error, said ? said : place(wanted[k], data));
        }
    }
    return error;
}
} // namespace

// BF16 rows for a step, usable only on success, each at its place in a table of them. fd is open with O_DIRECT, so that a random read of this large file leaves the page cache alone. -1 args,
// -2 bounds, -3 short read, -10002 nonfinite, -10001 inexact, otherwise -errno.
extern "C" int rapid_ngram_places(int fd, const uint64_t* keys, const int32_t* places, int64_t count, int64_t limit, uint16_t* out) {
    if (fd < 0 || !keys || !places || !out || count <= 0 || count > 1048576 || limit <= 0) return -1;
    if (!inside(keys, count, limit)) return bounds;
    static const int32_t go_on = 0;
    std::vector<int32_t> all(count);
    std::iota(all.begin(), all.end(), 0);
    return read_pages(fd, keys, all.data(), count, &go_on, [&](int32_t i, const uint8_t* data) { return decode(data+keys[i]%per_page*row, out+int64_t(places[i])*width); });
}

// The same for the many rows of a chunk of a prompt, whose keys may repeat: every row is read once. Returns how many rows it has read, or an error as above; -10003: another thread has set
// `stop`.
extern "C" int64_t rapid_ngram_table(int fd, const uint64_t* keys, int64_t count, int64_t limit, const int32_t* stop, uint16_t* out) {
    if (fd < 0 || !keys || !stop || !out || count <= 0 || count > 1048576 || limit <= 0) return -1;
    if (!inside(keys, count, limit)) return bounds;
    std::vector<int32_t> rows, next(count, -1);         // where a row stands first, and from each place on where it stands again
    rows.reserve(count);
    {
        const int bits = std::bit_width(uint64_t(count))+1;
        std::vector<int32_t> seen(size_t(1) << bits, -1);
        for (int32_t i = 0; i < count; ++i) {
            size_t at = keys[i]*0x9e3779b97f4a7c15 >> (64-bits);
            while (seen[at] >= 0 && keys[seen[at]] != keys[i]) at = (at+1) & (seen.size()-1);
            if (seen[at] < 0) rows.push_back(seen[at] = i);
            else { next[i] = next[seen[at]]; next[seen[at]] = i; }
        }
    }
    const auto place = [&](int32_t i, const uint8_t* data) {
        const int said = decode(data+keys[i]%per_page*row, out+int64_t(i)*width);
        for (int32_t j = next[i]; j >= 0; j = next[j]) std::memcpy(out+int64_t(j)*width, out+int64_t(i)*width, width*sizeof *out);
        return said;
    };
    const int error = read_pages(fd, keys, rows.data(), int64_t(rows.size()), stop, place);
    return error ? error : int64_t(rows.size());
}
