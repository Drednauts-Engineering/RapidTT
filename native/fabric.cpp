#include "distributed_context.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <dlfcn.h>
#include <functional>
#include <map>
#include <poll.h>
#include <stdexcept>
#include <unistd.h>
#include <vector>

// Two ordered processes. SSH carries setup collectives, not model activations.
namespace {
using namespace tt::tt_metal::distributed::multihost;
using Data = ttsl::Span<std::byte>;
void require(bool condition, const char *msg) {
    if (!condition)
        throw std::runtime_error(msg);
}
struct Deferred final : Request {
    std::function<Status()> op;
    std::function<bool()> available;
    Status status;
    Status wait() override {
        if (op) {
            status = op();
            op = {};
        }
        return status;
    }
    std::optional<Status> test() override {
        if (op && !available())
            return std::nullopt;
        return wait();
    }
    void cancel() override { op = {}; }
    bool active() const override { return bool(op); }
};
struct Pair final : DistributedContext {
    int me, count, rx, tx, base;
    mutable std::map<int, std::deque<std::vector<std::byte>>> pending;
    Pair(int p, int n, int r, int t, int b = 0)
        : me(p), count(n), rx(r), tx(t), base(b) {
        id_ = generate_unique_id();
    }
    ContextPtr job_world() const override { return DistributedContext::get_current_world(); }
    Rank rank() const override { return Rank(me); }
    Size size() const override { return Size(count); }
    bool supports_fault_tolerance() const override { return false; }
    bool is_revoked() override { return false; }
    void revoke_and_shrink() override { throw std::runtime_error("cannot shrink pair"); }
    void abort(int error) const override { std::_Exit(error ? error : 1); }
    void io(bool send, void *p, size_t bytes) const {
        while (bytes) {
            auto n = send ? ::write(tx, p, bytes) : ::read(rx, p, bytes);
            if (n < 0 && errno == EINTR)
                continue;
            require(n > 0, "control channel closed");
            p = static_cast<char *>(p) + n;
            bytes -= n;
        }
    }
    void send(Data d, Rank r, Tag tag) const override {
        require(count == 2 && *r == 1 - me, "invalid peer");
        int h[] = {0x52545431, *tag, int(d.size())};
        io(true, h, sizeof h);
        io(true, d.data(), d.size());
    }
    void ssend(Data d, Rank r, Tag t) const override { send(d, r, t); }
    bool ready(Tag t, bool block = false) const {
        auto &q = pending[*t];
        while (q.empty()) {
            struct pollfd in{rx, POLLIN, 0};
            if (!block && poll(&in, 1, 0) <= 0)
                return false;
            int h[3];
            io(false, h, sizeof h);
            require(h[0] == 0x52545431 && h[2] >= 0 && h[2] < 1 << 26, "invalid setup message");
            auto &b = pending[h[1]].emplace_back(h[2]);
            io(false, b.data(), b.size());
        }
        return true;
    }
    size_t snoop_incoming_msg_size(Rank r, Tag t) const override {
        require(count == 2 && *r == 1 - me, "invalid sender");
        ready(t, true);
        return pending[*t].front().size();
    }
    void recv(Data d, Rank r, Tag t) const override {
        require(snoop_incoming_msg_size(r, t) == d.size(), "wrong receive size");
        auto &q = pending[*t];
        if (!d.empty())
            std::memcpy(d.data(), q.front().data(), d.size());
        q.pop_front();
    }
    RequestPtr isend(Data d, Rank r, Tag t) const override {
        send(d, r, t);
        auto a = std::make_shared<Deferred>();
        a->status = {rank(), t, int(d.size())};
        return a;
    }
    RequestPtr irecv(Data d, Rank r, Tag t) const override {
        auto a = std::make_shared<Deferred>();
        a->available = [=, this] { return ready(t); };
        a->op = [=, this] {
            recv(d, r, t);
            return Status{r, t, int(d.size())};
        };
        return a;
    }
    void exchange(Data d, Data o, int t) const {
        if (count == 1) {
            if (!d.empty())
                std::memmove(o.data(), d.data(), d.size());
            return;
        }
        if (!me)
            send(d, Rank(1), Tag(t));
        recv(o, Rank(1 - me), Tag(t));
        if (me)
            send(d, Rank(0), Tag(t));
    }
    void barrier() const override { exchange({}, {}, -1); }
    void broadcast(Data d, Rank r) const override {
        if (count > 1) {
            if (me == *r)
                send(d, Rank(1 - me), Tag(-2));
            else
                recv(d, r, Tag(-2));
        }
    }
    void gather(Data d, Data o, Rank r) const override {
        if (*r != me) {
            send(d, r, Tag(-3));
            return;
        }
        require(o.size() == d.size() * count, "wrong gather size");
        std::memmove(o.data() + me * d.size(), d.data(), d.size());
        if (count > 1)
            recv(o.subspan((1 - me) * d.size(), d.size()), Rank(1 - me), Tag(-3));
    }
    void scatter(Data d, Data o, Rank r) const override {
        if (*r != me) {
            recv(o, r, Tag(-4));
            return;
        }
        require(d.size() == o.size() * count, "wrong scatter size");
        if (count > 1)
            send(d.subspan((1 - me) * o.size(), o.size()), Rank(1 - me), Tag(-4));
        std::memmove(o.data(), d.data() + me * o.size(), o.size());
    }
    void all_gather(Data d, Data o) const override {
        require(o.size() == d.size() * count, "wrong all_gather size");
        std::memmove(o.data() + me * d.size(), d.data(), d.size());
        if (count > 1)
            exchange(d, o.subspan((1 - me) * d.size(), d.size()), -5);
    }
    void all_to_all(Data d, Data o) const override {
        require(o.size() == d.size() && o.size() % count == 0, "wrong all_to_all size");
        size_t n = d.size() / count;
        std::memmove(o.data() + me * n, d.data() + me * n, n);
        if (count > 1)
            exchange(d.subspan((1 - me) * n, n), o.subspan((1 - me) * n, n), -6);
    }
    void all_reduce(Data d, Data o, ReduceOp op, DType ty) const override {
        require(o.size() == d.size(), "reduce size");
        if (count == 1) {
            std::memmove(o.data(), d.data(), d.size());
            return;
        }
        std::vector<std::byte> tmp(d.size());
        exchange(d, tmp, -7);
        auto apply = [&]<typename T>() {
            require(d.size() % sizeof(T) == 0, "reduce align");
            for (size_t i = 0; i < d.size(); i += sizeof(T)) {
                T a, b;
                std::memcpy(&a, d.data() + i, sizeof a);
                std::memcpy(&b, tmp.data() + i, sizeof b);
                switch (op) {
                case ReduceOp::SUM:
                    a += b;
                    break;
                case ReduceOp::MAX:
                    a = std::max(a, b);
                    break;
                case ReduceOp::MIN:
                    a = std::min(a, b);
                    break;
                case ReduceOp::PROD:
                    a *= b;
                    break;
                case ReduceOp::LAND:
                    a = a && b;
                    break;
                case ReduceOp::LOR:
                    a = a || b;
                    break;
                case ReduceOp::BAND:
                    if constexpr (std::is_integral_v<T>) {
                        a &= b;
                        break;
                    } else
                        throw std::runtime_error("band");
                case ReduceOp::BOR:
                    if constexpr (std::is_integral_v<T>) {
                        a |= b;
                        break;
                    } else
                        throw std::runtime_error("bor");
                }
                std::memcpy(o.data() + i, &a, sizeof a);
            }
        };
        switch (ty) {
        case DType::BOOL:
        case DType::BYTE:
        case DType::UINT8:
            return apply.operator()<uint8_t>();
        case DType::INT8:
            return apply.operator()<int8_t>();
        case DType::INT16:
            return apply.operator()<int16_t>();
        case DType::UINT16:
            return apply.operator()<uint16_t>();
        case DType::INT32:
            return apply.operator()<int>();
        case DType::UINT32:
            return apply.operator()<unsigned>();
        case DType::INT64:
            return apply.operator()<int64_t>();
        case DType::UINT64:
            return apply.operator()<uint64_t>();
        case DType::FLOAT32:
            return apply.operator()<float>();
        case DType::FLOAT64:
            return apply.operator()<double>();
        default:
            throw std::runtime_error("unsupported reduce");
        }
    }
    void reduce(Data d, Data o, ReduceOp op, DType t, Rank r) const override {
        std::vector<std::byte> tmp(d.size());
        all_reduce(d, *r == me ? o : Data(tmp), op, t);
    }
    void reduce_scatter(Data d, Data o, ReduceOp op, DType t) const override {
        std::vector<std::byte> tmp(d.size());
        require(d.size() == o.size() * count, "scatter size");
        all_reduce(d, tmp, op, t);
        std::memcpy(o.data(), tmp.data() + me * o.size(), o.size());
    }
    void scan(Data d, Data o, ReduceOp op, DType t) const override {
        std::vector<std::byte> tmp(d.begin(), d.end());
        all_reduce(tmp, o, op, t);
        if (!me)
            std::memcpy(o.data(), tmp.data(), tmp.size());
    }
    ContextPtr duplicate() const override { return std::make_shared<Pair>(me, count, rx, tx, base); }
    ContextPtr split(Color c, Key k) const override {
        int a[] = {*c, *k}, b[2];
        exchange(ttsl::as_writable_bytes(DataInts(a)), ttsl::as_writable_bytes(DataInts(b)), -8);
        if (*c == SPLIT_COLOR_UNDEFINED)
            return {};
        if (a[0] != b[0])
            return std::make_shared<Pair>(0, 1, rx, tx, base ^ me);
        if (b[1] == *k)
            return duplicate();
        int i = int(b[1] < *k);
        return std::make_shared<Pair>(i, count, rx, tx, base ^ i ^ me);
    }
    using DataInts = ttsl::Span<int>;
    ContextPtr create_sub_context(DataInts ranks) const override {
        auto it = std::find(ranks.begin(), ranks.end(), me);
        if (it == ranks.end())
            return {};
        return std::make_shared<Pair>(it - ranks.begin(), ranks.size(), rx, tx, base ^ ranks[0]);
    }
    void translate_ranks_to_other_ctx(DataInts ranks, const ContextPtr &dst, DataInts result) const override {
        auto &other = dynamic_cast<const Pair &>(*dst);
        for (size_t i = 0; i < ranks.size(); ++i) {
            int r = ranks[i] ^ base ^ other.base;
            result[i] = r >= other.count ? -1 : r;
        }
    }
};
} // namespace
// TT-Metal 0.84.0 tells the cores in the memory of all cards of a mesh to stop (TensorPrefetcherManager::stop), those of the other host, too. It has no
// way to them, and ends the process. "All" is a function that it calls by its name, and this library is loaded before it. So here all of them are those
// of this host, a row of the mesh, as soon as somebody has said which ones these are.
namespace {
int row, cards;
std::atomic<int> asked;
}
extern "C" {
void rapid_prefetch_here(int rank, int count) { row = rank, cards = count; }
int rapid_prefetch_asked() { return asked; }            // how often TT-Metal has called it

void coordinate(void *self, unsigned, unsigned) asm("_ZN2tt8tt_metal11distributed14MeshCoordinateC1Ejj");
void range(void *self, const void *first, const void *last) asm("_ZN2tt8tt_metal11distributed19MeshCoordinateRangeC1ERKNS1_14MeshCoordinateES5_");
void range_set(void *self, const void *range) asm("_ZN2tt8tt_metal11distributed22MeshCoordinateRangeSetC1ERKNS1_19MeshCoordinateRangeE");
void *full_mesh_subset(void *result, const void *prefetcher) asm("_ZNK2tt8tt_metal11distributed23TensorPrefetcherManager16full_mesh_subsetEv");
void *full_mesh_subset(void *result, const void *prefetcher) {
    ++asked;
    if (!cards) {
        void *theirs = dlsym(RTLD_NEXT, "_ZNK2tt8tt_metal11distributed23TensorPrefetcherManager16full_mesh_subsetEv");
        return reinterpret_cast<decltype(&full_mesh_subset)>(theirs)(result, prefetcher);
    }
    alignas(16) std::byte room[3][512];                 // more than these classes need. They own no memory with two numbers in them
    coordinate(room[0], row, 0);
    coordinate(room[1], row, cards - 1);
    range(room[2], room[0], room[1]);
    range_set(result, room[2]);
    return result;
}
}

extern "C" int rapid_pair_context(int r, int in, int out) {
    try {
        DistributedContext::set_current_world(std::make_shared<Pair>(r, 2, in, out));
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "rapidtt pair: %s\n", e.what());
        return -1;
    }
}
