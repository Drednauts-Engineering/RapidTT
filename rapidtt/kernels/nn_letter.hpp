#pragma once
// A letter to the cores in the memory that push weights (nn_push.hpp: Letter), from a processor on NoC 0: at one of the two of every bank NoC 1 leads to the GDDR and
// not to the core.
#include "nn_io.hpp"

namespace nn::letter {
// args: the first of 17 common arguments: where the senders look for it, and which cores they are (nn/push.py: Mail)
inline void send(uint32_t from, uint32_t bytes, uint32_t args) {
    const uint32_t to = get_common_arg_val<uint32_t>(args);
    for (uint32_t k = 1; k <= 16; ++k) {
        const uint32_t sender = get_common_arg_val<uint32_t>(args+k);
        noc_async_write_one_packet<true, true>(from, get_noc_addr(sender & 0xffff, sender >> 16, to), bytes);
    }
    noc_async_posted_writes_flushed();
}

// To the first cores the first units of experts that are in the GDDR (nn_push.hpp: Letter, 1). There is one sender for the even cores and one for the others: each of them needs
// one, or the next letter could come before it has read this one.
struct Experts {
    static constexpr uint32_t most = 16;
    nn::word* line;
    uint32_t count = 0;

    void add(uint32_t address, uint32_t core, uint32_t units) {
        const auto pair = line+4+count/2*4;
        pair[0] = 1;
        pair[1+count%2] = address;
        pair[3] = (count%2 ? pair[3] : 0) | (core | units << 8) << 16*(count%2);
        ++count;
    }

    // kind: with what is needed earlier. to, flag: where the cores want them, and where each counts what has come. args: of send()
    void send(uint32_t kind, uint32_t to, uint32_t flag, uint32_t args) const {
        line[0] = kind;
        line[1] = count;
        line[2] = to;
        line[3] = flag;
        nn::settle(line+3);
        letter::send(reinterpret_cast<uint32_t>(line), 16*(1+(count+1)/2), args);
    }
};
}  // namespace nn::letter
