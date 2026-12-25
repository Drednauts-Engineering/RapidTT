#pragma once
// Physical M8, one W acquisition per expert/stripe. GU and Down have
// distinct slab lifetimes; no cross-core polls, writes to CBs, or flags.
namespace zpf {
constexpr uint32_t pages=110*48, bytes=4096, shards=4;
constexpr uint32_t copies(bool gate,uint32_t groups) {
    // Each 4 KiB page becomes four 1 KiB runs on successive workers.
    // Two GU images (when they fit); up to three disjoint 36-owner
    // Down images. Choose by stripe, not by worker, across worker wrap.
    return gate ? 1+(groups<=pages/40) : 1+(groups<=pages/18)+(groups<=pages/27);
}
constexpr uint32_t bank(uint32_t block,uint32_t t,uint32_t copy,uint32_t images) {
    // All permitted divisions give whole rotations over the 110 workers.
    // Split the worker's 192 KiB vertically, then shear successive images
    // by 36 workers so they cannot target the same core for the same K.
    const uint32_t range=pages*shards/images;
    const uint32_t key=block*shards+t+36*copy;
    return copy*range+(key<range ? key : key-range);
}
template<uint32_t m,typename T>
inline uint64_t middle(const T& t,uint32_t first,uint32_t p,uint32_t k,uint32_t offset=0) {
    static_assert(m==8);
    const uint32_t page=(first+p)*9+k;
    return t.get_noc_addr(page/4,page%4*bytes+offset);
}
}
