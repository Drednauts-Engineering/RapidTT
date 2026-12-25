#pragma once
// The writer's NoC barrier and the command boundary protect the retained shards.
namespace turbo {
constexpr uint32_t temp = 8320;
inline uint64_t shard(uint32_t worker,uint32_t addr) {
    const auto c=get_virtual_coord_from_worker_logical_coord(worker%11,worker/11);
    return get_noc_addr(c.x,c.y,addr);
}
// The first 110 tasks retain [X, squares] locally. Tasks 110..127 use the
// first 1600 bytes of workers 22..39: only workers 0..19 receive tiles of
// the router or Q_a while Normalize still reads the squares of other tasks.
template<bool own = true>
inline uint64_t state(uint32_t base, [[maybe_unused]] uint32_t task) {
#if defined(TURBO_STATE) && TURBO_STATE == 2
    if (task >= 110) return shard(task-110+22,base);
#endif
    if constexpr (own) return get_noc_addr(base+temp);
    return shard(task,base+temp);
}
inline void collapse(uint32_t base,uint32_t task,uint32_t x,uint32_t sums) {
    const auto dst = state(base,task);
    noc_async_write(x,dst,1280);
    for (uint32_t j=0;j<5;++j)
        noc_async_write(sums+j*256,dst+1280+j*64,64);
}
inline void partials(uint32_t base,uint32_t task,uint32_t dst) {
    noc_async_read(state(base,task),dst,1280);
    for (uint32_t i=0;i<16;++i)
        noc_async_read(state<false>(base,16*(task/16)+i)+1280,dst+2560+320*i,320);
}
inline void qa(uint32_t base,uint32_t row,uint32_t part,uint32_t src) {
    const auto image=shard(part,base+32*row);
    for (uint32_t f=0;f<20;++f) noc_async_write(src+32*f,image+256*f,32);
}
inline void router(uint32_t base,uint32_t row,uint32_t part,uint32_t src) {
    // 20 senders x 2 halves x (8 faces of hi, 8 of lo) x M8.
    // No face straddles a 320-column producer or a 256-column split.
    for (uint32_t f=0;f<20;++f) {
        const uint32_t face=20*part+f;
        const auto image=shard(face/16,base+(face%16/8)*4096+(face%8)*256+row*32);
        noc_async_write(src+640+32*f,image,32);
        noc_async_write(src+1280+32*f,image+2048,32);
    }
    // One status per producer. The four never-written slots retain zero.
    // Every K split contains status for every producer that starts in it.
    noc_async_write(src+1920,shard(part*5/4,base+8192+16*row),16);
}
}
