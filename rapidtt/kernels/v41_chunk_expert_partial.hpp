#pragma once
// Called by both data movers. Form only a subtree of Y's ordered FP32
// reduction. The owner accumulates from zero in slot order. The nonowner
// adds the local head *after* its tail, copying a singleton verbatim.
namespace zpref {
constexpr uint32_t skipped=0xfffffffeu;
struct Plan { uint32_t first=6, mask=0, count=0, wrap=0; };
inline Plan prefix(const volatile uint32_t* ids,const volatile uint32_t* ix,
                   uint32_t rank,bool owner) {
    Plan p;
    uint32_t local=0,leaf=0;
    if (ids[12]) return p;
    for(uint32_t i=0;i<6;++i) {
        if (ids[i]>=384) return p;
        if ((ids[i]&1)!=rank) continue;
        local|=1u<<i;
        if (ix[i]<192 || ix[i]==skipped) leaf|=1u<<i;
    }
    p.wrap=!owner && local==leaf;
    if (!owner && !p.wrap) local&=local-1; // head stays separate
    for(uint32_t i=0;i<6;++i) if (local&(1u<<i)) {
        if (!(leaf&(1u<<i))) break;
        if (!p.count) p.first=i;
        p.mask|=1u<<i;
        ++p.count;
    }
    if (p.count<2) return Plan{};
    return p;
}
} // namespace zpref
