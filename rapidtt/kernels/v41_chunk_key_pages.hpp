#pragma once
#include <stdint.h>
// One 4K-token logical page maps to 136 (paired) or 272 wire pages.
// Addresses are interleaved in banks of eight. Copying a whole bank row
// preserves the byte layout from the original 1088-byte BFP8 tiles.
namespace chunk_records {
struct Span {uint32_t first,last;};
constexpr Span stream_span(uint32_t first,uint32_t slot,uint32_t block,uint32_t pages){
    if(first>=1048576 || slot>=8)return {0,0};
    const uint32_t end=first+512<=1048576?first+512:1048576;
    // A panel writes four 1088-byte tiles. Two consecutive panels
    // share one bank row. Cover all eight banks even at a 32-token
    // resume offset, then round outwards to the wire page size.
    const uint32_t step=pages==136?128:64;
    const uint32_t lo=block?(first/step)*step:0;
    const uint32_t hi=((end+step-1)/step)*step;
    return {((lo*pages)>>15)*8,((hi*pages+32767)>>15)*8};
}
constexpr uint32_t translate(uint32_t p,uint32_t physical,uint32_t pages){
    return physical*pages+p%pages;
}
}
