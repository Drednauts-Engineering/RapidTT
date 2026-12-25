#pragma once
// Skip an entire inactive tree/block panel. Keep the original per-row
// predicate for every mixed panel and every quarter/merge. Never bypass
// compressor, key, tile or KV publication. Control contains 32 linked rows.
inline bool fenced_live(const volatile uint32_t* ctrl,uint32_t prefix,uint32_t mode) {
    const uint32_t pos=ctrl[0];
    if (mode>=4 || pos<31 || pos>=1048576 || ctrl[1] || ctrl[2]!=31 || ctrl[3]) return true;
    const uint32_t n=(pos+1)/(1048576/prefix);
    return n>(mode==2 ? 16384u : mode==3 ? 32768u : 512u);
}
