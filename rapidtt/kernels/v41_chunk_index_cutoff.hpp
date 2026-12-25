// TopK-XL stores 2048 sorted words in a 128 x 16 transposed array.
// Skip whole batches from the head of the winning list. At most step-1
// words in each list can be strictly above the largest step-th word.
// Thus whenever remaining > lists*(step-1), consuming that batch is safe.
// Space for up to 2048 local IDs and their exact score words.
constexpr uint32_t packet_stride=16448;
template<uint32_t needed>
inline uint32_t v41_chunk_index_cutoff(const uint32_t* packets,uint32_t lists,uint32_t* scratch) {
    auto* rev=scratch;
    auto* index=rev+64;
    auto* key=index+64;
    auto* winners=key+64;
    uint32_t width=1;
    while(width<lists) width*=2;
    auto word=[&](uint32_t j,uint32_t r) {
        uint32_t i=(r%128)*16+r/128;
        return packets[j*(packet_stride/4)+(i^rev[j])];
    };
    for(uint32_t j=0;j<width;++j) {
        const auto* a=packets+j*(packet_stride/4);
        rev[j]=j<lists && smag_order(a[0])<smag_order(a[2047])?2047u:0u;
        index[j]=0;
        key[j]=0;
        winners[width+j]=j;
    }
    if(lists==1) return word(0,needed-1);
    auto update=[&](uint32_t i) {
        uint32_t a=winners[2*i],b=winners[2*i+1];
        winners[i]=key[a]>=key[b]?a:b;
    };
    uint32_t remaining=needed,last=0xffffffffu;
    for(uint32_t step=needed/2;step;step/=2) {
        const uint32_t limit=lists*(step-1);
        if(remaining<=limit) continue;
        for(uint32_t j=0;j<lists;++j)
            key[j]=smag_order(word(j,index[j]+step-1));
        for(uint32_t i=width-1;i;i--) update(i);
        while(remaining>limit) {
            uint32_t j=winners[1];
            // A skipped batch may already contain the global cutoff.
            if(key[j]<last) last=key[j];
            remaining-=step;
            index[j]+=step;
            if(remaining<=limit) break;
            key[j]=smag_order(word(j,index[j]+step-1));
            for(uint32_t i=(width+j)/2;i;i/=2) update(i);
        }
    }
    return last&0x80000000u?last^0x80000000u:~last;
}
