#pragma once

// A U7 panel holds at most 32 positions of one sequence. Each data mover
// reads its own copy so the producer and consumer agree even on empty panels.
struct FlashPanel {
    const volatile uint32_t* meta;
    uint32_t slot = RAPIDTT_SLOTS, start = RAPIDTT_SLOT_CONTEXT, end = 0, live = 0;

    FlashPanel(uint32_t ctrl, uint32_t side) {
        const uint32_t base = get_write_ptr(13) + side * 2048u;
        for (uint32_t r = 0; r < 32; ++r)
            noc_async_read(graph_mem(ctrl, 1024).get_noc_addr(r), base + 64*r, 64);
        noc_async_read_barrier();
        invalidate_l1_cache();
        meta = reinterpret_cast<const volatile uint32_t*>(base);
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t p = pos(r), s = meta[16*r+1];
            if (s >= RAPIDTT_SLOTS || p >= RAPIDTT_SLOT_CONTEXT) continue;
            if (slot == RAPIDTT_SLOTS) slot = s;
            if (s == slot && p < start) start = p;
        }
        if (slot == RAPIDTT_SLOTS) start = 0;
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t p = pos(r);
            if (slot < RAPIDTT_SLOTS && meta[16*r+1] == slot && p < RAPIDTT_SLOT_CONTEXT && p-start < 32u) {
                live |= 1u << r;
                if (p >= end) end = p+1u;
            }
        }
    }
    // The same in steps, for one core that reads the tables of several panels and tells the others: ask for a table, and behind the barrier look for the
    // panel in it. keep() writes what it says into four words, and with() has the panel from these and the table.
    static void ask(uint32_t ctrl, uint32_t table) {
        for (uint32_t r = 0; r < 32; ++r)
            noc_async_read_one_packet(graph_mem(ctrl, 1024).get_noc_addr(r), table + 64*r, 64);
    }
    static FlashPanel find(uint32_t table) {
        FlashPanel panel(reinterpret_cast<const volatile uint32_t*>(table));
        uint32_t at[32], slots[32];
        for (uint32_t r = 0; r < 32; ++r) at[r] = panel.meta[16*r], slots[r] = panel.meta[16*r+1];
        for (uint32_t r = 0; r < 32; ++r) {
            if (slots[r] >= RAPIDTT_SLOTS || at[r] >= RAPIDTT_SLOT_CONTEXT) continue;
            if (panel.slot == RAPIDTT_SLOTS) panel.slot = slots[r];
            if (slots[r] == panel.slot && at[r] < panel.start) panel.start = at[r];
        }
        if (panel.slot == RAPIDTT_SLOTS) panel.start = 0;
        for (uint32_t r = 0; r < 32; ++r)
            if (panel.slot < RAPIDTT_SLOTS && slots[r] == panel.slot && at[r] < RAPIDTT_SLOT_CONTEXT && at[r]-panel.start < 32u) {
                panel.live |= 1u << r;
                if (at[r] >= panel.end) panel.end = at[r]+1u;
            }
        return panel;
    }
    void keep(uint32_t at) const {
        auto* words = reinterpret_cast<volatile uint32_t*>(at);
        words[0] = slot, words[1] = start, words[2] = end, words[3] = live;
    }
    static FlashPanel with(uint32_t table, uint32_t at) {
        const auto* words = reinterpret_cast<const volatile uint32_t*>(at);
        FlashPanel panel(reinterpret_cast<const volatile uint32_t*>(table));
        panel.slot = words[0], panel.start = words[1], panel.end = words[2], panel.live = words[3];
        return panel;
    }
    uint32_t pos(uint32_t r) const { return meta[16*r]; }
    bool valid(uint32_t r) const { return (live >> r) & 1u; }
    uint32_t visible(uint32_t r, uint32_t ratio) const {
        return valid(r) && ratio ? (pos(r)+1u)/ratio : 0u;
    }
    // BF16 output tiles are in four 16x16 faces. Clear padding after
    // compute so even stale projection or RoPE scratch cannot leak NaNs.
    uint32_t clean(uint32_t tile) const {
        uint32_t missing = ~live;
        while (missing) {
            const uint32_t r = __builtin_ctz(missing);
            auto* line = reinterpret_cast<volatile uint32_t*>(tile + (r/16)*1024 + (r%16)*32);
            for (uint32_t j = 0; j < 8; ++j) line[j] = line[j+128] = 0u;
            missing &= missing-1;
        }
        return tile;
    }

private:
    explicit FlashPanel(const volatile uint32_t* table) : meta(table) {}
};
