"""kv_formats: dequantize the official compressed-KV records that each query reads.

Above 512 visible entries a query reads its selected IDs, otherwise entries
0..visible-1; entry j of row r becomes FP32 row r*512+j of the L1 slab (parallel._slab).
Arithmetic runs on the SFPU.
"""
from ..spec import MODEL
from .index import program
from .kv_plan import RECORD_BYTES


def decode(g, records, selected, slab, config):
    from .kv_plan import PAGED_KV, SLOTS, page_table, plane_rows
    tt = g.tt
    # The plane holds the records of all slots, one behind the other.
    if ('RAPIDTT_KVFMT' not in config or 'RAPIDTT_ATT_L1' not in config or g.slots != SLOTS or
            tuple(records.shape) != (plane_rows(int(config['RAPIDTT_ATTN_PREFIX'])), RECORD_BYTES//4) or
            PAGED_KV != ('RAPIDTT_PAGED_KV' in config) or
            tuple(selected.shape) != (g.batch, MODEL.index.keep) or slab is not g.weights['tp4.l1']):
        raise ValueError('invalid kv_formats decode geometry')
    # Sixteen entries per task: one uint32 code tile, one BF16 scale-image tile,
    # and eight FP32 output tiles in four passes of two (CB16 double-buffered = 4
    # tiles to eliminate TRISC2 pack backpressure). Dual-NoC aliases CB0->CB2 and
    # CB1->CB3 so NCRISC (NoC0) reads even entries and BRISC (NoC1) reads odd
    # entries into disjoint bands of the same L1 buffer.
    defines = {**config, 'RAPIDTT_DUAL_NOC': 1}
    tensors = [g.ctrl, records, selected, slab]
    if PAGED_KV:
        tensors.append(page_table(g))
    program(g, 'v41_record_values', tensors, work=g.batch*32,
            buffers={0: (tt.uint32, 4096, 2), 1: (tt.bfloat16, 2048, 2),
                     **({i: (tt.uint32, 1024, 1) for i in (12, 13)} if PAGED_KV else {}),
                     8: (tt.uint32, 128, 2), 9: (tt.uint32, 64, 2), 10: (tt.uint32, 64, 1),
                     16: (tt.float32, 4096, 4)},
            config=defines, args=(g.slots,), unpack=(0,), alias={0: 2, 1: 3})
