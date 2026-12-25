"""The NoC multicasts of the kernels must never block each other for good (rules: kernels/mcast.hpp, model: noc_tree.py). CPU only.

    python3 -B -m unittest tests.test_multicast        RAPIDTT_KERNELS=DIR checks other kernel sources

GEOMETRY has one function per kernel that multicasts. It returns independent parts, each a list of phases, each a list of flows:
  part    runs at its own pace, so it may share no link and no receiver with another part
  phase   its flows can be in flight together; phases of one part never overlap, for the reason given in the function
"""
import json
import os
import re
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from noc_tree import COLUMNS, Flow, check, tree
from rapidtt.nn.launch import Apart

KERNELS = Path(os.environ.get('RAPIDTT_KERNELS') or HERE.parent/'rapidtt/kernels')
GRID = 0, 0, 10, 9
# Three of the 14 Tensix columns are not in the 11 x 10 grid. Which ones differs between cards.
CHIPS = COLUMNS[:11], COLUMNS[3:], tuple(c for c in COLUMNS if c not in (2, 7, 12))
GEOMETRY = {}


def kernel(*files):
    def add(f):
        GEOMETRY.update((file, f) for file in files)
        return f
    return add


def one(noc, sender=(0, 0), rect=GRID):
    return [[[Flow(noc, sender, rect)]]]


# ---- One sender per NoC. ----------------------------------------------------------------------------------------------
SWITCH = {'v41_attention_heads_io.cpp': 'RAPIDTT_CRUSH_BUNDLE', 'v41_attention_inputs_io.cpp': 'RAPIDTT_PREP_BATCH'}


@kernel(*SWITCH, 'v41_attention_controls.cpp', 'v41_chunk_gates_io.cpp', 'v41_chunk_attention_add_io.cpp', 'v41_chunk_expert_add_io.cpp')
def core0(file, noc, side, defines, **_):
    return one(noc) if side == 0 and (file not in SWITCH or defines.get(SWITCH[file])) else []


@kernel('v41_kv_delta.cpp')
def tp_delta(noc, side, defines, **_):
    return one(noc) if side == 0 and defines.get('RAPIDTT_TP_BATCH') == 1 else []     # 2: the sending half, no multicast


@kernel('v41_draft_attention_io.cpp')
def draft_attn(noc, side, defines, **_):
    return one(noc, rect=(0, 0, 9, 7)) if side == 1 and not defines.get('DRAFT_ATTN_TOGETHER') else []     # only a flag


@kernel('v41_engram_gates_io.cpp')
def hw_engram(noc, side, defines, args, **_):
    gx, gy = args[0]
    return one(noc, rect=(0, 0, gx-1, gy-1)) if side == 0 and defines['RAPIDTT_ENGRAM_FUSED'] else []


@kernel('v41_sfpu_rows_io.cpp')
def vector_rows(noc, side, **_):
    return one(noc) if side == 1 else []


@kernel('v41_direct_wait.cpp')
def direct_wait(noc, defines, **_):
    return one(noc) if 'WAIT_TELLS' in defines else []          # only a flag


@kernel('v41_expert_shared_io.cpp')
def ep_shared(noc, side, defines, **_):
    root = 106+defines.get('SHARED_CORNER', 0) if defines['POOL_GU'] else 108
    return one(noc, (root % 11, root//11)) if side == 0 else []


@kernel('nn_experts_io.cpp', 'nn_push_post.cpp')
def nn_experts(noc, side, **_):
    return one(noc, (10, 9)) if side == 0 else []


@kernel('nn_column_cast.cpp')
def nn_column(noc, defines, **_):
    root, first, last = (defines[k] for k in ('NN_ROOT', 'NN_FIRST', 'NN_LAST'))
    sender = root if noc else last
    return one(noc, (sender % 11, sender//11), (first % 11, first//11, last % 11, last//11))


@kernel('nn_route_root.cpp')
def nn_route(noc, defines, **_):
    # The core behind those of the columns of the router, with the shared expert's, and those of the rows (nn_route.hpp)
    cores = Apart(defines['NN_PERIOD'], defines['NN_SHARE'], 110, defines.get('NN_FIRST', 0)).cores
    root = cores[defines.get('NN_BEFORE', 0)+defines['NN_EXPERTS']//32+defines['NN_SHARED']+defines['NN_MOST']]
    return one(noc, (root % 11, root//11))


@kernel('nn_route_chunk_cast.cpp')
def nn_route_chunk(noc, defines, **_):
    return one(noc, (10, 9), (0, defines.get('NN_TOP', 0), 10, 9)) if noc else []


@kernel('nn_experts_chunk_io.cpp')
def nn_experts_chunk(noc, defines, **_):
    # Blocks of 8 cores (nn_experts_chunk.hpp): one upright in each column, and one in each of the two rows below them. In a block all send to all.
    rects = [(x, 0, x, 7) for x in range(11)]+[(0, y, 7, y) for y in (8, 9)]
    return [[[Flow(noc, (x, y), (a, b, c, d)) for x in range(a, c+1) for y in range(b, d+1)]] for a, b, c, d in rects] if noc or defines.get('NN_SPARSE') else []


@kernel('v41_chunk_index_products_io.cpp')
def chunk_index(noc, side, defines, **_):
    return one(noc, (10, 9) if side else (0, 0)) if defines.get('CHUNK_INDEX_XCAST') or defines.get('CHUNK_INDEX_WCAST') else []


@kernel('nn_page_all.cpp')
def nn_page_all(noc, **_):
    return one(noc)


@kernel('nn_residual_io.cpp')
def nn_residual(noc, defines, **_):
    return [] if noc else one(noc, (defines['NN_ROOT'] % 11, defines['NN_ROOT']//11))      # on NoC 1 there are cores that send to the root alone


@kernel('v41_expert_products_io.cpp')
def tfmt_ep(noc, side, defines, **_):
    # EP_W3 & 1 with XCAST and XROT: worker 0 sends the first half of X on NoC 0, the last worker the second half on NoC 1.
    if not (defines.get('EXPERT_XCAST') or defines.get('EXPERT_XONE')):
        return []
    x, y = defines['RAPIDTT_GRID_X']-1, defines['RAPIDTT_GRID_Y']-1
    two = defines.get('EXPERT_XCAST') and defines.get('EXPERT_XROT') and defines.get('EP_W3', 0) & 1
    return one(noc, rect=(0, 0, x, y)) if side == 0 else one(noc, (x, y), (0, 0, x, y)) if two else []


@kernel('nn_streams_io.cpp')
def nn_streams(noc, defines, **_):
    """The root behind the last core of the line, to the rectangle of whole rows that has them all (nn/streams.py)."""
    root = defines['NN_PARTS']//defines['NN_EACH']
    return one(noc, (root % 11, root//11), (0, 0, min(10, root), root//11)) if defines.get('NN_ROOT') else []


@kernel('nn_follow.cpp', 'nn_lend.cpp')
def nn_core0(noc, **_):
    return one(noc)


@kernel('nn_chunk_root.cpp')
def nn_chunk(noc, defines, **_):
    groups = defines['NN_GROUPS']                       # of whole rows. The first core of each to all of it
    return [[[Flow(noc, (0, y), (0, y, 10, y+10//groups-1))]] for y in range(0, 10//groups*groups, 10//groups)] if noc == 0 else []


@kernel('nn_dense_io.cpp')
def nn_dense(noc, defines, **_):
    # The root is the core behind the last one that computes, or this one if there is none behind it. All of its multicasts go to the same cores.
    last = defines['CORES']-1
    root = min(last+1, 109)
    return one(noc, (root % 11, root//11), (0, 0, min(last, 10), last//11))


@kernel('nn_again_io.cpp', 'nn_near_io.cpp')
def nn_again(noc, **_):
    return one(noc, (10, 9))


@kernel('nn_bench.cpp')
def nn_bench(noc, defines, **_):
    # A round starts when all receivers have answered to the flag behind the data of the last one.
    root, last = defines.get('ROOT', 0), defines.get('LAST', 109)
    return one(noc, (root % 11, root//11), (0, 0, 10, last//11))


@kernel('nn_gated_io.cpp', 'nn_ngrams_io.cpp')
def nn_root(noc, defines, **_):
    # The core behind the line sends to all rows that have it or a core of the line: a few times, always to the same rectangle.
    parts, last = defines.get('PARTS', 64), defines.get('LAST', 109)
    return one(noc, (parts % 11, parts//11), (0, 0, 10, last//11))


@kernel('nn_patch_source.cpp')
def nn_patch_source(noc, defines, **_):
    # The first core to all on NoC 0, and the last one on NoC 1. Or those of each half or fifth to this part. Or for each third of the first nine
    # rows two in the row below them.
    groups = defines['GROUPS']
    high = 10//groups
    return [[[Flow(noc, (9+noc-2*g, 9) if groups == 3 else (10, high*(g+1)-1) if noc else (0, high*g), (0, high*g, 10, high*(g+1)-1))]]
            for g in range(groups)]


@kernel('nn_patch_wire.cpp')
def nn_patch_wire(noc, defines, **_):
    # The gate, the core before the senders, to all. One flag for each of the other cards.
    gate = 109-defines['LINKS']*2
    return one(noc, (gate % 11, gate//11)) if noc == 1 else []


@kernel('nn_draw_io.cpp')
def nn_draw(noc, **_):
    return one(noc) if noc == 0 else []         # once in a program


@kernel('nn_lookup_write_io.cpp', 'nn_lookup_choose_io.cpp')
def nn_lookup(noc, **_):
    # From the first core to all: the queries, once in a program, or marks again and again, but each time behind the write barrier.
    return one(noc) if noc == 0 else []


# ---- Senders whose trees share nothing. -------------------------------------------------------------------------------
@kernel('nn_sum_line.cpp')
def nn_sum(noc, defines, **_):
    # nn_sum.hpp: the rows of the line are cut into pieces, and the first core of each sends to the others.
    cores, wide = defines['LINE'], defines['PIECE']
    ends = [(x, y, min(x+wide, 11 if y < cores//11 else cores % 11)-1) for y in range(-(-cores//11)) for x in range(0, 11, wide)]
    return [[[Flow(noc, (x, y), (x, y, last, y))]] for x, y, last in ends if last > x] if noc == 0 else []


@kernel('v41_weight_stream_io.cpp')
def stream(noc, side, defines, cores, args=(), **_):
    # Each root sends to its own W x H rectangle from the top left corner.
    if side or not defines.get('RAPIDTT_CAST'):
        return []
    (x0, y0, x1, y1), = cores
    w, h = defines['RAPIDTT_CAST_W'], defines['RAPIDTT_CAST_H']
    roots = [(x, y) for y in range(y0, y1+1, h) for x in range(x0, x1+1, w)]
    assert not args or [a[0] for a in args] == [x | y << 8 for x, y in (roots[0], roots[-1])]
    return [[[Flow(noc, (x, y), (x, y, x+w-1, y+h-1))]] for x, y in roots]


@kernel('v41_chunk_plain_matrix_io.cpp')
def chunk_dense(noc, side, defines, cores, **_):
    (_, _, x1, y1), = cores
    return [[[Flow(noc, (0, y), (0, y, x1, y))]] for y in range(y1+1)] if side == 0 and defines.get('CHUNK_ROW_CAST') else []


@kernel('v41_draft_router_io.cpp')
def draft_route(noc, side, defines, **_):
    if side == 0 or defines.get('DRAFT_ROUTE_SELECT'):
        return []
    return [[[Flow(noc, (x, y), (x, y+1, x, y+2))]] for x in range(11) for y in ((2, 5) if x == 4 else (1, 4, 7))]


@kernel('v41_draft_markov_io.cpp')
def draft_markov(noc, side, defines, **_):
    # The first core of each row sends to one or two parts of its row, 512 bytes each. Core (6, 0) and (1, 1) do not run the kernel.
    if side or not defines.get('MARKOV_FUSED_PROJ') or defines['MARKOV_PERSISTENT_STEPS'] == 1 and not defines.get('MARKOV_SYNC_MULTI'):
        return []
    row, last = divmod(defines['SAMPLE_PARTS']+1, 11)
    parts = {0: ((1, 5), (7, 10)), 1: ((2, 6), (7, 10)), row: ((1, 6), (7, last)) if last > 6 else ((1, last),)}
    return [[[Flow(noc, (0, y), (a, y, b, y), size=512) for a, b in parts.get(y, ((1, 6), (7, 10)))]] for y in range(row+1)]


@kernel('v41_sfpu_grid_io.cpp')
def vgrid(noc, side, defines, args, **_):
    # Compute cores (1 .. strips, 1 .. batch). W comes from the row above on NoC 0, X from the column to the left on NoC 1.
    batch, strips = args[0]
    return ([[[Flow(noc, (x, 0), (x, 1, x, batch))]] for x in range(1, strips+1)] if side == 1 else
            [[[Flow(noc, (0, y), (1, y, strips, y))]] for y in range(1, batch+1)])


@kernel('nn_attn_move.cpp')
def nn_attn(noc, runs=1, sets=1, strip=1, **_):
    # The queries of a group go to all rows of cores that have members of it (nn_attn.hpp). A run that is alone has a caster for every group, beside
    # the lead. If it has more groups than that, or there are more runs, the lead is the caster of all, from the corner of its slab.
    wide, span = 11//runs, 9//(strip*sets)
    rows = [[1+(s*span+i)*strip+g for i in range(span)] for s in range(sets) for g in range(strip)]
    pieces = [[(y, y) for y in of] if strip > 1 else [(of[0], of[-1])] for of in rows]
    alone = runs == 1 and len(rows) < wide
    casts = [[[Flow(noc, (x+(1+g)*alone, 0), (x, a, x+wide-1, b)) for a, b in of] for g, of in enumerate(pieces)] for x in range(0, runs*wide, wide)]
    return [[flows] for flows in casts[0]] if alone else [[sum(of, [])] for of in casts]


@kernel('nn_attn_read.cpp')
def nn_attn_strips(noc, strip=1, **_):
    # The lowest member of a strip, a piece of a column, to the others: NoC 1 goes up.
    return [[[Flow(noc, (x, y+strip-1), (x, y, x, y+strip-1))]] for x in range(11) for y in range(1, 11-strip, strip)] if strip > 1 else []


@kernel('v41_chunk_heads_first_io.cpp')
def index_direct(noc, **_):
    # The last core of each plane, in the corner of its five rows where the trees of NoC 1 start, to the whole plane: once in a program.
    return [[[Flow(noc, (10, y+4), (0, y, 10, y+4))]] for y in (0, 5)] if noc else []


# ---- Several senders of a row or column to this row or column. --------------------------------------------------------
@kernel('nn_attn_long_cast.cpp')
def nn_attn_long(noc, defines, **_):
    # The first core of the rows of every KV head, in their upper left corner, to these rows (nn_attn_long.hpp)
    high = defines['NN_DOWN']//defines['NN_KV']
    return [[[Flow(noc, (0, y), (0, y, 10, y+high-1))]] for y in range(0, defines['NN_KV']*high, high)]
@kernel('nn_gated_chunk_gather.cpp')
def nn_gated_chunk(noc, defines, **_):
    # Every core of a column to the whole of it, the upper half on NoC 1.
    high = defines['NN_HIGH']
    return [[[Flow(noc, (x, y), (x, 0, x, high-1)) for y in (range(high//2) if noc else range(high//2, high))]] for x in range(11)]


@kernel('v41_chunk_index_score_io.cpp')
def index_score(noc, side, **_):
    return [[[Flow(noc, (x, y), (0, y, 10, y)) for x in range(11)]] for y in range(10)] if side == 0 else []


# ---- Trees that meet: phases and turns. -------------------------------------------------------------------------------
@kernel('v41_index_score_io.cpp')
def dsa_score(noc, side, defines, **_):
    # Turns: a sender waits for SEM_TURN and passes it on after its write barrier (the last one of a group after that of its flag), through
    # all groups. It sends to its group, which can be a part of a row, whole rows and a part of a row. One core gets a unicast.
    if side or not defines.get('RAPIDTT_SCORE_MCAST'):
        return []
    gx, groups, rows = defines['RAPIDTT_SCORE_GX'], defines.get('RAPIDTT_SCORE_GROUPS', 1), defines['RAPIDTT_SCORE_ROWS']
    turns, first = [], 0
    for g in range(groups):
        size = gx*10//groups + (g < gx*10 % groups)
        (y0, x0), (y1, x1) = divmod(first, gx), divmod(first+size-1, gx)
        rects = [(x0, y0, x1, y1)]
        if y0 != y1:
            top, bottom = y0 + (x0 > 0), y1 - (x1 < gx-1)
            rects = [(x0, y0, gx-1, y0)]*(x0 > 0) + [(0, y1, x1, y1)]*(x1 < gx-1) + [(0, top, gx-1, bottom)]*(top <= bottom)
        turns += [[Flow(noc, (w % gx, w//gx), r) for r in rects if r[:2] != r[2:]] for w in range(first, first+rows)]
        first += size
    return [turns]


@kernel('v41_chunk_router_io.cpp')
def rows_route(noc, side, **_):
    # Five splits of two rows. Row 0 of a split sends on NoC 0, row 1 on NoC 1, both to both rows.
    # Turns: core lx waits for the token at box + 208 and passes it to lx + 1 after its write barrier. barrier_22() sends its flag before
    # the first turn and after the last one.
    return [[[Flow(noc, (x, y+side), (0, y, 10, y+1))] for x in range(11)] for y in range(0, 10, 2)]


def with_flags(phases):
    """A core starts the next phase as soon as it has its flag, while others still wait for theirs."""
    flags = [f._replace(size=4) for flows in phases for f in flows]
    return [flows+flags for flows in phases]


def rows_then_columns(noc, xs, ys):
    """X along each row, then W along each column, from the corner where the tree of this NoC starts."""
    a, b = (xs[-1], ys[-1]) if noc else (xs[0], ys[0])
    return ([Flow(noc, (a, y), (xs[0], y, xs[-1], y)) for y in ys], [Flow(noc, (x, b), (x, ys[0], x, ys[-1])) for x in xs])


@kernel('v41_chunk_matrix_io.cpp')
def pf4_dense(noc, defines, **_):
    # Phases: a W root waits until all cores of its column have announced W, which they do after X has landed in their row (READY follows
    # the write barrier). An X root waits for its row in the same way, so all W columns of the last split have landed. The rectangle is
    # full, so each column waits for all rows and each row for all columns. X is sent once, or in chunks with at least one W chunk between
    # two of them; the X root waits for its row before every chunk, so the argument holds for each chunk. The two halves of a GSPLIT row
    # work independently.
    # LANES12: twelve lanes, the last two in rows 8 and 9. Core (r, 8) and (r, 9) belong to row r: its X root also sends down (up)
    # column r to them and waits for them too, and rows 8 and 9 get their W along the row.
    d = defines
    if not d.get('MATRIX_DUAL') and noc:
        return []
    extra, split = d.get('MATRIX_LANES12'), d.get('MATRIX_GSPLIT')
    ys = range(8 if extra else d['MATRIX_Y'])
    parts = []
    for n, xs in enumerate((range(5), range(5, 10)) if split else (range(d['MATRIX_X']),)):
        x, w = rows_then_columns(noc, xs, ys)
        if extra:
            x += [] if split else [Flow(noc, f.sender, (y, 8, y, 9)) for y, f in enumerate(x)]    # split: one core, by unicast
            w += [Flow(noc, (7 if noc else 0, y), (0, y, 7, y)) for y in ((8+n,) if split else (8, 9))]
        parts.append(with_flags([x, w]))
    return parts


@kernel('v41_chunk_expert_products_io.cpp')
def u4(noc, side, defines, **_):
    # A band of two rows works on one job after the other. The sixth one of Gate and Up stands upright in columns 9 and 10.
    # Gate and Up: every second core of a row, or of a column of the upright band, sends its pieces of X to the others there. No phases.
    # Down: X for the whole band (one root), or for each row (two roots). Phases: a root sends when all receivers have announced, which they do
    # after they have got every piece of the last cast.
    if side:
        return []
    if defines['U3_GATE']:
        parts = [[[Flow(0, (x, y), (0, y, 8, y)) for x in range(0, 9, 2)]] for y in range(10)]
        parts += [[[Flow(0, (x, y), (x, 0, x, 8)) for y in range(0, 9, 2)]] for x in (9, 10)]*(defines['EXPERTS_BANDS'] == 6)
    else:
        parts = [[[Flow(0, (0, y), (0, y, 9, y+1))], [Flow(0, (0, r), (0, r, 9, r)) for r in (y, y+1)]] for y in range(0, 10, 2)]
    return [with_flags(phases) for phases in parts]


# ---- Sources. ---------------------------------------------------------------------------------------------------------
def code(path):
    return re.sub(r'//[^\n]*|/\*.*?\*/', ' ', path.read_text(), flags=re.S)


def squeeze(text):
    return re.sub(r'\s+', '', text)


SOURCES = {p.name: code(p) for p in sorted(KERNELS.iterdir()) if p.suffix in ('.cpp', '.hpp', '.h')}

# What the phases and turns above rest on. If a text is gone, check the reasoning in the function again, then change it here.
HANDSHAKES = {
    'nn_column_cast.cpp': [
        'noc_async_write_barrier(); nn::mark(3); if constexpr (side == 0) { nn::raise(NN_ROOT, get_semaphore(3));',
        'nn::until(nn::words(get_semaphore(3)), 1); cb_push_back(0, NN_INPUTS);'],
    'nn_route_share_compute.cpp': ['cb_wait_front(cb_x, inputs);', 'cb_push_back(cb_shares, 1);'],
    'nn_route_root.cpp': ['cb_wait_front(cb_shares, 1);', 'mcast::write(table, nn::over(0, cores-1, table)'],
    'v41_index_score_io.cpp': [
        'noc_semaphore_wait(sem_ptr(SEM_TURN), 1u); noc_semaphore_set(sem_ptr(SEM_TURN), 0u);',
        'wait_turn(); if (lw == 0u) mcast_write(cb1_base, cb1_base, 4096u, false);',
        'mcast_write(qoff + 8192u, qoff + 8192u, 8192u, false); } noc_async_write_barrier(); if (lw + 1u == rows) {',
        '4u, true); noc_async_write_barrier();', 'pass_turn(g_first + gw); } else { pass_turn(w + 1u); }'],
    'v41_chunk_router_io.cpp': [
        'if (lx) { noc_semaphore_wait(turn, 1u); noc_semaphore_set(turn, 0u); } for (uint32_t bi = 0; bi < blk_cnt; ++bi) {',
        'mcast::write(addr0 + off, maddr, 8192u, lanes - 1u); } } noc_async_write_barrier(); if (lx < 10u) {'],
    'v41_chunk_matrix_io.cpp': [
        'x_pref = false; noc_async_read_barrier(); horizontal.wait_peers(); ex_wait_peers();',
        'if (piece == 0u) { horizontal.wait_peers(); ex_wait_peers(); }',
        'if (piece == first_p) { horizontal.wait_peers(); ex_wait_peers(); }',
        'if (piece == 0) horizontal.wait_peers();',
        'horizontal.announce(); horizontal.collect_val(xi + 1u, is_last_x); } else { ex_announce(); ex_collect_val(xi + 1u, is_last_x); }',
        'void signal_ready_val(uint32_t v) const { noc_async_write_barrier();'],
    'v41_chunk_expert_products_io.cpp': [
        'if (asked < total && asked < got + PLACES && (ask != mine || state == IDLE) && cb_pages_reservable_at_back(0, (asked - got + 1u) * PIECE)) {',
        '} else { noc_semaphore_inc(to_sender[ask], 1); }', 'if (state == READ && *word_at(box + FREE) == peers) { *word_at(box + FREE) = 0u;',
        'if (state == SENDING && ncrisc_noc_nonposted_writes_flushed(noc_index)) { auto* said = word_at(box + SAID);',
        'if (pc == 0u) cast.wait_peers(); cast.send_chunk(a + pc * P * 2048u, P * 2048u); noc_async_write_barrier();',
        'cast.announce(); for (uint32_t pc = 0; pc < pieces; ++pc) { noc_semaphore_wait_min(cast.word(pcast::READY), pc + 1u);'],
    'v41_sfpu_grid_io.cpp': ['const bool weights = role == 1;', 'if (write != weights) { const auto w = TensorAccessor('],
}


class Sources(unittest.TestCase):
    def test_only_mcast_hpp_calls_the_noc(self):
        """TT-Metal's multicasts always reserve the path, which can hang the chip."""
        call = re.compile(r'\b(?!get_noc_multicast_addr)(\w*noc_\w*m(?:ulti)?cast\w*|async_write_multicast\w*)\s*(?:<[^;()]*>)?\s*\('
                          r'|(\w*fast_write\w*)\s*(?:<[^;()]*>)?\s*\(([^;]*)\)\s*;')
        for file, text in SOURCES.items():
            if file in ('mcast.hpp', 'mcast_number.hpp'):
                continue
            for m in call.finditer(text):
                with self.subTest(file):
                    # noc, command buffer, source, destination, length, channel, mcast
                    self.assertTrue(m[2] and re.split(r',(?![^(]*\))', m[3])[6].strip() == 'false', m[0])

    def test_each_user_names_its_pattern(self):
        for file, text in SOURCES.items():
            if re.search(r'\bmcast::|\btell_all\(', text) and file != 'mcast.hpp':
                with self.subTest(file):
                    self.assertTrue(re.search(r'(?m)^#include "mcast\.hpp"  // (one|apart|ring)\b', (KERNELS/file).read_text()),
                                    'uses mcast:: without its own line: #include "mcast.hpp"  // one | apart | ring: ...')

    def test_each_user_has_a_geometry(self):
        users = {file for file, text in SOURCES.items() if file.endswith('.cpp') and re.search(r'\bmcast::|\btell_all\(|\bpcast::Cast<|\bxcast::|\bdense::cast\(', text)}
        self.assertTrue(users)
        self.assertEqual(users - GEOMETRY.keys(), set())

    def test_handshakes(self):
        for file, texts in HANDSHAKES.items():
            for text in texts:
                with self.subTest(file):
                    self.assertTrue(squeeze(text) in squeeze(SOURCES.get(file, '')), 'missing: '+text)


class Model(unittest.TestCase):
    """What a stress test has measured on four cards, with both NoCs at once."""

    def flows(self, mode, size=8192, columns_vc=4, corner=True):
        out = []
        for noc in (0, 1):
            x0, y0 = (10, 9) if noc else (0, 0)
            rows = [(noc, (x0, y), (0, y, 10, y), 4, size) for y in range(10)]
            columns = [(noc, (x, y0), (x, 0, x, 9), columns_vc, size) for x in range(11)]
            pairs = range(1, 10, 2) if noc else range(0, 10, 2)
            out += {'one': [(noc, (x0, y0), GRID)],
                    'row': [(noc, (x, y), (0, y, 10, y)) for y in range(10) for x in range(11)],
                    'lines': [f for f in rows+columns if corner or f[1] != (x0, y0)],
                    'rows1x2': [(noc, (x, y), (0, r, 10, r)) for y in pairs for x in range(11) for r in (y, y ^ 1)],
                    'rows2': [(noc, (x, y), (0, y & ~1, 10, y | 1)) for y in pairs for x in range(11)],
                    'grid': [(noc, (abs(x0-x), y0), GRID) for x in range(6)]}[mode]
        return out

    def test_measured(self):
        for hangs, mode, options in (
                (False, 'one', {}), (False, 'row', {}), (True, 'rows1x2', {}),
                (False, 'lines', dict(size=256)), (True, 'lines', dict(size=512)), (True, 'lines', {}), (True, 'lines', dict(corner=False)),
                (False, 'lines', dict(columns_vc=5))):
            for chip in CHIPS:
                with self.subTest(mode, **options):
                    self.assertEqual(check(self.flows(mode, **options), chip) is not None, hangs)

    def test_turns(self):
        """Measured: senders that take turns do not hang. Not measured: without turns these trees meet at two resources or more."""
        for mode in ('grid', 'rows2'):
            flows = self.flows(mode)
            self.assertTrue(all(check([f]) is None for f in flows))
            self.assertEqual(len(check(flows)), 2)

    def test_circles_need_two_rows_and_two_columns(self):
        rows = [(0, (0, y), (0, y, 10, y)) for y in range(10)]
        columns = [(0, (x, 0), (x, 0, x, 9)) for x in range(11)]
        self.assertEqual(len(check(rows+columns)), 4)
        self.assertIsNone(check(rows[3:4]+columns))
        self.assertIsNone(check(rows+columns[3:4]))

    def test_small_packets(self):
        """A flag keeps no output, but it stops what comes behind it. A simulation of the NoC gets stuck with the last set."""
        rows = [(0, (0, y), (0, y, 10, y)) for y in range(10)]
        columns = [(0, (x, 0), (x, 0, x, 9), 4, 4) for x in range(11)]
        self.assertIsNone(check(rows+columns))
        large = [(0, (0, 0), (0, 1, 0, 2)), (0, (2, 2), (0, 0, 0, 2))]
        self.assertIsNone(check(large))
        self.assertIsNotNone(check(large+[(0, (10, 9), (0, 2, 4, 2), 4, 4)]))

    def test_one_sender(self):
        """Its packets keep their order on a common way. If the ways meet again, they can block each other."""
        self.assertIsNone(check([(0, (0, 0), GRID), (0, (0, 0), (0, 0, 10, 0)), (0, (0, 0), (0, 0, 0, 9))]))
        self.assertIsNotNone(check([(0, (5, 0), (0, 0, 10, 4)), (0, (5, 0), (0, 2, 4, 6))]))

    def test_beside_the_programs(self):
        """Why the cores that are borrowed from the column of the dispatcher (rapidtt/aside.py) send no multicasts: a flag for all cores, while a
        program sends something to all of them, can close a circle, though each of the two is safe."""
        for chip in COLUMNS[:12], COLUMNS[2:], tuple(c for c in COLUMNS if c not in (7, 10)):
            for noc, root in (0, (10, 0)), (0, (5, 4)), (1, (0, 0)):
                flags, data = [Flow(noc, (11, y), GRID, size=4) for y in (2, 3, 4)], Flow(noc, root, GRID)
                self.assertIsNone(check(flags, chip))
                self.assertIsNone(check([data], chip))
                self.assertIsNotNone(check([data, *flags], chip))

    def test_corner(self):
        """The tree of a root in the top left corner (NoC 1: bottom right) stays inside its rectangle, so disjoint rectangles are apart."""
        for x0, y0, x1, y1 in ((a, b, c, d) for a in range(11) for b in range(10) for c in range(a, 11) for d in range(b, 10)):
            for noc, root in ((0, (x0, y0)), (1, (x1, y1))):
                for _, _, kind, x, y, _ in tree((noc, root, (x0, y0, x1, y1))):
                    self.assertTrue(COLUMNS[x0] <= x <= COLUMNS[x1] and y0+2 <= y <= y1+2)


class Kernels(unittest.TestCase):
    def parts(self, file, noc, side=None, **kw):
        return GEOMETRY[file](**dict(dict(file=file, noc=noc, side=noc if side is None else side, defines={}, args=[], cores=[GRID]), **kw))

    def safe(self, parts):
        """Every phase is free of circles, and the parts share nothing, so any phase of one may run beside any phase of another."""
        self.assertTrue(parts)
        for chip in CHIPS:
            part_of = {}
            for n, phases in enumerate(parts):
                for flows in phases:
                    self.assertIsNone(check(flows, chip))
                    for r in (r for f in flows for r in tree(f, chip)):
                        self.assertEqual(part_of.setdefault(r, n), n, r)

    def needs_phases(self, parts):
        for phases in parts:
            self.assertGreater(len(phases), 1)
            self.assertIsNotNone(check(sum(phases, [])))

    def test_one_sender(self):
        for file, side, defines in (
                ('v41_attention_heads_io.cpp', 0, dict(RAPIDTT_CRUSH_BUNDLE=4)), ('v41_attention_inputs_io.cpp', 0, dict(RAPIDTT_PREP_BATCH=1)),
                ('v41_kv_delta.cpp', 0, dict(RAPIDTT_TP_BATCH=1)), ('v41_chunk_gates_io.cpp', 0, {}), ('v41_chunk_attention_add_io.cpp', 0, {}),
                ('v41_chunk_expert_add_io.cpp', 0, {}), ('v41_attention_controls.cpp', 0, {}),
                ('v41_expert_shared_io.cpp', 0, dict(POOL_GU=0)), ('v41_expert_shared_io.cpp', 0, dict(POOL_GU=1)),
                ('v41_expert_shared_io.cpp', 0, dict(POOL_GU=1, SHARED_CORNER=1)),
                ('v41_chunk_index_products_io.cpp', 0, dict(CHUNK_INDEX_XCAST=1)), ('v41_chunk_index_products_io.cpp', 1, dict(CHUNK_INDEX_WCAST=1)),
                ('nn_experts_io.cpp', 0, {}), ('nn_push_post.cpp', 0, {}),
                *(('nn_route_root.cpp', 0, dict(NN_EXPERTS=e, NN_SHARED=s, NN_MOST=m, NN_PERIOD=2, NN_SHARE=1))
                  for e, s in ((256, 1), (512, 0)) for m in (1, 8, 32)),
                # Beside the gated streams (nets/qwen4.py): it sends when nothing of their root is on its way any more.
                *(('nn_route_root.cpp', 0, dict(NN_EXPERTS=256, NN_SHARED=1, NN_MOST=m, NN_PERIOD=p, NN_SHARE=1, NN_FIRST=73))
                  for m, p in ((1, 3), (8, 2))),
                *(('nn_route_chunk_cast.cpp', 1, dict(NN_TOP=top)) for top in (0, 4, 7, 8)),
                ('nn_route_chunk_cast.cpp', 1, {}),
                *(('v41_expert_products_io.cpp', s, dict(EXPERT_XCAST=1, EXPERT_XROT=1, EP_W3=s, RAPIDTT_GRID_X=11, RAPIDTT_GRID_Y=10)) for s in (0, 1))):
            with self.subTest(file, side=side, **defines):
                parts = self.parts(file, side, defines=defines)
                self.assertEqual([len(phase) for phases in parts for phase in phases], [1])
                self.safe(parts)
        self.safe(self.parts('nn_residual_io.cpp', 0, defines=dict(NN_ROOT=104)))
        self.safe(self.parts('nn_page_all.cpp', 0))
        self.safe(self.parts('v41_draft_attention_io.cpp', 0, 1))
        for tiles, each in (96, 1), (176, 2), (24, 1), (48, 1), (4, 1):         # the trunk and the experts of Mistral 5 Nano and Flash, a small one
            self.safe(self.parts('nn_streams_io.cpp', 0, defines=dict(NN_ROOT=1, NN_PARTS=tiles, NN_EACH=each)))
        self.safe(self.parts('nn_follow.cpp', 0))
        self.safe(self.parts('nn_lend.cpp', 0))
        self.safe(self.parts('v41_sfpu_rows_io.cpp', 1))
        for args in ([11, 10], [8, 8]):
            self.safe(self.parts('v41_engram_gates_io.cpp', 0, defines=dict(RAPIDTT_ENGRAM_FUSED=1), args=[args]))

    def test_early(self):
        for width, others in ((48, 0), (24, 0), (24, 4), (24, 32)):
            for rows in (1, 8, 16, 32):
                count = width+16+rows+1
                apart = Apart.beside(count+1, others, 110, 11)
                if apart:
                    cores = apart.cores
                    cast = dict(NN_ROOT=cores[count-1], NN_FIRST=cores[0], NN_LAST=cores[-1])
                    table = dict(NN_FIRST=apart.first, NN_PERIOD=apart.period, NN_SHARE=apart.share, NN_BEFORE=width, NN_EXPERTS=512,
                                 NN_SHARED=0, NN_MOST=rows)
                    # NoC 0: the first sender tells the root when its writes have all been answered. Only then can
                    # the root hand CB0 to the share kernel, whose result it needs before it can send the table.
                    first, = self.parts('nn_column_cast.cpp', 0, defines=cast)
                    last, = self.parts('nn_route_root.cpp', 0, defines=table)
                    self.safe([first+last, *self.parts('nn_column_cast.cpp', 1, defines=cast)])

    def test_nn(self):
        for noc in (0, 1):
            for root, last in ((0, 109), (0, 54), (57, 54)):
                self.safe(self.parts('nn_bench.cpp', noc, defines=dict(ROOT=root, LAST=last)))
        for parts, last in ((64, 65), (16, 21)):
            self.safe(self.parts('nn_gated_io.cpp', 0, defines=dict(PARTS=parts, LAST=last)))
        for high in range(2, 11):
            self.safe([part for noc in (0, 1) for part in self.parts('nn_gated_chunk_gather.cpp', noc, defines=dict(NN_HIGH=high))])
        for cores in range(1, 111):
            self.safe([part for noc in (0, 1) for part in self.parts('nn_dense_io.cpp', noc, defines=dict(CORES=cores))])
        for groups in (1, 2, 3):
            self.safe(self.parts('nn_patch_source.cpp', 1, defines=dict(GROUPS=groups)))
        for groups in (2, 3, 5):
            self.safe(self.parts('nn_chunk_root.cpp', 0, defines=dict(NN_GROUPS=groups)))
        for groups in (1, 2, 3, 5):
            for noc in (0, 1):
                self.safe(self.parts('nn_patch_source.cpp', noc, defines=dict(GROUPS=groups)))
        for links in (1, 2):
            self.safe(self.parts('nn_patch_wire.cpp', 1, defines=dict(LINKS=links)))
        for file in 'nn_lookup_write_io.cpp', 'nn_lookup_choose_io.cpp':
            self.safe(self.parts(file, 0))
        self.safe(self.parts('nn_lookup_write_io.cpp', 0))
        for cores in (3, 64, 96, 104, 110):
            for wide in range(2, 12):
                self.safe(self.parts('nn_sum_line.cpp', 0, defines=dict(LINE=cores, PIECE=wide)))
        self.safe(self.parts('nn_lookup_write_io.cpp', 0))

    def test_projections(self):
        """v41_input_cast.hpp. Any rectangles: Model.test_corner."""
        for (x1, y1), (w, h) in (((10, 7), (11, 1)), ((10, 7), (11, 2)), ((9, 7), (10, 4)), ((10, 9), (11, 10)),
                                 *(((7, 7), (8, h)) for h in (1, 2, 4))):
            self.safe(self.parts('v41_weight_stream_io.cpp', 0, cores=[(0, 0, x1, y1)], defines=dict(RAPIDTT_CAST=1, RAPIDTT_CAST_W=w, RAPIDTT_CAST_H=h)))
        for w in (8, 9, 10, 11):
            self.safe(self.parts('v41_chunk_plain_matrix_io.cpp', 0, cores=[(0, 0, w-1, 9)], defines=dict(CHUNK_ROW_CAST=w)))

    def test_attention(self):
        for strip in 1, 2, 4, 8:
            for sets in (n for n in (1, 2, 4, 8) if n*strip < 10):
                for runs in range(1, 12):
                    self.safe(self.parts('nn_attn_move.cpp', 0, runs=runs, sets=sets, strip=strip))
            if strip > 1:
                self.safe(self.parts('nn_attn_read.cpp', 1, strip=strip))
        for kv in 1, 2, 4, 8:
            self.safe(self.parts('nn_attn_long_cast.cpp', 0, defines=dict(NN_DOWN=10, NN_KV=kv)))
        self.safe(self.parts('v41_chunk_heads_first_io.cpp', 1, 0))

    def test_draft(self):
        self.safe(self.parts('v41_draft_router_io.cpp', 0, 1))
        for parts in (50, 51, 100, 101, 102):
            self.safe(self.parts('v41_draft_markov_io.cpp', 0,
                                 defines=dict(MARKOV_FUSED_PROJ=1, MARKOV_PERSISTENT_STEPS=5, SAMPLE_PARTS=parts)))

    def test_vgrid(self):
        for batch, strips in ((b, s) for b in (2, 5, 8) for s in (6, 8, 10)):
            w, x = (self.parts('v41_sfpu_grid_io.cpp', noc, 1-noc, args=[[batch, strips]]) for noc in (0, 1))
            self.safe(w+x)
            self.assertIsNotNone(check([f._replace(noc=0) for part in w+x for flows in part for f in flows]))     # both on one NoC

    def test_rings(self):
        self.safe(self.parts('v41_chunk_index_score_io.cpp', 0))
        self.safe(self.parts('nn_experts_chunk_io.cpp', 1))
        self.safe(self.parts('nn_experts_chunk_io.cpp', 0, defines=dict(NN_SPARSE=1)))

    def test_dsa_score(self):
        for groups in range(1, 9):
            for rows in range(2, 7):
                with self.subTest(groups=groups, rows=rows):
                    parts = self.parts('v41_index_score_io.cpp', 0, defines=dict(
                        RAPIDTT_SCORE_MCAST=1, RAPIDTT_SCORE_GX=11, RAPIDTT_SCORE_ROWS=rows, RAPIDTT_SCORE_GROUPS=groups))
                    self.assertTrue(all(len({f.sender for f in flows}) == 1 for phases in parts for flows in phases))
                    self.safe(parts)
                    self.needs_phases(parts)

    def test_nep_route(self):
        for noc in (0, 1):
            parts = self.parts('v41_chunk_router_io.cpp', noc)
            self.safe(parts)
            self.needs_phases(parts)

    def test_pf4_dense(self):
        for noc in (0, 1):
            for defines in (*(dict(MATRIX_X=x, MATRIX_Y=8) for x in (7, 8, 9, 10)), dict(MATRIX_X=10, MATRIX_Y=8, MATRIX_GSPLIT=1),
                            dict(MATRIX_X=10, MATRIX_Y=10, MATRIX_LANES12=1), dict(MATRIX_X=10, MATRIX_Y=10, MATRIX_LANES12=1, MATRIX_GSPLIT=1)):
                with self.subTest(noc=noc, **defines):
                    parts = self.parts('v41_chunk_matrix_io.cpp', noc, defines=dict(defines, MATRIX_DUAL=1))
                    self.safe(parts)
                    self.needs_phases(parts)
        self.safe(self.parts('v41_chunk_matrix_io.cpp', 0, defines=dict(MATRIX_X=10, MATRIX_Y=8)))

    def test_direct_wait(self):
        self.assertFalse(self.parts('v41_direct_wait.cpp', 1))
        self.safe(self.parts('v41_direct_wait.cpp', 1, defines=dict(WAIT_TELLS=11 | 10 << 8)))

    def test_u4(self):
        for gate, bands in ((1, 6), (1, 5), (0, 5)):
            with self.subTest(gate=gate, bands=bands):
                parts = self.parts('v41_chunk_expert_products_io.cpp', 0, defines=dict(U3_GATE=gate, EXPERTS_BANDS=bands))
                self.safe(parts)
                # Even the phases of Down are safe together: the root of the second row starts on the way of the first root's packets and needs
                # a single output there, as in a ring.
                for phases in parts:
                    self.assertIsNone(check(sum(phases, [])))


class Recorded(unittest.TestCase):
    """The programs that serving and decode really sent (fixtures/multicast_programs.json, from two receipts of the program recorder)."""
    LIVE = """v41_attention_heads_io v41_draft_attention_io v41_draft_markov_io v41_draft_router_io v41_index_score_io v41_expert_shared_io v41_engram_gates_io v41_chunk_gates_io v41_chunk_attention_add_io
        v41_chunk_router_io v41_chunk_matrix_io v41_chunk_plain_matrix_io v41_weight_stream_io v41_expert_products_io v41_kv_delta v41_chunk_expert_products_io v41_chunk_expert_add_io v41_sfpu_grid_io v41_chunk_index_score_io"""

    def test_programs(self):
        live = set()
        for program in json.loads((HERE/'fixtures/multicast_programs.json').read_text())['programs']:
            parts = []
            for k in program['kernels']:
                found = GEOMETRY[k['file']](**k)
                cores = {(x, y) for x0, y0, x1, y1 in k['cores'] for x in range(x0, x1+1) for y in range(y0, y1+1)}
                for f in (f for phases in found for flows in phases for f in flows):
                    x0, y0, x1, y1 = f.rect
                    self.assertLessEqual({f.sender, *((x, y) for x in range(x0, x1+1) for y in range(y0, y1+1))}, cores, (k, f))
                    live.add(k['file'].removesuffix('.cpp'))
                parts += found
            if parts:
                with self.subTest(program['kernels'][0]['file'], defines=program['kernels'][0]['defines']):
                    Kernels.safe(self, parts)
        self.assertEqual(live, set(self.LIVE.split()))


if __name__ == '__main__':
    unittest.main()
