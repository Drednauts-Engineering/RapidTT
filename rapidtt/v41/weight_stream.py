"""Programs that multiply by weights in GDDR, and the layout of these weights: 16 KiB pages of BF16 or their BFP form."""
import hashlib
from functools import lru_cache

import numpy as np

from ..kernel_files import KERNELS
from ..ops import backend
from ..spec import LAYOUT, MODEL
from .bfp import page_bytes

LINEAR, GATE, DOWN, GROUPED, SECOND, QUERY = range(6)
PARTS = LAYOUT.parts//LAYOUT.shards     # of the heads, on a card (spec/layout.py)
WORDS = 80
# The weights are read in one of two ways. In the pipeline (kernels/v41_weight_stream_pipeline.hpp) each mover reads one half of every page and
# has several bursts in flight, across the ends of the stripes. The other programs read burst by burst (v41_weight_stream_pages.hpp).
# With a mailbox one core of a rectangle reads the input of a pipeline for all of them and multicasts it into every CB0
# (kernels/v41_input_cast.hpp). The mailbox has to be in L1 before any trace: allocate_expert_mailbox puts it there when the cards are
# opened. Each program has its own block of flags in it (BASE + kind*BLOCK). 'out.b.slice' is a tensor-parallel column slice of
# out.b (parallel.py), whose core rectangle differs from that of out.b.
STASH_GAP, STASH_HEAD = 30, 31      # numbers of circular buffers: ahead of weights that lie in L1 already (weight_prefetch.py)
CAST_KINDS = {'QKV.a': 0, 'QKV.b': 1, 'out.a': 2, 'out.b': 3, 'out.b.slice': 4}
# Each item is (N, K, input groups, mode). A grouped projection concatenates
# its eight outputs directly in the BF16 input buffer of the second program.
_A = MODEL.attention
EXPERT = ((MODEL.moe.inner, MODEL.hidden, 1, GATE), (MODEL.hidden, MODEL.moe.inner, 1, DOWN))
OUTPUT = ((_A.out_groups*_A.out_rank, _A.heads//_A.out_groups*_A.head_dim, _A.out_groups, GROUPED),
          (MODEL.hidden, _A.out_groups*_A.out_rank, 1, SECOND))
QKV = ((_A.q_rank+_A.kv_dim, MODEL.hidden, 1, QUERY), (_A.heads*_A.head_dim, _A.q_rank, 1, SECOND))
# What one program computes: Q_b and O_a for the heads of a card, and its columns of O_b, which need those of all heads.
QB_CARD = (QKV[1][0]//LAYOUT.shards, *QKV[1][1:])
OA_CARD = (OUTPUT[0][0]//LAYOUT.shards, OUTPUT[0][1], OUTPUT[0][2]//LAYOUT.shards, GROUPED)
OB_CARD = (OUTPUT[1][0]//LAYOUT.shards, *OUTPUT[1][1:])
# A part of the layout, which is what a program of the prefill computes.
OA_SLICE = (OUTPUT[0][0]//LAYOUT.parts, OUTPUT[0][1], OUTPUT[0][2]//LAYOUT.parts, GROUPED)
OB_SLICE = (OUTPUT[1][0]//LAYOUT.parts, *OUTPUT[1][1:])
QB_SLICE = (QKV[1][0]//LAYOUT.parts, *QKV[1][1:])
# The same for the draft model. It has two parts: one on each card of its rank, or both on the only one.
DRAFT_PARTS = 2
DRAFT_OA = (OUTPUT[0][0]//DRAFT_PARTS, OUTPUT[0][1], OUTPUT[0][2]//DRAFT_PARTS, GROUPED)
DRAFT_DOWN = (EXPERT[1][0]//DRAFT_PARTS, *EXPERT[1][1:])


def size(shape):
    n, k = shape
    if not (0 < k <= 8192 and k % 256 == 0 and n > 0 and n % 32 == 0):
        raise ValueError(f'unsupported stream shape {shape}')
    return (n//32)*(k//256 | 1)*16384


def pack(tensor, raw, column_scale=None):
    """The pages of a BF16 matrix [output, input]. column_scale: a factor for every input."""
    if tensor.kind != 30:
        raise ValueError(f'{tensor.name} is not BF16')
    shape = tensor.shape[-2:]
    data = np.frombuffer(raw, np.uint8)
    dest = np.empty(size(shape)//2, np.uint16)
    if column_scale is not None:
        column_scale = np.ascontiguousarray(column_scale, np.float32)
        if column_scale.shape != (shape[1],):
            raise ValueError('bad projection scale')
    status = backend().rapid_stream_weights(data.ctypes.data, data.size, *shape, dest.ctypes.data, dest.size,
                                           None if column_scale is None else column_scale.ctypes.data)
    if status:
        raise ValueError(f'cannot pack {tensor.name} for native streams ({status})')
    return dest.reshape(-1, 4096, 2).view(np.uint32).reshape(-1, 4096)


def awaited(tt, device, tensor):
    """A tensor on the host, as soon as the card has got so far. tensor.cpu() would sleep until then, 20 ms in a step, and a CPU that has slept takes two to four times as long for what comes next,
    while all cards wait for it. This thread keeps looking, and leaves the lock of Python to the others. A card that has stopped ends both with the same error."""
    host = tensor.cpu(blocking=False)
    tt.event_synchronize(tt.record_event(device))
    return host


def host_u32(tt, data):
    spec = tt.TensorSpec(tt.Shape(data.shape), tt.uint32, tt.ROW_MAJOR_LAYOUT)
    return tt.host_tensor_from_bytes(data.view(np.uint8).ravel(), spec)


class HostPair:
    """The host's side of a device tensor that is written again and again: fill what next() returns, then send() it.

    There are two of them, since the last one may still be on its way to the card. Where TT-NN shares the memory of a host
    tensor they are filled in place. Otherwise every send() makes a new one."""
    def __init__(self, tt, shape):
        self.tt, self.turn = tt, 0
        self.words = [np.zeros(tuple(shape), np.uint32) for _ in range(2)]
        self.hosts = [host_u32(tt, words) for words in self.words]
        views = [host.to_numpy() for host in self.hosts]
        self.shared = all(v.flags.writeable and np.shares_memory(v, h.to_numpy()) for v, h in zip(views, self.hosts))
        if self.shared:
            self.words = views

    def next(self):
        self.turn ^= 1
        return self.words[self.turn]

    def send(self, *tensors):
        if not self.shared:
            self.hosts[self.turn] = host_u32(self.tt, self.words[self.turn])
        for tensor in tensors:
            self.tt.copy_host_to_device_tensor(self.hosts[self.turn], tensor)


def place(tt, device, data):
    weight = host_u32(tt, data).to(device)
    if weight.buffer_page_size() != 4*data.shape[1]:
        raise ValueError('incorrect stream pitch')
    return weight


def split_cores(grid, n, groups, *, rectangles=False):
    """Assign contiguous output stripes. A core only needs one input group."""
    if n % (groups*32) or groups > grid.x*grid.y:
        raise ValueError('invalid group geometry')
    stripes = n//32//groups
    # Use all available cores unless fewer have the same maximum stripe count.
    gx, gy = min(((x, y) for x in range(1, grid.x+1) for y in range(1, grid.y+1)
                  if x*y % groups == 0 and groups <= x*y <= stripes*groups
                  and (not rectangles or y % groups == 0)),
                 key=lambda xy: (((n//32-1)//(xy[0]*xy[1])), -xy[0]*xy[1]))
    per = gx*gy//groups
    spans = []
    for i in range(gx*gy):
        group, idx = divmod(i, per)
        start = group*stripes+idx*stripes//per
        stop = group*stripes+(idx+1)*stripes//per
        spans.append((start, stop-start, group))
    return gx, gy, spans


def table(jobs, batch):
    if not jobs or not 1 <= batch <= 256:
        raise ValueError('invalid stream batch')
    data = np.zeros((len(jobs), WORDS), np.uint32)
    first = 0
    for rec, (addresses, rows, coeff) in zip(data, jobs, strict=True):
        count = len(rows)
        if not 1 <= count <= 32 or len(addresses) != 3 or len(coeff) != count:
            raise ValueError('bad stream job')
        rec[:3] = addresses
        rec[3:5] = first, count
        rec[5:5+count].view('f')[:] = coeff
        rec[37:37+count] = rows
        if np.any(rec[37:37+count] >= batch):
            raise ValueError('invalid source row')
        first += count
    return data, first


MAILBOX_WORDS = 128
EXPERT_CB_BYTES = 1024000  # EP-STREAM peak bound incl. hot + cold GU; stricter than either card cap


def allocate_expert_mailbox(tt, card):
    """Zeroed X mailbox line per worker (v41_expert_input_cast.hpp), allocated on a card that
    holds no trace yet: every program captured later is created after it, so TT-Metal's
    own CB/L1-buffer clash validation covers each of them."""
    grid = card.compute_with_storage_grid_size()
    if (grid.x, grid.y) != (11, 10):
        raise ValueError(f'the kernels are laid out for the 11x10 workers of a P150A, not {grid.x}x{grid.y}')
    if tt.get_memory_view(card, tt.BufferType.TRACE).total_bytes_allocated_per_bank:
        raise ValueError('the mailbox of the multicasts must be there before the first trace')
    data = np.zeros((grid.x*grid.y, MAILBOX_WORDS), np.uint32)
    cfg = tt.create_sharded_memory_config(
        data.shape, tt.CoreGrid(y=grid.y, x=grid.x), tt.ShardStrategy.HEIGHT,
        orientation=tt.ShardOrientation.ROW_MAJOR)
    box = host_u32(tt, data).to(card, cfg)
    free = tt.get_memory_view(card, tt.BufferType.L1).largest_contiguous_bytes_free_per_bank
    if free < EXPERT_CB_BYTES + 4096:
        raise MemoryError(f'{free} bytes of L1 are free on every worker, the expert programs need {EXPERT_CB_BYTES + 4096}')
    return box


@lru_cache(maxsize=1)
def revision():
    files = ('v41_weight_stream_io.cpp', 'v41_weight_stream_compute.cpp', 'v41_stripes.hpp', 'v41_weight_stream_pages.hpp', 'v41_weight_stream_pipeline.hpp', 'v41_input_cast.hpp', 'mcast.hpp',
             'v41_attention_slab.hpp', 'v41_unpack_run.hpp', 'v41_phase_sums.hpp')
    return '0x'+hashlib.sha256(b''.join((KERNELS/n).read_bytes() for n in files)).hexdigest()[:8]


def activation_tiles(x, groups, k, height):
    x = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, groups*k)
    data = np.empty((groups*k//32, height*16), np.uint32)
    if backend().rapid_activation(x.ctypes.data, len(x), groups, k, height, data.ctypes.data):
        raise ValueError('invalid activation tile shape')
    return data


def tile_rows(data, height, rows):
    if not 0 < rows <= height <= 32:
        raise ValueError('invalid tile row count')
    tiles = data.reshape(-1, height, 32)
    width = len(tiles)*32
    if data.dtype != np.float32 or not data.flags.c_contiguous:
        faces = tiles.reshape(len(tiles), 2*height, 16)
        parts = []
        for i in range(0, height, 16):
            h = min(16, height-i)
            pair = faces[:,2*i:2*(i+h)].reshape(len(tiles), 2, h, 16)
            parts.append(pair.transpose(2,0,1,3).reshape(h,width))
        return np.concatenate(parts)[:rows]
    out = np.empty((rows, width), np.float32)
    if backend().rapid_tile_rows(data.ctypes.data, height, rows, width, out.ctypes.data):
        raise ValueError('invalid output tile shape')
    return out


def tile_m(rows):
    if not 1 <= rows <= 32:
        raise ValueError('invalid tile row count')
    return 1 << (rows-1).bit_length()


def column_slice(dims, item):
    """A tensor-parallel consumer: the same K, groups and mode on fewer output stripes."""
    return (len(dims) == 4 and dims[1:] == item[1:] and dims[0] % 32 == 0 and
            0 < dims[0] < item[0])


def midtile_shape(dims, m, page_bytes=None):
    # Across eight DRAM banks, one aligned page feeds 5 Q_a, 8 O_a or
    # 9 shared GLU tiles straight into the consumer's Mx32 CB0.
    # page_bytes regroups the same face-ordered tiles into socket-sized
    # pages for a fabric edge; the tile data and its order are unchanged.
    if dims in (OA_CARD,DRAFT_OA) and page_bytes is not None:
        total = m*dims[0]*2
        if page_bytes % (m*64) or total % page_bytes:
            raise ValueError('middle page must hold whole tiles')
        return total//page_bytes, page_bytes//2
    for pair, pages in ((QKV, 8), (OUTPUT, 32), (EXPERT, 8)):
        if dims in pair or column_slice(dims, pair[1]):
            if page_bytes is not None:
                total = m*pair[1][1]*2
                if page_bytes % (m*64) or total % page_bytes:
                    raise ValueError('middle page must hold whole tiles')
                pages = total//page_bytes
            return pages, m*pair[1][1]//pages
    raise ValueError('unsupported tiled middle stream')


def cast_plan(gx, gy, groups, spans, blocks, m, mode, scratch, x0=0, y0=0, *, allow_empty=False):
    """Core rectangles of the read-once multicast: (width, height, [(x0, y0, index) per core]) or None.
    A group is a rectangle of whole grid rows whose first core is its root; unless allow_empty is set,
    every core of the program has a stripe, a group has at least two cores, and row-major rows
    (B2..B8 QKV.a/out.a) need as many 64-column slices as cores and a staging area for their runs and
    the peers' slice buffer."""
    cores = gx*gy
    if groups < 1 or cores % groups or cores//groups < 2 or (not allow_empty and any(length < 1 for _, length, _ in spans)):
        return None
    per = cores//groups
    if groups == 1:
        w, h = gx, gy
    elif per % gx == 0:
        w, h = gx, per//gx
    else:
        return None
    where = []
    for i, (_, _, group) in enumerate(spans):
        if group != i//per:
            return None
        where.append((x0, y0+group*h, i-group*per))
    if m > 1 and mode in (QUERY, GROUPED):
        slices = blocks*4
        most = -(-slices//(w*h))
        if slices < w*h or 2*m*most*128 > scratch:
            return None
    return w, h, where


# The cores of Q_b in the launch of a program that sends (direct_wire.LANES): (columns, rows, the first row).
LOW = 11, 8, 2


def split_low(n):
    """[(first stripe, stripes, 0)] of a matrix of n stripes on the cores of LOW."""
    per = LOW[0]*LOW[1]
    return [(i*n//per, (i+1)*n//per-i*n//per, 0) for i in range(per)]


def whole_burst(blocks):
    """Pages that a mover asks for at once in a matrix of BFP8 with so many of them in a stripe."""
    return next(n for n in range(8, 0, -1) if blocks % n == 0)


WHOLE_PAGES = 55        # of BFP8: what a core has room for ahead of such a product (weight_prefetch.py)


def split_whole(n, blocks):
    """[(first stripe, stripes, 0)] of a matrix of n stripes on all 110 cores, for a product with nothing beside it. The first core has fewer than the others: while it waits for the input
    these bring the first ones into L1 (weight_prefetch.py)."""
    one = max(1, n//110-round(WHOLE_PAGES/blocks))
    return [(0, one, 0), *((one+i*(n-one)//109, (i+1)*(n-one)//109-i*(n-one)//109, 0) for i in range(109))]


def spread(dims, m, bits, *, cast, qa_l1=False, tp_l1=False):
    """The cores of a divided matrix of the attention on an 11x10 grid: (first column, columns, rows, [(first stripe, stripes, input group)] of each core), or None for those of
    split_cores(). cast: the input comes by a multicast. qa_l1, tp_l1: it lies in L1, or the results go there."""
    n, _, groups, _ = dims
    if m == 8 and cast and qa_l1 and dims == QKV[0]:
        # 6x10 @ x0=3 (all 10 Y-rows, balanced 3L/3R): 4 empty corners incl. root (3,0), 56 active.
        empty = {0, 5, 54, 59}
        spans, s = [], 0
        for i in range(60):
            spans.append((s, int(i not in empty), 0))
            s += i not in empty
        return 3, 6, 10, spans
    if dims == OB_CARD:
        x0, gx, gy = (3, 5, 8) if n//32 < 80 else (2, 8, 10)       # 40 stripes: 16.1 us, on 8 columns by 5 rows 19.0
        per = n//32//(gx*gy)
        return x0, gx, gy, [(i*per, per, 0) for i in range(gx*gy)]
    if dims == QKV[0]:
        x0, gx, gy = (2, 7, 8) if qa_l1 else (2, 8, 7)
        return x0, gx, gy, [(i, 1, 0) for i in range(56)]
    if dims == OA_CARD:
        # A rectangle of 8 columns for the 32 stripes of each group. With more groups these have fewer rows, and a core more stripes.
        each = groups//2
        return 2, 8, 8, [(i*each, each, i*each // 32) for i in range(64)]
    if dims == QB_CARD and tp_l1 and bits == 4:
        # 9x10 @ x0=1 (all 10 Y-rows, 90 active workers. Of 256 stripes 76 have 3 and 14 have 2).
        x0, gx, gy = (1, 9, 10) if m == 8 and cast else (2, 7, 10)
        per, all_ = gx*gy, n//32
        return x0, gx, gy, [(i*all_//per, (i+1)*all_//per - i*all_//per, 0) for i in range(per)]


# Target TP4 slices and static short Shared streams; the draft's matrices all
# have phase 2 (draft_graph below). 0=HiFi4, 1=ordinary HiFi2 for the controlled
# comparison, 2=two phases 0,2 (hifi2.hpp).
_BFP_PHASE = dict.fromkeys((QB_CARD, OA_CARD, QB_SLICE, OA_SLICE, OB_SLICE, *EXPERT), 2)


def descriptor(tt, device, dims, x, out, jobs, count, joined, m, *, bits=16, midtile=False, linear2=False, gate_rows=0,
               mid_page=None, mailbox=0, tp_tail=0, tp_pair=False, tp_wire=False, tp_l1=0, compressor=False,
               tp_dense=False, target_shared=False, shared_width=0, shared_cast=0, quarter=False, seed=False, band=None, qa_l1=0,
               qb_rect=None, co_compress=False, for_draft=False, among=None, stash=None, tiles_l1=0):
    """The program that multiplies up to m rows by a matrix. dims: (outputs, inputs, groups, mode). jobs: a table of so many, or the words of the only one (parallel._jobs), which
    then are arguments. among: (first, all), the place of the output stripes in rows or tiles of so many. stash: the weights that its cores may have in L1 already (weight_prefetch.py).
    tiles_l1: where the compressor finds its rows in tiles, as the norm has left them for Q_a."""
    n, k, groups, mode = dims
    known = isinstance(jobs, np.ndarray)
    if linear2 and (mode != LINEAR or n != 2*_A.kv_dim or groups != 1 or bits != 16 or midtile or not 1 <= gate_rows <= 32):
        raise ValueError('linear2 needs two joined 512-wide BF16 LINEAR matrices')
    pitch = page_bytes(bits)
    weight_dtype = getattr(tt, {16: 'bfloat16', 8: 'bfloat8_b', 4: 'bfloat4_b'}[bits])
    if shared_width:
        if (not target_shared or bits!=4 or count!=1 or shared_width not in (1024,1280,MODEL.moe.shared_inner)
                or dims not in ((shared_width,MODEL.hidden,1,GATE),(MODEL.hidden,shared_width,1,DOWN))):
            raise ValueError('invalid short Shared geometry')
    mid_defines = []
    short_down = for_draft and dims == DRAFT_DOWN
    draft_linear = for_draft and mode == LINEAR
    if for_draft and (count != 1 or bits != 4 or m != 8):
        raise ValueError('expected a single DSpark BFP4 projection')
    if tp_wire:
        if (mode not in (LINEAR, SECOND) and not short_down) or out.buffer_page_size()!=2048 or n*4<2048:
            raise ValueError('bad TP4 output wire')
        mid_defines.append(('RAPIDTT_TP_WIRE','1'))
    if tp_pair:
        if not midtile or not column_slice(dims,OUTPUT[1]) or mid_page!=2048:
            raise ValueError('bad TP4 O_b middle')
        mid_defines.append(('RAPIDTT_TP_PAIR','1'))
    if tp_tail and (not midtile or mid_page!=2048 or not (dims==QKV[0] or column_slice(dims,QKV[1]))):
        raise ValueError('bad TP4 Q middle packet')
    tiled_input = midtile and mode in (SECOND, DOWN)
    if midtile:
        if count != 1 or m not in (2, 4, 8):
            raise ValueError('a tiled middle needs one job of two to eight rows')
        if not known and (tuple(jobs.shape) != (1, WORDS) or jobs.dtype != tt.uint32 or
                          jobs.buffer_page_size() != WORDS*4):
            raise ValueError('bad tiled middle job')
        middle = x if tiled_input else out
        shape = (8,m*shared_width//8) if shared_width else midtile_shape(EXPERT[1] if short_down else dims, m, mid_page)
        if tp_tail:
            shape = shape[0]+tp_tail,shape[1]
        if tp_pair:
            shape = shape[0]//2,shape[1]
            if tuple(joined.shape)!=shape or joined.dtype!=tt.bfloat16 or joined.buffer_page_size()!=2048:
                raise ValueError('bad TP4 O_b second half')
        if among and not tiled_input:
            if dims != OA_CARD or mid_page != 2048 or among[1] % (n//32):
                raise ValueError('bad place for the results of O_a')
            shape = shape[0]*(among[1]//(n//32)), shape[1]
        if (tuple(middle.shape) != shape or middle.dtype != tt.bfloat16 or
                middle.buffer_page_size() != shape[1]*2):
            raise ValueError('bad tiled middle buffer')
        mid_defines.append(('RAPIDTT_MIDTILES', str(shape[1]//(m*32))))
    if among:
        if not 0 <= among[0] <= among[1]-n//32 or mode in (SECOND, LINEAR) and out.buffer_page_size() != among[1]*128:
            raise ValueError('bad place for columns among others')
        if among[0]:
            mid_defines.append(('RAPIDTT_OUT_STRIPE', str(among[0])))
    ep = []
    # The CB in which the packer leaves BF16 for the writer. QUERY has FP32 in CB16 as well, for the joined row.
    bf16_cb = {QUERY: 17, GROUPED: 16, GATE: 16}.get(mode, 0)
    blocks = k//256
    grid = device.compute_with_storage_grid_size()
    # Use whole bursts at both ends of the double buffer. Cap native reads
    # at eight pages so Down pipelines three groups instead of staging K.
    bursts = (4, 5, 3, 2, 1) if bits == 16 else range(8, 0, -1)
    burst = next(i for i in bursts if blocks % i == 0)
    # The deep pipeline covers the static first/second programs of the QKV and output pairs at B1, and
    # at B2..8 with native tile inputs/outputs (the paths whose row loopback / midtile reads it replaces).
    label = {QKV[0]: 'QKV.a', QKV[1]: 'QKV.b', OUTPUT[0]: 'out.a', OUTPUT[1]: 'out.b'}.get(dims)
    # A split target never runs full O_a on this mailbox (nor switches
    # group geometry at B1). Narrow owner Q_b slices have dedicated mailboxes.
    if dims == OA_CARD or for_draft and mode == GROUPED:
        label = 'out.a'
    elif column_slice(dims, QKV[1]):
        label = 'QKV.b'
    proj = mode in (QUERY, GROUPED, SECOND) and (m == 1 or midtile)
    shared_pipe = (dims in EXPERT or shared_width or short_down) and midtile and bits in (4,8) and m == 8
    phase = _BFP_PHASE.get(dims, 0) if bits == 4 and m == 8 and (proj or (shared_pipe and target_shared)) else 0
    if dims==OB_CARD and tp_dense and bits==4 and m==8:
        phase = _BFP_PHASE[OB_SLICE]
    if shared_pipe and shared_width:
        phase = _BFP_PHASE[EXPERT[mode-1]]
    if shared_width and mode == DOWN:
        ep.append(('RAPIDTT_TIGHT_DOWN','1'))
    if for_draft:
        phase = 2
    if phase:
        ep.append(('RAPIDTT_BFP_PHASE', str(phase)))
    if band is not None:
        # 80 stripes of the half that each rank's leaf computes.
        half = MODEL.ngram_kv_dim//LAYOUT.ranks
        if (not tp_wire or n!=80*32 or k!=MODEL.ngram.width or band not in range(0,half//32,80) or
            tuple(out.shape)!=(half*4//2048*x.shape[0],512) or bits!=8 or mode!=LINEAR):
            raise ValueError('bad Engram band')
    if seed:
        # The key and value of every draft layer in one matrix, or one tap's part of the draft's input.
        if not mailbox or k!=MODEL.hidden or n not in (len(MODEL.draft.layers)*_A.kv_dim,MODEL.hidden) or tp_wire:
            raise ValueError('bad seed projection')
    if seed or quarter:
        from .parallel import ENGRAM_STRIPES, VOCAB_STRIPES
        if (not tp_dense or not (bits == 8 and m == 8 and count == 1 and mode == LINEAR and
                groups == 1 and (seed or band is not None or (k == MODEL.hidden and n//32 in VOCAB_STRIPES) or
                                 (k == MODEL.ngram.width and n//32 in ENGRAM_STRIPES))) or
                for_draft or midtile or linear2):
            raise ValueError('expected one TP4 BFP8 head or Engram projection')
        mid_defines.append(('RAPIDTT_CRUSH_LINEAR','1'))
    proj = proj or shared_pipe or quarter or seed or draft_linear
    if draft_linear:
        if k != MODEL.hidden:
            raise ValueError('bad DSpark head')
        # Same static LINEAR activation staging as the target compressor.
        mid_defines.append(('RAPIDTT_COMPRESS_STREAM','1'))
    if compressor:
        if not (bits == 16 and mode == LINEAR and groups == 1 and k == MODEL.hidden and count == 1
                and n == (2*_A.kv_dim if linear2 else _A.kv_dim) and not midtile and not mailbox and m <= 8):
            raise ValueError('bad TP4 compressor')
        proj = True
    if bits == 16 and not proj:
        raise ValueError('only the pipeline reads BF16 matrices')
    proj_defines = []
    slots = 2
    if tp_dense and proj:
        # Small BFP4-B shards: trade fewer tiles per publication for
        # earlier compute. Keep room for every outstanding transaction.
        if bits == 4 and blocks == 32:
            burst = 4
        elif bits == 4 and blocks == 16:
            burst = 2 if (m == 8 and not for_draft and not quarter and not seed) else 4
        elif bits == 4 and blocks == 5 and m == 8 and not for_draft and not quarter and not seed:
            burst = 5
        elif bits == 8 and blocks == 20 and qa_l1 and m == 8 and not for_draft and not quarter and not seed:
            burst = 4
    if proj:
        depth = 3 if draft_linear else 2      # bursts that each mover has in flight
        slots = depth+2                     # bursts that the circular buffer holds
        if tp_dense and not for_draft and not quarter and not seed:
            if m == 8 and ((bits == 4 and blocks in (5, 16, 32)) or (bits == 8 and blocks == 20 and qa_l1)):
                # One burst of a core at a time: with more, the first reads of 60 to 90 cores, which have one to three
                # stripes each, would queue at the banks. The room for six lets a core that waits for the input go on
                # reading weights meanwhile.
                depth = 1
                slots = 6
            elif bits == 4 and blocks == 32:
                # Keep depth=2 (zero extra DRAM queue pressure), enlarge ring to 6 so peers
                # buffer 4 bursts ahead during root's 128 KiB activation read+multicast.
                slots = 6
            elif bits == 8 and blocks == 20 and qa_l1:
                slots = 6
        if stash:
            # The buffer has room for all that may be there. If a core needs more, the rest comes as the first ones are used.
            if (stash.dims, stash.page) != (dims, pitch) or stash.pages % burst:
                raise ValueError('the weights in L1 are not those of this program')
            slots = stash.pages//burst
        proj_defines = [('RAPIDTT_PROJ', '1'), ('RAPIDTT_PROJ_DEPTH', str(depth)),
                        ('RAPIDTT_PROJ_SLOTS', str(slots)),
                        ('RAPIDTT_PROJ_LAG', str(0 if (shared_pipe or (m == 8 and tp_dense and not for_draft and not quarter and not seed and ((bits == 4 and blocks in (16, 32)) or (bits == 8 and blocks == 20 and qa_l1)))) else 1))]
    rotate = mode in (GATE,DOWN)
    x0 = y0 = 0
    if rotate:
        gx, gy = grid.x, grid.y
        spans = [(i,i,0) for i in range(gx*gy)]
    else:
        # Quarter O_a: two disjoint 8x4 multicast rectangles, one stripe per worker.
        gx, gy, spans = split_cores(grid, n, groups, rectangles=(dims == OA_CARD or for_draft and mode==GROUPED) and grid.y >= groups)
        # Center non-full TP4 dense rectangles across Blackhole's left/right DRAM midline
        # while keeping ALL 10 Y-rows active whenever possible. At B6 (m==8) with multicast
        # mailbox, assign zero stripes to the multicast root(s) so root never contends against
        # its own weight stripe (v41_weight_stream_compute.cpp and v41_weight_stream_io.cpp both handle length==0 cleanly).
        zero_root = False
        if tp_dense and not for_draft and not qb_rect and not co_compress and (grid.x, grid.y) == (11, 10):
            if place := spread(dims, m, bits, cast=bool(mailbox), qa_l1=bool(qa_l1), tp_l1=bool(tp_l1)):
                x0, gx, gy, spans = place
                zero_root = not spans[0][1]
    if qb_rect:
        if (dims!=QB_CARD or not tp_l1 or m!=8 or qb_rect not in ((7,10),(11,8),LOW)):
            raise ValueError('invalid Q_b overlap')
        gx, gy, *low = qb_rect
        y0 = sum(low)
        per, all_ = gx*gy, n//32
        spans = [(i*all_//per,(i+1)*all_//per-i*all_//per,0) for i in range(per)]
    if co_compress:
        if not compressor or m!=8 or n not in (_A.kv_dim,2*_A.kv_dim):
            raise ValueError('invalid Compressor overlap')
        gx, gy, x0 = 4, n//128, 7
        spans = [(i,1,0) for i in range(gx*gy)]
    stripes = n//32
    if band is not None:
        spans = [(first+band,length,group) for first,length,group in spans]
        n = half  # Original 25*B-page wire pitch, also used on B1..4
    # projcast: read the activation once per core rectangle and multicast it (needs the pre-trace mailbox).
    cast = None
    cast_label = label or ('out.b.slice' if mode == SECOND and column_slice(dims, OUTPUT[1]) else None)
    if proj and mailbox and cast_label in CAST_KINDS and not rotate and gx*gy >= 2:
        stage_bytes = 0 if m == 1 else 2*k*min(m, 8)
        cast = cast_plan(gx, gy, groups, spans, blocks, m, mode, max(64, stage_bytes), x0=x0, y0=y0, allow_empty=zero_root)
    # Static Shared tiles have their own mailbox: every worker in the
    # rectangle has a stripe, so no idle worker can miss a multicast.
    shared_kind = None
    if shared_cast:
        if not (shared_pipe and shared_width and (gx,gy)==(11,10)):
            raise ValueError('shared cast requires static M8 on 11x10')
        if mode == GATE:
            gx = 9 if shared_width==2304 else 8
            gy = shared_width//32//gx
            spans = [(i,i,0) for i in range(gx*gy)]
            shared_kind = {1024:0,1280:1,2304:2}[shared_width]
        else:
            shared_kind = 3
        cast=(gx,gy,[(0,0,i) for i in range(gx*gy)])
        mailbox=shared_cast
    if seed or (band is not None and m==8):
        # Same read-once multicast as static QKV.a, but a private mailbox
        # per topology. The 80 main workers each consume two K-full stripes.
        if seed and n==MODEL.hidden:
            gx, gy = 10, 8
            spans = [(i*2,2,0) for i in range(80)]
        if (gx*gy not in (48,80) or not mailbox or k//64 < gx*gy):
            raise ValueError('invalid pipeline topology')
        cast=(gx,gy,[(0,0,i) for i in range(gx*gy)])
        shared_kind = int(gx*gy==48)
    whole = quarter and band is None and bool(mailbox)
    if whole:
        # One product of all cores, and one of them reads the rows. Its lines are in a mailbox where no other multicast has them.
        if (grid.x, grid.y) != (11, 10) or stripes < 110:
            raise ValueError('expected a part for each of 110 cores')
        gx, gy, spans = 11, 10, split_whole(stripes, blocks)
        cast, shared_kind = (gx, gy, [(0, 0, i) for i in range(110)]), 2
    if qa_l1:
        if dims!=QKV[0] or not cast or m!=8 or bits!=8:
            raise ValueError('invalid tiled QKV.a input')
        mid_defines.append(('TURBO_QA','1'))
    if for_draft and shared_pipe:
        if not mailbox or (gx,gy) != (11,10):
            raise ValueError('static shared requires preallocated mailbox')
        # No idle participant: at most 80 stripes, one per worker. Private
        # mailbox kinds 3 (Gate/Up) and 4 (Down and O_b, same 80 workers).
        gx,gy = (9,8) if mode == GATE else (10,8)
        spans = [(i,i,0) for i in range(gx*gy)]
        cast = (gx,gy,[(0,0,i) for i in range(gx*gy)])
        cast_label = 'out.b' if mode == GATE else 'out.b.slice'
    if for_draft and mode == SECOND and k == OUTPUT[1][1]:
        # split_cores' tie-break may choose 8x10. Keep a fixed 10x8
        # topology for this mailbox across both O_b and Shared Down.
        gx,gy = 10,8
        spans = [(i,1,0) for i in range(80)]
        cast = (gx,gy,[(0,0,i) for i in range(80)]) if mailbox else None
    if not rotate and sum(length for _, length, _ in spans) != stripes:
        raise ValueError('the core rectangle does not cover this projection')
    if stash:
        if not (cast and proj) or {(x0+i % gx, y0+i//gx): (first, length) for i, (first, length, _) in enumerate(spans) if length} != stash.cores:
            raise ValueError('the weights in L1 are on other cores than this program')
        proj_defines.append(('RAPIDTT_STASH', str(STASH_HEAD)))
        if (0, 0) in stash.cores:
            proj_defines.append(('RAPIDTT_STASH_WAITS', '1'))
    if tp_l1:
        if not (cast and dims in (OA_CARD,QB_CARD)):
            raise ValueError('L1 head edge requires native TP4 Q_b or multicast O_a')
        mid_defines.append(('RAPIDTT_HEAD_L1','1'))
        if PARTS > 1:
            mid_defines.append(('RAPIDTT_PARTS',str(PARTS)))
    if tiles_l1 and not (compressor and m == 8):
        raise ValueError('only the compressor takes tiles of eight rows that Q_a had')
    if compressor:
        mid_defines.append(('RAPIDTT_COMPRESS_STREAM','1'))
        if tiles_l1:
            mid_defines.append(('RAPIDTT_TILES_L1',str(9+linear2)))         # which argument it is
    if tiled_input and proj and not cast:
        raise ValueError('the pipeline has a tiled input only with a multicast')
    dual_root = bool(
        cast is not None and count == 1 and tp_dense and not for_draft and
        (bool(qa_l1) or (bool(tp_l1) and bool(bf16_cb)) or (bool(midtile) and not bf16_cb))
    )
    cast_ahead_cap = 5 if (m == 8 and tp_dense and not for_draft and not quarter and not seed and ((bits == 4 and blocks in (5, 16, 32)) or (bits == 8 and blocks == 20 and qa_l1))) else (4 if (tp_dense and not for_draft and ((bits == 4 and blocks == 32) or (bits == 8 and blocks == 20 and qa_l1))) else 2)
    if whole:
        cast_ahead_cap = slots
    cast_defines = [] if cast is None else [
        ('RAPIDTT_CAST', '1'), ('RAPIDTT_CAST_KIND', str(CAST_KINDS[cast_label] if shared_kind is None else shared_kind)), ('RAPIDTT_CAST_W', str(cast[0])),
        ('RAPIDTT_CAST_H', str(cast[1])),
        ('RAPIDTT_CAST_AHEAD', str(max(0, min(cast_ahead_cap, slots - depth))))] + (
        [('RAPIDTT_CAST_DUAL_ROOT', '1')] if dual_root else [])
    cores = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(x0, y0), tt.CoreCoord(x0+gx-1, y0+gy-1))])
    pointers, compute = tt.RuntimeArgs(), tt.RuntimeArgs()
    if known and (count != 1 or rotate or len(jobs) > 37+m):
        raise ValueError('a program with several jobs reads them from a table')
    buffers = [x, out] if known else [x, out, jobs]
    args = [blocks, mode, groups]
    for b in buffers:
        args.extend(tt.TensorAccessorArgs(b).get_compile_time_args())
    base = [*(b.buffer_address() for b in buffers), *([0] if known else [])]
    for i, (first, length, group) in enumerate(spans):
        cx, cy = x0 + i % gx, y0 + i // gx
        pointers[cx][cy] = (base + [first, length, group, count, joined.buffer_address(), 0] +       # argument 8 is free
                            ([gate_rows] if linear2 else []) +
                            ([mailbox, cast[2][i][0] | cast[2][i][1] << 8, cast[2][i][2]] if cast else []) +
                            ([tp_l1] if tp_l1 else []) + ([qa_l1] if qa_l1 else []) + ([tiles_l1] if tiles_l1 else []))
        compute[cx][cy] = [count, length] + ([first] if bf16_cb == 17 else [])

    # As many for six rows as for eight: TT-NN takes programs with the same tiles for the same one, and that has a fixed number of arguments.
    words = [*jobs.tolist(), *[0]*(37+m-len(jobs))] if known else None

    def kernel(source, compile_args, runtime_args, cfg):
        return tt.KernelDescriptor(kernel_source=str(KERNELS/(source+'.cpp')),
                                   core_ranges=cores, compile_time_args=compile_args,
                                   runtime_args=runtime_args, config=cfg, **(dict(common_runtime_args=words) if known and source == 'v41_weight_stream_io' else {}),
                                   compiler_include_paths=[str(KERNELS)],
                                   defines=ep + [('RAPIDTT_STREAM_REV', revision()),
                                            ('RAPIDTT_BF16_CB', str(bf16_cb)),
                                            ('RAPIDTT_BURST', str(burst)),
                                            ('RAPIDTT_WEIGHT_PAGE', str(pitch)),
                                            ('RAPIDTT_ROWS', str(m)),
                                            ('RAPIDTT_LINEAR2', str(int(linear2))),
                                            ('RAPIDTT_WORKERS', str(gx*gy if rotate else 0)),
                                            ('RAPIDTT_STRIPES', str(n//32))]
                                   + (mid_defines + proj_defines + cast_defines + [('RAPIDTT_JOB_KNOWN', str(int(known)))] if source == 'v41_weight_stream_io' else []))

    taken = []

    def cb(ids, dtype, page, pages=1):
        # Specify the actual matmul M geometry, not just smaller DMA pages.
        # W stays 32x32, so neither K order nor accumulation precision changes.
        tile = tt.TileDescriptor(m, 32, False) if ids[0] in (0, 16, 17) and m < 32 else None
        taken.append(page*pages)
        return tt.CBDescriptor(page*pages, cores,
                               [tt.CBFormatDescriptor(i, dtype, page, tile) for i in ids])

    # The writer keeps its page of the job until the last output. Gate shows it to compute as CB10, for the coefficients.
    metadata = [] if known else [cb([7], tt.uint32, WORDS*4), cb([8, 10] if mode == GATE else [8], tt.uint32, WORDS*4)]
    outputs = []
    if not bf16_cb and not tiled_input:
        outputs.append(cb([5], tt.uint32, 2048))        # nobody uses it
    if bf16_cb != 16:
        outputs.append(cb([16], tt.float32, m*128, 2))
    if bf16_cb:
        outputs.append(cb([bf16_cb], tt.bfloat16, m*64, 1 if mode == QUERY else 2))
    fidelity = tt.MathFidelity.HiFi2 if phase else tt.MathFidelity.HiFi4
    cfg = tt.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=True)
    weight = [cb([1, 4], weight_dtype, pitch//8, 8*burst*slots)]
    if (proj and not cast and m > 1 and (bf16_cb or compressor or quarter or draft_linear)) or dual_root:
        # Side 1 tells side 0 that its share of the activation tile is in CB0.
        weight.append(cb([3], tt.uint32, 64, 2))
    if not tiled_input:
        # Rows of the activation before they are tiles. A one-row tile is already in face order.
        weight.append(cb([2], tt.uint32, 64, 1 if m == 1 else 2*k*min(m, 8)//64))
    if bits != 16 or cast:
        # The multicast of the activation (v41_input_cast.hpp) runs on DM0 = RISCV_0 on NoC 0, like v41_sfpu_products_io.cpp's.
        reader = tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_0, tt.NOC.NOC_0)
        writer = tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_1, tt.NOC.NOC_1)
    else:
        reader, writer = tt.ReaderConfigDescriptor(), tt.WriterConfigDescriptor()
    cbs = [cb([0], tt.bfloat16, m*64, blocks*8)] + weight + outputs + metadata
    if stash:
        # The weights come last, behind a gap that puts them where they lie.
        gap = stash.at-(sum(taken)-pitch*burst*slots)
        if gap <= 0:
            raise ValueError('the buffers of this program reach the weights in L1')
        cbs = [x for x in cbs if x is not weight[0]] + [cb([STASH_GAP], tt.uint32, gap), cb([STASH_HEAD], tt.uint32, 64), weight[0]]
    return tt.ProgramDescriptor(kernels=[
        kernel('v41_weight_stream_io', [0]+args, pointers, reader),
        kernel('v41_weight_stream_io', [1]+args, pointers, writer),
        kernel('v41_weight_stream_compute', [blocks, 0, int(mode == GATE)], compute, cfg)
    ], cbs=cbs)
