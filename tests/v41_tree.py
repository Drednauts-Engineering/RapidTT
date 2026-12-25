"""The planes of the keys, values and index of a text on the host, byte for byte, for the readers of trees (tests/test_v41_draft_tree.py).

The real sources of the kernels (v41_index_score_io, v41_record_values_io, v41_rope_keys_io, v41_index_keys_io, v41_fork) run on the host through
tests/tree_readers.cpp (ctypes). What writes the planes is a model with the addresses that kv_plan.rows and v41_kv_delta have: the window at
pos % 160, a record and a key for each row at pos, or one for two rows at (pos-1)/2 of an odd pos, whose half of an even pos waits at
(pos/2) % 17. The tiles of keys come from the real reader of index_keys. The content is a hash of (plane, path of tokens, position in the
text): a leaf that computes from the same path and position gives the bytes of plain decoding of its path. The choice is the exact best 512
(scores in sign and magnitude, downwards, the lower ID first), as index_top makes it. The numbers of a subset are mapped as TREE_JOIN of
index_top does it."""
import ctypes
import hashlib
import subprocess
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
KERNELS = HERE.parent/'rapidtt'/'kernels'
CONTEXT = 1 << 20
SLAB = 0x100000
SLAB_BYTES = 48*4096
CORES = 110
RING = 256


# ---------------------------------------------------------------------------------------------- native side
_MAP_32BIT = 0x40


class Native:
    """Program libraries built on demand; one low arena and one worker-L1 slab shared by all of them."""

    def __init__(self, arena_mib=384):
        self.tmp = Path(tempfile.mkdtemp(prefix='tree_readers_'))
        stub = self.tmp/'stub'
        for header in ('api/dataflow/dataflow_api.h', 'internal/firmware_common.h',
                       'api/compute/compute_kernel_hw_startup.h', 'api/compute/tilize.h',
                       'api/compute/tile_move_copy.h', 'api/compute/reconfig_data_format.h',
                       'api/compute/matmul.h', 'api/compute/eltwise_unary/relu.h'):
            (stub/header).parent.mkdir(parents=True, exist_ok=True)
            (stub/header).touch()
        libc = ctypes.CDLL(None, use_errno=True)
        libc.mmap.restype = ctypes.c_void_p
        libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
        self.arena_bytes = arena_mib << 20
        self.arena = libc.mmap(None, self.arena_bytes, 3, 0x22 | _MAP_32BIT, -1, 0)
        if not self.arena or self.arena in (ctypes.c_void_p(-1).value,) or self.arena + self.arena_bytes > 1 << 32:
            raise OSError('no MAP_32BIT arena for the tree reader harness')
        # Worker L1 with the control header of each row of a step, at an address of 32 bits (v41_attention_controls.cpp).
        self.headers = libc.mmap(None, 1 << 16, 3, 0x22 | _MAP_32BIT, -1, 0)
        if self.headers in (None, ctypes.c_void_p(-1).value) or self.headers + (1 << 16) > 1 << 32:
            raise OSError('no MAP_32BIT page for the headers')
        self.slab = np.zeros(CORES*SLAB_BYTES, np.uint8)
        self.libs = {}
        self.keep = []

    def lib(self, kernel, defines):
        key = (kernel, tuple(sorted(defines.items())))
        if key not in self.libs:
            out = self.tmp/f'k{len(self.libs)}_{kernel}.so'
            flags = [f'-D{k}={v}' for k, v in sorted(defines.items())]
            subprocess.run(['c++', '-std=c++20', '-O1', '-shared', '-fPIC', '-fpermissive', '-w',
                            '-I', str(self.tmp/'stub'), '-I', str(KERNELS), '-I', str(HERE),
                            f'-DTREE_KERNEL={kernel}', *flags, str(HERE/'tree_readers.cpp'), '-o', str(out)],
                           check=True)
            so = ctypes.CDLL(str(out))
            so.tm_init.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p]
            so.tm_handle.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_uint64]
            so.tm_cb.argtypes = [ctypes.c_int, ctypes.c_uint32, ctypes.c_int]
            so.tm_log.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_uint64]
            so.tm_log.restype = ctypes.c_uint64
            so.tm_pending.restype = ctypes.c_uint64
            so.tm_args.argtypes = [ctypes.c_void_p, ctypes.c_int]
            so.tm_invalidates.restype = ctypes.c_uint64
            so.tm_compute.argtypes = [ctypes.c_uint32]
            if so.tm_init(self.arena, self.arena_bytes, self.slab.ctypes.data) != 0:
                raise OSError('tree reader harness init failed')
            self.libs[key] = so
        return self.libs[key]

    def run(self, so, tensors, args, work, cbs, *, writer=True, logs=(), extra=(), first=0, stride=1):
        """One program: reader over all tasks, model compute, writer. Returns {cb: logged bytes}.
        `extra` arrays get the DRAM handles after the tensors' (v41_fork's descriptor names them). first, stride: the tasks of one core of several."""
        so.tm_reset()
        for i, (cb, page) in enumerate(cbs.items()):
            so.tm_cb(cb, page, int(cb in logs))
        handles = []
        for i, t in enumerate(tensors):
            if isinstance(t, int):
                handles.append(t)
                continue
            so.tm_handle(i, t.ctypes.data, t.nbytes)
            handles.append(0x1000+i)
        for i, t in enumerate(extra):
            so.tm_handle(len(tensors)+i, t.ctypes.data, t.nbytes)
        words = np.array([first, stride, work, *handles, *args], np.uint32)
        so.tm_args(words.ctypes.data, len(words))
        so.tm_run(0)
        so.tm_compute(len(range(first, work, stride)))
        if writer:
            so.tm_run(1)
        out = {}
        for cb in logs:
            n = so.tm_log(cb, None, 0)
            buf = np.zeros(n, np.uint8)
            so.tm_log(cb, buf.ctypes.data, n)
            out[cb] = buf
        out['invalidates'] = so.tm_invalidates()
        return out

    # worker-L1 (dsa_l1) addressing, exactly dsa_l1::at
    def l1(self, plane, i, bytes_):
        return (i % CORES)*SLAB_BYTES + plane*4096 + (i//CORES)*bytes_


# ---------------------------------------------------------------------------------------------- content model
_SEEDS = {}


def _seed(kind, path):
    key = (kind, path)
    if key not in _SEEDS:
        _SEEDS[key] = np.uint64(int.from_bytes(hashlib.blake2b(repr(key).encode(), digest_size=8).digest(), 'little'))
    return _SEEDS[key]


def blobs(kind, path, lpos, nbytes):
    """Deterministic bytes of rows of a plane, a function of (plane kind, token path, LOGICAL position):
    splitmix64 of the seed, the position and the word index. [len(lpos), nbytes] uint8."""
    lpos = np.atleast_1d(np.asarray(lpos, np.uint64))
    words = (nbytes+7)//8
    with np.errstate(over='ignore'):
        x = (_seed(kind, path)+lpos[:, None]*np.uint64(0x9E3779B97F4A7C15)
             + np.arange(words, dtype=np.uint64)[None, :]*np.uint64(0xD1B54A32D192ED03))
        x = (x ^ (x >> np.uint64(30)))*np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27)))*np.uint64(0x94D049BB133111EB)
        x ^= x >> np.uint64(31)
    return np.ascontiguousarray(x).view(np.uint8).reshape(len(lpos), words*8)[:, :nbytes]


def blob(kind, path, lpos, nbytes):
    return blobs(kind, path, [lpos], nbytes)[0]


def keyrows(kind, path, lpos):
    """FP32 index keys (128 finite floats each, exponents 2^-7 .. 2^8, random signs)."""
    u = blobs(('key', kind), path, lpos, 512).view(np.uint32)
    u = (u & np.uint32(0x807fffff)) | ((np.uint32(120)+(u >> np.uint32(23)) % np.uint32(16)) << np.uint32(23))
    return u.view(np.float32)


def keyrow(kind, path, lpos):
    return keyrows(kind, path, [lpos])[0]


def pack_keys(fp):
    """The harness packer model (tree_readers.cpp TREE_KERNEL 5) for keys [n, 128]: exps [n, 4, 2] (one shared
    exponent byte per depth tile and face) and mantissas [n, 4, 2, 16] (sign + top 7 mantissa bits)."""
    u = fp.view(np.uint32).reshape(-1, 4, 2, 16)
    exps = ((u >> 23) & 0xff).max(axis=3).astype(np.uint8)
    mant = (((u >> 16) & 0x7f) | ((u >> 24) & 0x80)).astype(np.uint8)
    return exps, mant


def visible(pos, ratio):
    return (pos+1)//ratio


# ---------------------------------------------------------------------------------------------- rows of a block
class Row:
    """One physical row: storage position s, logical position l, its token path (tuple), its link (1-based)."""
    __slots__ = ('s', 'l', 'path', 'link')

    def __init__(self, s, l, path, link):
        self.s, self.l, self.path, self.link = s, l, tuple(path), link

    @property
    def hole(self):
        return self.s-self.l


def chain_rows(p, tokens, width=6, filler='fill'):
    """A linear block: rows p.. with the given tokens (row 0 = seed), filled to `width` with junk tokens."""
    rows, path = [], ()
    for i in range(width):
        path = path+((tokens[i],) if i < len(tokens) else ((filler, i),))
        rows.append(Row(p+i, p+i, path, i))
    return rows


def comb_rows(p, chain, leaves, width=6):
    """A parity comb: row 0 seed, rows 1..k chain (chain = tokens c0..ck), leaves {row: (depth, token)},
    the other rows dead (junk continuing the previous row)."""
    k = len(chain)-1
    rows = chain_rows(p, chain, k+1)
    for r in range(k+1, width):
        if r in leaves:
            d, t = leaves[r]
            assert 1 <= d <= k+1 and (r-d) % 2 == 0
            rows.append(Row(p+r, p+d, tuple(chain[:d])+(t,), d))
        else:
            rows.append(Row(p+r, p+r, rows[-1].path+(('dead', r),), r))
    return rows


def controls(rows):
    ctrl = np.zeros((len(rows), 256), np.uint32)
    for i, row in enumerate(rows):
        ctrl[i, 0], ctrl[i, 2], ctrl[i, 4] = row.s, row.link, row.hole
    return ctrl


# ---------------------------------------------------------------------------------------------- one world
class World:
    """All position-indexed planes of one sequence: windows, records, key rings and tiles of a ratio-1 (L20) and
    a ratio-2 (paired) source, the pair carries. `committed` gives the token path of every committed position
    (a single shared path tag: both worlds of a comparison share their committed prefix)."""

    def __init__(self, end, prefix_tag='committed', tiles=True):
        self.end, self.tag = end, prefix_tag
        cap = {1: CONTEXT, 2: CONTEXT//2}
        self.window = {k: np.zeros((160, 2048), np.uint8) for k in ('w0', 'w2', 'w20', 'w24')}
        self.records = {r: np.zeros((cap[r], 384), np.uint8) for r in (1, 2)}
        self.ring = {r: np.zeros((RING, 512), np.uint8) for r in (1, 2)}
        self.tiles = {r: np.zeros((cap[r]//32*4, 1088), np.uint8) for r in (1, 2)}
        self.carry = np.zeros((17, 4096), np.uint8)
        # committed prefix [0, end): windows, records, rings, and tiles of every published key
        self.publish_prefix(end, tiles)

    def path_of(self, pos):
        return (self.tag,)

    def write_row(self, row):
        """The unchanged writers of one row at its storage position (content of its path and logical position).
        A committed position has the shared prefix tag as its path, so a row's path is (tag,)+block tokens."""
        s, l, path = row.s, row.l, (self.tag,)+row.path
        for k, w in self.window.items():
            w[s % 160] = blob(k, path, l, 2048)
        self.records[1][s] = blob('rec1', path, l, 384)
        self.ring[1][s % RING] = keyrow(1, path, l).view(np.uint8)
        if s % 2:
            self.records[2][(s-1)//2] = blob('rec2', path, l, 384)
            self.ring[2][((s-1)//2) % RING] = keyrow(2, path, l).view(np.uint8)
        else:
            self.carry[(s//2) % 17] = blob('carry', path, l, 4096)

    def publish_prefix(self, end, tiles):
        tag = (self.tag,)
        lo = max(0, end-160)
        for k, w in self.window.items():
            pos = np.arange(lo, end)
            w[pos % 160] = blobs(k, tag, pos, 2048)
        for r in (1, 2):
            n = visible(end-1, r) if end else 0
            first = max(0, n-RING)
            ids = np.arange(first, n)
            self.ring[r][ids % RING] = keyrows(r, tag, ids if r == 1 else 2*ids+1).view(np.uint8)
            if tiles is True:
                self.fill_records(r, 0, n)
                self.fill_tiles(r, 0, n)
            else:
                # only the newest 20,000 published entries (every 1M-boundary read stays inside them)
                self.fill_records(r, max(0, n-20000), n)
                self.fill_tiles(r, max(0, n-20000), n)
        if end and end % 2:
            # the last committed position is even: its carry
            self.carry[((end-1)//2) % 17] = blob('carry', tag, end-1, 4096)

    def fill_records(self, r, lo, hi):
        ids = np.arange(lo, hi)
        if len(ids):
            self.records[r][ids] = blobs(f'rec{r}', (self.tag,), ids if r == 1 else 2*ids+1, 384)

    def fill_tiles(self, r, lo, hi):
        """Committed key tiles [lo, hi) as the refresh packer would have built them."""
        ids = np.arange(lo, hi)
        if len(ids):
            self.set_tile_keys(r, ids, keyrows(r, (self.tag,), ids if r == 1 else 2*ids+1))

    def set_tile_keys(self, r, ids, fps):
        exps, mant = pack_keys(fps)
        panel, row = ids//32, ids % 32
        flat = self.tiles[r].reshape(-1)
        for t in range(4):
            base = (panel*4+t)*1088
            for f in range(2):
                face = (row//16)*2+f
                flat[base+16*face+row % 16] = exps[:, t, f]
                at = base+64+256*face+16*(row % 16)
                flat[at[:, None]+np.arange(16)[None, :]] = mant[:, t, f]


# ---------------------------------------------------------------------------------------------- programs
def kv_defines(ratio):
    # --kv-format=official: every layer's spec.config carries RAPIDTT_KVFMT, window-only layers too
    cap = CONTEXT//ratio if ratio else 0
    return {'RAPIDTT_ATTN_CONTEXT': CONTEXT, 'RAPIDTT_ATTN_PREFIX': cap, 'RAPIDTT_KVFMT': 1}


class Pipeline:
    """Run the 1M kv_formats TP4/L1 DSA reader chain of one layer kind on a world and a block of rows."""

    def __init__(self, native):
        self.n = native
        self.stale = {}      # ratio -> seed: score() reads stale index query / weights (the gate's fast path)

    def refresh_slots(self, world, ratio, ctrl, last_first):
        """index_keys as it is with several slots: eight tasks for every row, all at the same time on cores of their own. Here one after the other, from either end: whoever comes last has the say."""
        batch = len(ctrl)
        so = self.n.lib(5, {**kv_defines(ratio), 'RAPIDTT_KEY_BATCH': batch, 'RAPIDTT_KEY_RING': RING, 'RAPIDTT_SLOTS': 8, 'RAPIDTT_SLOT_CONTEXT': CONTEXT//8})
        for task in sorted(range(8*batch), reverse=last_first):
            self.n.run(so, [ctrl, world.ring[ratio], world.tiles[ratio]], [], 8*batch, {0: 4096, 8: 64, 9: 64, 16: 1088}, first=task, stride=8*batch)

    def refresh(self, world, ratio, ctrl, batch):
        """index_keys at `batch` with this control row 0 (the block's, or a private relocation row)."""
        so = self.n.lib(5, {**kv_defines(ratio), 'RAPIDTT_KEY_BATCH': batch, 'RAPIDTT_KEY_RING': RING})
        panels = 1+(batch > ratio)
        self.n.run(so, [ctrl, world.ring[ratio], world.tiles[ratio]], [], 4*panels,
                   {0: 4096, 8: 64, 9: 64, 16: 1088})

    def score(self, world, rows, ratio, mode, blocks=None):
        """index_score (kv_formats packed): 'full', 'short', 'subset' (gather) or 'compact'. Returns [B, width] u32."""
        b = len(rows)
        ctrl = controls(rows)
        subset = mode in ('subset', 'compact')
        width = 2048*8 if subset else (2048 if mode == 'short' else CONTEXT//ratio)
        pages = (width+2047)//2048
        rws = 2 if b > 1 and not subset else 1
        panels = 2 if rws == 1 else 1
        stripes = min(width//32, max(1, 110//b))
        d = {**kv_defines(ratio), 'RAPIDTT_SCORE_PACKED': 1, 'RAPIDTT_SCORE_FP32': 0,
             'RAPIDTT_SCORE_SUBSET': int(subset), 'RAPIDTT_SCORE_PAGES': pages, 'RAPIDTT_SCORE_BATCH': b,
             'RAPIDTT_SCORE_ROWS': rws, 'RAPIDTT_SCORE_PANELS': panels, 'RAPIDTT_EXACT_Q': 1}
        if mode == 'compact':
            d['RAPIDTT_COMPACT'] = 1
        so = self.n.lib(3, d)
        query = np.stack([blob('iq', row.path, row.l, 32*512) for row in rows]).reshape(b*32, 512)
        weights = np.stack([blob('iw', row.path, row.l, 128) for row in rows])
        if ratio in self.stale:
            # dsa_index_gate's fast path: the index query / weights programs did not run this replay, so their
            # outputs hold whatever an earlier replay left (here: random bytes).
            rng = np.random.default_rng(self.stale[ratio])
            query = rng.integers(0, 256, query.shape, dtype=np.uint8).astype(query.dtype)
            weights = rng.integers(0, 256, weights.shape, dtype=np.uint8).astype(weights.dtype)
        scores = np.zeros((b*pages, 8192), np.uint8)
        if mode == 'compact':
            keys = self.compact(world, rows, blocks)
        else:
            keys = world.tiles[ratio]
        tensors = [ctrl, query, weights, keys, scores]
        cbs = {0: 4096, 1: 4096, 8: 64*rws, 9: 64, 16: 4096, 24: 4096, 25: 1088}
        if subset:
            tensors.append(np.ascontiguousarray(blocks, np.uint32))
            cbs[10] = 8192
            cbs[11] = 64*16*panels
        out = self.n.run(self.n.lib(3, d), tensors, [1, stripes], b*stripes, cbs)
        return scores.view(np.uint32).reshape(b, pages*2048), out['invalidates']

    def compact(self, world, rows, blocks):
        """v41_index_blocks_keys's compact planes (one per row): row r, block slot j -> L20 tile bytes of key block blocks[r][j]
        (chronological below 16,385 keys). A copy model of v41_index_blocks_keys (unchanged; it never reads a hole flag)."""
        b = len(rows)
        out = np.zeros((b*2048, 1088), np.uint8)
        tiles = world.tiles[1]
        for r, row in enumerate(rows):
            n = row.s+1
            if n <= 512:
                continue
            for j in range(min(512, (n+31)//32)):
                if n <= 16384:
                    out[r*2048+4*j:r*2048+4*j+4] = tiles[4*j:4*j+4]
                    continue
                for i in range(4):
                    bid = int(blocks[r][4*j+i])
                    valid = bid < (n+7)//8
                    for k in range(4):
                        dst = out[r*2048+4*j+k]
                        src = tiles[bid//4*4+k]
                        for f in range(2):
                            a, z = 64+512*(i//2)+128*(i % 2)+256*f, 64+512*(bid % 4//2)+128*(bid % 2)+256*f
                            dst[a:a+128] = src[z:z+128] if valid else 0
                            ea, ez = 32*(i//2)+8*(i % 2)+16*f, 32*(bid % 4//2)+8*(bid % 2)+16*f
                            dst[ea:ea+8] = src[ez:ez+8] if valid else 0
        return out

    def kvdec(self, world, rows, ratio, selected):
        b = len(rows)
        so = self.n.lib(2, {**kv_defines(ratio), 'RAPIDTT_TP': 1, 'RAPIDTT_ATT_L1': 8})
        out = self.n.run(so, [controls(rows), world.records[ratio], np.ascontiguousarray(selected, np.uint32),
                              SLAB], [1], b*32, {0: 4096, 1: 2048, 8: 64, 9: 64, 10: 64, 16: 4096}, logs=(0, 1, 9))
        return out

    def bundle(self, world, rows, ratio, window):
        b = len(rows)
        chunks = 20 if ratio else 4
        d = {**kv_defines(ratio), 'RAPIDTT_TP': 1, 'RAPIDTT_ATT_L1': 8, 'RAPIDTT_TILED_PITCH': 20,
             'RAPIDTT_TILED_CHUNKS': chunks, 'RAPIDTT_DSA_INVERSE': 0, 'RAPIDTT_PANEL_GROUPS': chunks,
             'RAPIDTT_PANEL_TILES': 4}
        so = self.n.lib(1, d)
        coeffs = np.stack([blob('coeff', row.path, row.l, 512) for row in rows])
        for r, row in enumerate(rows):
            raw = blob('raw', row.path, row.l, 16*2048).reshape(16, 2048)
            for h in range(16):
                at = self.n.l1(28, r*16+h, 2048)
                self.n.slab[at:at+2048] = raw[h]
        headers = np.ctypeslib.as_array((ctypes.c_uint32*(16*b)).from_address(self.n.headers)).reshape(b, 16)
        headers[:] = controls(rows)[:, :16]
        headers[:, 8:13] = 0xdeadbeef                   # the geometry of the window that v41_attention_controls.cpp puts there is not for this reader
        out = self.n.run(so, [controls(rows), coeffs, world.window[window], SLAB], [self.n.headers], b*(16+chunks*4),
                         {0: 4096, 1: 4096, 8: 64, 9: 64, 16: 4096, 17: 4096}, logs=(1,))
        return out

    def row_outputs(self, rows, ratio, chunks):
        """Per row: its K panels (live ones) and Q tiles in the slab after the bundle writer."""
        res = []
        for r in range(len(rows)):
            kv = []
            for panel in range(chunks):
                for c in range(16):
                    at = self.n.l1(0, (r*20+panel)*16+c, 4096)
                    kv.append(self.n.slab[at:at+4096].copy())
            q = []
            for k in range(16):
                at = self.n.l1(24, r*16+k, 2048)
                q.append(self.n.slab[at:at+2048].copy())
            res.append((kv, q))
        return res


# ---------------------------------------------------------------------------------------------- selection
def sm_key(bits):
    """v41_index_select's normalization (NaN -> -inf, -0 -> +0) then sign-magnitude order, as an integer key."""
    u = bits.astype(np.uint64)
    mag = u & 0x7fffffff
    u = np.where(mag == 0, 0, u)
    u = np.where(mag > 0x7f800000, 0xff800000, u)
    mag = u & 0x7fffffff
    return np.where(u >> 31, 0x7fffffff-mag, 0x80000000+mag)


def top512(scores, count):
    k = sm_key(scores[:count])
    order = np.lexsort((np.arange(count), -k.astype(np.int64)))[:512]
    return order.astype(np.uint32)


def count_of(row, ratio, mode):
    v = visible(row.s, ratio)
    if mode in ('subset', 'compact'):
        return 16384-((8-v % 8) % 8) if v > 16384 else v
    return v


def blocks_from_scores(scores, count):
    """A deterministic model of index_blocks' candidate list from a full L20 score row: block maxima (normalized;
    the newest, possibly partial block is pinned last as index_blocks pins it with +inf), the 2,047 best older
    blocks by (maximum descending, lower block first). Any such function of the older blocks' maxima and the
    newest block's ID gives the same list in two worlds whose older blocks agree."""
    nb = (count+7)//8
    newest = nb-1
    k = sm_key(scores[:count]).astype(np.int64)
    pad = np.full(nb*8, -1, np.int64)
    pad[:count] = k
    peaks = pad.reshape(nb, 8).max(axis=1)[:newest]
    order = np.lexsort((np.arange(newest), -peaks))[:2047]
    out = np.zeros(2048, np.uint32)
    out[:len(order)] = order
    out[len(order)] = newest
    if len(order) < 2047:
        out[len(order)+1:] = 0
    return out, len(order)+1


# ---------------------------------------------------------------------------------------------- one block, all kinds
# (window plane, compressed ratio, selection) of the four layer kinds on the 1M kv_formats TP4/L1 path:
#   w0  layers 0, 1     window only (no compressed prefix)
#   w2  layers 2..19    a paired (ratio-2) source: full scan (short below 2,048 positions)
#   w20 layer 20        the ratio-1 source: full scan (short below 2,048); its row nominates the candidate blocks
#   w24 layers 24..36   L20 rerankers: compact (v41_index_blocks_keys) block scan above 16,384 keys, chronological below
#   w28                 the same rerank through index_score's own block gather (the non-fast_scan path)
KINDS = (('w0', 0), ('w2', 2), ('w20', 1), ('w24', 1), ('w28', 1))


def synthetic_ids(row, ratio):
    """A selection for contexts whose full scans are index_quarters's (>= 262,144, never a tree): 512 IDs that depend on
    the row's logical position only (spread ancestors) plus its own published entry last."""
    l, s = row.l, row.s
    lo = visible(l-1, ratio)
    own = visible(l, ratio) > lo
    ids = [lo-1-3*j for j in range(512-own)]
    if own:
        ids.append(visible(s, ratio)-1)
    return np.array(ids, np.uint32)


def run_block(pipe, world, rows, kinds=KINDS):
    """Write the block's rows, refresh both key-tile planes from the block's first control row, then run every
    layer kind: score -> exact top-512 -> kvdec -> bundle. Returns {kind: per-kind results}."""
    b = len(rows)
    for row in rows:
        world.write_row(row)
    ctrl = controls(rows)
    for ratio in (1, 2):
        pipe.refresh(world, ratio, ctrl, b)
    top = max(row.s for row in rows)
    small, big = top < 2048, top >= 1 << 18
    out, l20 = {}, None
    for kind, ratio in kinds:
        res = {'ratio': ratio}
        if ratio:
            selected = np.zeros((b, 512), np.uint32)
            blocks = np.zeros((b, 2048), np.uint32)
            mode = 'short' if small else 'full'
            if kind in ('w24', 'w28') and not small:
                mode = 'compact' if kind == 'w24' else 'subset'
                for r, row in enumerate(rows):
                    v = visible(row.s, 1)
                    if v <= 16384:
                        continue
                    if big:
                        newest = (v-1)//8
                        blocks[r] = list(range(newest-2047, newest))+[newest]
                    else:
                        blocks[r] = blocks_from_scores(l20[r], v)[0]
            res['mode'], res['blocks'] = mode, blocks
            if big and mode in ('full', 'short'):
                for r, row in enumerate(rows):
                    if visible(row.l, ratio) > 512:
                        selected[r] = synthetic_ids(row, ratio)
                res['scores'] = None
            else:
                scores, inv = pipe.score(world, rows, ratio, mode, blocks)
                res['scores'], res['invalidates'] = scores, inv
                if kind == 'w20':
                    l20 = scores
                for r, row in enumerate(rows):
                    count = count_of(row, ratio, mode)
                    if count <= 512:
                        continue
                    e = top512(scores[r], count)
                    if mode in ('compact', 'subset') and visible(row.s, 1) > 16384:
                        e = blocks[r][e//8]*8+e % 8
                    selected[r] = e
            res['selected'] = selected
            k = pipe.kvdec(world, rows, ratio, selected)
            live = k[9].view(np.uint32).reshape(-1, 16)[:, 0]
            codes, images, per_row = k[0].reshape(-1, 4096), k[1].reshape(-1, 2048), []
            at = 0
            for r in range(b):
                n = int(live[r*32:r*32+32].sum())
                per_row.append((codes[at:at+n].copy(), images[at:at+n].copy()))
                at += n
            res['kvdec'] = per_row
        pipe.bundle(world, rows, ratio, 'w20' if kind == 'w28' else kind)
        res['rows'] = pipe.row_outputs(rows, ratio, 20 if ratio else 4)
        res['n'] = [view_n(row, ratio) for row in rows]
        out[kind] = res
    return out


def view_n(row, ratio):
    """tiled::View.n of a row (logical position)."""
    l = row.l
    local = min(l+1, 128)
    v = visible(l, ratio) if ratio else 0
    return local+min(v, 512)


def hole_span(row, ratio, mode):
    """(first hole entry, hole entries, own entry or None) of a leaf's score row, in score-index space."""
    s, l = row.s, row.l
    count = count_of(row, ratio, mode)
    own = visible(s, ratio)-visible(s-1, ratio)
    h = visible(s-1, ratio)-visible(l-1, ratio)
    return count-own-h, h, (count-1 if own else None)


def compare_rows(tree, lin, rt, rl, rows_t, rows_l, kinds=None):
    """Per-kind byte comparison of tree row rt against linear row rl. Returns a list of mismatch descriptions."""
    bad = []
    rowt, rowl = rows_t[rt], rows_l[rl]
    for kind, res_t in tree.items():
        if kinds and kind not in kinds:
            continue
        res_l, ratio = lin[kind], res_t['ratio']
        if res_t['n'][rt] != res_l['n'][rl]:
            bad.append((kind, 'View.n', res_t['n'][rt], res_l['n'][rl]))
        if ratio:
            if res_t.get('scores') is not None:
                mode = res_t['mode']
                ct, cl = count_of(rowt, ratio, mode), count_of(rowl, ratio, mode)
                # Score rows are only written and ranked when the row sees more than 512 entries. A leaf whose
                # storage prefix passes 512 while its path's does not (a block straddling the threshold: the
                # 504-519 / 1,008-1,039 bands, chains in production) ranks entries the linear decode never ranks;
                # both still read every entry in order (kvdec, compared below).
                if ct > 512 and cl > 512:
                    lo, h, own = hole_span(rowt, ratio, mode) if rowt.hole else (ct, 0, None)
                    st, sl = res_t['scores'][rt], res_l['scores'][rl]
                    if ct-h != cl:
                        bad.append((kind, 'count', ct, h, cl))
                    elif not (np.array_equal(st[:lo], sl[:lo]) and (st[lo:lo+h] == 0xff800000).all()
                              and np.array_equal(st[lo+h:ct], sl[lo:cl])):
                        bad.append((kind, 'scores'))
            sel_t, sel_l = res_t['selected'][rt].copy(), res_l['selected'][rl]
            if rowt.hole and visible(rowt.l, ratio) > 512:
                own_t, own_l = visible(rowt.s, ratio)-1, visible(rowl.s, ratio)-1
                if visible(rowt.l, ratio) > visible(rowt.l-1, ratio):
                    sel_t[sel_t == own_t] = own_l
            if visible(rowl.l, ratio) > 512 and not np.array_equal(sel_t, sel_l):
                bad.append((kind, 'selected'))
            ct, cl = res_t['kvdec'][rt], res_l['kvdec'][rl]
            if not (np.array_equal(ct[0], cl[0]) and np.array_equal(ct[1], cl[1])):
                bad.append((kind, 'kvdec'))
        kvt, qt = res_t['rows'][rt]
        kvl, ql = res_l['rows'][rl]
        live = (res_t['n'][rt]+31)//32
        for panel in range(live):
            if not all(np.array_equal(kvt[panel*16+c], kvl[panel*16+c]) for c in range(16)):
                bad.append((kind, 'K panel', panel))
                break
        if not all(np.array_equal(a, z) for a, z in zip(qt, ql)):
            bad.append((kind, 'Q'))
    return bad


# ---------------------------------------------------------------------------------------------- relocation
def world_planes(world, group):
    """The world's planes for a group of planes that move together (one world plane stands for the three paired
    sources and for every layer's window ring; DSpark's ring follows the same window rule)."""
    return {'attn.window.0': list(world.window.values()), 'attn.global.20': [world.records[1]],
            'attn.keys.20': [world.ring[1]], 'attn.global.2': [world.records[2]], 'attn.keys.2': [world.ring[2]],
            'attn.partial.2': [world.carry]}[group]


def relocate(pipe, world, s, l):
    """Commit a leaf: v41_fork (the real kernel) per (source row, destination row) group, then the key-tile
    refreshes with a private batch-1 control row at the leaf's logical position (draft_tree.relocation)."""
    from rapidtt.v41 import draft_tree
    groups, refresh = draft_tree.relocation(s, l)
    so = pipe.n.lib(4, {})
    for src, dst, group in groups:
        planes = world_planes(world, group)
        desc = np.zeros((2+len(planes), 16), np.uint32)
        desc[0, :2] = src, dst
        for i, plane in enumerate(planes):
            desc[2+i, :4] = 0x1002+i, plane.shape[1], 1, 1
        pipe.n.run(so, [desc, np.zeros((1, 16), np.uint32)], [len(planes), 1], 1, {0: 4352}, writer=False,
                   extra=planes)
    for source, pos in refresh:
        if source in (20, 2):
            ctrl = np.zeros((1, 256), np.uint32)
            ctrl[0, 0] = pos
            pipe.refresh(world, 1 if source == 20 else 2, ctrl, 1)


def key_bytes(tiles, i):
    panel, row = divmod(i, 32)
    out = []
    for t in range(4):
        tile = tiles[panel*4+t]
        for f in range(2):
            face = (row//16)*2+f
            out.append(tile[16*face+row % 16:16*face+row % 16+1])
            out.append(tile[64+256*face+16*(row % 16):64+256*face+16*(row % 16)+16])
    return np.concatenate(out)


def committed_equal(a, b, l):
    """Every plane entry a position <= l owns (windows of l-127..l, records and keys of the visible prefix,
    the carry of an even l) is byte-identical. Returns the differing planes."""
    bad = []
    for k in a.window:
        pos = np.arange(max(0, l-127), l+1) % 160
        if not np.array_equal(a.window[k][pos], b.window[k][pos]):
            bad.append(('window', k))
    for r in (1, 2):
        v = visible(l, r)
        if not np.array_equal(a.records[r][:v], b.records[r][:v]):
            bad.append(('records', r))
        ids = np.arange(max(0, v-200), v) % RING
        if not np.array_equal(a.ring[r][ids], b.ring[r][ids]):
            bad.append(('ring', r))
        for i in range(max(0, v-64), v):
            if not np.array_equal(key_bytes(a.tiles[r], i), key_bytes(b.tiles[r], i)):
                bad.append(('tiles', r, i))
                break
    if l % 2 == 0 and not np.array_equal(a.carry[(l//2) % 17], b.carry[(l//2) % 17]):
        bad.append(('carry',))
    return bad


def lanes(native):
    """tests/tree_lanes.cpp: the real index_score::reduce_heads on the lane model; returns reduce(a[32,32], g[32])."""
    out = native.tmp/'lanes.so'
    if not out.exists():
        subprocess.run(['c++', '-std=c++20', '-O0', '-shared', '-fPIC', '-fpermissive', '-w', '-ffp-contract=off',
                        '-I', str(native.tmp/'stub'), '-I', str(KERNELS), str(HERE/'tree_lanes.cpp'),
                        '-o', str(out)], check=True)
    so = ctypes.CDLL(str(out))
    so.tl_reduce.argtypes = [ctypes.c_void_p]*3

    def reduce(a, g):
        a = np.ascontiguousarray(a, np.float32)
        g = np.ascontiguousarray(g, np.float32)
        o = np.zeros(32, np.float32)
        so.tl_reduce(a.ctypes.data, g.ctypes.data, o.ctypes.data)
        return o
    return reduce
