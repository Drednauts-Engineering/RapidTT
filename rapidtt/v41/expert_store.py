"""The routed experts: the official MXFP4 weights, converted (tools/weights) to block floating point with formats for every expert and
matrix, and read from a directory for each shard of the experts.

- Formats: Gate/Up and Down each BFP2_B (2560-byte pages) or BFP4_B (4608-byte pages), the
  engine stream page layout (32-row stripes, odd page stride, [N,K] tiles transposed on unpack).
- Selection: the precision profile (spec/precision.py) names the set of converted experts and has a table with the
  bits of every expert, for Gate/Up and for Down.
- Rotations: the expert input x' = x . blockdiag(H32) once per layer and card (rotate()). The Down
  signs D_h are folded into the stored Up rows, so Gate/Up produce the signed h. BFP2 Down jobs rotate
  it in the Gate epilogue (h' = h . blockdiag(H32), v41_expert_products_compute.cpp); BFP4 Down jobs skip
  the rotation and use 'dn4i' = BFP4(W_down diag(D_h)) (identity beats H32 for BFP4 Down: held-out
  0.058 vs 0.091, while H32 wins for BFP2: 0.372 vs 0.389). H32 entries are BF16(+-1/sqrt(32)).
- Bank/job ABI (per expert and role): bank mode bits 4-5 (Gate/Up) and 6-7 (Down):
  0 = not a TFMT entry, 1 = BFP2_B, 2 = BFP4_B, 3 = T1792-I (expert_packets.py). The dispatcher writes job words 69/70 = 2 (BFP2_B) or
  4 (BFP4_B); the reader and compute treat any other value as BFP4, so a new format must add its own
  word value and handling there. Staged file keys: gu2/gu4/dn2/dn4 (a new format adds its own keys).
"""
CODES = {2: 1, 4: 2}                      # page bits -> bank code
import json

import numpy as np

from ..spec import LAYOUT, MACHINE, MODEL, PRECISION

PAGE = {2: 2560, 4: 4608}
BLOCKS = {'gate': MODEL.hidden//256, 'down': MODEL.moe.inner//256}      # 256-wide K blocks per stripe
STRIPES = {'gate': MODEL.moe.inner//32, 'down': MODEL.hidden//32}


def matrix_bytes(role, bits):
    blocks = BLOCKS[role]
    return STRIPES[role] * (blocks | 1) * PAGE[bits]


def attach(dev, rank):
    """Open the converted experts that the precision profile names."""
    from .expert_packets import NativeStore
    from .expert_products import allocate_mid
    dev.expert_set = NativeStore(PRECISION, rank)
    # Retain the distributed intermediate alongside the other pre-trace pins.
    for c, card in enumerate(dev.cards):
        buf = allocate_mid(dev.tt, card)
        dev.weights.append(buf)
        dev.expert_set.mid[c] = buf.buffer_address()


def hadamard():
    """H32 (Sylvester): symmetric and its own inverse."""
    h = np.array([[1.0]])
    while h.shape[0] < 32:
        h = np.block([[h, h], [h, -h]])
    return (h/np.sqrt(32)).astype(np.float32)


def hadamard_tile():
    """H32 with entries BF16(+-1/sqrt(32)), one 32x32 tile in face order, as u32 [1, 512]."""
    u = int(np.array([1 / np.sqrt(32)], np.float32).view(np.uint32)[0])
    bf16 = (u + 0x7fff + ((u >> 16) & 1)) >> 16
    bits = np.where(hadamard() > 0, bf16, bf16 | 0x8000).astype(np.uint16)
    faces = bits.reshape(2, 16, 2, 16).transpose(0, 2, 1, 3).reshape(-1)
    return np.ascontiguousarray(faces).view(np.uint32).reshape(1, 512)


def h_tile(g):
    key = 'expert.h32'
    if key not in g.weights:
        g.weights[key] = g.const(hadamard_tile())
    return g.weights[key]


def rotate_program(tt, device, src, dst, h, rows, cols=MODEL.hidden):
    """y = x . blockdiag(H32) for a row-major BF16 [rows, cols] buffer: one task per 32 rows x
    32 columns (reader stages rows into faces, one HiFi4 32x32 matmul, writer restores rows).
    h=None: two tiles per worker on one row. Make H32 locally and leave the first two rows of cores to dispatch and its sends."""
    from .graph import KERNELS, _source
    if not 1 <= rows or cols % 32 or not 32 <= cols <= 8192:
        raise ValueError('invalid TFMT rotation geometry')
    work = (rows+31)//32 * (cols//32)
    grid = device.compute_with_storage_grid_size()
    params = [src.buffer_address(), dst.buffer_address()]
    if h is None:
        gx, gy, y0 = 10, 8, 2
        if rows != 1 or work != 2*gx*gy or grid.x < gx or grid.y < gy+y0:
            raise ValueError('expected a single row of 160 TFMT tiles on 80 cores')
    else:
        gx, y0 = min(work, grid.x), 0
        gy = min((work+gx-1)//gx, grid.y)
        params += [h.buffer_address(), rows, cols]
    workers = gx*gy
    cores = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(0, y0), tt.CoreCoord(gx-1, y0+gy-1))])
    data, math = tt.RuntimeArgs(), tt.RuntimeArgs()
    for i in range(workers):
        data[i % gx][y0+i // gx] = [i, workers, work] + params
        math[i % gx][y0+i // gx] = [(work+workers-1-i)//workers]

    def kernel(suffix, cfg, rt, static, side=0):
        path, rev = _source('v41_expert_rotate'+suffix)
        defines = [('GRAPH_REV', rev), ('GRAPH_SIDE', str(side))]
        if h is None and suffix == '_io':
            defines.append(('EXPERT_ROT_PAIR', '1'))
        return tt.KernelDescriptor(kernel_source=path, core_ranges=cores, compile_time_args=static,
                                   runtime_args=rt, config=cfg, compiler_include_paths=[str(KERNELS)],
                                   defines=defines)
    access = tt.TensorAccessorArgs(src).get_compile_time_args()
    cfg = tt.ComputeConfigDescriptor(math_fidelity=tt.MathFidelity.HiFi4, fp32_dest_acc_en=True,
                                     math_approx_mode=False)
    kernels = [kernel('_io', tt.ReaderConfigDescriptor(), data, access),
               kernel('_io', tt.WriterConfigDescriptor(), data, access, 1),
               kernel('_compute', cfg, math, [])]
    buffers = {0: (tt.bfloat16, 2048, 2), 1: (tt.bfloat16, 2048, 1), 16: (tt.bfloat16, 2048, 2),
               2: (tt.uint32, 2048, 1), 3: (tt.uint32, 2048, 1)}
    cbs = [tt.CBDescriptor(size*n, cores, [tt.CBFormatDescriptor(i, dtype, size)])
           for i, (dtype, size, n) in buffers.items()]
    return tt.ProgramDescriptor(kernels=kernels, cbs=cbs)


def rotate(g, src, dst, wire=None, *, op=None):
    """Once per layer and card. op: dispatch, which already holds dst but only uses its address."""
    from .l1_slab import both
    if not 1 <= g.batch <= 32:
        raise ValueError('TFMT rotation needs 1..32 rows')
    h = None if g.batch == 1 else h_tile(g)
    desc = rotate_program(g.tt, g.device, src, dst, h, g.batch)
    if op is not None:
        op = both(g, op, ([src], desc))
    else:
        op = ([src, dst] if h is None else [src, dst, h]), desc
    if wire:
        wire(op=op)
    else:
        g.append(g.tt.generic_op, *op)


def folder(eid):
    """Where the files of an expert are in a converted set. Two ranks have a shard each, the only one has both."""
    return f'rank{eid % LAYOUT.expert_shards}'


class Store:
    """The TFMT pages of a rank's experts: <source>/rank<shard>/layer-LL.{gu2,gu4,dn2,dn4i}.bin + layer-LL.json."""

    def __init__(self, precision, rank):
        self.place = MACHINE.place(precision.source['experts'], f'source.experts of precision {precision.name}')
        self.rank, self.table = rank, precision.experts
        self.index, self.files = {}, {}

    def entry(self, layer, eid):
        """What the converted set says of an expert: where its pages are, and its place in the calibration. Nothing if it is not there: a host
        needs those with BFP4, for there are packets of all others (expert_packets.py)."""
        where = folder(eid)
        if (layer, where) not in self.index:
            rows = json.loads(self.place.file(f'{where}/layer-{layer:02d}.json').read_text())['experts']
            for e, rec in rows.items():
                if 4 in self.formats(layer, int(e)):
                    self._check(layer, int(e), rec)
            self.index[layer, where] = rows
        return self.index[layer, where].get(str(eid), {})

    def _check(self, layer, eid, rec):
        for key in self._keys(layer, eid):
            if key not in rec:
                raise ValueError(f'{self.place} has no {key} pages of expert {layer}/{eid}, which the precision profile asks for')

    def _keys(self, layer, eid):
        """Names of the pages of Gate and Up, and of Down."""
        gu, dn = self.formats(layer, eid)
        return f'gu{gu}', 'dn2' if dn == 2 else 'dn4i'

    def formats(self, layer, eid):
        gu, dn = self.table
        return int(gu[layer, eid]), int(dn[layer, eid])

    def bits(self, layer, eid):
        """Bank mode bits for the formats of (layer, eid)."""
        gu, dn = self.formats(layer, eid)
        return (CODES[gu] << 4) | (CODES[dn] << 6)

    def parts(self, layer, eid):
        gu, dn = self.formats(layer, eid)
        g = matrix_bytes('gate', gu)
        return g, g, matrix_bytes('down', dn)

    def matrices(self, layer, eid):
        """Gate, Up, Down pages as u32 arrays [pages, pitch/4] (independent copies)."""
        rec = self.entry(layer, eid)
        self._check(layer, eid, rec)
        out = []
        for key, bits, role in zip(self._keys(layer, eid), self.formats(layer, eid), ('gate', 'down')):
            name = f'{folder(eid)}/layer-{layer:02d}.{key}.bin'
            if name not in self.files:
                self.files[name] = np.memmap(self.place.file(name), np.uint8, 'r')
            off, size = rec[key]
            if size != (2 if role == 'gate' else 1) * matrix_bytes(role, bits):
                raise ValueError(f'TFMT size mismatch {layer}/{eid}/{key}')
            data = np.array(self.files[name][off:off + size]).view(np.uint32).reshape(-1, PAGE[bits] // 4)
            out += [data[:len(data) // 2], data[len(data) // 2:]] if role == 'gate' else [data]
        return [np.ascontiguousarray(m) for m in out]
