"""speed_gddr: how fast can GDDR weight pages reach L1 in the dense-projection pattern?

kernels/speed_gddr.cpp streams page sequences from interleaved DRAM into a private L1 ring
on every worker with no consumer, timed with the device wall clock (1350 ticks/us, span = max end
- min start over all movers). Request size, bytes in flight, transaction-id windows, NoC choice,
bank spread, core count and page size (BF16 16,384 B, BFP8 8,704 B) vary per row.

Never asserts a speed. TSV rows carry the prefix 'speed_gddr'. Piece checks (first/last word of every
read against a hash of its word index) must report zero errors.
"""
import os
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from rapidtt.kernel_files import KERNELS
from rapidtt.v41 import weight_stream
from rapidtt.v41.weight_stream import OUTPUT, QKV, place, split_cores

TICKS = 1350.0
PITCH = {'bf16': 16384, 'bfp8': 8704}
PAGES = {'bf16': 24000, 'bfp8': 40000}
META = 8192
BUDGET = 1000000            # ring data per worker, both movers
GRIDS = {1: (1, 1), 8: (8, 1), 16: (4, 4), 32: (8, 4), 56: (7, 8), 88: (11, 8), 110: (11, 10)}
NOC = {0: 'noc0', 1: 'noc1', 2: 'alt', 3: 'halves', 4: 'alt-req'}
HASH = (2654435761, 0x5bd1e995)


class Cfg:
    """One microbenchmark row. spans[i] = (first page, units) for worker i (row-major in grid)."""
    def __init__(self, name, fmt, grid, spans, *, blocks=0, stride=0, step=1, req=1, parts=1, owner=2,
                 window=1, depth=1, check=0, group='I'):
        self.name, self.fmt, self.grid, self.spans = name, fmt, grid, spans
        self.blocks, self.stride, self.step, self.req, self.parts = blocks, stride, step, req, parts
        self.owner, self.window, self.depth, self.check, self.group = owner, window, depth, check, group

    pitch = property(lambda self: PITCH[self.fmt])
    cores = property(lambda self: self.grid[0]*self.grid[1])
    piece = property(lambda self: self.req*self.pitch//self.parts)

    @property
    def cap(self):
        """Pieces one mover owns in one window (the kernel's `cap`)."""
        per = self.window*self.parts
        if self.owner <= 1:
            return per
        if self.owner == 3:
            return per//2
        alternates = self.owner == 4 or self.blocks == 0 or self.blocks % self.window == 0
        return (self.window+1)//2*self.parts if alternates else per

    def ring(self, side):
        if (self.owner == 0 and side == 1) or (self.owner == 1 and side == 0):
            return 0
        return self.depth*self.cap*self.piece

    def cb(self, side):
        return (64+128+META+self.ring(side)+63)//64*64+64

    @property
    def bytes(self):
        return sum(units for _, units in self.spans)*self.pitch

    def validate(self):
        if self.parts not in (1, 2, 4, 8) or self.owner not in NOC or not 1 <= self.depth <= 15:
            raise ValueError(self.name)
        if self.owner == 3 and self.parts % 2:
            raise ValueError(f'{self.name}: piece parity needs even parts')
        if self.req > 1 and (self.blocks or self.step != 8 or self.parts != 1):
            raise ValueError(f'{self.name}: multi-page requests must be contiguous in one bank')
        if self.piece % 64 or self.pitch % 64:
            raise ValueError(f'{self.name}: unaligned piece')
        if self.depth*self.cap > META//12:
            raise ValueError(f'{self.name}: check table')
        if self.depth > 1 and self.cap*-(-self.piece//16384) > 128:
            raise ValueError(f'{self.name}: transaction id outstanding limit')
        if self.ring(0)+self.ring(1) > BUDGET:
            raise ValueError(f'{self.name}: ring budget')
        last = 0
        for first, units in self.spans:
            if units % self.req or (self.blocks and units % self.blocks):
                raise ValueError(f'{self.name}: units')
            if units:
                top = first + ((units//self.blocks-1)*self.stride + (self.blocks-1)*self.step if self.blocks
                               else (units-1)*self.step)
                last = max(last, top)
        if last >= PAGES[self.fmt]:
            raise ValueError(f'{self.name}: needs {last+1} pages')


def pieces_of(c, side, first, units):
    """Mirror of kernels/speed_gddr.cpp: the (request, page, offset, size) reads of one mover."""
    out, page, stripe, b = [], first, first, 0
    for r in range(units//c.req):
        for q in range(c.parts):
            mine = ((side == 0, side == 1, ((b if c.blocks else r) & 1) == side, (q & 1) == side,
                     (r & 1) == side)[c.owner])
            if mine:
                out.append((r, page, q*c.piece if c.req == 1 else 0, c.piece))
        if c.blocks:
            page += c.step
            b += 1
            if b == c.blocks:
                b, stripe = 0, stripe+c.stride
                page = stripe
        else:
            page += c.step*c.req
    return out


def burst(fmt, blocks):
    """The production burst (descriptor()): BF16 (4, 5, 3, 2, 1), BFP8 8..1."""
    return next(i for i in ((4, 5, 3, 2, 1) if fmt == 'bf16' else range(8, 0, -1)) if blocks % i == 0)


def grid_of(cores):
    return GRIDS[cores]


def stream_cfg(name, fmt, cores, stripes, blocks, **kw):
    gx, gy = grid_of(cores)
    stride = blocks | 1
    spans = [(i*stripes*stride, stripes*blocks) for i in range(gx*gy)]
    return Cfg(name, fmt, (gx, gy), spans, blocks=blocks, stride=stride, **kw)


def pin_cfg(name, fmt, cores, units, **kw):
    gx, gy = grid_of(cores)
    # Worker i reads bank i % 8 only: pages bank + 8*k are consecutive in that bank.
    spans = [(i % 8 + 8*(i//8)*units, units) for i in range(gx*gy)]
    return Cfg(name, fmt, (gx, gy), spans, blocks=0, stride=0, step=8, **kw)


OPS = (('QKV.a', QKV[0], 'bf16'), ('QKV.b', QKV[1], 'bf16'), ('QKV.b', QKV[1], 'bfp8'),
       ('out.a', OUTPUT[0], 'bf16'), ('out.a', OUTPUT[0], 'bfp8'),
       ('out.b', OUTPUT[1], 'bf16'), ('out.b', OUTPUT[1], 'bfp8'))


def op_cfg(label, dims, fmt, **kw):
    """The real stripe split of one dense program (split_cores on the 11x10 grid)."""
    n, k, groups, _ = dims[:4]
    gx, gy, spans = split_cores(SimpleNamespace(x=11, y=10), n, groups)
    blocks = k//256
    stride = blocks | 1
    return Cfg(f'{label}-{fmt}-{kw.pop("tag")}', fmt, (gx, gy),
               [(first*stride, count*blocks) for first, count, _ in spans], blocks=blocks, stride=stride,
               group='O', **kw)


def configs():
    out = []
    # V: protocol checks on the real transaction-id path (errors must be 0).
    for name, fmt, kw in (('alt-w5d1', 'bfp8', dict(owner=2, window=5, depth=1)),
                          ('alt-w5d3', 'bfp8', dict(owner=2, window=5, depth=3)),
                          ('halves-w4d2', 'bf16', dict(owner=3, parts=2, window=4, depth=2)),
                          ('halves-w8d5', 'bf16', dict(owner=3, parts=2, window=8, depth=5)),
                          ('noc0-w8d4', 'bf16', dict(owner=0, window=8, depth=4)),
                          ('noc1-w2d15', 'bfp8', dict(owner=1, window=2, depth=15))):
        out.append(stream_cfg('check-'+name, fmt, 56, 2, 32, check=1, group='V', **kw))
    out.append(pin_cfg('check-pin-r2', 'bf16', 56, 32, req=2, owner=4, window=2, depth=2, check=1, group='V'))
    out.append(pin_cfg('check-pin-q4', 'bf16', 56, 32, parts=4, owner=3, window=3, depth=3, check=1, group='V'))
    # P: each worker owns one bank (pinned, contiguous): request size x bytes in flight x NoC.
    for req, parts in ((1, 8), (1, 4), (1, 2), (1, 1), (2, 1), (4, 1)):
        size = req*16384//parts
        for owner, label in ((0, 'noc0'), (1, 'noc1'), (3 if parts > 1 else 4, 'both')):
            for flight in (2, 8, 32):                      # pages in flight per worker (32/128/512 KiB)
                window = max(flight//req, 1)
                out.append(pin_cfg(f'pin-{size//1024}K-{label}-f{flight}', 'bf16', 110, 128, req=req, parts=parts,
                                   owner=owner, window=window, depth=1, group='P'))
            if size in (8192, 16384, 65536):
                out.append(pin_cfg(f'pin-{size//1024}K-{label}-f8d2', 'bf16', 110, 128, req=req, parts=parts,
                                   owner=owner, window=max(4//req, 1), depth=2, group='P'))
    # I: interleaved pages in the projection pattern (blocks 32, stride 33, 6 stripes per worker).
    for fmt in ('bf16', 'bfp8'):
        for label, kw in (('alt', dict(owner=2)), ('halves', dict(owner=3, parts=2)),
                          ('quarters', dict(owner=3, parts=4)), ('noc0', dict(owner=0)), ('noc1', dict(owner=1))):
            for window in (1, 2, 4, 8, 16):
                for depth in (1, 2, 4):
                    if window == 1 and depth == 2:
                        continue
                    out.append(stream_cfg(f'ilv-{fmt}-{label}-w{window}d{depth}', fmt, 110, 6, 32, window=window,
                                          depth=depth, group='I', **kw))
    # C: worker count with the production-like and a deep pattern.
    for fmt in ('bf16', 'bfp8'):
        base = dict(owner=3, parts=2) if fmt == 'bf16' else dict(owner=2)
        w = burst(fmt, 32)
        for cores in (16, 32, 56, 88, 110):
            out.append(stream_cfg(f'cores{cores}-{fmt}-base', fmt, cores, 6, 32, window=w, depth=1, group='C', **base))
            out.append(stream_cfg(f'cores{cores}-{fmt}-w8d3', fmt, cores, 6, 32, window=8, depth=3, group='C', **base))
    # L: one worker (per-mover issue/latency limits) and eight (one per bank pair).
    for fmt in ('bf16', 'bfp8'):
        base = dict(owner=3, parts=2) if fmt == 'bf16' else dict(owner=2)
        for cores in (1, 8):
            for window in (1, 2, 4, 8, 16):
                for depth in (1, 4):
                    out.append(stream_cfg(f'few{cores}-{fmt}-w{window}d{depth}', fmt, cores, 8, 32, window=window,
                                          depth=depth, group='L', **base))
    # O: the four real programs' stripe splits, production reader vs deeper pipelines.
    for label, dims, fmt in OPS:
        blocks = dims[1]//256
        pat = dict(owner=3, parts=2) if fmt == 'bf16' else dict(owner=2)
        w = burst(fmt, blocks)
        units = max(c for _, c in op_cfg(label, dims, fmt, tag='x', **pat).spans)
        for tag, window, depth in (('base', w, 1), ('d2', w, 2), ('d3', w, 3), ('stripe-d2', blocks, 2),
                                   ('all', units, 1)):
            out.append(op_cfg(label, dims, fmt, tag=tag, window=window, depth=depth, **pat))
        # the other reader shape on the same pages
        alt = dict(owner=2) if fmt == 'bf16' else dict(owner=3, parts=2)
        out.append(op_cfg(label, dims, fmt, tag='other-d2', window=w, depth=2, **alt))
    keep = []
    for c in out:
        try:
            c.validate()
        except ValueError:
            if c.group == 'V' or c.name.endswith(('-base', '-w8d3')):
                raise  # protocol checks and production replicas must always be present
            continue
        keep.append(c)
    return keep


def hashed(pages, pitch):
    """Words word_hash(index) for a [pages, pitch/4] stream, built in chunks."""
    data = np.empty((pages, pitch//4), np.uint32)
    flat = data.reshape(-1)
    for i in range(0, flat.size, 1 << 24):
        n = min(1 << 24, flat.size-i)
        flat[i:i+n] = np.arange(i, i+n, dtype=np.uint32)*np.uint32(HASH[0]) ^ np.uint32(HASH[1])
    return data


def build(tt, weights, results, c):
    gx, gy = c.grid
    cores = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(0, 0), tt.CoreCoord(gx-1, gy-1))])
    ct = (list(tt.TensorAccessorArgs(weights).get_compile_time_args()) +
          list(tt.TensorAccessorArgs(results).get_compile_time_args()))
    kernels, cbs = [], []
    for side, (proc, noc) in enumerate(((tt.DataMovementProcessor.RISCV_0, tt.NOC.NOC_0),
                                        (tt.DataMovementProcessor.RISCV_1, tt.NOC.NOC_1))):
        rt = tt.RuntimeArgs()
        for i, (first, units) in enumerate(c.spans):
            rt[i % gx][i//gx] = [side, weights.buffer_address(), c.pitch, results.buffer_address(), 2*i+side,
                                 first, units, c.blocks, c.stride, c.step, c.req, c.parts, c.owner, c.window,
                                 c.depth, c.check]
        kernels.append(tt.KernelDescriptor(kernel_source=str(KERNELS/'speed_gddr.cpp'), core_ranges=cores,
                                           compile_time_args=ct, runtime_args=rt,
                                           config=tt.DataMovementConfigDescriptor(proc, noc),
                                           compiler_include_paths=[str(KERNELS)], defines=[]))
        cbs.append(tt.CBDescriptor(c.cb(side), cores, [tt.CBFormatDescriptor(side, tt.uint32, 64, None)]))
    return tt.ProgramDescriptor(kernels=kernels, cbs=cbs)


def analyze(rows, c):
    rec = rows[:2*c.cores].astype(np.uint64)
    t0 = (rec[:, 0] | (rec[:, 1] << np.uint64(32))).reshape(-1, 2)
    t1 = (rec[:, 2] | (rec[:, 3] << np.uint64(32))).reshape(-1, 2)
    live = t1 > 0
    span = float(t1[live].max()-t0[live].min())/TICKS
    start = np.where(live, t0, np.iinfo(np.uint64).max).min(axis=1)
    end = np.where(live, t1, 0).max(axis=1)
    busy = np.array([units > 0 for _, units in c.spans])
    cores = (end[busy].astype(np.float64)-start[busy].astype(np.float64))/TICKS
    expected = sum(units//c.req for _, units in c.spans)*c.parts
    return dict(span=span, gbps=c.bytes/span/1e3, p50=float(np.median(cores)), worst=float(cores.max()),
                errors=int(rec[:, 5].sum()), pieces=int(rec[:, 4].sum()), expected=expected,
                banks=[int(v) for v in rec[0, 8:17]])


class ConfigTests(unittest.TestCase):
    def test_all_rows_validate(self):
        rows = configs()
        self.assertGreater(len(rows), 200)
        names = [c.name for c in rows]
        self.assertEqual(len(names), len(set(names)))

    def test_mirror_covers_every_page_once(self):
        for c in configs():
            seen = {}
            for i, (first, units) in enumerate(c.spans):
                for side in (0, 1):
                    for _, page, offset, size in pieces_of(c, side, first, units):
                        for k in range(c.req):
                            key = (page + (c.step*k if c.req > 1 else 0), offset)
                            self.assertNotIn(key, seen, c.name)
                            seen[key] = side
            want = sum(units//c.req*c.parts*(c.req if c.req > 1 else 1) for _, units in c.spans)
            self.assertEqual(len(seen), want, c.name)

    def test_no_window_owns_more_than_its_ring(self):
        for c in configs():
            self.assertLessEqual(c.ring(0)+c.ring(1), BUDGET, c.name)
            for first, units in c.spans[:5]:
                for side in (0, 1):
                    count = {}
                    for r, *_ in pieces_of(c, side, first, units):
                        count[r//c.window] = count.get(r//c.window, 0)+1
                    self.assertLessEqual(max(count.values(), default=0), c.cap if c.ring(side) else 0, c.name)

    def test_op_configs_use_the_real_split(self):
        for label, dims, fmt in OPS:
            c = op_cfg(label, dims, fmt, tag='t')
            n, k, groups, _ = dims[:4]
            stripes = n//32
            self.assertEqual(sum(units//c.blocks for _, units in c.spans), stripes)
            self.assertEqual(c.stride, (k//256) | 1)
            first = [p//c.stride for p, units in c.spans if units]
            self.assertEqual(first, sorted(first))

    def test_production_bursts(self):
        self.assertEqual([burst('bfp8', b) for b in (5, 16, 32)], [5, 8, 8])
        self.assertEqual([burst('bf16', b) for b in (20, 5, 16, 32)], [4, 5, 4, 4])

    def test_program_builds_on_a_mock_device(self):
        tt = MagicMock()
        tt.RuntimeArgs.side_effect = lambda: __import__('collections').defaultdict(dict)
        tt.CBDescriptor.side_effect = lambda size, cores, formats: (size, formats)
        tt.KernelDescriptor.side_effect = SimpleNamespace
        tt.ProgramDescriptor.side_effect = SimpleNamespace
        weights = SimpleNamespace(buffer_address=lambda: 0x100000)
        results = SimpleNamespace(buffer_address=lambda: 0x200000)
        for c in configs():
            desc = build(tt, weights, results, c)
            self.assertEqual([k.runtime_args[0][0][0] for k in desc.kernels], [0, 1])
            args = desc.kernels[1].runtime_args
            gx, gy = c.grid
            self.assertEqual(len(args), gx)
            self.assertEqual(sum(len(col) for col in args.values()), gx*gy)
            self.assertEqual(args[gx-1][gy-1][4], 2*(gx*gy-1)+1)
            self.assertEqual([size % 64 for size, _ in desc.cbs], [0, 0])


def open_card(tt):
    return tt.open_mesh_device(mesh_shape=tt.MeshShape(1, 1), trace_region_size=64 << 20)


def fake_tt():
    """Just enough of ttnn for the buffers of a graph and descriptor(): shapes, page sizes and addresses."""
    tt = MagicMock()
    counter = iter(range(0x100000, 1 << 30, 0x10000))
    tt.uint32, tt.bfloat16, tt.float32 = 'u32', 'bf16', 'f32'
    tt.ROW_MAJOR_LAYOUT = 'rm'

    def tensor(shape, dtype):
        width = shape[-1]*(2 if dtype == 'bf16' else 4)
        t = SimpleNamespace(shape=tuple(shape), dtype=dtype, buffer_page_size=lambda: width, address=next(counter))
        t.buffer_address = lambda: t.address
        t.cpu = lambda: t
        t.to_numpy = lambda: np.zeros(t.shape, np.float32 if dtype != 'u32' else np.uint32)
        return t

    class Host:
        def __init__(self, data, spec):
            self.spec = spec

        def to(self, device, *args):
            return tensor(self.spec.shape, 'u32')
    tt.to_dtype.side_effect = lambda t, dtype: t
    tt.empty.side_effect = lambda shape, dtype, layout, device: tensor(shape, dtype)
    tt.TensorSpec.side_effect = lambda shape, dtype, layout: SimpleNamespace(shape=tuple(shape), dtype=dtype)
    tt.Shape.side_effect = lambda shape: tuple(shape)
    tt.host_tensor_from_bytes.side_effect = lambda data, spec: Host(data, spec)
    tt.RuntimeArgs.side_effect = lambda: __import__('collections').defaultdict(dict)
    tt.CBDescriptor.side_effect = lambda size, cores, formats: (size, formats)
    tt.CBFormatDescriptor.side_effect = lambda *args: args
    tt.TileDescriptor.side_effect = lambda *args: args
    tt.ProgramDescriptor.side_effect = SimpleNamespace
    tt.KernelDescriptor.side_effect = SimpleNamespace
    tt.ComputeConfigDescriptor.side_effect = SimpleNamespace
    return tt


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN'), 'requires a free Blackhole device')
class DeviceTests(unittest.TestCase):
    def test_a_microbench(self):
        import ttnn as tt
        card = open_card(tt)
        self.addCleanup(tt.close_mesh_device, card)
        weights = {}
        for fmt in ('bf16', 'bfp8'):
            weights[fmt] = place(tt, card, hashed(PAGES[fmt], PITCH[fmt]))
            self.assertEqual(weights[fmt].buffer_page_size(), PITCH[fmt])
        results = tt.empty([256, 32], dtype=tt.uint32, layout=tt.ROW_MAJOR_LAYOUT, device=card)
        print('speed_gddr\tname\tgroup\tfmt\tcores\tnoc\treq_B\tparts\twindow\tdepth\tbytes_per_core\tGBps_med\tGBps_max\t'
              'pct512\tcore_p50_us\tcore_max_us\thost_GBps\terrors', flush=True)
        bad, first = [], True
        for c in configs():
            try:
                desc = build(tt, weights[c.fmt], results, c)
                runs = []
                for _ in range(3):
                    start = time.perf_counter()
                    tt.generic_op([weights[c.fmt], results], desc)
                    tt.synchronize_device(card)
                    host = time.perf_counter()-start
                    r = analyze(results.cpu().to_numpy(), c)
                    r['host'] = c.bytes/host/1e9
                    runs.append(r)
                if first:
                    first = False
                    print(f'speed_gddr\tgeometry\tbanks={runs[0]["banks"][0]} bank_noc_xy={runs[0]["banks"][1:]}',
                          flush=True)
                runs.sort(key=lambda r: r['gbps'])
                med = runs[len(runs)//2]
                errors = sum(r['errors'] for r in runs)
                if errors or any(r['pieces'] != r['expected'] for r in runs):
                    bad.append(c.name)
                print(f'speed_gddr\t{c.name}\t{c.group}\t{c.fmt}\t{c.cores}\t{NOC[c.owner]}\t{c.piece}\t{c.parts}\t'
                      f'{c.window}\t{c.depth}\t{c.bytes//c.cores}\t{med["gbps"]:.1f}\t{runs[-1]["gbps"]:.1f}\t'
                      f'{med["gbps"]/512*100:.1f}\t{med["p50"]:.1f}\t{med["worst"]:.1f}\t{med["host"]:.1f}\t{errors}',
                      flush=True)
            except Exception as exc:  # a failed row must not hide the rest
                bad.append(c.name)
                print(f'speed_gddr\tERROR\t{c.name}\t{type(exc).__name__}: {str(exc)[:300]}', flush=True)
        self.assertEqual(bad, [], 'rows with errors or unexpected piece counts')


if __name__ == '__main__':
    unittest.main()
