"""The kernels that move data between the four cards, on the host: what a row adds to the KV state, the scan of the index
over four cards, the keys of the nominated blocks, and the columns of a divided projection.

The builders of the engine make the programs, which run core by core on arrays (sim/movers.cpp). What must arrive follows
from kv_plan and from the meaning of the data, for one sequence of 1M positions, eight of 128K, and eight in pages."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import ctypes
from functools import lru_cache
from itertools import count
import mmap
from pathlib import Path
from queue import SimpleQueue
import subprocess
import tempfile
from threading import Lock
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.spec import HUB, LAYOUT, LEAF
from rapidtt.v41 import direct_wire, kv_plan, edges, parallel, index_quarters
from rapidtt.v41.executor import controls
from rapidtt.v41.graph import Graph, KERNELS, Storage
from rapidtt.v41.kv_plan import LONG_CONTEXT, PAGE_TOKENS, plan
from rapidtt.v41.reference_attention import best

GARBAGE = 0x7fc0ddaa
rng = np.random.default_rng(1214)
KV_LAYOUTS = {'one': lambda: kv_plan.configure(1), 'eight': lambda: kv_plan.configure(8),
              'pages': lambda: kv_plan.configure_paged(8, 2 << 20)}


# ---- cards on the host ---------------------------------------------------------------------------------------------
class Buffer:
    addresses = count(1 << 16, 64)

    def __init__(self, shape, dtype):
        rows, width = self.shape = tuple(shape)
        self.dtype, self.page = dtype, width*(2 if dtype == 'bf16' else 4)
        # The planes of the KV state are large and mostly unused: memory only where something is written.
        self.words = np.zeros((rows, self.page//4), 'I')
        if self.words.nbytes < 1 << 26:
            self.words[:] = GARBAGE
        self.address, self.written = next(self.addresses), 0

    def buffer_address(self):
        return self.address

    def buffer_page_size(self):
        return self.page


def ignored(*_):
    pass


TT = NS(uint32='u32', float32='f32', bfloat16='bf16', ROW_MAJOR_LAYOUT=None, generic_op=None,
        empty=lambda shape, dtype, layout, device: Buffer(shape, dtype), RuntimeArgs=lambda: defaultdict(dict),
        CoreCoord=ignored, CoreRange=ignored, CoreRangeSet=ignored, CBFormatDescriptor=ignored,
        KernelDescriptor=NS, ProgramDescriptor=NS, ReaderConfigDescriptor=NS, WriterConfigDescriptor=NS,
        CBDescriptor=lambda size, *_: size, TensorAccessorArgs=lambda tensor: NS(get_compile_time_args=list))


class Card(Graph):
    """A card that runs a program as soon as it is built."""
    def __init__(self, rank, card, batch, layer=0):
        device = NS(compute_with_storage_grid_size=lambda: NS(x=11, y=10))
        storage = Storage(NS(tt=TT, cards=[device]*2), rank, kv_plan.SLOTS)
        storage.context = LONG_CONTEXT
        super().__init__(storage, card, batch, [])
        self.layer = layer
        if card:
            self.ctrl = self.empty(batch, 256)

    def append(self, fn, tensors, desc):
        table = np.array([(t.address, t.shape[0], t.page, t.words.ctypes.data, 0) for t in tensors], np.uint64)
        cores = [(side, words) for side, kernel in enumerate(desc.kernels)
                 for column in kernel.runtime_args.values() for words in column.values()]
        for i in rng.permutation(len(cores)):
            side, words = cores[i]
            kernel, words = desc.kernels[side], np.array(words, 'I')
            with COMPILER:
                run = library(kernel.kernel_source, tuple(kernel.defines))
            error = run(words.ctypes.data, len(words), table.ctypes.data, len(table), desc.cbs[side])
            if error:
                raise AssertionError(error.decode())
        for t, row in zip(tensors, table):
            t.written += int(row[-1])


HARNESS = str(Path(__file__).with_name('sim')/'movers.cpp')
TMP, COMPILER = tempfile.TemporaryDirectory(), Lock()
for header in 'api/dataflow/dataflow_api.h', 'internal/firmware_common.h':      # of TT-Metal: movers.cpp has what is used
    path = Path(TMP.name)/header
    path.parent.mkdir(parents=True)
    path.touch()


@lru_cache(None)
def library(source, defines):
    out = f'{TMP.name}/{library.cache_info().misses}.so'
    subprocess.run(['g++', '-std=c++20', '-O1', '-shared', '-fPIC', '-w', '-fpermissive', f'-I{TMP.name}', f'-I{KERNELS}',
                    f'-DKERNEL="{source}"', *(f'-D{k}={v}' for k, v in defines), HARNESS, '-o', out], check=True)
    run = ctypes.PyDLL(out).run                 # one call at a time: the library keeps its state in globals
    run.argtypes = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32
    run.restype = ctypes.c_char_p
    return run


def part(place):
    """The words of a Place."""
    return place.tensor.words[place.row:place.pages, place.first//4:(place.first+place.size)//4]


class Direct(direct_wire.Direct):
    """The transfers of direct_wire.py without their programs: what a card sends is there when the other one waits for it."""
    def __init__(self, rank, links):
        self.rank, self.links, self.plan = rank, links, direct_wire.Plan()

    def name(self, t):
        """What both hosts have to agree on: the key, the sender and the shape of the place."""
        return list(self.plan.names[t.way.receiver, t.way.side])[t.kind]

    def send(self, g, *transfers, coming=(), **_):
        for t in transfers:
            assert t.way.sender == (self.rank, g.card)
            self.links[t.way, t.kind].put((self.name(t), part(t.source).copy()))
        self.wait(g, *coming)

    def wait(self, g, *transfers, **_):
        for t in transfers:
            assert t.way.receiver == (self.rank, g.card)
            name, words = self.links[t.way, t.kind].get(timeout=30)
            assert name == self.name(t), (name, self.name(t))
            part(t.target)[:] = words.reshape(-1, t.target.size//4)


class Edges(edges.Edges):
    """The links between the cards, without sockets."""
    def __init__(self, rank, links):
        self.rank, self.direct = rank, Direct(rank, links)


def on_both(work, batch, layer=0):
    """work(group) on both hosts, which are two threads."""
    links = defaultdict(SimpleQueue)
    with ThreadPoolExecutor(LAYOUT.ranks) as pool:
        for done in [pool.submit(work, NS(g=Card(rank, HUB, batch, layer), peer=Card(rank, LEAF, batch, layer), edges=Edges(rank, links)))
                     for rank in range(LAYOUT.ranks)]:
            done.result()
    assert all(link.empty() for link in links.values()), 'nobody waits for what was sent'


def words(*shape):
    return rng.integers(0, 1 << 32, shape, 'I')


class KVLayout:
    """Where the records of a sequence are: in one stretch, or in pages of 4,096 positions."""
    def __init__(self):
        self.table = np.full(kv_plan.page_table_shape(), 0xffffffff, 'I')
        self.free = iter(rng.permutation(kv_plan.TOTAL_PHYS_PAGES))

    def rows(self, slot, keys, ratio):
        """The rows of these records in the plane of a source."""
        if not kv_plan.PAGED_KV:
            return slot*(kv_plan.SLOT_CONTEXT//ratio)+keys
        pages, inside = np.divmod(keys, PAGE_TOKENS//ratio)
        for page in np.unique(pages):
            if self.table[slot, page] == 0xffffffff:
                self.table[slot, page] = next(self.free)
        return self.table[slot, pages].astype(int)*(PAGE_TOKENS//ratio)+inside


def key_bytes(tiles, keys):
    """[keys, 4, 2, 17]: what the tiles hold of these index keys. 32 keys of 128 numbers are four BFP8_b tiles next to each
    other. A tile has an exponent for each row of its four faces, then the numbers of the faces."""
    held, (panel, row) = tiles.view('B').reshape(-1), np.divmod(np.asarray(keys)[:, None, None], 32)
    tile, face = (4*panel+np.arange(4)[:, None])*1088, row//16*2+np.arange(2)
    numbers = (tile+64+256*face+16*(row % 16))[..., None]+np.arange(16)
    return np.concatenate((held[tile+16*face+row % 16][..., None], held[numbers]), -1)


def steps():
    """(positions, slots) of steps at every boundary, and with rows of several sequences."""
    limit = kv_plan.SLOT_CONTEXT
    starts = 0, 8, 11, 14, 157, 159, 509, 511, 1022, 1025, 16382, limit//4-1, limit//2-3, limit-8
    for start in starts:
        for rows in 1, 2, 3, 5, 6, 8:
            yield range(start, start+rows), [int(rng.integers(kv_plan.SLOTS))]*rows
    for rows in ([2, 3], [1]*8, [3, 3, 2], [6, 2], [4, 1, 2]) if kv_plan.SLOTS > 1 else ():
        for _ in range(4):
            where = zip(rng.choice(starts, len(rows)).tolist(), rng.permutation(kv_plan.SLOTS).tolist(), rows)
            yield [list(l) for l in zip(*((start+i, slot) for start, slot, n in where for i in range(n)))]


# ---- the tests -----------------------------------------------------------------------------------------------------
class MoverTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(kv_plan.configure)

    def equal(self, got, want, *what):
        got, want = (np.ascontiguousarray(x).view('I') for x in (got, want))
        np.testing.assert_array_equal(got, want, err_msg=str(what))

    def test_new_rows(self):
        """What a step adds to the KV state is on all four cards afterwards. v41_kv_delta carries it from the owner."""
        for name, configure in KV_LAYOUTS.items():
            configure()
            for positions, slots in steps():
                for layer in 0, 24, 20, 2:              # nothing but the window, selected records, each one, pairs of them
                    with self.subTest(layout=name, layer=layer, positions=positions, slots=slots):
                        self.new_rows(plan(layer, len(positions)), controls(positions, slots, LONG_CONTEXT))

    def new_rows(self, spec, ctrl):
        b, layer, (kind, pages) = spec.batch, spec.layer, parallel.delta_layout(spec)
        kv, offset = KVLayout(), 10 if b > 2 else 0     # pages: the input of Q_b can be in front
        window, phases, ids, records, carries = (words(b, n) for n in (512, 128, 512, 96, 1024))
        planes = [('window', kv_plan.SLOTS*160, 512), ('phases', b, 128), ('ids', b, 512)]
        want = {'window': {}, 'phases': dict(enumerate(phases)), 'ids': {}, 'records': {}, 'carries': {}}
        for r, row in enumerate(spec.rows(ctrl)):
            want['window'][row.window] = window[r]
            if spec.lookup and row.selection:
                want['ids'][r] = ids[r]
            if row.append is not None:
                slot = 0 if not kv_plan.PAGED_KV else int(ctrl[r, 1])      # else the row has the slot in it already
                want['records'][int(kv.rows(slot, np.array([row.append]), spec.ratio)[0])] = records[r]
            if row.write_partial is not None:
                want['carries'][row.write_partial] = carries[r]
        packet = np.full((offset+pages, 512), GARBAGE, 'I')
        packet[offset:offset+b] = window                # attention_inputs writes these two
        packet[offset+b:offset+b+(b+3)//4].reshape(-1)[:b*128] = phases.reshape(-1)

        def state(c):
            c.ctrl.words[:] = ctrl
            out = {name: c.temp(name, *shape) for name, *shape in planes}
            if spec.source is not None:
                out['records'] = c.cache(f'attn.global.{spec.source}', kv_plan.plane_rows(spec.capacity), 96)
                if kv_plan.PAGED_KV:
                    kv_plan.page_table(c).words[:] = kv.table
            if kind == 3:
                out['carries'] = c.cache(f'attn.partial.{layer}', kv_plan.SLOTS*17, 1024)
            wire = c.temp('packet', *packet.shape)
            wire.words[:] = packet

            def run():
                # The card receives one header per row in L1 (v41_attention_controls). Its address, as in sim/movers.cpp, fits in 32 bits.
                with mmap.mmap(-1, b*64, flags=mmap.MAP_PRIVATE | getattr(mmap, 'MAP_32BIT', 0x40)) as headers:
                    table = np.ndarray((b, 16), dtype='I', buffer=headers)
                    table[:] = ctrl[:, :16]
                    self.assertLess(table.ctypes.data, 1 << 32)
                    with patch.object(parallel, 'positions', return_value=table.ctypes.data):
                        parallel._delta(c, wire, out['window'], out['phases'], [out.get('records'), out['ids']], kind, offset)
            return out, wire, run

        owner = LAYOUT.layer_rank(layer)
        have, wire, send = state(Card(owner, HUB, b, layer))
        for name in have:
            for row, data in want[name].items():
                have[name].words[row] = data
        send()
        packet = wire.words
        for rank, card in (owner, LEAF), (1-owner, HUB), (1-owner, LEAF):
            have, _, receive = state(Card(rank, card, b, layer))
            receive()
            for name, plane in have.items():
                for row, data in want[name].items():
                    self.equal(plane.words[row], data, name, row)
                self.assertEqual(plane.written, len(want[name])*plane.page, f'{name}: other rows were written too')

    def test_nominated_blocks(self):
        """v41_index_blocks_keys puts the keys of a row's 2,048 blocks of eight together, or all keys while there are not more."""
        for name, configure in KV_LAYOUTS.items():
            configure()
            tiles, limit = words(*plan(20, 1).tiles_shape), kv_plan.SLOT_CONTEXT
            for b, start in (1, 509), (6, 509), (6, 8191), (2, 16382), (8, 16380), (1, 40000), (6, limit//4), (3, limit-3):
                with self.subTest(layout=name, rows=b, start=start):
                    self.nominated_blocks(tiles, range(start, start+b), int(rng.integers(kv_plan.SLOTS)))

    def nominated_blocks(self, tiles, positions, slot):
        b, kv, spec = len(positions), KVLayout(), plan(24, len(positions))
        c = Card(LAYOUT.layer_rank(24), HUB, b)
        c.ctrl.words[:] = controls(positions, [slot]*b, LONG_CONTEXT)
        keys, blocks, out = Buffer(tiles.shape, 'u32'), c.temp('blocks', b, 2048), c.temp('packed', b*2048, 272)
        keys.words, want = tiles, []
        for r, position in enumerate(positions):
            n = position+1
            if n > 16384:
                ids = np.sort(rng.choice((n+7)//8, 2048, replace=False)).astype('I')
                ids[-2:] = 0xffffffff                   # one absent block in each half of the pair
                blocks.words[r] = ids
                held = key_bytes(tiles, kv.rows(slot, (ids[:-2, None].astype(int)*8+np.arange(8)).ravel(), 1))
                want.append(np.concatenate((held, np.zeros((16, *held.shape[1:]), 'B'))))
            else:
                want.append(key_bytes(tiles, kv.rows(slot, np.arange(-(-n//32)*32 if n > 512 else 0), 1)))
        ts, scratch = [c.ctrl, keys, blocks, out], 5504         # as index._index
        if kv_plan.PAGED_KV:
            ts.append(kv_plan.page_table(c))
            ts[-1].words[:], scratch = kv.table, 6656
        c.op('v41_index_blocks_keys', ts, work=b*512, scratch=scratch, dual=True, defines=spec.config)
        for r, keys in enumerate(want):
            np.testing.assert_array_equal(key_bytes(out.words, r*16384+np.arange(len(keys))), keys, err_msg=f'row {r}')
        self.assertEqual(out.written, sum(map(len, want))//32*4*1088)

    def test_columns(self):
        """v41_columns_join puts the columns of all cards next to each other on the owner."""
        vocabulary, ngram = ([n*32 for n in stripes] for stripes in (parallel.VOCAB_STRIPES, parallel.ENGRAM_STRIPES))
        for owner, sizes in ((LAYOUT.head_rank, vocabulary), (LAYOUT.ngram_rank, ngram),
                             (0, [1024]*4), (1, [1024]*4), (0, [512, 1536, 1024, 1024]), (1, [1024, 1024, 512, 1536])):
            for b in range(1, 9):
                with self.subTest(owner=owner, sizes=sizes, rows=b):
                    pieces, out = [words(b, n) for n in sizes], Buffer((b, sum(sizes)), 'f32')

                    def host(group):
                        g, p = group.g, group.peer
                        hub, leaf = (pieces[LAYOUT.shard(g.rank, card)] for card in (HUB, LEAF))
                        rows, wire = g.temp('hub', *hub.shape), p.temp('leaf', parallel.wire_pages(b, leaf.shape[1]*4), 512)
                        rows.words[:] = hub
                        wire.words.reshape(-1)[:leaf.size] = leaf.reshape(-1)
                        parallel._collect(group, owner, 'test', [4*n for n in sizes], [rows, wire],
                                    out if g.rank == owner else None)
                    on_both(host, b)
                    self.equal(out.words, np.concatenate(pieces, 1))

    def test_scan(self):
        """The best 512 of all records from the lists of four cards that each know a quarter, the first of equal scores.

        Numbers of the SFPU are not the subject here: the scores are given, and numpy ranks the list of a card."""
        for layer in 2, 20:
            # The quarters begin at 262,144, 524,288 and 786,432. A card ranks its list from 513 records on: the first
            # positions with 512 are 262,655 (a record for each position) and 263,167 (for two).
            for start, b in ((262141, 8), (262144, 1), (262143, 2), (262650, 8), (263162, 6), (524285, 5), (524288, 4),
                             (786430, 7), (LONG_CONTEXT-8, 8), (LONG_CONTEXT-3, 3)):
                with self.subTest(layer=layer, start=start, rows=b):
                    self.scan(plan(layer, b), controls(range(start, start+b), [0]*b, LONG_CONTEXT))

    def scan(self, spec, ctrl):
        b, owner, span = spec.batch, LAYOUT.layer_rank(spec.layer), spec.capacity//LAYOUT.shards
        known = [row.visible for row in spec.rows(ctrl)]
        scores = rng.integers(-256, 257, (b, spec.capacity)).astype('f')            # many are equal
        rising = np.arange(spec.capacity, dtype='f')
        for r, special in enumerate((0, np.nan, -np.inf, rising, -rising)[:b]):
            scores[r] = special
        scores[-1, ::2048] = np.inf
        maxima, query, weights = words(b, spec.capacity//8), words(b*32, 128), words(b, 32)
        tiles = words(spec.capacity//8, 272) if spec.capacity < LONG_CONTEXT else np.zeros((spec.capacity//8, 272), 'I')
        panels = {row.append//32 for row in spec.rows(ctrl) if row.append is not None}
        fresh = np.array([4*panel+i for panel in sorted(panels) for i in range(4)], int)        # rows with new keys
        tiles[fresh] = words(len(fresh), 272)
        got = {}

        def top(values):
            return best(np.where(np.isnan(values), -np.inf, values), 512)

        def quarter(config):
            return int(config['RAPIDTT_QUARTER'])*span

        def score(c, q, w, keys, out, config, records):
            got[quarter(config)//span] = q, w, keys
            out.words[:] = scores[:, quarter(config):][:, :span].copy().view('I').reshape(out.shape)

        def block_maxima(c, name, tensors, *, config, **_):
            tensors[2].words[:] = maxima[:, quarter(config)//8:][:, :span//8].reshape(tensors[2].shape)

        def top512(c, values, out, config, mode, remap=None):
            for r, n in enumerate(known):
                if mode == 'merge':
                    listed = n//span*512+min(n % span, 512)
                    out.words[r] = remap.words[r, top(values.words.view('f')[r, :listed])]
                elif n-quarter(config) > 512:           # else v41_index_quarters_pack takes all
                    out.words[r] = top(scores[r, quarter(config):min(n, quarter(config)+span)])

        def candidates(c, _, config, maxima):
            got['maxima'] = maxima

        def host(group):
            c, packed = group.g, None
            for card in c, group.peer:
                card.ctrl.words[:] = ctrl
            if c.rank == owner:
                packed = c.cache('keys', *tiles.shape)
                packed.words = tiles
                c.temp('dsa.rotated', b*32, 128).words[:] = query
                c.temp('attn.weights', b, 32).words[:] = weights
                got['selected'] = c.temp('attn.selected', b, 512)
            index_quarters.full(group, spec, packed)
        with (patch.object(index_quarters, 'score', score), patch.object(index_quarters, 'program', block_maxima),
              patch.object(index_quarters, 'top512', top512), patch.object(index_quarters, 'candidates', candidates)):
            on_both(host, b, spec.layer)
        for card in range(LAYOUT.shards):
            q, w, keys = got[card]
            self.equal(q.words, query, card)
            self.equal(w.words, weights, card)
            if card:
                mine = fresh[fresh//(span//8) == card]
                self.equal(keys.words[mine-card*span//8], tiles[mine], card)
                self.assertEqual(keys.written, len(mine)*keys.page)
        for r, n in enumerate(known):
            self.equal(got['selected'].words[r], top(scores[r, :n]).astype('I'), 'row', r)
        if not spec.paired:
            self.equal(got['maxima'].words.reshape(b, -1), maxima)


if __name__ == '__main__':
    unittest.main()
