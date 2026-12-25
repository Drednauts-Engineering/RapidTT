"""The routed experts of a step on one card, from the dispatch of their rows to Down: TT-NN and the kernels of the engine.

    card = Card(test, {0: {2: 'bfp2', 4: 'compact', 6: 'ram'}})     # tools/sim 1, or a card
    words = card.run(0, x, ids, coeff)                              # [row, slot, 5120]

The weights are random. The same expert has the same ones in every layer, and may be somewhere else there: in native pages ('bfp2'), in a
compact home, or in host RAM ('ram'). Only 'bfp4' is another matrix. replaceable() gives a layer homes for experts that come from host RAM.
If the card has a Hands, they come there without the expert programs.

The simulator (ttsim 1.19) refuses two things that the cards do. There the kernels are a copy with two changes: BFP2 weights are unpacked
to the register format BFP2 (15) and not BFP4 (7), and the stride W of the unpacker, which nothing uses, is 0 and not what its register
held. And a tile that goes behind the end of a circular buffer stops the simulator (it reports an ebreak)."""
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

from rapidtt import kernel_files
from rapidtt.spec import HUB, MODEL
from rapidtt.spec.kernels import choose
from rapidtt.v41 import expert_fetch as aside, graph, expert_packets, weight_stream, trits, expert_store, expert_products
from rapidtt.v41.expert_jobs import dispatch
from rapidtt.v41.graph import Graph, Storage
from rapidtt.v41.host_pages import WeightPages
from tests.test_v41_expert_jobs import resident
from tests.v41_expert_pages import bf16
from tests.v41_graph import execute

HIDDEN, INNER, TOP_K = MODEL.hidden, MODEL.moe.inner, MODEL.moe.top_k
CODE = dict(bfp2=1, bfp4=2, compact=3, ram=3)       # of the format, for Gate and Up and for Down
NOBODY = 1                                          # an expert of the other rank
NONE = 0xffffffff

WITHIN = '''#include "api/debug/assert.h"
#define WITHIN(at, cb, n) ({ const auto& c = get_local_cb_interface(cb); ASSERT(c.at + (n)*c.fifo_page_size <= c.fifo_limit); })
inline void push_back_within(uint32_t cb, uint32_t n) { PACK((WITHIN(fifo_wr_ptr, cb, n))); cb_push_back(cb, n); }
inline void pop_front_within(uint32_t cb, uint32_t n) { UNPACK((WITHIN(fifo_rd_ptr, cb, n))); cb_pop_front(cb, n); }
#define cb_push_back push_back_within
#define cb_pop_front pop_front_within
'''


def for_the_simulator(test):
    """See above. The check of the circular buffers is an assert of TT-Metal for the data movers, and WITHIN for the compute kernel: the LLK
    has one as well, but not without another that refuses the format of BFP2 weights."""
    os.environ['TT_METAL_LIGHTWEIGHT_KERNEL_ASSERTS'] = '1'
    copy = Path(test.enterContext(tempfile.TemporaryDirectory()))/'kernels'
    shutil.copytree(graph.KERNELS, copy)
    stride = 'TTI_WRCFG(p_gpr_unpack::TMP_LO, p_cfg::WRCFG_32b, UNP0_ADDR_CTRL_ZW_REG_1_Zstride_ADDR32);'
    for name, old, new in (('v41_expert_products_compute.cpp', '15u, unpack_dst_format[id],', '15u, 15u,'),
                           ('v41_expert_products_compute.cpp', '#include "v41_stripes.hpp"\n', WITHIN+'#include "v41_stripes.hpp"\n'),
                           ('v41_chunk_expert_products_compute.cpp', '15u, unpack_dst_format[id],', '15u, 15u,'),
                           *((name, stride, 'TT_SETDMAREG(0, 0, 0, HI_16(p_gpr_unpack::TMP_LO)); '+stride)
                             for name in ('v41_expert_short_pack.hpp', 'v41_chunk_expert_unpack.hpp'))):
        text = (copy/name).read_text()
        test.assertEqual(text.count(old), 1, f'{name} has changed')
        (copy/name).write_text(text.replace(old, new))
    for module in graph, kernel_files:
        test.enterContext(patch.object(module, 'KERNELS', copy))
    kernel_files.version.cache_clear()
    test.addCleanup(kernel_files.version.cache_clear)


class Matrix:
    """Random BFP2 weights as T1792-I packets, one for every DRAM bank in turn (expert_packets.py), and their table of exponent words."""
    def __init__(self, rng, blocks):
        self.blocks = blocks
        self.packets = rng.integers(0, 243, (expert_packets.PAGES, expert_packets.PITCH[expert_packets.TI]), 'B')
        lanes = self.packets[:, 1536:].reshape(-1, 32, 2, 4)
        lanes[:, :, 0] = rng.choice(np.array([0, 1, 3], 'B'), (expert_packets.PAGES, 32, 4, 4)) @ np.array([1, 4, 16, 64], 'B')  # no negative zero
        lanes[:, :, 1] = rng.integers(0, 256, (expert_packets.PAGES, 32, 4), 'B')
        self.table = rng.integers(117, 122, (256, 4), 'B').view('<u4').ravel()

    def image(self, form):
        """What is in the DRAM of a card."""
        if form == 'compact':
            pages = np.zeros((expert_packets.PAGES+8, trits.PACKET), 'B')
            pages[:expert_packets.PAGES] = trits.transcode(self.packets).view('B').reshape(expert_packets.PAGES, -1)
            pages[expert_packets.PAGES:, :expert_packets.LUT] = self.table.view('B')
            return pages.view('<u4')
        if form == 'bfp2':
            return trits.native(*trits.from_t1792(self.packets), self.table).view('<u4')
        rng = np.random.default_rng(self.packets[0])
        tiles = rng.integers(0, 256, (8*expert_packets.PAGES, 576), 'B')
        tiles[:, :64] = rng.integers(117, 122, (len(tiles), 64))
        low, high = tiles[:, 64:] & 15, tiles[:, 64:] >> 4
        tiles[:, 64:] = np.where(low == 8, 0, low) | np.where(high == 8, 0, high) << 4
        return tiles.reshape(expert_packets.PAGES, -1).view('<u4')

    def wire(self):
        """What is in host RAM: the packets in the order of the matrix, and the table."""
        return np.concatenate([self.packets[expert_packets.swizzle(self.blocks)].ravel(), self.table.view('B')])


class Card:
    def __init__(self, test, layers, card=HUB, mesh=None):
        """layers: {layer: {expert: where it is}}. card: LEAF for the programs of the other card, which reads nothing from host RAM. mesh: a card that is
        open already (tests/on_cards.py)."""
        simulated = 'RAPIDTT_SIMULATED' in os.environ
        if simulated:
            for_the_simulator(test)
        import ttnn as tt
        self.tt, self.test, self.card = tt, test, card
        self.device = mesh or tt.open_mesh_device(mesh_shape=tt.MeshShape(1, 1), trace_region_size=32 << 20)
        if not mesh:
            test.addCleanup(tt.close_mesh_device, self.device)
        box, mid = weight_stream.allocate_expert_mailbox(tt, self.device), expert_products.allocate_mid(tt, self.device)
        for t in box, mid:
            test.addCleanup(tt.deallocate, t)
        self.layers, size = layers, expert_packets.matrix_bytes(expert_packets.TI)

        def bits(layer, eid):
            return CODE[layers[layer][eid]]*0x50
        n = max(layers)+1
        self.dev = dev = resident(tt=tt, cards=[self.device]*2, expert_mailboxes=[box]*2, weight_pages=WeightPages(tt, self.device),
                                  plan=NS(bank=np.zeros((n, MODEL.moe.experts, 4), np.uintp)), kinds=[(16, 16, 29)]*n, expert_set=NS(
            mid=[mid.buffer_address()]*2, warm_packet=trits.PACKET, bits=bits, wire_bits=bits, wire_parts=lambda layer, eid: (size,)*3,
            parts=lambda layer, eid: (expert_packets.matrix_bytes(4 if layers[layer][eid] == 'bfp4' else 2),)*3,
            warm_layers={(card, layer) for layer, where in layers.items() if 'compact' in where.values()}))
        test.addCleanup(dev.weight_pages.close)
        self.experts = {eid: [Matrix(np.random.default_rng((eid, i)), k) for i, k in enumerate(expert_packets.WIDTHS)]
                        for eid in sorted({eid for where in layers.values() for eid in where})}
        self.homes, self.slots, bank = {}, {}, dev.plan.bank
        ram = [eid for eid in self.experts if any(where.get(eid) == 'ram' for where in layers.values())]
        dev.weight_pages.reserve([3*size]*max(1, len(ram)))
        for eid in ram or [min(self.experts)]:
            segment, base = dev.weight_pages.add(np.concatenate([m.wire() for m in self.experts[eid]]).view('<u4'))
            for layer, where in layers.items():
                if where.get(eid) == 'ram':
                    dev.ram[layer, eid] = segment, base
                    bank[layer, eid] = HUB+1 | bits(layer, eid) | segment+1 << 8, base, base+size, base+2*size
        dev.weight_pages.finish()
        for layer, where in layers.items():
            for eid, form in where.items():
                if form != 'ram':
                    bank[layer, eid] = card+1 | bits(layer, eid), *(t.buffer_address() for t in self.home(eid, form))
        self.storage = Storage(dev, 0, 1)
        test.addCleanup(self.storage.close)

    def home(self, eid, form):
        """The tensors with the matrices of an expert."""
        if (eid, form) not in self.homes:
            self.homes[eid, form] = [weight_stream.place(self.tt, self.device, m.image(form)) for m in self.experts[eid]]
        return self.homes[eid, form]

    def replaceable(self, layer, seeds):
        """Give a layer whose experts are in host RAM a home for each of these, which are there at first."""
        self.slots[layer] = tensors = [[weight_stream.place(self.tt, self.device, m.image('compact')) for m in self.experts[eid]] for eid in seeds]
        self.dev.panel_cache = True
        self.dev.panel_slots[layer] = [(eid, *(t.buffer_address() for t in home)) for eid, home in zip(seeds, tensors)]
        self.dev.expert_set.warm_layers.add((HUB, layer))

    def inside(self, layer):
        """The counters of the replaceable homes of a layer (v41_expert_jobs.cpp), and who is there: with all of its bytes."""
        tensors = self.slots[layer]
        state = self.storage.fixed[HUB]['panel.cache', layer].cpu().to_numpy()[0]
        owners = state[16:16+4*len(tensors)].reshape(-1, 4)[:, 3].tolist()
        for eid, home in zip(owners, tensors):
            if eid != MODEL.moe.experts:
                for role, (t, m) in enumerate(zip(home, self.experts[eid], strict=True)):
                    with self.test.subTest(layer=layer, home_of=eid, matrix=role):
                        np.testing.assert_array_equal(t.cpu().to_numpy(), m.image('compact'))
        return state[:7].tolist(), owners

    def run(self, layer, x, ids, coeff):
        """The results for some rows [row, 5120] as words [row, slot, 5120]: NONE where the expert is not on this card."""
        rows, present = len(x), np.isin(ids, list(self.layers[layer]))
        g, places, out = self.step(layer, x, ids, coeff)
        execute(g)
        found, words = places.cpu().to_numpy()[:, :TOP_K], out.cpu().to_numpy()
        g.close()
        self.test.assertEqual((found != NONE).tolist(), present.tolist())
        return np.where(present[..., None], words[np.where(present, found, 0)], NONE).astype('I')

    def step(self, layer, x, ids, coeff):
        """The programs for some rows, none of which has run yet: their graph, where they say which result is whose, and the results."""
        tt, rows = self.tt, len(x)
        info = np.zeros((rows, 32), 'I')
        info[:, :TOP_K], info[:, TOP_K:2*TOP_K] = ids, coeff.astype('f').view('I')
        g = Graph(self.storage, self.card, rows, [])
        g.layer = layer
        source = g.bf16(rows, HIDDEN)
        tt.copy_host_to_device_tensor(tt.Tensor(bf16(x), tt.bfloat16), source)
        if choose('experts.gate', rows=rows) != 'multicast':        # which rotates its input itself
            source, plain = g.bf16(rows, HIDDEN), source
            expert_store.rotate(g, plain, source)
        hidden, out, places = g.bf16(TOP_K*rows, INNER), g.empty(TOP_K*rows, HIDDEN), g.empty(rows, 16)
        jobs = dispatch(g, g.const(info), source, hidden, out, places)
        if expert_packets.aside(self.dev, self.card, layer):        # others bring the experts that the dispatch asks for: so it has run, and they, too
            execute(g)
            g.ops.clear()
            self.dev.fetch.work(layer)
        expert_products.append(g, source, hidden, out, jobs)
        return g, places, out


class Hands:
    """What brings the experts of a Card to their homes (rapidtt/kernels/v41_expert_fetch.hpp), without any core for it: this process looks into the queue
    after the dispatch, and does what stands there. The queue is in the L1 of cores that compute."""
    def __init__(self, card, cores=3, taken=0):
        self.card, self.cores, self.taken = card, cores, taken
        tt, device = card.tt, card.device
        grid = device.compute_with_storage_grid_size()
        words = np.zeros((grid.x*grid.y, aside.BOX//4), 'I')
        words[:, aside.POSTED//4], words[:, aside.DONE//4:aside.DONE//4+3] = taken, taken
        self.box = weight_stream.host_u32(tt, words).to(device, tt.create_sharded_memory_config(
            words.shape, tt.CoreGrid(y=grid.y, x=grid.x), tt.ShardStrategy.HEIGHT, orientation=tt.ShardOrientation.ROW_MAJOR))
        card.test.addCleanup(tt.deallocate, self.box)
        self.queue, self.arrivals = self.box.buffer_address(), self.box.buffer_address()+aside.DONE
        places = [device.worker_core_from_logical_core(tt.CoreCoord(x, 0)) for x in range(cores)]
        self.places = [(p.x, p.y) for p in places]

    def work(self, layer):
        test, tt = self.card.test, self.card.tt
        words = self.box.cpu().to_numpy().copy()
        ring, posted = words[:self.cores, :aside.POSTED//4].reshape(self.cores, -1, 4), int(words[0, aside.POSTED//4])
        test.assertTrue((words[:self.cores] == words[0]).all(), 'every core has the same records')
        homes = {t.buffer_address(): t for home in self.card.slots[layer] for t in home}
        size, of = expert_packets.matrix_bytes(expert_packets.TI), {place: eid for (l, eid), place in self.card.dev.ram.items() if l == layer}
        for n in range(posted-self.taken & NONE):
            segment, offset, home, blocks = map(int, ring[0, (self.taken+n) % aside.RECORDS])
            eid, role = next((eid, (offset-base)//size) for (s, base), eid in of.items() if s == segment-1 and 0 <= offset-base < 3*size)
            matrix, pages = self.card.experts[eid][role], homes[home].cpu().to_numpy().view('B').copy()
            test.assertEqual(blocks, expert_packets.WIDTHS[role])
            pages[:expert_packets.PAGES, :matrix.packets.shape[1]] = matrix.packets
            pages[expert_packets.PAGES:, :expert_packets.LUT] = matrix.table.view('B')
            tt.copy_host_to_device_tensor(weight_stream.host_u32(tt, pages.view('<u4')), homes[home])
        words[:, aside.DONE//4:aside.DONE//4+self.cores] = self.taken = posted
        tt.copy_host_to_device_tensor(weight_stream.host_u32(tt, words), self.box)
