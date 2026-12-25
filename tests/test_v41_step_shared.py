"""The shared expert of a step, and the scales of the norms in the L1 of the cores. CPU only.

Shared       in steps of 1 to 8 rows on both ranks, with every scan of the index: its two programs on card 1. The division of its work
(v41_expert_shared.hpp, compiled) has every page of the weights once, and every partial sum goes to the core that continues it.
HotVectors   l1_gammas.py: only card 0 has the scales, and every byte is where its code points."""
import hashlib
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace as NS
import unittest

import numpy as np

from rapidtt.v41 import weight_stream, expert_products, parallel, l1_gammas, expert_shared

ROOT = Path(__file__).resolve().parents[1]
KERNELS = ROOT/'rapidtt/kernels'


def stem(desc):
    return Path(desc.kernels[0].kernel_source).stem


class Shared(unittest.TestCase):
    def test_production_steps(self):
        from tests.test_v41_step_transfers import engine, w
        for mode in w.MODES:
            for rank in (0, 1):
                e = engine(rank, mode)
                for b in (1, 5, 6, 7, 8):
                    s = w.v.build_step(e, b, True)
                    try:
                        q = s.groups[0].peer
                        self.assertEqual(q.card, 1)
                        ops = [d for fn, _, d in q.ops if fn is q.tt.generic_op]
                        sh = [i for i, desc in enumerate(ops) if stem(desc) == 'v41_expert_shared_io']
                        self.assertEqual(len(sh), 40, (mode, rank, b))          # two in each of the 20 layers of a rank, for any number of rows
                        for i, j in zip(sh[::2], sh[1::2], strict=True):
                            self.assertEqual(j, i + 1)
                            for k, gate in ((ops[i].kernels[0], '1'), (ops[j].kernels[0], '0')):
                                self.assertEqual(dict(k.defines)['POOL_GU'], gate)
                                self.assertEqual(dict(k.defines)['RAPIDTT_BFP_PHASE'], '2')
                    finally:
                        s.close()

    def test_task_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            for flags in ['-DPOOL_GU=1'], ['-DPOOL_GU=1', '-DSHARED_CORNER=1'], ['-DPOOL_GU=0']:
                exe = Path(tmp)/'plan'
                subprocess.run(['c++', '-std=c++20', '-O2', '-I', str(KERNELS), *flags, '-x', 'c++', '-',
                                '-o', exe], input=PLAN, text=True, check=True)
                subprocess.run([exe], check=True)

    def test_program(self):
        from tests import test_v41_expert_products as fast
        tt = fast.mock_tt()
        dev = NS(compute_with_storage_grid_size=lambda: NS(x=11, y=10))
        for b in (6, 7, 8):
            for gate in (True, False):
                d = expert_shared.shared_program(tt, dev, fast.buf(), fast.buf(), fast.buf(), b, (64, 128, 192), 0x1000, 0x8000, gate)
                self.assertLessEqual(sum(size for size, _ in d.cbs), weight_stream.EXPERT_CB_BYTES)
                self.assertTrue(d.kernels[2].config.fp32_dest_acc_en)


class HotVectors(unittest.TestCase):
    def test_layout_and_image(self):
        for rank in (0, 1):
            slots, size = l1_gammas.layout(rank, 0)
            self.assertEqual(size, 16384)
            self.assertEqual(l1_gammas.layout(rank, 0, l1_gammas.HEADS_UNIT), (slots, 12800))    # without the padding at the end
            self.assertEqual(l1_gammas.layout(rank, 1), ({}, 0))
            self.assertTrue(all(n.endswith('norm.weight') for n in slots))
            widths = {}
            def weight(name):
                n = 5120 if name.endswith(('attn_norm.weight', 'ffn_norm.weight')) or name == 'output_norm.weight' else \
                    1280 if 'q_a_norm' in name else 128 if 'k_norm' in name else 512
                widths[name] = n
                h = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)
                return (np.arange(n, dtype=np.float32) + h % 1000) / 7
            data = l1_gammas.image(NS(weight=weight), rank, 0).view('B').reshape(110, -1)
            for name, s in slots.items():
                words = weight(name).view('B').reshape(s.pages, -1)
                for p in range(s.pages):
                    row, col = divmod(s.first+p, 110)
                    start = s.offset + row*s.pitch
                    np.testing.assert_array_equal(data[col, start:start+words.shape[1]], words[p])

    def test_address_map(self):
        """What a core has in L1 for good, stacked from the top as TT-Metal does it, and the same with one buffer a page too low."""
        sizes = {'ep.box': 512, 'ep.mid': expert_products.MID_SHARD, 'tp4.l1': parallel.SLAB_PAGES*4096, 'fpu.scratch': 8384, 'vector.mailbox': 64,
                 'gammas.bank': l1_gammas.HV_BYTES[l1_gammas.UNIT]}
        at, top = {}, 1536*1024
        for name, size in sizes.items():
            at[name] = top = top-size
        rest = sizes['gammas.bank'], 116672, l1_gammas.CB_CAP, expert_products.MID_SHARD
        self.assertEqual({name for *_, name in l1_gammas.address_map(at, *rest)}, {*sizes, 'system', 'CB'})
        with self.assertRaises(MemoryError):
            l1_gammas.address_map({**at, 'tp4.l1': at['tp4.l1']-4096}, *rest)

    def test_slab(self):
        """parallel.py allocates what the kernels use (v41_attention_slab.hpp), for one, two and four parts of the heads on a card."""
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp)/'internal').mkdir()
            (Path(tmp)/'internal/firmware_common.h').write_text(
                '#include <cstdint>\nstruct Core { uint32_t x, y; };\nCore get_virtual_coord_from_worker_logical_coord(uint32_t, uint32_t);\n'
                'uint64_t get_noc_addr(uint32_t, uint32_t, uint32_t);\n')
            for parts, pages in parallel.SLAB.items():
                subprocess.run(['c++', '-std=c++20', '-fsyntax-only', '-I', tmp, '-I', str(KERNELS), f'-DRAPIDTT_PARTS={parts}', '-x', 'c++', '-'],
                               input=f'#include "v41_attention_slab.hpp"\nstatic_assert(dsa_l1::pages == {pages});\n', text=True, check=True)

    def test_readers(self):
        from tests.test_v41_step_transfers import engine, w
        e = engine(0, 'short')
        slots, _ = l1_gammas.layout(0, 0)
        gs = e.storage.fixed[0]
        gs['gammas.bank'] = NS(buffer_address=lambda: 0x140000)
        gs['gammas.codes'] = {k: s.code(0x140000) for k, s in slots.items()}
        s = w.v.build_step(e, 6, True)
        try:
            hot = {0: 0, 1: 0}
            for q in s.queues:
                for fn, _, desc in q.ops:
                    if fn is q.tt.generic_op and 'HOT_GAMMA' in dict(desc.kernels[0].defines):
                        self.assertIn(stem(desc), ('v41_hyper_streams_io', 'v41_attention_inputs_io', 'v41_compressor_io'))
                        hot[q.card] += 1
            self.assertTrue(hot[0])
            self.assertFalse(hot[1])
        finally:
            s.close()


PLAN = r'''
#include "v41_expert_shared.hpp"
#include <cassert>
int main() {
    using namespace shared_pool;
    int pages[3][160][20]={}, from[110]={}, to[110]={};
    for(unsigned w=0;w<(gate?72+helpers:110);w++) {
        unsigned load=0;
        for(unsigned j=0;j<tasks(w);j++) {
            const auto t=task(w,j);
            assert(t.pages && t.pages%chunk==0 && t.start+t.pages<=(gate?20:9));
            load+=t.pages;
            for(unsigned p=t.start;p<t.start+t.pages;++p) ++pages[t.op][t.stripe][p];
            if(t.send()) {assert(!t.start && !from[t.target]); from[t.target]=t.pages*160+t.stripe;}
            if(t.start) {assert(!to[w]);to[w]=t.start*160+t.stripe;}
        }
        assert(load && load<=(gate?28:14));
    }
    for(unsigned i=0;i<110;++i) assert(from[i]==to[i]);
    for(int op=0;op<3;op++) for(int s=0;s<160;s++) for(int p=0;p<20;p++)
        assert(pages[op][s][p]==(gate?(op<2&&s<72):(op==2&&p<9)));
}
'''

if __name__ == '__main__':
    unittest.main()
