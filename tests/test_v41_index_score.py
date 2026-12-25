from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

from rapidtt.v41 import kv_plan
from rapidtt.v41.graph import Storage
from rapidtt.v41.index_score import score
from rapidtt.v41.kv_plan import BFP8_TILE, plan
from tests.v41_graph import Plan


def score_graph(spec, slots):
    tt = MagicMock()
    tt.RuntimeArgs.side_effect = lambda: defaultdict(dict)
    tt.CBDescriptor.side_effect = lambda size, cores, formats: size
    tt.KernelDescriptor.side_effect = tt.ProgramDescriptor.side_effect = SimpleNamespace
    tt.ComputeConfigDescriptor.side_effect = SimpleNamespace
    # The mailbox of the multicast is sharded in L1.
    tt.host_tensor_from_bytes.return_value.to.return_value = SimpleNamespace(buffer_address=lambda: 0x80000)
    card = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10))
    storage = Storage(SimpleNamespace(tt=tt, cards=[card]), spec.layer//20, slots)
    storage.context = kv_plan.LONG_CONTEXT
    return Plan(storage, 0, spec.batch, [])


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(kv_plan.configure)

    def score(self, layer, batch, records, *, slots=1, slot_group=0, solo=False, quarter=None):
        """The defines, the tensors and all (task, stripes per row) of one scan."""
        spec = plan(layer, batch)
        g = score_graph(spec, slots)
        g.slot_group, g.solo_slot = slot_group, solo
        config = spec.config if quarter is None else {**spec.config, 'RAPIDTT_QUARTER': quarter}
        width = {'full': spec.capacity//(1 if quarter is None else 4), 'short': 2048, 'subset': 16384}[records]
        tiles = g.empty(g.batch*2048, BFP8_TILE//4) if records == 'subset' else g.empty(*spec.tiles_shape)
        if quarter:
            tiles = g.empty(width//8, BFP8_TILE//4)
        blocks = g.empty(batch, 2048) if records == 'subset' else None
        q, w, out = g.empty(batch*32, 128), g.empty(batch, 32), g.empty(batch*width//2048, 2048)
        score(g, q, w, tiles, out, config, records, blocks=blocks)
        (_, tensors, desc), = g.ops
        self.assertEqual(tensors[:5], [g.ctrl, q, w, tiles, out])
        self.assertEqual(tensors[5:], [g.weights['heads.sync']] if blocks or len(tensors) > 5 else [])
        reader, writer, compute = desc.kernels
        self.assertEqual(Path(reader.kernel_source).stem, 'v41_index_score_io')
        self.assertTrue(compute.config.fp32_dest_acc_en)
        tasks = []
        for x, column in reader.runtime_args.items():
            for y, args in column.items():
                first, step, total, *base, n_slots, stripes = args
                self.assertEqual((base, n_slots), ([t.buffer_address() for t in tensors], slots))
                self.assertEqual(args, writer.runtime_args[x][y])
                own = range(first, total, step)
                self.assertEqual(compute.runtime_args[x][y], [len(own)])
                tasks.extend(own)
        self.assertEqual(sorted(tasks), list(range(total)))
        defines = {k: v for k, v in reader.defines if k.startswith('RAPIDTT_')}
        self.assertEqual(int(defines['RAPIDTT_SCORE_PAGES']), width//2048)
        self.assertEqual(defines['RAPIDTT_SCORE_BATCH'], str(batch))
        self.assertEqual(('RAPIDTT_COMPACT' in defines, defines['RAPIDTT_SCORE_SUBSET']),
                         (records == 'subset', str(int(records == 'subset'))))
        # Two phases are exact for the whole prefix alone (the short list has the tail that is still being written).
        self.assertEqual('RAPIDTT_BFP_PHASE' in defines, records == 'full')
        return defines, total, stripes

    def test_one_sequence(self):
        for layer, batch, rows, panels in ((2, 1, 1, 2), (20, 1, 1, 2), (2, 7, 2, 1), (20, 8, 2, 1), (20, 32, 2, 1)):
            with self.subTest(layer=layer, batch=batch):
                defines, total, stripes = self.score(layer, batch, 'full')
                self.assertEqual((defines['RAPIDTT_SCORE_ROWS'], defines['RAPIDTT_SCORE_PANELS']), (str(rows), str(panels)))
                self.assertNotIn('RAPIDTT_SCORE_MCAST', defines)
                self.assertEqual((total, stripes), (batch*max(1, 110//batch), max(1, 110//batch)))
        for batch in range(2, 7):       # one stripe for each core, whose keys serve all rows
            defines, total, stripes = self.score(20, batch, 'full')
            self.assertEqual((defines['RAPIDTT_SCORE_MCAST'], defines['RAPIDTT_SCORE_ROWS']), ('1', str(batch)))
            self.assertEqual((total, stripes), (110, 110))
        for quarter in range(4):
            self.assertEqual(self.score(2, 6, 'full', quarter=quarter)[1:], (110, 110))
        for batch, rows in ((1, 1), (6, 2)):
            defines, total, stripes = self.score(20, batch, 'short')
            self.assertEqual((defines['RAPIDTT_SCORE_ROWS'], total, stripes), (str(rows), batch*min(64, 110//batch), min(64, 110//batch)))
        for batch in (1, 6):            # each row has blocks of its own
            defines, _, _ = self.score(24, batch, 'subset')
            self.assertEqual((defines['RAPIDTT_SCORE_ROWS'], defines['RAPIDTT_SCORE_PANELS']), ('1', '2'))

    def test_several_sequences(self):
        kv_plan.configure(8, 131072)
        for batch, group, solo, rows, groups in ((6, 0, False, None, None), (6, 0, True, 6, None), (6, 3, False, 3, '2'),
                                                 (8, 2, False, 2, '4'), (5, 5, True, 5, None)):
            with self.subTest(batch=batch, group=group, solo=solo):
                defines, *_ = self.score(20, batch, 'full', slots=8, slot_group=group, solo=solo)
                self.assertEqual('RAPIDTT_SCORE_MCAST' in defines, rows is not None)
                self.assertEqual(defines['RAPIDTT_SCORE_ROWS'], str(rows or 1))
                self.assertEqual(defines.get('RAPIDTT_SCORE_GROUPS'), groups)
                self.assertEqual('RAPIDTT_SOLO_SLOT' in defines, solo)
        for group in (4, 7):
            with self.assertRaises(ValueError):
                self.score(20, 6, 'full', slots=8, slot_group=group)

    def test_reject_other_geometry(self):
        spec = plan(20, 2)
        g = score_graph(spec, 1)
        q, w, tiles, out = g.empty(64, 128), g.empty(2, 32), g.empty(*spec.tiles_shape), g.empty(2*512, 2048)
        blocks = g.empty(2, 2048)
        for args, kw in (((q, w, g.empty(spec.capacity, 128), out, spec.config, 'full'), {}),
                         ((q, w, g.bf16(*spec.tiles_shape), out, spec.config, 'full'), {}),
                         ((q, w, tiles, g.empty(2, 2048), spec.config, 'full'), {}),
                         ((q, w, tiles, out, spec.config, 'short'), {}),
                         ((q, w, tiles, out, spec.config, 'full'), dict(blocks=blocks)),
                         ((q, w, tiles, g.empty(16, 2048), spec.config, 'subset'), dict(blocks=blocks)),
                         ((q, w, tiles, out, {**spec.config, 'RAPIDTT_QUARTER': 4}, 'full'), {}),
                         ((q, w, tiles, out, {k: v for k, v in spec.config.items() if k != 'RAPIDTT_KVFMT'}, 'full'), {})):
            with self.assertRaises(ValueError):
                score(g, *args, **kw)
        g.slots = 2
        with self.assertRaises(ValueError):
            score(g, q, w, tiles, out, spec.config, 'full')
        self.assertFalse(g.ops)
