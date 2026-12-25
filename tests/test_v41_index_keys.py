import unittest

from rapidtt.v41 import kv_plan
from rapidtt.v41.executor import controls
from rapidtt.v41.index_keys import append
from rapidtt.v41.kv_plan import BFP8_TILE, KEY_RING, LONG_CONTEXT, plan
from tests.test_v41_index_score import score_graph


class KeyTileTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(kv_plan.configure)

    def check_work(self, spec, panels, *, slots=1):
        g = score_graph(spec, slots)
        tt = g.tt
        tt.CBFormatDescriptor.side_effect = lambda *args: args
        keys, tiles = g.empty(slots*KEY_RING, 128), g.empty(*spec.tiles_shape)
        append(g, keys, tiles, spec.key_config)
        (_, tensors, desc), = g.ops
        self.assertEqual(tensors, [g.ctrl, keys, tiles])
        reader, writer, compute = desc.kernels
        defines = dict(reader.defines)
        self.assertEqual((defines['RAPIDTT_KEY_BATCH'], defines['RAPIDTT_KEY_RING']), (str(spec.batch), str(KEY_RING)))
        self.assertTrue(compute.config.fp32_dest_acc_en)
        self.assertIs(compute.config.unpack_to_dest_mode[0], tt.UnpackToDestMode.UnpackToDestFp32)
        tt.CBFormatDescriptor.assert_any_call(0, tt.float32, 4096)
        tt.CBFormatDescriptor.assert_any_call(16, tt.bfloat8_b, BFP8_TILE)
        work = []
        for x, column in reader.runtime_args.items():
            for y, args in column.items():
                first, stride, total, *base = args
                tasks = range(first, total, stride)
                self.assertEqual(base, [t.buffer_address() for t in tensors])
                self.assertEqual(args, writer.runtime_args[x][y])
                self.assertEqual(compute.runtime_args[x][y], [len(tasks)])
                work.extend(tasks)
        self.assertEqual(sorted(work), list(range(panels*4)))

    def test_replay_bounded_by_new_panels(self):
        for layer in (2, 20):
            for batch in (1, 2, 3, 32):
                spec = plan(layer, batch)
                # Start on the token which publishes key 31, maximizing
                # the number of panels touched by a contiguous group.
                pos = 63 if spec.paired else 31
                ctrl = controls(range(pos, pos+batch), [0]*batch, LONG_CONTEXT)
                panels = {r.append//32 for r in spec.rows(ctrl) if r.append is not None}
                self.check_work(spec, len(panels))

    def test_mixed_rows_refresh_two_panels_each(self):
        kv_plan.configure(8, 131072)
        for batch in (1, 6):
            self.check_work(plan(20, batch), 2*batch, slots=8)

    def test_invalid_geometry(self):
        spec = plan(2, 1)
        g = score_graph(spec, 1)
        keys, tiles = g.empty(KEY_RING, 128), g.empty(*spec.tiles_shape)
        for k, t, config in ((g.empty(spec.capacity, 128), tiles, spec.key_config),
                             (keys, g.empty(spec.capacity, 128), spec.key_config),
                             (keys, g.bf16(*spec.tiles_shape), spec.key_config),
                             (keys, tiles, {**spec.config, 'RAPIDTT_KEY_RING': '100'})):
            with self.assertRaises(ValueError):
                append(g, k, t, config)
        with self.assertRaises(ValueError):         # only a paged block of 256 or 512 rows is known to be one run
            append(g, keys, tiles, spec.key_config, contiguous=True)
        g.slots = 2
        with self.assertRaises(ValueError):
            append(g, keys, tiles, spec.key_config)
        self.assertFalse(g.ops)
