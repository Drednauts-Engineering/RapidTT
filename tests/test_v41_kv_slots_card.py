"""Several slots of keys and values on one card, against one slot of 1M positions.

Groups of several sequences (positions at the ends of panels, of the top k, of 16K and of slots) go through the writers and readers of keys
and values with eight slots of 32K positions. Then each sequence runs alone in the only slot of 1M positions on the same card. The ring of
keys, the tiles of keys, the records and the carries of slot k must equal those of slot 0 bit for bit, and so must the decoded records of
each row (record_values) and its scores (index_score)."""
import os
from types import SimpleNamespace
import unittest

import numpy as np

from rapidtt.v41 import kv_plan
from rapidtt.v41.executor import controls
from rapidtt.v41.graph import Graph, Storage
from rapidtt.v41.kv_plan import KEY_RING, LONG_CONTEXT, configure, plan
from rapidtt.v41.parallel import _slab
from tests.test_v41_compressor import weight
from tests.v41_graph import HEADS, decoded, execute

N, S = 8, 32768
# (slot, first position, rows per step): runs of <= 4 rows, several sequences per step
SEQUENCES = {3: S-40, 0: 1000, 7: 50, 5: 16360, 1: 0, 6: 2030}


def schedule(rng, steps=14):
    pos = dict(SEQUENCES)
    out = []
    for _ in range(steps):
        slots = sorted(rng.choice(list(pos), size=int(rng.integers(2, 5)), replace=False))
        group = []
        for slot in slots:
            take = int(rng.integers(1, 5))
            take = min(take, 8-len(group), S-pos[slot])
            group += [(pos[slot]+i, int(slot)) for i in range(take)]
            pos[slot] += take
        out.append(group)
    return out


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN') == '1', 'requires a free Blackhole device')
class Slots(unittest.TestCase):
    def setUp(self):
        import ttnn as tt
        from rapidtt.v41.weight_stream import host_u32
        self.tt, self.host_u32 = tt, host_u32
        self.card = tt.open_mesh_device(mesh_shape=tt.MeshShape(1, 1))
        self.addCleanup(tt.close_mesh_device, self.card)
        self.addCleanup(configure, 1)

    def storage(self, slots):
        st = Storage(SimpleNamespace(tt=self.tt, cards=[self.card], weight=weight), 0, slots)
        st.context = LONG_CONTEXT
        self.addCleanup(st.close)
        return st

    def zero(self, t):
        data = np.zeros(t.shape, np.uint32)
        host = self.host_u32(self.tt, data)
        self.tt.copy_host_to_device_tensor(host, t)
        self.tt.synchronize_device(self.card)

    def run_layer(self, layer):
        rng = np.random.default_rng(1214 + layer)
        steps = schedule(rng)
        inputs = [{'key': rng.standard_normal((len(g), 128), dtype='f'),
                   'latent': rng.standard_normal((2*len(g), 512), dtype='f'),
                   'query': rng.standard_normal((len(g)*32, 128), dtype='f'),
                   'weights': rng.standard_normal((len(g), 32), dtype='f'),
                   'selected': rng.integers(0, 1 << 15, (len(g), 512)).astype(np.uint32)} for g in steps]

        def build(storage, rows, data, planes):
            """One step: key ring + tile refresh, the latent records (+ carries), then the readers of each row."""
            from rapidtt.v41.compressor import compress, key
            from rapidtt.v41.index_keys import append
            from rapidtt.v41.record_values import decode
            from rapidtt.v41.index_score import score
            b = len(rows)
            spec = plan(layer, b)
            g = Graph(storage, 0, b, [])
            g.layer = layer
            g.ctrl = g.const(controls([p for p, _ in rows], [s for _, s in rows], LONG_CONTEXT))
            if not planes:
                planes.update(ring=g.cache(f'attn.keys.{layer}', *spec.pages()[f'attn.keys.{layer}']),
                              tiles=g.cache(f'attn.tiles.{layer}', *spec.tiles_shape),
                              records=g.cache(f'attn.global.{layer}', *spec.pages()[f'attn.global.{layer}']))
                if spec.paired:
                    planes['partial'] = g.cache(f'attn.partial.{layer}', g.slots*17, 1024)
                for t in planes.values():
                    self.zero(t)
            key(g, g.const(data['key']), planes['ring'], spec.key_config)
            append(g, planes['ring'], planes['tiles'], spec.key_config)
            joined = g.const(data['latent'] if spec.paired else data['latent'][:b])
            compress(g, joined, planes['records'], spec.config)
            slab = _slab(g)
            decode(g, planes['records'], g.const(data['selected']), slab, {**spec.config, **HEADS})
            scores = g.temp('attn.scores', b*(spec.capacity//2048), 2048)
            score(g, g.const(data['query']), g.const(data['weights']), planes['tiles'], scores, spec.config, 'full')
            execute(g)
            out = decoded(slab, b), scores.cpu().to_numpy().reshape(b, -1)
            g.close()
            return out

        # Multi-slot: every step's mixed group in one graph.
        configure(N, S)
        multi, planes = self.storage(N), {}
        m_out = [build(multi, rows, data, planes) for rows, data in zip(steps, inputs)]
        m_planes = {k: t.cpu().to_numpy() for k, t in planes.items()}
        spec = plan(layer, 1)
        per = spec.slot_capacity
        tiles_per = per//8
        # One slot: one sequence after the other in slot 0, whose planes start from zero, with the same rows and inputs. One row per graph:
        # then the score kernel streams the keys for a single query, too (graphs with several slots never pair queries), and an odd row of a
        # pair takes its gate from the carry, as after the end of a step.
        configure(1)
        single = self.storage(1)                # one for all: L1 has no room for the slab of every sequence
        for slot in SEQUENCES:
            fplanes = {}
            last = None
            for rows, data, (m_rows, m_scores) in zip(steps, inputs, m_out):
                b = len(rows)
                for i, (pos, s) in enumerate(rows):
                    if s != slot:
                        continue
                    pick = {'key': data['key'][[i]], 'query': data['query'][i*32:(i+1)*32],
                            'weights': data['weights'][[i]], 'selected': data['selected'][[i]],
                            'latent': (np.concatenate([data['latent'][[i]], data['latent'][[b+i]]])
                                       if spec.paired else data['latent'][[i]])}
                    f_rows, f_scores = build(single, [(pos, 0)], pick, fplanes)
                    where = f'layer {layer} slot {slot} pos {pos}'
                    visible = (pos+1)*spec.capacity//LONG_CONTEXT
                    n = min(512, visible)
                    np.testing.assert_array_equal(m_rows[i][:n], f_rows[0][:n], err_msg=where+' kvdec')
                    if visible > 512:
                        np.testing.assert_array_equal(m_scores[i][:visible], f_scores[0][:visible],
                                                      err_msg=where+' score')
                    last = pos
            f = {k: t.cpu().to_numpy() for k, t in fplanes.items()}
            visible = (last+1)*spec.capacity//LONG_CONTEXT
            first = SEQUENCES[slot]*spec.capacity//LONG_CONTEXT
            region = slice(slot*per+first, slot*per+visible)
            np.testing.assert_array_equal(m_planes['records'][region], f['records'][first:visible],
                                          err_msg=f'layer {layer} slot {slot} records')
            panels = slice(slot*tiles_per+first//32*4, slot*tiles_per+(visible+31)//32*4)
            np.testing.assert_array_equal(m_planes['tiles'][panels], f['tiles'][first//32*4:(visible+31)//32*4],
                                          err_msg=f'layer {layer} slot {slot} tiles')
            keys = np.arange(max(first, visible-KEY_RING), visible)
            np.testing.assert_array_equal(m_planes['ring'][slot*KEY_RING + keys % KEY_RING],
                                          f['ring'][keys % KEY_RING], err_msg=f'layer {layer} slot {slot} ring')
            if spec.paired:
                np.testing.assert_array_equal(m_planes['partial'][slot*17:(slot+1)*17], f['partial'],
                                              err_msg=f'layer {layer} slot {slot} carries')
        # Slots no sequence used stay zero in every plane.
        for k, a in m_planes.items():
            rows = {'ring': KEY_RING, 'tiles': tiles_per, 'records': per, 'partial': 17}[k]
            for slot in set(range(N)) - set(SEQUENCES):
                self.assertFalse(a[slot*rows:(slot+1)*rows].any(), f'layer {layer} {k} slot {slot}')
        self.assertTrue(kv_plan.SLOTS == 1)

    def test_paired_source_layer2(self):
        self.run_layer(2)

    def test_l20(self):
        self.run_layer(20)


if __name__ == '__main__':
    unittest.main()
