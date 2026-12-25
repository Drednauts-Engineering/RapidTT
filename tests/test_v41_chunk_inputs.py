"""Norms, rotations and windows of a chunk on one card (attention_inputs, v41_kv_delta, v41_chunk_rope_32, v41_chunk_rope_128), against recorded results."""
import unittest

import numpy as np

from tests.v41_recorded import Recorded


def controls(rng, rows, start, empty):
    """The controls of rows from position start on: position, slot, and the angles of the rotation in both places. empty: rows without a token."""
    words = np.zeros((rows, 256), 'I')
    angles = words.view('f')
    for r in range(rows):
        words[r, :2] = start+r, 0
        if r in empty:                          # a slot that is not there, or a position behind the end
            words[r, :2] = (start+r, 1) if r % 2 == 0 else (1 << 20, 0)
        theta = rng.uniform(-3.14, 3.14, size=32).astype('f')
        angles[r, 16:48] = angles[r, 80:112] = np.cos(theta)
        angles[r, 48:80] = angles[r, 112:144] = np.sin(theta)
    return words


def coefficients(rng, rows):
    """32 pairs of cosine and sine, and the scale of the row."""
    out = np.zeros((rows, 128), 'f')
    for row in out:
        theta = rng.uniform(-3.14, 3.14, size=32).astype('f')
        row[0:64:2], row[1:64:2] = np.cos(theta), np.sin(theta)
        row[64:] = np.float32(rng.uniform(0.5, 2.0))
    return out


class Inputs(Recorded):
    WANT = {
        'norms, panel': 'b32e4133026dfae3',
        'norms, block': 'bb6425114b6eafbf',
        'norms and queries, panel': 'a339f3395bfda88f',
        'norms and queries, block': '9a19490861b75b41',
        'window, panel': '2b25d92a25c99926',
        'window, kept': 'b6a439ebf0ec30df',
        'window, 2 panels': '76e0b5e19f532053',
        'window, 4 panels': '259dbf13f0bdd614',
        'window and IDs, 4 panels': 'b78a190aa9b560b1',
        'records to the other card, panel': '6e0abbe2317b8ec1',
        'records to the other card, block': '29a0073e973d69d0',
        'v41_chunk_rope_32, hub': 'ad5ce95b998c8089',
        'v41_chunk_rope_32, leaf': '97103bb20eaeb5b3',
        'v41_chunk_rope_128, hub': '30decd3284a35cf9',
        'v41_chunk_rope_128, leaf': '3bca9c34eea3cedd',
    }

    def test_recorded(self):
        from rapidtt.v41 import attention_inputs, parallel
        from rapidtt.v41.index import program
        from rapidtt.v41.kv_plan import plan
        from rapidtt.v41.chunk_views import Panel
        tt = self.tt
        rng, scale = np.random.default_rng(20261219), np.float32(0.25)

        def normal(*shape):
            return rng.standard_normal(shape).astype('f')*scale

        def gamma(n):
            return 0.5+rng.uniform(0.0, 1.0, (1, n)).astype('f')

        near, far = controls(rng, 512, 150, (17, 99, 305)), controls(rng, 512, 496, (17, 99))
        qkv, leaf, kv_gamma, q_gamma, window = normal(512, 34560), normal(128, 8192), gamma(512), gamma(1280), normal(160, 512)
        angles = coefficients(rng, 128)
        with self.graph(512) as g:
            near, far, qkv, leaf, kv_gamma, q_gamma, angles = (g.const(x.view('I')) for x in (near, far, qkv, leaf, kv_gamma, q_gamma, angles))

            def case(name, build, outs, rows, layer=0, **options):
                with self.graph(rows, layer) as q:
                    build(q)
                    self.check(name, q, q.ops, outs, **options)

            # ---- the norms and rotations of a layer that sees the window only, and of one that asks the index
            for layer, queries, pages, control in (3, False, 40, near), (24, True, 72, far):
                spec = plan(layer, 32)
                what = 'norms and queries' if queries else 'norms'
                for rows, size in (32, 'panel'), (512, 'block'):
                    panels = rows//32
                    fan, qr, win = g.empty(panels*pages, 512), g.empty(rows, 1280) if queries else None, g.empty(160, 512)

                    def build(q):
                        q.weights = {f'blk.{layer}.attn_kv_a_norm.weight': kv_gamma, f'blk.{layer}.attn_q_a_norm.weight': q_gamma}
                        if panels == 1:
                            q.ctrl = Panel(control, 0, 16)
                            attention_inputs.prepare(q, Panel(qkv, 0, 16), None, qr, win, spec.config, fan=fan)
                        else:
                            q.ctrl = control
                            attention_inputs.prepare_batch(q, qkv, qr, win, spec.config, fan=fan, panel_pages=pages)

                    def read():             # the pages behind the 40 of a panel are for the other card's queries
                        return [self.read(fan).reshape(panels, pages, 512)[:, :40]]+([self.read(qr)] if queries else [])
                    case(f'{what}, {size}', build, [fan, win]+([qr] if queries else []), rows, layer, read=read)

            # ---- the window of 160 rows, and what the panels of a chunk keep of it
            plain, paired = (g.const(rng.integers(0, 1 << 30, size=(4*pages, 512), dtype='I')) for pages in (40, 72))
            win, kept, coeffs, chosen = g.empty(160, 512), g.empty(3*160, 512), g.empty(128, 128), g.empty(128, 512)
            holds = [Panel(kept, i, 3) for i in range(3)]

            def refill():
                self.fill(win, window)
            case('window, panel', lambda q: q.op('v41_kv_delta', [Panel(near, 0, 16), Panel(plain, 0, 4), win, Panel(coeffs, 0, 4)], [0], work=64, scratch=2048,
                                                 defines={'RAPIDTT_TP_DELTA': 0, 'RAPIDTT_TP_RX': 1}),
                 [coeffs], 32, before=refill, read=lambda: [self.read(win), self.read(coeffs)[:32]])
            case('window, kept', lambda q: q.copy(win, holds[0]), [kept], 32, before=refill, read=lambda: [self.read(kept)[:160]])
            case('window, 2 panels', lambda q: parallel.delta_hold_batch(q, Panel(near, 0, 8), Panel(plain, 0, 2), win, holds[0], Panel(coeffs, 0, 2),
                                                                   kind=0, panels=2, panel_pages=40),
                 [kept, coeffs], 64, before=refill, read=lambda: [self.read(win), self.read(kept)[:160], self.read(coeffs)[:64]])
            case('window, 4 panels', lambda q: parallel.delta_hold_batch(q, Panel(near, 0, 4), plain, win, kept, coeffs, kind=0, panels=4, panel_pages=40),
                 [kept, coeffs], 128, before=refill, read=lambda: [self.read(t) for t in (win, kept, coeffs)])
            case('window and IDs, 4 panels', lambda q: parallel.delta_hold_batch(q, Panel(far, 0, 4), paired, win, kept, coeffs, selected=chosen, kind=1, panels=4,
                                                                           panel_pages=72),
                 [kept, coeffs, chosen], 128, before=refill, read=lambda: [self.read(t) for t in (win, kept, coeffs, chosen)])

            # ---- a layer whose records come from two rows each: what the hub sends to the other card. A panel has 17 rows of carries, in 24 places
            more = np.random.default_rng(20261221)
            packets, ids = g.empty(16*112, 512), g.const(more.integers(0, 1 << 16, size=(512, 512), dtype='I'))
            values = g.const(more.integers(0, 1 << 30, size=(1024, 96), dtype='I'))
            carries = more.integers(0, 1 << 30, size=(16*24, 1024), dtype='I')
            carry, all_carries, control = g.const(carries[:17]), g.const(carries), g.const(controls(more, 512, 1024, (17, 99)))
            case('records to the other card, panel', lambda q: q.op('v41_kv_delta', [Panel(control, 0, 16), Panel(packets, 0, 16), win, Panel(coeffs, 0, 4),
                                                                                 Panel(ids, 0, 16), values, carry], [0], work=128, scratch=2048,
                                                                    defines={'RAPIDTT_TP_DELTA': 3, 'RAPIDTT_TP_RX': 0}),
                 [packets], 32, read=lambda: [self.read(packets)[:112]])
            case('records to the other card, block', lambda q: parallel.delta_tx_batch(q, control, packets, win, coeffs, ids, values, all_carries, kind=3,
                                                                                 panel_pages=112, carry_stride=24),
                 [packets], 512)

            # ---- the rotation of the queries of 128 rows, on the card with all of Q_a, K and V, and on that with its queries only
            out = g.empty(4*512, 512)
            for kernel, layer, tasks, depth in ('v41_chunk_rope_32', 3, 4, 4), ('v41_chunk_rope_128', 0, 2, 8):
                for card, rows, columns in ('hub', Panel(qkv, 0, 4), 34560), ('leaf', leaf, 8192):
                    case(f'{kernel}, {card}', lambda q: program(q, kernel, [angles, rows, out], work=128*tasks, unpack=(0,),
                                                                config={**plan(layer, 32).config, 'CHUNK_RAW_COLS': columns},
                                                                buffers={0: (tt.float32, 4096, 6), 16: (tt.float32, 4096, 6), 17: (tt.float32, 4096, depth)}),
                         [out], 128)


if __name__ == '__main__':
    unittest.main()
