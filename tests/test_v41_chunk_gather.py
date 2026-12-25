"""How all four cards of a chunk get the parts of each other, and the owner those of all, as a model without a card: every page arrives
once, with the right bytes (chunk_edges.Edges)."""
from types import SimpleNamespace as NS
from unittest.mock import patch
import unittest

import numpy as np


class _FakeBuf:
    """A buffer in the eight banks of the DRAM, whose bytes the model of a transfer reads and writes."""
    _nxt = [0x10000000]

    def __init__(self, card, rows, width, page, dtype='u32', data=None):
        self.card = card
        self.shape = (rows, width)
        self._page = page
        self.dtype = dtype
        self._addr = _FakeBuf._nxt[0]
        _FakeBuf._nxt[0] += ((rows + 7) // 8) * page + 4096
        nbytes = rows * page
        self.mem = np.zeros(nbytes // 4, dtype=np.uint32) if data is None else data.view(np.uint32).reshape(-1).copy()

    def buffer_address(self):
        return self._addr

    def buffer_page_size(self):
        return self._page


def _slice_view(t):
    from rapidtt.v41.graph import _backing
    b = _backing(t)
    off_bytes = (t.buffer_address() - b.buffer_address()) * 8
    nbytes = t.shape[0] * t.buffer_page_size()
    assert off_bytes >= 0 and off_bytes + nbytes <= b.mem.nbytes, (off_bytes, nbytes, b.mem.nbytes)
    return b.mem[off_bytes // 4:(off_bytes + nbytes) // 4]


class Exchanges(unittest.TestCase):
    def test_all_gather(self):
        """allgather_duplex: two rounds, with another program in the launch of each, bring the parts of all four cards to every card."""
        from rapidtt.v41 import chunk_edges

        # Test both 10 MiB/shard (ag.attention/ag.request: 20480 pages) and 128 KiB/shard (ag.routes: 256 pages)
        for total_pages in (256, 512):
            shard_pages = total_pages // 4
            shard_words = shard_pages * 512
            rng = np.random.default_rng(401 + total_pages)
            orig = [rng.integers(1, 0x7FFFFFFF, size=shard_words, dtype=np.uint32) for _ in range(4)]

            planes_by_card = {}
            qs_by_rank = {}
            rounds_rec = {0: [], 1: []}  # rank -> list of round events

            for r in (0, 1):
                qs = []
                planes = []
                for c in (0, 1):
                    k = 2 * r + c
                    q = NS(rank=r, card=c, tt=NS(uint32='u32', bfloat16='bf16'))
                    p = _FakeBuf(c, total_pages, 512, 2048)
                    p.mem[k * shard_words:(k + 1) * shard_words] = orig[k]
                    qs.append(q)
                    planes.append(p)
                    planes_by_card[k] = p
                qs_by_rank[r] = (qs, planes)

            # Intercept duplex_local (deferred) and duplex (piped) to record & replay round by round
            for r in (0, 1):
                qs, planes = qs_by_rank[r]
                edges = chunk_edges.Edges.__new__(chunk_edges.Edges)
                edges.rank = r
                co_seen = []

                def fake_dloc(self_, g, out_p, in_p, *, defer):
                    self.assertTrue(defer)
                    return ('loc', 2 * g.rank + g.card, out_p, in_p)

                def fake_dxrs(self_, g, out_p, in_p, *, pipe, co):
                    co_seen.append((g.card, co))
                    rounds_rec[g.rank].append((pipe, ('xrs', 2 * g.rank + g.card, out_p, in_p)))

                co = [{0: 'GU0_c0', 1: 'GU0_c1'}, {0: 'Down0_c0', 1: 'Down0_c1'}]
                with patch.object(chunk_edges.Edges, 'duplex_local', fake_dloc), \
                     patch.object(chunk_edges.Edges, 'duplex', fake_dxrs):
                    edges.allgather_duplex(qs, planes, co=co)

                self.assertEqual(len(rounds_rec[r]), 4)  # 2 rounds x 2 cards
                self.assertEqual(co_seen, [(0, 'GU0_c0'), (1, 'GU0_c1'), (0, 'Down0_c0'), (1, 'Down0_c1')])

            # Replay Round 0 (events 0,1 per rank) and Round 1 (events 2,3 per rank) synchronously
            for rd in (0, 1):
                evs = rounds_rec[0][2 * rd:2 * rd + 2] + rounds_rec[1][2 * rd:2 * rd + 2]
                # Snapshot all TX slices BEFORE writing any RX slice (proves zero intra-round hazard!)
                loc_tx = {}; xrs_tx = {}
                for (_, me_l, out_l, in_l), (_, me_x, out_x, in_x) in evs:
                    self.assertEqual(me_l, me_x)
                    loc_tx[me_l] = (_slice_view(out_l).copy(), in_l)
                    xrs_tx[me_x] = (_slice_view(out_x).copy(), in_x)
                for me in range(4):
                    loc_peer = (me & 2) | (1 - (me & 1))
                    xrs_peer = me ^ 2
                    tx_l_data, _ = loc_tx[loc_peer]
                    _, rx_l_buf = loc_tx[me]
                    self.assertEqual(tx_l_data.size, _slice_view(rx_l_buf).size)
                    _slice_view(rx_l_buf)[:] = tx_l_data
                    tx_x_data, _ = xrs_tx[xrs_peer]
                    _, rx_x_buf = xrs_tx[me]
                    self.assertEqual(tx_x_data.size, _slice_view(rx_x_buf).size)
                    _slice_view(rx_x_buf)[:] = tx_x_data

            for k in range(4):
                for s in range(4):
                    got = planes_by_card[k].mem[s * shard_words:(s + 1) * shard_words]
                    self.assertTrue(np.array_equal(got, orig[s]), f'allgather mismatch card {k} shard {s}')

    def test_scatter(self):
        """scatter_duplex: two rounds (7.5 and 2.5 MiB) bring part D of the plane of card i to column i of card D."""
        from rapidtt.v41 import chunk_edges, parallel

        # Use scaled M=128 rows (width=5120 B -> shard=640 KiB=320 pages, half=160 pages; exact multiple of 64!)
        M = 128
        width = 5120
        S_bytes = M * width          # 655,360 B = 320 pages
        total_pages = 4 * (S_bytes // 2048)  # 1280 pages (% 64 == 0)
        rng = np.random.default_rng(402)
        orig = {}
        qs_by_rank = {}
        outs_by_card = {}
        ops_by_rank = {0: [], 1: []}  # ordered stream of ('copy', ...) or ('wire', loc, xrs)

        for r in (0, 1):
            qs, planes, outs = [], [], []
            for c in (0, 1):
                k = 2 * r + c
                mid = _FakeBuf(c, 4 * total_pages, 512, 2048)  # ample zpf.mid scratch
                q = NS(rank=r, card=c, locals={'scratch.mid': mid}, tt=NS(uint32='u32'))
                pl = _FakeBuf(c, total_pages, 512, 2048)
                for dst in range(4):
                    arr = rng.integers(1, 0x7FFFFFFF, size=(M, width // 4), dtype=np.uint32)
                    orig[k, dst] = arr
                    pl.mem[dst * (S_bytes // 4):(dst + 1) * (S_bytes // 4)] = arr.reshape(-1)
                out = _FakeBuf(c, M, 5120, 20480)
                qs.append(q); planes.append(pl); outs.append(out)
                outs_by_card[k] = out
            qs_by_rank[r] = (qs, planes, outs)

        for r in (0, 1):
            qs, planes, outs = qs_by_rank[r]
            edges = chunk_edges.Edges.__new__(chunk_edges.Edges)
            edges.rank = r

            def fake_copy(q, src, dst, *, src_rows=None, dst_rows=None, width=2048, count=None):
                ops_by_rank[q.rank].append(('copy', 2 * q.rank + q.card, src, dst, src_rows, dst_rows, width, count))

            def fake_dloc(self_, g, out_p, in_p, *, defer):
                self.assertTrue(defer)
                return ('loc', 2 * g.rank + g.card, out_p, in_p)

            def fake_dxrs(self_, g, out_p, in_p, *, pipe):
                ops_by_rank[g.rank].append(('wire', pipe, ('xrs', 2 * g.rank + g.card, out_p, in_p)))

            with patch.object(parallel, 'copy', fake_copy), \
                 patch.object(chunk_edges.Edges, 'duplex_local', fake_dloc), \
                 patch.object(chunk_edges.Edges, 'duplex', fake_dxrs):
                edges.scatter_duplex(qs, planes, outs)

        def run_copy(src, dst, src_rows, dst_rows, w, cnt):
            s = _slice_view(src).view(np.uint8)
            d = _slice_view(dst).view(np.uint8)
            if src_rows is None and dst_rows is None:
                d[:cnt] = s[:cnt]
            elif src_rows is None and dst_rows is not None:
                nrows = cnt // w
                dp = dst.buffer_page_size()
                for row in range(nrows):
                    d[row * dp + dst_rows:row * dp + dst_rows + w] = s[row * w:(row + 1) * w]
            else:
                raise AssertionError('unexpected copy mode')

        # Split recorded ops into pre-copy, wire round 1, wire round 2, post-copy
        w0 = [i for i, op in enumerate(ops_by_rank[0]) if op[0] == 'wire']
        w1 = [i for i, op in enumerate(ops_by_rank[1]) if op[0] == 'wire']
        self.assertEqual(len(w0), 4)  # 2 rounds x 2 cards
        self.assertEqual(len(w1), 4)

        # Pre-wire copies
        for r, widx in ((0, w0), (1, w1)):
            for op in ops_by_rank[r][:widx[0]]:
                self.assertEqual(op[0], 'copy')
                run_copy(*op[2:])

        # Replay 2 wire rounds synchronously (verify balanced 3*H and 1*H sizes!)
        H_words = (S_bytes // 2) // 4
        for rd, expect_mult in ((0, 3), (1, 1)):
            evs = [ops_by_rank[0][w0[2 * rd]], ops_by_rank[0][w0[2 * rd + 1]],
                   ops_by_rank[1][w1[2 * rd]], ops_by_rank[1][w1[2 * rd + 1]]]
            loc_tx = {}; xrs_tx = {}
            for _, (_, me_l, out_l, in_l), (_, me_x, out_x, in_x) in evs:
                self.assertEqual(_slice_view(out_l).size, expect_mult * H_words)
                self.assertEqual(_slice_view(out_x).size, expect_mult * H_words)
                loc_tx[me_l] = (_slice_view(out_l).copy(), in_l)
                xrs_tx[me_x] = (_slice_view(out_x).copy(), in_x)
            for me in range(4):
                loc_peer = (me & 2) | (1 - (me & 1))
                xrs_peer = me ^ 2
                _slice_view(loc_tx[me][1])[:] = loc_tx[loc_peer][0]
                _slice_view(xrs_tx[me][1])[:] = xrs_tx[xrs_peer][0]

        # Post-wire copies
        for r, widx in ((0, w0), (1, w1)):
            for op in ops_by_rank[r][widx[-1] + 1:]:
                self.assertEqual(op[0], 'copy')
                run_copy(*op[2:])

        # Verify EVERY card D holds P_i[D] at column quarter i AND planes[c] stayed 100% read-only!
        for d_card in range(4):
            out_mat = outs_by_card[d_card].mem.reshape(M, 5120)
            for src_card in range(4):
                got = out_mat[:, src_card * 1280:(src_card + 1) * 1280]
                self.assertTrue(np.array_equal(got, orig[src_card, d_card]),
                                f'scatter_duplex mismatch dst={d_card} src={src_card}')
        for r in (0, 1):
            _, planes, _ = qs_by_rank[r]
            for c, pl in enumerate(planes):
                k = 2 * r + c
                want_pl = np.concatenate([orig[k, dst].reshape(-1) for dst in range(4)])
                self.assertTrue(np.array_equal(pl.mem, want_pl), f'scatter_duplex mutated input plane card {k}')

    def test_fan(self):
        """Edges.fan in two rounds, from both owners. A program of each round shares the launch of the owner's hub."""
        from rapidtt.v41 import chunk_edges

        rng = np.random.default_rng(403)
        for owner in (0, 1):
            pages = 64
            orig = rng.integers(1, 0x7FFFFFFF, size=pages * 512, dtype=np.uint32)
            bufs = {}
            rounds = {0: [[], []], 1: [[], []]}  # rank -> [round0_legs, round1_legs]

            for r in (0, 1):
                g = NS(rank=r, card=0, tt=NS(uint32='u32'))
                p = NS(rank=r, card=1, tt=NS(uint32='u32'))
                hub = _FakeBuf(0, pages, 512, 2048)
                leaf = _FakeBuf(1, pages, 512, 2048)
                if r == owner:
                    hub.mem[:] = orig
                bufs[2 * r] = hub; bufs[2 * r + 1] = leaf
                edges = chunk_edges.Edges.__new__(chunk_edges.Edges)
                edges.rank = r
                edges.local = {(0, 2048): ('l0_tx', 'l0_rx'), (1, 2048): ('l1_tx', 'l1_rx')}
                edges.host = {(c, s): f'h{c}{s}' for c in (0, 1) for s in (0, 1)}
                card_launches = [0, 0]
                riding = []

                def fake_prog(q, sock, pkt, tx, rx, pipe=None, defer=False, co=None):
                    cid = 2 * q.rank + q.card
                    leg = (cid, tx, rx, pkt)
                    if defer:
                        return leg
                    # Determine round: owner c0/c1 & other c0 do round 0 then round 1; other c1 does only round 1!
                    rd = 1 if (q.rank != owner and q.card == 1) else card_launches[q.card]
                    card_launches[q.card] += 1
                    if co:
                        riding.append((q.rank, q.card, rd, co))
                    if pipe is not None:
                        rounds[q.rank][rd].append(pipe)
                    rounds[q.rank][rd].append(leg)

                with patch.object(chunk_edges, 'program', fake_prog):
                    edges.fan(g, p, owner, hub, leaf, co=('up', 'down') if r == owner else (None, None))
                self.assertEqual(riding, [(owner, 0, 0, 'up'), (owner, 0, 1, 'down')] if r == owner else [])
                # Verify launch count: <= 2 per card (other c1 only 1)!
                self.assertEqual(card_launches, [2, 2] if r == owner else [2, 1])

            for rd in (0, 1):
                legs = rounds[0][rd] + rounds[1][rd]
                txs = {(tx, rx): _slice_view(pkt).copy() for cid, tx, rx, pkt in legs if cid == tx}
                rxs = [(cid, tx, rx, pkt) for cid, tx, rx, pkt in legs if cid == rx]
                self.assertEqual(len(txs), len(rxs))
                for cid, tx, rx, pkt in rxs:
                    self.assertIn((tx, rx), txs)
                    _slice_view(pkt)[:] = txs[tx, rx]

            for k in range(4):
                self.assertTrue(np.array_equal(bufs[k].mem, orig), f'piped fan mismatch owner={owner} card={k}')

    def test_collect(self):
        """Edges.bring and collect: the parts of all cards, or of the leaves only, end on the hub of host 0. The queues of the
        cards run side by side, and a launch ends when the other end of each of its legs has run."""
        from rapidtt.v41 import chunk_edges, parallel
        from rapidtt.v41.chunk_views import Panel

        rows, width = 64, 1024                          # of the columns of one card, in bytes: 32 pages
        pages = rows*width//2048
        rng = np.random.default_rng(404)
        for hubs in (True, False):
            queues, parts, orig, given = [[], [], [], []], {}, {}, {}
            out = _FakeBuf(0, rows, width, 4*width)

            def fake_prog(q, sock, pkt, tx, rx, pipe=None, defer=False, co=None):
                me = 2*q.rank+q.card
                self.assertIn(me, (tx, rx))
                if tx//2 == rx//2:                      # along the host: the pair of sockets from the leaf to the hub
                    self.assertEqual(sock, ('leaf', 'tx' if me == tx else 'rx'))
                else:                                   # from host 1
                    self.assertEqual((sock, tx//2, tx % 2), (('host', q.card, 1), 1, rx % 2))
                leg = (me, tx, rx, pkt)
                if defer:
                    return leg
                queues[me].append([leg] if pipe is None else [pipe, leg])

            def fake_copy(q, src, dst, *, dst_rows, width, count):
                queues[2*q.rank+q.card].append((src, dst, dst_rows, width, count))

            for r in (0, 1):
                qs = [NS(rank=r, card=c, tt=NS(uint32='u32'), locals={'scratch.mid': _FakeBuf(c, 4*pages, 512, 2048)}) for c in (0, 1)]
                mine = []
                for c in (0, 1):
                    k = 2*r+c
                    orig[k] = rng.integers(1, 0x7FFFFFFF, size=(rows, width//4), dtype=np.uint32)
                    whole = _FakeBuf(c, 8*pages, 512, 2048)
                    parts[k] = Panel(whole, 0, 8)
                    _slice_view(parts[k])[:] = orig[k].reshape(-1)
                    mine.append(parts[k] if c or hubs else None)
                edges = chunk_edges.Edges.__new__(chunk_edges.Edges)
                edges.rank = r
                edges.local = {(1, 2048): (('leaf', 'tx'), ('leaf', 'rx'))}
                edges.host = {(c, 1): ('host', c, 1) for c in (0, 1)}
                with patch.object(chunk_edges, 'program', fake_prog), patch.object(parallel, 'copy', fake_copy):
                    if hubs:
                        edges.collect(qs, mine, out)
                    else:
                        given[r] = edges.bring(qs, mine, pages, [q.locals['scratch.mid'] for q in qs])
            self.assertEqual([sum(isinstance(x, list) for x in q) for q in queues], [2, 2, 2, 1])

            left = [[list(x) if isinstance(x, list) else x for x in q] for q in queues]
            while any(left):
                moved = False
                for k in range(4):
                    if left[k] and isinstance(left[k][0], tuple):
                        src, dst, first, w, count = left[k].pop(0)
                        self.assertEqual((k, count), (0, rows*w))
                        _slice_view(dst).view(np.uint8).reshape(rows, -1)[:, first:first+w] = _slice_view(src).view(np.uint8).reshape(rows, w)
                        moved = True
                running = [leg for q in left if q and isinstance(q[0], list) for leg in q[0]]
                for tx, rx in {leg[1:3] for leg in running}:
                    ends = {leg[0]: leg for leg in running if leg[1:3] == (tx, rx)}
                    if len(ends) == 2:
                        _slice_view(ends[rx][3])[:] = _slice_view(ends[tx][3])
                        for k in (tx, rx):
                            left[k][0].remove(ends[k])
                        moved = True
                for q in left:
                    if q and q[0] == []:
                        q.pop(0)
                self.assertTrue(moved, ('nobody can go on', [len(q) for q in left]))

            if hubs:
                np.testing.assert_array_equal(out.mem.reshape(rows, -1), np.concatenate([orig[k] for k in range(4)], 1))
            else:
                self.assertIsNone(given[1])
                near, none, far = given[0]
                self.assertIsNone(none)
                for got, k in (near, 1), (far, 3):
                    np.testing.assert_array_equal(_slice_view(got), orig[k].reshape(-1))
            for k, t in parts.items():                  # what is sent stays as it is
                np.testing.assert_array_equal(_slice_view(t), orig[k].reshape(-1))


if __name__ == '__main__':
    unittest.main()
