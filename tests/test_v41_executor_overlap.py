"""What the host does in a step while the cards work: plans, n-grams, the order of its messages, and the trees of the draft. CPU only.

- PlanCache: a plan that comes in the middle of a request does not push out those that every request needs.
- The logits of the last step go out before the next step is staged, and what is still to be checked waits until the other rank has said
  hello.
- draft_tree: what it makes of the page of the draft model, with ties, -0.0, -FLT_MAX, NaN, inf and an invalid seed.
- Trees with third choices: every tree that the policy builds is valid, and so are its controls and what is accepted of it."""
import json
import struct
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import numpy as np

from rapidtt.v41 import engram, plan_cache, draft_tree
from tests.fake_engine import bare


def _score_key_u32(bits):
    bits = int(bits) & 0xffffffff
    mag = bits & 0x7fffffff
    return (0x7fffffff - mag) if (bits >> 31) else (0x80000000 + mag)


def _normalize_f32_u32(arr_f32):
    u = np.asarray(arr_f32, np.float32).view(np.uint32).copy()
    mag = u & np.uint32(0x7fffffff)
    u[mag == 0] = np.uint32(0)
    u[mag >= np.uint32(0x7f800000)] = np.uint32(0x7f800000)
    return u


def _sim_fused_top3_sync_pack(full_logits, full_bias, seed, vocab=129280):
    """Exact software mirror of v41_draft_markov_compute + v41_draft_markov_choose (TX + RX inline pack)."""
    n0, n1 = 65280, 64000
    steps = full_logits.shape[0]
    ids = np.zeros((1 + 4 * steps) * 32, np.uint32)
    tokens = [int(seed)]

    for r in range(steps):
        # Card 0 (102 x 640) and Card 1 (100 x 640) exact per-window top-3 -> TX top-3.
        card_top3 = []
        for card, (lo, width, parts) in enumerate(((0, n0, 102), (n0, n1, 100))):
            row_sum = (full_logits[r, lo:lo + width].astype(np.float32)
                       + full_bias[r, lo:lo + width].astype(np.float32)).astype(np.float32)
            norm = _normalize_f32_u32(row_sum)
            # Simulate 32-lane x 20-vector window scan + 3x fold/promote per part.
            win_out = []
            for p in range(parts):
                base = lo + p * 640
                w = norm[p * 640:(p + 1) * 640]
                # Order by (score_key desc, global_id asc).
                keys = np.where((w >> 31) != 0, 0x7fffffff - (w & 0x7fffffff), 0x80000000 + (w & 0x7fffffff))
                # Lexsort: primary -keys (desc), secondary local idx (asc).
                order = np.lexsort((np.arange(640), -keys.astype(np.int64)))
                top3 = [(int(w[int(idx)]), base + int(idx)) for idx in order[:3]]
                win_out.append(top3)
            # TX core single-pass top-3 reduction across parts windows.
            b = [(0xff800000, 0xffffffff, 0x007fffff)] * 3
            for top3 in win_out:
                for s, gid in top3:
                    k = _score_key_u32(s)
                    if k > b[0][2] or (k == b[0][2] and gid < b[0][1]):
                        b[2], b[1], b[0] = b[1], b[0], (s, gid, k)
                    elif k > b[1][2] or (k == b[1][2] and gid < b[1][1]):
                        b[2], b[1] = b[1], (s, gid, k)
                    elif k > b[2][2] or (k == b[2][2] and gid < b[2][1]):
                        b[2] = (s, gid, k)
            b = [(s, 0 if k == 0x007fffff else gid) for s, gid, k in b]
            card_top3.append(b)

        (a1_s, a1_id), (a2_s, a2_id), (a3_s, a3_id) = card_top3[0]
        (b1_s, b1_id), (b2_s, b2_id), (b3_s, b3_id) = card_top3[1]
        ka1, kb1 = _score_key_u32(a1_s), _score_key_u32(b1_s)
        if ka1 > kb1 or (ka1 == kb1 and a1_id <= b1_id):
            best_s, best_id = a1_s, a1_id
        else:
            best_s, best_id = b1_s, b1_id
        if best_s == 0x7f800000:
            best_id = 0xffffffff
        elif best_s == 0xff800000:
            best_id = 0

        p2a_s, p2a_id = (a2_s, a2_id) if best_id == a1_id else (a1_s, a1_id)
        p2b_s, p2b_id = (b2_s, b2_id) if best_id == b1_id else (b1_s, b1_id)
        r3_s, r3_id, r3_k = 0xff800000, 0xffffffff, 0x007fffff
        if best_s not in (0x7f800000, 0xff800000):
            kp2a, kp2b = _score_key_u32(p2a_s), _score_key_u32(p2b_s)
            r2_id = p2a_id if (kp2a > kp2b or (kp2a == kp2b and p2a_id <= p2b_id)) else p2b_id
            for s, gid in ((a1_s, a1_id), (a2_s, a2_id), (a3_s, a3_id),
                           (b1_s, b1_id), (b2_s, b2_id), (b3_s, b3_id)):
                if gid == best_id or gid == r2_id:
                    continue
                k = _score_key_u32(s)
                if k > r3_k or (k == r3_k and gid < r3_id):
                    r3_s, r3_id, r3_k = s, gid, k

        base_w = (1 + 4 * r) * 32
        ids[base_w:base_w + 128] = 0
        ids[base_w + 0], ids[base_w + 1] = a1_s, a1_id
        ids[base_w + 2], ids[base_w + 3] = r3_s, r3_id
        ids[base_w + 32], ids[base_w + 33] = b1_s, b1_id
        ids[base_w + 64], ids[base_w + 65] = p2a_s, p2a_id
        ids[base_w + 96], ids[base_w + 97] = p2b_s, p2b_id
        if r + 1 < steps:
            tokens.append(best_id)
        else:
            invalid = tokens[0] >= vocab
            for idx in range(steps):
                tk = tokens[idx + 1] if idx + 1 < steps else best_id
                invalid = invalid or tk >= vocab
                ids[idx] = 0xffffffff if invalid else tk
    return ids


class Plans(unittest.TestCase):
    def test_a_new_plan_in_the_middle_of_a_request(self):
        """A plan of six rows that is new in the second request is taken to cost as much as the one of eight rows and some room: nothing is pushed out for it."""
        trace_total = 256 << 20
        dram_total = 4096 << 20
        used_t = [0, 0]
        used_d = [0, 0]

        class FakePlan:
            def __init__(self, key, t_cost, d_cost):
                self.key = key
                self.batch = key[0]
                self.t_cost = t_cost
                self.d_cost = d_cost
                self.closed = False
                self.commands = NS(segments=[(NS(card=0), 1, None), (NS(card=1), 2, None)])
                for i in (0, 1):
                    used_t[i] += t_cost[i]
                    used_d[i] += d_cost[i]

            def close(self):
                if not self.closed:
                    self.closed = True
                    for i in (0, 1):
                        used_t[i] -= self.t_cost[i]
                        used_d[i] -= self.d_cost[i]

        costs = {
            (8, False): ((16 << 20, 12 << 20), (32 << 20, 24 << 20)),
            (7, False): ((14 << 20, 10 << 20), (28 << 20, 20 << 20)),
            (1, True):  ((8 << 20, 8 << 20), (16 << 20, 16 << 20)),
            (6, True):  ((12 << 20, 10 << 20), (24 << 20, 20 << 20)),
        }

        def mem_view(card, kind):
            tot = trace_total if kind == 0 else dram_total
            u = used_t[card] if kind == 0 else used_d[card]
            return NS(num_banks=8, total_bytes_per_bank=tot // 8,
                      total_bytes_allocated_per_bank=u // 8,
                      largest_contiguous_bytes_free_per_bank=(tot - u) // 8)

        tt = NS(synchronize_device=lambda c: None, get_memory_view=mem_view,
                BufferType=NS(TRACE=0, DRAM=1))
        pc = plan_cache.PlanCache(NS(dev=NS(tt=tt, cards=[0, 1])))
        ex = NS(micro=8)

        def make_step(executor, n, micro, predict):
            t_c, d_c = costs[(n, predict)]
            return FakePlan((n, predict, 'tp4.2048'), t_c, d_c)

        # Two requests, as (rows, with a draft): first (8, no) and (1, yes), which pushes the first one out and says what it costs.
        # Then (8, no) again, (1, yes), which is still there, and (6, yes), which leaves both.
        pc.get(ex, (8, False, 'tp4.2048'), make_step)
        pc.get(ex, (1, True, 'tp4.2048'), make_step)
        self.assertIn((8, False, 'tp4.2048'), pc._charges)
        pc.get(ex, (8, False, 'tp4.2048'), make_step)
        pc.get(ex, (1, True, 'tp4.2048'), make_step)
        p6 = pc.get(ex, (6, True, 'tp4.2048'), make_step)
        # Both are still there.
        self.assertIn((8, False, 'tp4.2048'), pc.plans)
        self.assertIn((1, True, 'tp4.2048'), pc.plans)
        self.assertIn((6, True, 'tp4.2048'), pc.plans)
        self.assertEqual(pc.drops[(1, True, 'tp4.2048')], 0)
        self.assertEqual(pc.drops[(8, False, 'tp4.2048')], 1)
        # (1, yes) is there without a build, and (7, no) leaves all of them.
        pc.get(ex, (1, True, 'tp4.2048'), make_step)
        pc.get(ex, (7, False, 'tp4.2048'), make_step)
        self.assertEqual(len(pc.plans), 4)
        self.assertEqual(sum(pc.builds.values()), 5)
        self.assertEqual(sum(pc.drops.values()), 1)
        self.assertIs(pc.get(ex, (6, True, 'tp4.2048'), make_step), p6)


class Order(unittest.TestCase):
    def test_rows_in_the_ram_of_the_host(self):
        self.assertEqual(engram._HOST_ROWS, 262144)

    def test_logits_and_check_beside_the_stage(self):
        """The logits of the last step go out before the next one is staged. The read of the check is queued between this rank's hello (42) and that of the other one."""
        events = []

        class FakeLink:
            step = 0
            def send(self, kind, tag, n, data):
                events.append(('send', tag))
            def recv(self, kind, tag, n, sz):
                events.append(('recv', tag))
                return self._last_sig

        class FakePlan:
            drafted = True

            def stage(self, ex, histories, positions, slots):
                events.append(('stage', len(positions)))
            def execute(self, ex, full):
                events.append(('execute', full))
                return np.zeros((1, 4), np.float32)

        plan = FakePlan()
        link = FakeLink()
        orig_send = link.send
        def capture_send(kind, tag, n, data):
            link._last_sig = data
            orig_send(kind, tag, n, data)
        link.send = capture_send

        plans = NS(plans={(6, True): plan}, get=lambda *a: (events.append(('plans.get', a[1])), plan)[1])
        ex = bare(link, plans)
        ex.verify = NS(enqueue=lambda: events.append(('verify.enqueue',)))

        class _Seq:
            def __init__(self):
                self.tokens = []
                self.failed = False

        seq = _Seq()
        ex.slots[seq] = 0

        ex._pending_gather = NS(submit=lambda: events.append(('flush_logits',)))
        ex.run([seq], [[1, 2, 3, 4, 5, 6]], True)
        self.assertLess(events.index(('flush_logits',)), events.index(('stage', 6)))
        self.assertLess(events.index(('send', 42)), events.index(('verify.enqueue',)))
        self.assertLess(events.index(('verify.enqueue',)), events.index(('recv', 42)))
        self.assertLess(events.index(('recv', 42)), events.index(('execute', False)))


class PageOfTheDraft(unittest.TestCase):
    def test_the_best_three(self):
        """The best three of 32 hard pages, bit for bit, and that an invalid page is said."""
        rng = np.random.default_rng(2026)
        vocab = 129280
        for trial in range(32):
            logits = rng.standard_normal((5, vocab)).astype(np.float32) * np.float32(3.0)
            bias = rng.standard_normal((5, vocab)).astype(np.float32) * np.float32(1.5)
            seed = int(rng.integers(2, vocab))
            if trial % 8 == 1:
                # Cross-card exact 3-way tie at max!
                logits.fill(-5.0); bias.fill(0.0)
                for r in range(5):
                    logits[r, [65279, 65280, 129279]] = 10.0
            elif trial % 8 == 2:
                # 3-way tie inside the exact same SFPU lane (stride 64 in window 0)!
                logits.fill(-5.0); bias.fill(0.0)
                for r in range(5):
                    logits[r, [0, 64, 128, 192]] = 7.5
            elif trial % 8 == 3:
                # All -0.0 + 0.0 -> normalized +0.0 -> lowest IDs 0, 1, 2.
                logits.fill(-0.0); bias.fill(0.0)
            elif trial % 8 == 4:
                # Extreme finite negatives (-FLT_MAX / 4).
                logits.fill(np.float32(-1e38)); bias.fill(np.float32(-1e38))
                for r in range(5):
                    logits[r, [100, 70000, 70064]] = np.float32(-1e30)
            elif trial % 8 == 5:
                # Poison NaN / -Inf on step 2 (monotonic invalid propagation for steps 2, 3, 4!).
                logits[2, int(rng.integers(vocab))] = np.nan
                logits[3, int(rng.integers(vocab))] = -np.inf
            elif trial % 8 == 6:
                # Invalid seed >= VOCAB -> all 5 proposals must be 0xffffffff!
                seed = vocab + 7
            elif trial % 8 == 7:
                # Coarse quantized logits -> dense ties across both cards.
                logits = np.round(logits * 2) / 2
                bias = np.round(bias * 2) / 2

            ids = _sim_fused_top3_sync_pack(logits, bias, seed, vocab)
            p2, r2, m2 = draft_tree.parse_pairs(ids)
            p3, r3, m3, t3, m3_2 = draft_tree.parse_pairs_top3(ids)
            self.assertEqual(p2, p3)
            self.assertEqual(r2, r3)
            for j in range(5):
                if np.isnan(m2[j]):
                    self.assertTrue(np.isnan(m3[j]))
                else:
                    self.assertEqual(m2[j], m3[j])

            # Reference across full 129280 vocab.
            invalid = seed >= vocab
            for r in range(5):
                tot = (logits[r] + bias[r]).astype(np.float32)
                norm = _normalize_f32_u32(tot)
                keys = np.where((norm >> 31) != 0, 0x7fffffff - (norm & 0x7fffffff), 0x80000000 + (norm & 0x7fffffff))
                order = np.lexsort((np.arange(vocab), -keys.astype(np.int64)))
                w0, w1, w2 = int(order[0]), int(order[1]), int(order[2])
                poison = int(norm[w0]) == 0x7f800000
                tok = 0xffffffff if poison else w0
                invalid = invalid or tok >= vocab
                expected_prop = 0xffffffff if invalid else tok
                self.assertEqual(p3[r], expected_prop, (trial, r))
                if not invalid and not poison:
                    f0 = struct.unpack('<f', struct.pack('<I', int(norm[w0])))[0]
                    f1 = struct.unpack('<f', struct.pack('<I', int(norm[w1])))[0]
                    f2 = struct.unpack('<f', struct.pack('<I', int(norm[w2])))[0]
                    self.assertEqual(r3[r], w1, (trial, r))
                    self.assertEqual(m3[r], f0 - f1, (trial, r))
                    self.assertEqual(t3[r], w2, (trial, r))
                    self.assertEqual(m3_2[r], f0 - f2, (trial, r))
                else:
                    self.assertEqual(r3[r], -1, (trial, r))
                    self.assertEqual(t3[r], -1, (trial, r))


class Trees(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        policy_path = Path(__file__).resolve().parent.parent / 'config' / 'draft_tree_policy.json'
        cls.model = json.loads(policy_path.read_bytes())['model']

    def test_without_third_choices(self):
        self.assertTrue(draft_tree.TOP3)
        props = [10, 20, 30, 40, 50]
        runners = [11, 21, 31, 41, 51]
        margins = [0.2, 0.3, 0.4, 0.5, 0.6]
        c_plain = draft_tree.build(self.model, 100, props, runners, margins)
        c_none = draft_tree.build(self.model, 100, props, runners, margins, thirds=None, margins2=None)
        self.assertEqual(c_plain, c_none)

    @mock.patch.object(draft_tree, 'PRICE', 0)
    def test_random_trees(self):
        """300 trees at random positions and at the ends of panels: valid, with third choices, and with the right controls. Rows that cost nothing make the most leaves."""
        rng = np.random.default_rng(1214)
        rank2_placed = 0
        for trial in range(300):
            start = int(rng.choice([10, 100, 500, 2000, 16384, 16400, 16404, 32768]))
            props = rng.integers(2, 129280, size=5).tolist()
            runners = rng.integers(2, 129280, size=5).tolist()
            thirds = rng.integers(2, 129280, size=5).tolist()
            # Narrow margins, for which the policy takes third choices.
            m1 = rng.uniform(0.01, 1.5, size=5)
            m2 = m1 + rng.uniform(0.01, 1.0, size=5)
            if trial % 10 == 0:
                m1 = rng.uniform(0.01, 0.15, size=5)
                m2 = m1 + rng.uniform(0.01, 0.15, size=5)
            if trial % 15 == 1:
                thirds[1] = runners[1]  # duplicate must be ignored
            if trial % 15 == 2:
                thirds[0] = draft_tree.EOS  # EOS must be ignored
            comb = draft_tree.build(self.model, start, props, runners, m1.tolist(),
                                   thirds=thirds, margins2=m2.tolist())
            comb.check()
            # Round-trip words().
            self.assertEqual(draft_tree.Comb.from_words(comb.words()), comb)
            # A leaf is the second or the third choice of its depth, each once, or it repeats the row of the chain there.
            others = [(d, t) for _, d, t in comb.leaves if t not in comb.chain[d-1:d]]
            self.assertEqual(len(set(others)), len(others))
            for d, t in others:
                self.assertIn(t, (runners[d - 1], thirds[d - 1]))
                if t == thirds[d - 1] != runners[d - 1]:
                    rank2_placed += 1
                    # Verify accept() matches rank-2 leaf cleanly!
                    ids = list(comb.chain) + [thirds[d - 1]] + [999] * 6
                    if d - 1 < len(comb.chain):
                        ids[d - 1] = thirds[d - 1]
                    n_acc, rows, hit = comb.accept(ids[:6])
                    self.assertEqual(n_acc, d + 1)
                    self.assertEqual(hit[1:], (d, thirds[d - 1]))
            # Verify controls() and check_controls() pass (including BLOCK8 boundaries!).
            if draft_tree.allowed(start):
                ctrl = draft_tree.controls(start, comb, 0, 1 << 20)
                lpos = draft_tree.check_controls(ctrl, 1 << 20)
                self.assertEqual(len(lpos), 6)
        self.assertGreater(rank2_placed, 20, 'expected rank-2 leaves to be placed on tight-margin trials')

    def test_wrong_third_choices(self):
        out = np.zeros((1 + 4 * 5) * 32, np.uint32)
        for j in range(5):
            out[j] = 10 + j
            base = (1 + 4 * j) * 32
            # s0 = -1.0 (id=10+j), s1 = -2.0 (id=100+j), words 2..3 left 0 (+0.0 > -1.0 -> must be rejected!).
            s0 = struct.unpack('<I', struct.pack('<f', -1.0))[0]
            s1 = struct.unpack('<I', struct.pack('<f', -2.0))[0]
            out[base + 0], out[base + 1] = s0, 10 + j
            out[base + 32], out[base + 33] = s1, 100 + j
            out[base + 64], out[base + 65] = s1, 100 + j
            out[base + 96], out[base + 97] = 0xff800000, 0xffffffff
        props, runners, margins, thirds, margins2 = draft_tree.parse_pairs_top3(out)
        self.assertEqual(props, [10, 11, 12, 13, 14])
        self.assertEqual(runners, [100, 101, 102, 103, 104])
        self.assertEqual(thirds, [-1, -1, -1, -1, -1])
        self.assertTrue(all(np.isnan(x) for x in margins2))


if __name__ == '__main__':
    unittest.main()
