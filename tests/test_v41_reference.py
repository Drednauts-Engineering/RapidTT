import io
import itertools
import json
import socket
import unittest
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np

from rapidtt.link import IDS, Alone, Link
from rapidtt.run import main, reference, session
from rapidtt.v41.reference_attention import Cache, Pages, best, candidates, rotary
from rapidtt.v41.reference_experts import ParallelExperts, route
from rapidtt.v41.reference_model import Model, Sequence
from tests.fake_engine import no_cards


class Stub:
    store = SimpleNamespace(online=False)

    def __init__(self):
        self.calls = []

    def linear(self, name, x):
        if name.endswith('gate_inp.weight'):
            out = np.zeros((len(x), 384), np.float32)
            out[0, :12:2] = 4   # all local
            out[1, 1:12:2] = 3  # all remote
            out[2, :6] = 2      # reuse across rows
            return out
        return x

    def expert(self, layer, eid, x, coeff):
        self.calls.append((eid, len(x)))
        return x * (1+eid/100) * coeff[:, None]

    def weight(self, name):
        return np.zeros(384, np.float32)


class ParallelTests(unittest.TestCase):
    def test_session_input(self):
        source = io.BytesIO(b'{"ids":[[0]],"tokens":3}\n{"ids":[[0,5],[0,3465]]}\n\n')
        link = SimpleNamespace(source=source)
        with patch('sys.stderr', io.StringIO()):
            self.assertEqual(list(session(link, 2)), [([[0]], 3), ([[0, 5], [0, 3465]], 2)])
            for bad in (b'{"ids":[0]}', b'{"ids":[[-1]]}', b'{"ids":[[129280]]}',
                        b'{"ids":[[0]],"prompt":"x"}', b'{"tokens":1}', b'{"ids":[[0]],"tokens":true}'):
                link.source = io.BytesIO(bad+b'\n')
                with self.assertRaises(ValueError):
                    next(session(link, 1))

    def test_routing(self):
        bias = np.zeros(384, np.float32)
        bias[383] = 1
        ids, weights = route(np.zeros((1, 384), np.float32), bias)
        np.testing.assert_array_equal(ids, [[0, 1, 2, 3, 4, 383]])
        np.testing.assert_allclose(weights, .25)
        experts = ParallelExperts(Stub())
        self.addCleanup(experts.close)
        empty = experts.run(0, np.ones((1, 5120)), ids*0, weights, 1)
        self.assertEqual(empty.shape, (0, 5120))

    def test_routing_boundary_ties(self):
        logits = np.zeros((3, 384), np.float32)
        logits[0, [9, 12, 41, 319, 380]] = 2
        logits[0, [48, 82, 250, 301]] = 4
        logits[1, 383] = 8
        bias = np.zeros(384, np.float32)
        bias[360] = 10
        ids, coeff = route(logits, bias)
        np.testing.assert_array_equal(ids, [[9, 48, 82, 250, 301, 360],
                                            [0, 1, 2, 3, 360, 383],
                                            [0, 1, 2, 3, 4, 360]])
        scores = np.sqrt(np.logaddexp(np.float32(0), logits))
        raw = np.take_along_axis(scores, ids, axis=1)
        np.testing.assert_array_equal(coeff, 1.5 * raw / (raw.sum(axis=1, keepdims=True) + 1e-20))

    def test_pair(self):
        self._test_pair(False)

    def test_pair_reduced(self):
        self._test_pair(True)

    def test_pair_reduced_half(self):
        self._test_pair(True, True)

    def _test_pair(self, reduce, half=False):
        x = np.random.default_rng(42).normal(size=(3, 5120)).astype('f')
        with ExitStack() as stack:
            links = []
            for i, sock in enumerate(socket.socketpair()):
                stack.enter_context(sock)
                sock.settimeout(5)
                stream = stack.enter_context(sock.makefile('rwb'))
                links.append(Link(i, stream, stream, reduce, half))
            pool = stack.enter_context(ThreadPoolExecutor(1))
            ref = ParallelExperts(Stub())
            stack.callback(ref.close)
            expected, ids = ref(3, x)
            for i in range(2):
                src, dst = links[i], links[1-i]
                parallel = ParallelExperts(Stub(), src)
                stack.callback(parallel.close)
                remote = ParallelExperts(Stub())
                stack.callback(remote.close)
                hello = pool.submit(dst.hello, [[0]]*3, 2, False)
                src.hello([[0]]*3, 2, False)
                hello.result()
                profile, peer = {}, {'peers': []}
                done = pool.submit(dst.serve, remote, 3, 3, peer)
                actual, chosen = parallel(3, x, profile)
                done.result()
                self.assertGreater(profile['local'], 0)
                self.assertGreaterEqual(profile['wait'], 0)
                self.assertGreaterEqual(profile['rpc'], peer['peers'][0]['service'])
                self.assertEqual(peer['peers'][0]['layer'], 3)
                np.testing.assert_array_equal(ids, chosen)
                if half:
                    self.assertLess(np.linalg.norm(expected-actual)/np.linalg.norm(expected),.001)
                elif reduce:
                    np.testing.assert_allclose(expected, actual, rtol=1e-6, atol=1e-6)
                else:
                    np.testing.assert_array_equal(expected, actual)
                self.assertEqual(src.sent, dst.received)
                self.assertEqual(dst.sent, src.received)
                self.assertTrue(all(k % 2 == dst.rank for k, _ in remote.device.calls))
                self.assertEqual(len(remote.device.calls), 6)
                self.assertEqual(sum(n == 2 for _, n in remote.device.calls), 3)
            h = np.tile(x[:, None], (1, 4, 1))
            job = pool.submit(links[0].send_state, h, x[:, :4])
            got, pre = links[1].recv_state(3)
            job.result()
            np.testing.assert_array_equal(got, h)
            np.testing.assert_array_equal(pre, x[:, :4])
            hello = pool.submit(links[1].hello, [[0]], 2, True)
            with self.assertRaises(ValueError):
                links[0].hello([[0]], 2, False)
            with self.assertRaises(ValueError):
                hello.result()

    def test_reject_wrong_step_and_short_read(self):
        stream = io.BytesIO()
        link = Link(0, stream, stream)
        link.send(IDS, 40, 1, bytes(4))
        stream.seek(0)
        link.step += 1
        with self.assertRaises(ValueError):
            link.recv(IDS, 40, 1, 4)
        with self.assertRaises(EOFError):
            link.read(8)

    def test_what_both_ranks_say(self):
        with ExitStack() as stack, ThreadPoolExecutor(2) as pool:
            links = []
            for rank, sock in enumerate(socket.socketpair()):
                stack.enter_context(sock)
                sock.settimeout(5)
                links.append(Link(rank, sock.makefile('rb'), sock.makefile('wb')))
            for mine in (b'same', b'same'), (b'zero', b'one.'):
                self.assertEqual(list(pool.map(lambda link, words: link.both(58, 1, words), links, mine)), [mine, mine])
            list(pool.map(lambda link: link.agree(50, bytes(32), 'different'), links))
            jobs = [pool.submit(link.agree, 50, bytes([link.rank]*32), 'different') for link in links]
            for job in jobs:
                with self.assertRaisesRegex(RuntimeError, 'different'):
                    job.result()

    def test_alone(self):
        link = Alone()
        link.send(IDS, 40, 1, bytes(4))
        link.pass_on(b'a request')
        link.agree(50, bytes(32), 'different')
        link.hello([[0]], 2, False)
        self.assertEqual((link.rank, link.sent, link.both(58, 1, b'mine')), (0, 0, (b'mine',)))
        with self.assertRaisesRegex(RuntimeError, 'only rank'):
            link.recv(IDS, 40, 1, 4)


class GraphCLITests(unittest.TestCase):
    def test_incompatible_options(self):
        for extra in (['--dspark', '--hint', '7'], ['--dspark', '--lookahead', '6'], ['--dspark', '--lookahead', '0'],
                      ['--hint', '7'], ['--reduce-ep'], ['--ced-tail'],
                      ['--trace'], ['--profile'], ['--lookahe', '1'], ['--graph-context', '1048576'], ['weights'],
                      ['--dspark', 'dspark']):
            with self.subTest(extra=extra), no_cards('--rank', '1', '--graph', *extra) as mock:
                with self.assertRaises(SystemExit) as error:
                    main()
                self.assertEqual(error.exception.code, 2)
                mock.link.assert_not_called()

    def test_options_of_the_cards_need_them(self):
        for argv in (['--graph'], ['--dspark'], ['--verify-logits'], ['--save-routes', 'x.npz'], ['--record-programs']):
            with self.subTest(argv=argv), no_cards(*argv) as mock:
                with self.assertRaises(SystemExit) as error:
                    main()
                self.assertEqual(error.exception.code, 2)
                mock.link.assert_not_called()

    def test_an_unhinted_draft(self):
        for rank, extra, width in ((1, [], 5), (0, ['--lookahead', '2'], 2)):
            with (self.subTest(rank=rank), no_cards('--rank', str(rank), '--graph', '--dspark', *extra) as mock,
                  patch('rapidtt.run.time.monotonic', side_effect=itertools.count(10, 6)),
                  patch('rapidtt.run.generate', return_value=[([0], [2], None, 1)]) as steps):
                main()
                if rank:
                    self.assertEqual(json.loads(mock.out.getvalue())['ttft_seconds'], 6)
                else:
                    self.assertEqual(mock.out.getvalue(), '')
                self.assertIs(mock.engine.call_args.kwargs['draft'], True)
                self.assertEqual(steps.call_args.args[-3:], (width, [], True))

    def test_a_line_per_token_on_the_rank_that_samples(self):
        for rank, lines in (('0', []), ('1', [[2], [1]])):
            with (self.subTest(rank=rank), no_cards('--rank', rank, '--graph', '--ids', '0,4', '--tokens', '2') as mock,
                  patch('rapidtt.run.generate', return_value=[([0], [2], None, 1), ([0], [1], None, 1)]) as steps):
                main()
                self.assertEqual(steps.call_args.args[1:3], ([[0, 4]], 2))
                self.assertEqual([json.loads(line)['ids'] for line in mock.out.getvalue().splitlines()], lines)


class HistoryTests(unittest.TestCase):
    def test_partial_blocks_and_ties(self):
        scores = np.zeros(1048575, np.float32)
        scores[900000] = 1
        chosen = candidates(scores)
        self.assertEqual(len(chosen), 2048*8-1)
        self.assertEqual(chosen[-1], 1048574)
        self.assertIn(900000, chosen)
        np.testing.assert_array_equal(best(scores, 3), [0, 1, 900000])

    def test_pages(self):
        pages = Pages()
        for i in range(514):
            pages.append(i, -i)
        ids = [513, 0, 256, 256, 255, 511]
        np.testing.assert_array_equal(pages.gather(ids, slice(512))[:, -1], ids)
        q, w = -np.ones((32, 128), np.float32), np.ones(32, np.float32)
        np.testing.assert_array_equal(pages.scores(q, w)[ids], pages.scores(q, w, ids))
        for invisible in (-1, 514):
            with self.assertRaises(IndexError):
                pages.gather([invisible], slice(512))

    def test_rotary(self):
        x = np.arange(512, dtype=np.float32)
        for compressed in (True, False):
            y = rotary(x, 1048575, compressed)
            np.testing.assert_array_equal(y[:-64], x[:-64])
            np.testing.assert_allclose(rotary(y, 1048575, compressed, True), x, rtol=1e-6)

    def test_compression(self):
        class Fake:
            def weight(self, name):
                return 1

            def linear(self, name, x):
                return x[:128] if 'indexer' in name else x
        cache, x = Cache(), np.ones(512, np.float32)
        for pos in range(4):
            for layer in (2, 20):
                cache.compress(Fake(), layer, x, pos)
            self.assertEqual(cache.global_kv[2].count, (pos+1)//2)
            self.assertEqual(cache.global_kv[20].count, pos+1)

    def test_state_guards(self):
        model = Model(None)
        self.addCleanup(model.close)
        s = Sequence()
        with self.assertRaises(ValueError):
            model.step([s, s], [0, 1])
        with self.assertRaises(ValueError):
            model.step([s], [129280])
        with self.assertRaises(ValueError):
            model.step([s], [0], kv_only=True)
        s.tokens = range(1048576)
        with self.assertRaises(ValueError):
            model.step([s], [0])
        for prompts in ([[1], [1, 2]], [range(1048576)], [[]]):
            with self.assertRaises(ValueError):
                next(reference(model, prompts, 1))

    def test_ced_tail_and_eos(self):
        calls = []

        def step(seqs, tokens, trace, logits=True, kv_only=False):
            calls.append((len(seqs), kv_only))
            return np.eye(3, dtype=np.float32)[[1, 2][:len(seqs)]]

        model = SimpleNamespace(link=None, step=step, profiles=None)
        out = list(reference(model, [[0]*2561, [0]*2561], 3, ced=True))
        self.assertEqual(calls[:2], [(1, True), (1, False)])
        self.assertEqual(calls[-2], (2, False))
        self.assertEqual(sum(skip for n, skip in calls), 1)
        self.assertEqual(calls[-1], (1, False))
        self.assertEqual([active for active, *_ in out], [[0, 1], [1]])
