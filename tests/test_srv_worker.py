"""Two-rank request protocol: cancellation at block / prefill boundaries keeps both ranks in lockstep."""
from contextlib import contextmanager
import hashlib
import io
import json
import os
import socket
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np

from rapidtt import run, serve_worker
from rapidtt.images import FIRST, Grid
from rapidtt.link import HELLO, Link
from rapidtt.serve_teardown import RELEASE
from rapidtt.v41 import kv_plan, executor
from rapidtt.v41.batch_plans import DRAFTED, BatchPlanCache
from rapidtt.worker_proto import (SHUTDOWN, ControlSource, ProtocolError, encode_request, pack_decision, read_request,
                                  unpack_decision)
from tests.fake_engine import layout
from tests.srv_ranks import Ranks

SAMPLED = {'temperature': 0.8, 'seed': 5}


def prompt(n, seed=0):
    rng = np.random.default_rng(seed)
    return [0] + rng.integers(100, 120000, n - 1).tolist()


class Lockstep(unittest.TestCase):
    def assert_in_sync(self, ranks):
        self.assertEqual(ranks.resident(0), ranks.resident(1))
        self.assertEqual(ranks.r[0].driver.counter, ranks.r[1].driver.counter)
        self.assertEqual(ranks.r[0].link.step, ranks.r[1].link.step)
        self.assertFalse(any(r.error for r in ranks.r))

    def cancel_mid_generation(self, mode):
        ranks = Ranks(ngram_ahead=32, eos=False, step_delay=0.003)
        try:
            before = ranks.readies()
            ranks.send({'op': 'generate', 'id': 'long', 'max_tokens': 5000, 'mode': mode,
                        **({'sampling': SAMPLED} if mode == 'sample' else {})}, prompt(200))
            self.assertTrue(ranks.wait_for(lambda: len(ranks.tokens('long')) >= 20))
            ranks.stop('long')
            done = ranks.wait('long')
            ranks.barrier(before)
            self.assertEqual(done['finish'], 'cancelled')
            self.assertLess(done['n'], 5000)
            self.assertEqual(done['n'], len(ranks.tokens('long')))
            self.assert_in_sync(ranks)
            # The next request completes normally and reuses the surviving prefix.
            res, hw = ranks.resident(1)
            nxt, toks = ranks.generate('next', res + [7, 8, 9], 12, mode, SAMPLED if mode == 'sample' else None)
            self.assertEqual((nxt['ev'], nxt['finish'], nxt['reason']), ('done', 'length', 'extend'))
            self.assertEqual(len(toks), 12)
            self.assert_in_sync(ranks)
        finally:
            ranks.close()

    def test_cancel_mid_generation_greedy(self):
        self.cancel_mid_generation('greedy')

    def test_cancel_mid_generation_sampled(self):
        self.cancel_mid_generation('sample')

    def test_cancel_during_prefill(self):
        ranks = Ranks(ngram_ahead=32, step_delay=0.01)
        try:
            long = prompt(1500, 1)
            before = ranks.readies()
            ranks.send({'op': 'generate', 'id': 'pf', 'max_tokens': 10, 'mode': 'greedy'}, long)
            self.assertTrue(ranks.wait_for(lambda: any(e['ev'] == 'start' for e in ranks.events('pf'))))
            ranks.stop('pf')
            done = ranks.wait('pf')
            ranks.barrier(before)
            self.assertEqual((done['finish'], done['n']), ('cancelled', 0))
            res, hw = ranks.resident(1)
            self.assertGreater(len(res), 0)
            self.assertLess(len(res), len(long) - 1)
            self.assertEqual(res, long[:len(res)])
            self.assert_in_sync(ranks)
            # A retry of the same prompt continues from what was already prefilled.
            again, toks = ranks.generate('retry', long, 10)
            self.assertEqual((again['finish'], again['cached'], again['reason']), ('length', len(res), 'extend'))
            self.assert_in_sync(ranks)
        finally:
            ranks.close()

    def test_stop_before_start_and_unknown_stops(self):
        ranks = Ranks()
        try:
            ranks.stop('early')
            ranks.stop('somebody-else')
            done, toks = ranks.generate('early', prompt(50), 30)
            self.assertEqual(done['finish'], 'cancelled')
            self.assertLessEqual(done['n'], 6)        # at most the first verified block
            done, toks = ranks.generate('normal', prompt(50, 2), 10)
            self.assertEqual(done['finish'], 'length')
            self.assert_in_sync(ranks)
        finally:
            ranks.close()

    def test_validation_errors_do_not_touch_the_engine(self):
        ranks = Ranks()
        try:
            steps = ranks.r[0].link.step
            for rid, header, ids in (('z', {'max_tokens': 0}, [0, 5]),
                                     ('big', {'max_tokens': 1 << 20}, [0, 5]),
                                     ('mode', {'max_tokens': 3, 'mode': 'beam'}, [0, 5]),
                                     ('g', {'max_tokens': 3, 'mode': 'greedy', 'sampling': {'temperature': 0.7}}, [0, 5]),
                                     ('empty', {'max_tokens': 3}, []),
                                     ('bad id!', {'max_tokens': 3}, [0, 5])):
                ranks.send({'op': 'generate', 'id': rid, **header}, ids)
            self.assertTrue(ranks.wait_for(lambda: len([e for e in ranks.events() if e['ev'] == 'error']) == 6))
            self.assertTrue(all(not e['fatal'] for e in ranks.events() if e['ev'] == 'error'))
            self.assertEqual(ranks.r[0].link.step, steps)
            ranks.barrier([6, 6])               # rank 0 can be behind: generate() waits for the next READY of each
            done, _ = ranks.generate('ok', prompt(30), 5)
            self.assertEqual(done['finish'], 'length')
            self.assert_in_sync(ranks)
        finally:
            ranks.close()

    def test_stop_token_ids(self):
        ranks = Ranks(eos=False)
        try:
            ids = prompt(80, 3)
            done, toks = ranks.generate('free', ids, 30)
            target = toks[7]
            cut = toks[:toks.index(target) + 1]
            for mode, sampling in (('greedy', {'temperature': 0, 'stop_token_ids': [target]}),
                                   ('sample', {'temperature': 0, 'stop_token_ids': [target], 'logprobs': True})):
                done, got = ranks.generate(f's-{mode}', ids, 30, mode, sampling)
                self.assertEqual((done['finish'], got), ('stop', cut), mode)
                self.assertEqual(done['n'], len(cut))
            self.assert_in_sync(ranks)
        finally:
            ranks.close()

    def test_ignore_eos(self):
        ranks = Ranks()
        try:
            for seed in range(50):
                ids = prompt(60, seed)
                done, toks = ranks.generate(f'free{seed}', ids, 150)
                if done['finish'] == 'eos':
                    break
            self.assertEqual(done['finish'], 'eos')
            done, got = ranks.generate('through', ids, len(toks) + 20, 'sample', {'temperature': 0, 'ignore_eos': True})
            self.assertEqual((done['finish'], len(got)), ('length', len(toks) + 20))
            self.assertEqual(got[:len(toks)], toks)
            self.assert_in_sync(ranks)
        finally:
            ranks.close()

    def test_rank_disagreement_is_fatal_on_both_ranks(self):
        ranks = Ranks()
        try:
            ranks.send({'op': 'generate', 'id': 'split', 'max_tokens': 4}, None, prompts=[[0, 1, 2], [0, 1, 3]])
            self.assertTrue(ranks.wait_for(lambda: all(r.error for r in ranks.r), 30))
            self.assertTrue(all(isinstance(r.error, RuntimeError) for r in ranks.r))
        finally:
            ranks.close()

    def test_reset_and_shutdown(self):
        ranks = Ranks()
        try:
            ranks.generate('a', prompt(40), 4)
            before = ranks.readies()
            ranks.send({'op': 'reset'}, [])
            ranks.barrier(before)
            self.assertEqual(ranks.resident(0), ([], 0))
            done, _ = ranks.generate('b', prompt(40), 4)
            self.assertEqual(done['reason'], 'empty')
            ranks.send({'op': 'shutdown'}, [])
            for r in ranks.r:
                r.thread.join(10)
                self.assertFalse(r.thread.is_alive())
        finally:
            ranks.close()


class LoopLink:
    """Single-process stand-in for the engine link: every recv returns the last frame sent (the peer agrees)."""
    agree = Link.agree

    def __init__(self, rank, source):
        self.rank, self.source, self.frames, self.last = rank, source, [], b''

    def send(self, kind, layer, count, *bufs):
        self.last = b''.join(bytes(b) for b in bufs)
        self.frames.append(('send', kind, layer))

    def recv(self, kind, layer, count, size, minimum=None):
        self.frames.append(('recv', kind, layer))
        return memoryview(self.last)

    def drained(self):
        pass


class EntryPoint(unittest.TestCase):
    """serve_worker.main: what it asks run.engine() for, and what it does with that engine."""
    FLAGS = ('--rank', '1', '--release-timeout', '5')

    def main(self, engine, *flags):
        with patch.object(run, 'engine', engine), patch('sys.stderr', io.StringIO()) as err:
            return serve_worker.main([*self.FLAGS, *flags], process=False), err.getvalue()

    def test_one_request_at_a_time(self):
        seen = {}

        class FakeExecutor(executor.Executor):       # the real class's methods, no device
            def __init__(self, link):
                layout(self)
                self.input_rows, self.slots, self.draft_block, self.device = 0, {}, 5, NS(cards=(), tt=None)
                self.plans, self.link = NS(dual=True), link

            def warm_verifier(self):
                seen['warm'] = True
                self.warmed()

            def run(self, seq, chunks, predict, full=False, **kw):
                raise AssertionError('no engine step expected')
        link = LoopLink(1, io.BytesIO(encode_request({'op': 'shutdown'})))

        @contextmanager
        def engine(args, **options):
            seen.update(args=args, options=options)
            yield FakeExecutor(link)
            seen['frames'] = list(link.frames)

        with tempfile.TemporaryDirectory() as d:
            fifo = os.path.join(d, 'c.fifo')
            rc, log = self.main(engine, '--dspark', '--warmup', 'auto', '--control', fifo)
            self.assertTrue(os.path.exists(fifo), log[-2000:])
        self.assertEqual(rc, 0)
        args, options = seen['args'], seen['options']
        self.assertEqual((args.rank, args.dspark, args.chunked), (1, True, False))
        self.assertTrue(args.graph and args.session and args.ids_only and args.reuse_prefill)
        self.assertEqual((options.pop('teardown').rank, options), (1, dict(plans=None)))
        self.assertTrue(seen.get('warm'))
        self.assertEqual(seen['frames'], [('send', HELLO, SHUTDOWN), ('recv', HELLO, SHUTDOWN)])
        for text in ('"ev":"ready"', 'RAPIDTT_READY', '"phase":"drained"'):
            self.assertIn(text, log)
        self.assertTrue(serve_worker.should_warm(FakeExecutor(link)))

    def test_several_requests_have_their_own_plan_cache_and_prefill(self):
        seen = {}

        def engine(args, **options):
            seen.update(options, args=args)
            raise RuntimeError('no cards')
        self.addCleanup(kv_plan.configure, 1)
        for flags, chunked, paged in ((('--batch', '4'), False, False), (('--kv-pool', '2m'), False, True),
                                 (('--kv-pool', '2m', '--batch', '4', '--chunked-prefill'), True, True)):
            rc, log = self.main(engine, *flags)
            self.assertEqual(rc, 1)
            self.assertIn('no cards', log)
            self.assertEqual((seen['args'].chunked, seen['plans'], kv_plan.PAGED_KV), (chunked, BatchPlanCache, paged))

    def test_after_a_failed_warm_up_a_rank_waits_for_the_other(self):
        """The Metal channel of the other rank, which still closes its cards, runs over this process."""
        @contextmanager
        def engine(args, **options):
            yield NS(link=NS(rank=1, source=io.BytesIO(RELEASE)), micro=8, plans=NS(dual=True), input_rows=0, warm=False,
                     draft_block=5, slots={}, failed=False, warm_verifier=Mock(side_effect=MemoryError('no room')))
        rc, log = self.main(engine)
        self.assertEqual(rc, 1)
        self.assertIn('MemoryError: no room', log)
        self.assertIn('rank 1 exit after release=released', log)

    def test_an_unknown_option_is_refused(self):
        rc, log = self.main(None, '--graph-context', '1048576')
        self.assertEqual(rc, 1)
        self.assertIn('unrecognized arguments: --graph-context 1048576', log)

    def test_the_log_has_every_reason_against_a_model(self):
        reasons = '\n'.join(f'kernel_{i}.cpp: a number that is compiled in' for i in range(99))
        with patch.object(run, 'check', side_effect=ValueError(reasons)) as check:
            rc, log = self.main(None, '--kv-pool', '2m', '--chunked-prefill')
        check.assert_called_once_with(run.MODEL, run.LAYOUT, run.PRECISION, True)
        self.assertEqual(rc, 1)
        self.assertIn(reasons, log)
        closed, = (json.loads(line.partition(' ')[2]) for line in log.splitlines() if '"ev":"closed"' in line)
        self.assertEqual(len(closed['error']), 2000)        # the frontend reads one line

    def test_the_prefill_takes_its_room_before_the_optional_plans(self):
        """And it is closed with the engine still open, however the serving ends."""
        log = []
        plans = NS(warm_buckets=lambda model, buckets=None, **kw: log.append(('warm', buckets)))
        model = NS(plans=plans, link=None)
        prefill = NS(prime=lambda: log.append('prime'), close=lambda: log.append('close'))
        ours = NS(chunked_prefill=True, warmup='auto', batch=4, dspark_multi=True)
        warm = [('warm', ((1, True), (DRAFTED, True))), 'prime', ('warm', None)]
        with patch('rapidtt.v41.prefill.Prefill', return_value=prefill):
            with serve_worker.prefill(model, ours) as made:
                self.assertIs(made, prefill)
                self.assertEqual(log, warm)
            self.assertEqual(log, [*warm, 'close'])
            with self.assertRaisesRegex(OSError, 'channel'), serve_worker.prefill(model, ours):
                raise OSError('channel')
            self.assertEqual(log[-1], 'close')
            log.clear()
            ours.chunked_prefill = False
            with serve_worker.prefill(model, ours) as made:
                self.assertIsNone(made)
            self.assertEqual(log, [('warm', None)])


class Options(unittest.TestCase):
    def test_an_option_that_would_do_nothing_is_refused(self):
        for flags in ['--chunked-prefill'], ['--radix-cache'], ['--kv-offload-gb', '1']:
            with self.subTest(flags=flags), self.assertRaisesRegex(SystemExit, f'{flags[0]} needs .*--kv-pool'):
                serve_worker._options(['--rank', '1', *flags])
        serve_worker._options(['--rank', '1', '--batch', '2', '--kv-offload-gb', '1'])
        for flag, *more in (['--dspark'], ['--radix-cache', '--kv-pool', '1m'], ['--kv-offload-gb', '1', '--batch', '2']):
            with self.subTest(flag=flag), self.assertRaisesRegex(SystemExit, 'the toy engine has no '+flag):
                serve_worker._options(['--rank', '1', '--toy', flag, *more])
        self.assertTrue(serve_worker._options(['--rank', '1', '--chunked-prefill', '--kv-pool', '2m'])[0].chunked_prefill)

    def test_a_paged_layout_has_at_most_eight_slots(self):
        self.assertEqual(serve_worker._options(['--rank', '1', '--kv-slots', '8'])[0].kv_slots, 8)
        with patch('sys.stderr', io.StringIO()) as err, self.assertRaises(SystemExit):
            serve_worker._options(['--rank', '1', '--kv-slots', '9'])
        self.assertIn('9 is not in 1..8', err.getvalue())


class Wire(unittest.TestCase):
    def test_request_framing(self):
        ids = list(range(1000))
        data = encode_request({'op': 'generate', 'id': 'x', 'max_tokens': 3}, ids)
        src = io.BytesIO(data + data + b'\n')
        h, got, pixels = read_request(src)
        self.assertEqual((h['id'], got, pixels), ('x', ids, {}))
        self.assertEqual(read_request(src)[1], ids)
        self.assertIsNone(read_request(src))
        self.assertIsNone(read_request(io.BytesIO(b'')))
        bad = data[:-4] + b'\x00\x00\x00\x00'
        with self.assertRaises(ProtocolError):
            read_request(io.BytesIO(bad))
        with self.assertRaises(EOFError):
            read_request(io.BytesIO(data[:-3]))
        with self.assertRaises(ProtocolError):
            read_request(io.BytesIO(b'x' * 70000 + b'\n'))

    def test_a_request_without_images_has_the_bytes_that_it_always_had(self):
        ids = np.array([0, 5, 129279], '<i4').tobytes()
        self.assertEqual(encode_request({'op': 'generate', 'id': 'x', 'max_tokens': 3}, [0, 5, 129279]),
                         b'{"id":"x","max_tokens":3,"n":3,"op":"generate","sha":"%s"}\n%s'
                         % (hashlib.sha256(ids).hexdigest().encode(), ids))

    def images(self):
        """A request with an image that the ranks lack, one that they have, and one to forget."""
        new, old = Grid(4, 7), Grid(39, 39)
        a, b = FIRST+2000, FIRST+1000
        header = {'op': 'generate', 'id': 'x', 'max_tokens': 3, 'drop': [FIRST],
                  'images': [[a, 4, 7, 4*14*7*14*3], [b, 39, 39, 0]]}
        prompt = [0, *range(a, a+new.tokens), 7, *range(b, b+old.tokens), *range(a, a+new.tokens), 9]
        pixels = np.random.default_rng(1).integers(0, 256, (*new.size, 3), np.uint8)
        return header, prompt, {a: pixels}

    def test_images(self):
        header, prompt, pixels = self.images()
        data = encode_request(header, prompt, pixels)
        src = io.BytesIO(data + encode_request({'op': 'ping', 'id': 'y'}))
        got, ids, back = read_request(src)
        self.assertEqual({k: got[k] for k in header}, header)
        self.assertEqual((ids, list(back)), (prompt, list(pixels)))
        for base in pixels:
            self.assertEqual(back[base].dtype, np.uint8)
            np.testing.assert_array_equal(back[base], pixels[base])
        self.assertEqual(encode_request(got, ids, back), data)          # as rank 1 hands it on to rank 0
        self.assertEqual(read_request(src)[0]['id'], 'y')               # not one byte too many

    def test_an_image_in_pieces(self):
        """The stream between the ranks is not buffered: a read gives what is there."""
        pixels = np.random.default_rng(1).integers(0, 256, (*Grid(90, 90).size, 3), np.uint8)
        data = encode_request({'op': 'generate', 'id': 'x', 'images': [[FIRST, 90, 90, pixels.nbytes]]}, [FIRST, 5], {FIRST: pixels})
        a, b = socket.socketpair()
        with a, b, b.makefile('rb', buffering=0) as stream:
            writer = threading.Thread(target=a.sendall, args=(data+data,))
            writer.start()
            for _ in range(2):
                _, ids, back = read_request(stream)
                self.assertEqual(ids, [FIRST, 5])
                np.testing.assert_array_equal(back[FIRST], pixels)
            writer.join()
        with self.assertRaisesRegex(EOFError, 'truncated'):
            read_request(io.BytesIO(data[:-1]))

    def test_images_that_do_not_fit_together_are_refused(self):
        header, prompt, pixels = self.images()
        data = encode_request(header, prompt, pixels)
        with self.assertRaisesRegex(ProtocolError, 'digest'):
            read_request(io.BytesIO(data[:-1] + bytes([data[-1] ^ 1])))
        with self.assertRaises(EOFError):
            read_request(io.BytesIO(data[:-1]))
        a, b = (base for base, *_ in header['images'])
        for token in (-1, FIRST, b-1, b+Grid(39, 39).tokens, a+Grid(4, 7).tokens):
            with self.subTest(token=token), self.assertRaisesRegex(ProtocolError, 'outside the vocabulary and the images'):
                read_request(io.BytesIO(encode_request(header, [token], pixels)))
        for entry in ([a, 4, 7, 1], [a, 4, 7], [a, 0, 7, 0], [a, 4., 7, 0], [FIRST-1, 4, 7, 0], [1 << 30, 4, 7, 0],
                      [a, 100, 100, 0], None):
            with self.subTest(entry=entry), self.assertRaisesRegex(ProtocolError, 'invalid image'):
                read_request(io.BytesIO(json.dumps({'n': 0, 'images': [entry]}).encode() + b'\n'))

    def test_decision_frames(self):
        frame = pack_decision(True, 3, [5, 6, 7], 41)
        self.assertEqual(len(frame), 64)
        self.assertEqual(unpack_decision(frame, 41), (True, 3, [5, 6, 7]))
        with self.assertRaises(ProtocolError):
            unpack_decision(frame, 42)
        with self.assertRaises(ProtocolError):
            pack_decision(False, 9, list(range(9)))

    def test_fifo_control_source(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'control.fifo')
            src = ControlSource(path)
            self.assertFalse(src.should_stop('a'))            # no writer yet: never blocks
            fd = os.open(path, os.O_WRONLY | os.O_NONBLOCK)
            os.write(fd, b'stop a\nstop b')
            self.assertTrue(src.should_stop('a'))
            self.assertFalse(src.should_stop('b'))            # incomplete line
            os.write(fd, b'\njunk line\n')
            self.assertTrue(src.should_stop('b'))
            os.close(fd)
            self.assertFalse(src.should_stop('c'))            # writer gone: EOF is not an error
            fd = os.open(path, os.O_WRONLY | os.O_NONBLOCK)   # a reconnecting writer
            os.write(fd, b'stop c\n')
            self.assertTrue(src.should_stop('c'))
            os.close(fd)
            src.forget('a')
            self.assertFalse(src.should_stop('a'))
            src.close()


if __name__ == '__main__':
    unittest.main()
