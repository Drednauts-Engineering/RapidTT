import asyncio
import io
import json
import types
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt import batch_driver
from rapidtt.batch_backend import BatchEngineService
from rapidtt.direct_backend import DirectBackend, DirectControl
from rapidtt.engine_service import EngineRequest, EngineService
from rapidtt.host_sampler import SamplingParams
from rapidtt.link import Alone
from rapidtt.nn.driver import Driver as NNDriver
from rapidtt.nn.engine import Chunks
from rapidtt.nn.head import Order
from rapidtt.server import App
from rapidtt.server_metrics import Metrics
from rapidtt.worker_proto import encode_request, read_request


class DirectBackendTests(unittest.TestCase):
    def test_direct_backend_engine_service_lifecycle(self):
        async def run_case():
            def toy_builder(control, emit, td):
                emit('ready', info={'context': 4096, 'image_tokens': 0, 'paged_kv': True})
                while True:
                    req = control.next_request()
                    if req is None:
                        break
                    header, prompt, _ = req
                    op = header.get('op', 'generate')
                    if op == 'shutdown':
                        td.graceful = True
                        td.mesh_closed = True
                        break
                    if op == 'ping':
                        emit('pong', id=header.get('id'), ms=0.05, served=0)
                        continue
                    if op == 'reset':
                        emit('reset', id=header.get('id'))
                        continue
                    rid = header['id']
                    emit('start', id=rid, cached=0, prompt=len(prompt), reason='direct')
                    if control.should_stop(rid):
                        emit('done', id=rid, finish='cancelled', n=0, cached=0, reason='direct', prompt=len(prompt))
                        control.forget(rid)
                        continue
                    emit('tok', id=rid, ids=[42, 43], t=0.002, p=1)
                    emit('done', id=rid, finish='stop', n=2, cached=0, reason='direct', prompt=len(prompt), paged_kv=True, broken=0)
                    control.forget(rid)

            be = DirectBackend([], builder=toy_builder, max_batch=1)
            svc = EngineService(be, Metrics())
            await svc.start()
            self.assertTrue(svc.ready)
            pong_s = await be.probe()
            self.assertGreaterEqual(pong_s, 0.0)
            req = EngineRequest('req-1', [1, 2, 3], 4, SamplingParams(temperature=0.0))
            h = svc.submit(req)
            evs = [ev.kind async for ev in h.events()]
            self.assertEqual(evs, ['start', 'tokens', 'done'])
            await be.reset_prefix_cache()
            await svc.shutdown()
            self.assertTrue(be.teardown['graceful'])
            self.assertEqual(be.exit_codes, [0])

        asyncio.run(run_case())

    def test_direct_backend_batch_service_and_cancel(self):
        async def run_case():
            def toy_builder(control, emit, td):
                emit('ready', info={'context': 4096, 'image_tokens': 0, 'paged_kv': True})
                while True:
                    req = control.next_request()
                    if req is None:
                        break
                    header, prompt, _ = req
                    op = header.get('op', 'generate')
                    if op == 'shutdown':
                        td.graceful = True
                        td.mesh_closed = True
                        break
                    if op == 'reset':
                        emit('reset', id=header.get('id'))
                        continue
                    rid = header['id']
                    emit('start', id=rid, cached=0, prompt=len(prompt), reason='direct')
                    emit('tok', id=rid, ids=[7], t=0.001, p=0)
                    emit('done', id=rid, finish='stop', n=1, cached=0, reason='direct', prompt=len(prompt), paged_kv=True, broken=0)

            be = DirectBackend([], builder=toy_builder, max_batch=4)
            svc = BatchEngineService(be, Metrics(), max_running=4)
            await svc.start()
            hs = [svc.submit(EngineRequest(f'req-{i}', [1, 2, i], 2, SamplingParams(temperature=0.0))) for i in range(4)]
            for h in hs:
                evs = [ev.kind async for ev in h.events()]
                self.assertEqual(evs, ['start', 'tokens', 'done'])
            await svc.shutdown()
            self.assertTrue(be.teardown['graceful'])

        asyncio.run(run_case())

    def test_read_request_bytesio_fast_path(self):
        raw = encode_request({'op': 'generate', 'id': 'r1', 'max_tokens': 4, 'mode': 'greedy'}, [1, 2, 3, 4])
        header, ids, pixels = read_request(io.BytesIO(raw))
        self.assertEqual(header['id'], 'r1')
        self.assertEqual(ids, [1, 2, 3, 4])
        self.assertEqual(pixels, {})


class SingleRankOrderTests(unittest.TestCase):
    def test_single_rank_decide_skips_pack_decision(self):
        d = object.__new__(batch_driver.BatchDriver)
        d.decisions = 0
        d._agreed = False
        d.rank = 0
        d.link = Alone()
        d.control = DirectControl()
        d.reqs = {'r1': types.SimpleNamespace(pending=None)}
        d.swapped = []
        d.backlog = __import__('collections').deque()
        d.max_batch = 1
        d.paged_kv = None
        d.teardown = types.SimpleNamespace(stop_requested=False)
        with patch.object(batch_driver, 'HEAD', 0), patch.object(batch_driver, 'pack_decision', side_effect=AssertionError('pack_decision called')):
            flags, admits, stops, outs = d.decide()
        self.assertEqual((flags, admits, stops, outs), (0, [], [], []))

    def test_direct_control_next_request_skips_stdin(self):
        d = object.__new__(batch_driver.BatchDriver)
        d.forward = False
        d.requests = io.BytesIO(b'')
        d.control = DirectControl()
        d.control.push_op({'op': 'ping', 'id': 'p1'})
        req = d.next_request()
        self.assertEqual(req, ({'op': 'ping', 'id': 'p1'}, [], {}))

    def test_aside_models_use_subprocess_worker(self):
        from rapidtt.cli import _use_direct_backend
        local_one = [('localhost', [0], None)]
        for model, expected in [
            ('mistral-5-nano:standard', False),
            ('mistral-5-flash:standard', False),
            ('deepseek-v4.1-lite:standard', False),
            ('qwen4-35b-a3b:standard', True),
            ('muse-glimmer-1.5:standard', True),
        ]:
            plan = types.SimpleNamespace(ranks=local_one, model=model)
            self.assertEqual(_use_direct_backend(plan, env={}), expected, model)
        self.assertFalse(_use_direct_backend(types.SimpleNamespace(ranks=local_one, model='qwen4-35b-a3b:standard'),
                                             env={'RAPIDTT_SUBPROCESS_WORKER': '1'}))
        self.assertFalse(_use_direct_backend(types.SimpleNamespace(ranks=[('remote', [0], None)], model='qwen4-35b-a3b:standard'),
                                             env={}))


if __name__ == '__main__':
    unittest.main()
