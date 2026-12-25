"""The cards are closed, and with them the fabric routers, even while Python objects still refer to a submesh, and a rank has dropped its
engine before it reports `closed`.

The fakes model only the lifetimes in TT-Metal 0.84 that this relies on (tt_metal/distributed/mesh_device.cpp): `MeshDeviceImpl::close_impl`
releases this MeshDevice's share of `ScopedDevices`; `~ScopedDevices` calls `DeviceManager::close_devices`, which sends the termination
signal of the fabric routers; `devices_lifetime` of mesh_device_impl.hpp ends once every MeshDevice that holds the devices, such as a
submesh and its parent, has released them; the parent has only weak references to its submeshes."""
from contextlib import contextmanager
import gc
import io
import json
import os
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch
import weakref

from rapidtt import run, serve_worker
from rapidtt.link import Link
from rapidtt.serve_teardown import Teardown, close_engine, drop_tracebacks
from rapidtt.v41 import executor
from rapidtt.v41.card_mesh import Blackhole
from rapidtt.v41.card_weights import Resident
from rapidtt.worker_proto import encode_request
from tests.fake_engine import layout


class Chips:
    """The physical devices of one host: closed (routers terminated) when the last MeshDevice holding them lets go."""

    def __init__(self):
        self.holders = 0
        self.closed = False

    def acquire(self):
        self.holders += 1

    def release(self):
        self.holders -= 1
        if self.holders == 0:
            self.closed = True                       # DeviceManager::close_devices: fabric router termination


class FakeMesh:
    def __init__(self, chips, name, ids=(0, 1)):
        self.chips, self.name, self.ids, self.open = chips, name, ids, True
        self.subs = []                               # weak, like MeshDeviceImpl::submeshes_
        chips.acquire()

    def create_submeshes(self, shape=None):
        made = [FakeMesh(self.chips, f'card{i}', (i,)) for i in self.ids]
        self.subs = [weakref.ref(m) for m in made]
        return made

    def get_device_ids(self):
        return list(self.ids)

    def get_submeshes(self):
        return [m for m in (r() for r in self.subs) if m is not None]

    def close(self):                                 # close_impl: idempotent
        if self.open:
            self.open = False
            self.chips.release()

    def __del__(self):                               # ~MeshDevice -> close_impl
        self.close()


class FakeTT:
    def __init__(self, calls, fail=()):
        self.calls, self.fail = calls, set(fail)

    def close_mesh_device(self, mesh):
        self.calls.append(('close', mesh.name))
        if mesh.name in self.fail:
            raise RuntimeError(f'cannot close {mesh.name}')
        mesh.close()

    def synchronize_device(self, card):
        self.calls.append(('sync', card.name))

    def distributed_context_barrier(self):
        self.calls.append(('barrier',))


def device(calls, fail=(), cls=Blackhole):
    """A Blackhole on the fake mesh. fail: what cannot be closed."""
    dev = cls.__new__(cls)
    dev.tt, dev.chips = FakeTT(calls, fail), Chips()
    dev.mesh = FakeMesh(dev.chips, 'mesh')
    dev.cards = dev.mesh.create_submeshes()
    dev.constants, dev.expert_mailboxes = {}, [None, None]
    return dev


def alone():
    """Nobody to meet before the mesh closes."""


class DeviceLifetime(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.err = self.enterContext(patch('sys.stderr', io.StringIO()))

    def closed(self):
        return [name for kind, name in self.calls if kind == 'close']

    def test_close_reaches_the_cards_while_a_submesh_is_referenced(self):
        """To close the parent alone does not stop the routers while the engine holds a submesh."""
        dev = device(self.calls)
        held = dev.cards[1]                          # as host_pages holds it
        dev.close(alone)
        self.assertEqual(self.closed(), ['mesh', 'card0', 'card1'])
        self.assertTrue(dev.chips.closed)
        self.assertFalse(held.open)
        self.assertIn('blackhole devices-closed submeshes=2 errors=0\n', self.err.getvalue())   # what the gates look for

    def test_every_live_submesh_is_closed_once(self):
        dev = device(self.calls)
        extra = FakeMesh(dev.chips, 'extra')
        dev.mesh.subs.append(weakref.ref(extra))
        dev.close(alone)
        self.assertEqual(self.closed(), ['mesh', 'card0', 'card1', 'extra'])
        self.assertTrue(dev.chips.closed)

    def test_get_submeshes_failure_falls_back_to_the_cards(self):
        dev = device(self.calls)
        dev.mesh.get_submeshes = Mock(side_effect=RuntimeError('no submesh list'))
        dev.close(alone)
        self.assertEqual(self.closed(), ['mesh', 'card0', 'card1'])
        self.assertTrue(dev.chips.closed)

    def test_a_failing_close_does_not_skip_the_others(self):
        device(self.calls, fail={'card0'}).close(alone)
        self.assertEqual(self.closed(), ['mesh', 'card0', 'card1'])
        self.assertIn("submeshes=1 errors=1 ['RuntimeError: cannot close card0']", self.err.getvalue())
        self.calls.clear()
        with self.assertRaisesRegex(RuntimeError, 'cannot close mesh'):
            device(self.calls, fail={'mesh'}).close(alone)
        self.assertEqual(self.closed(), ['mesh', 'card0', 'card1'])

    def test_the_hosts_meet_directly_before_the_mesh_closes(self):
        """The release of the weights before it takes a different time on each host."""
        dev = device(self.calls, cls=Resident)
        note = lambda name: lambda *a: self.calls.append((name,))
        dev.weight_pages, dev.workers, dev.weights = NS(close=note('pages')), NS(shutdown=note('workers')), []
        for table in ('pinned', 'shared', 'bank', 'on_card', 'ram', 'panel_slots'):
            setattr(dev, table, {})
        close_engine(NS(close=lambda success: self.calls.append(('link', success))), dev, NS(close=note('engine')), True, Teardown())
        self.assertEqual(self.calls, [('link', True), ('engine',), ('pages',), ('workers',), ('sync', 'card0'), ('sync', 'card1'),
                                      ('barrier',), ('close', 'mesh'), ('close', 'card0'), ('close', 'card1')])

    def test_a_card_that_does_not_answer_is_closed_too(self):
        dev = Resident.__new__(Resident)
        dev.weight_pages = NS(close=Mock(side_effect=RuntimeError('operation timeout')))
        with patch.object(Blackhole, 'close') as close, self.assertRaisesRegex(RuntimeError, 'operation timeout'):
            dev.close(alone)
        close.assert_called_once_with(alone)

    def test_a_constructor_that_fails_closes_what_it_opened(self):
        """The caller gets no object, so nobody else can."""
        tt, chips = FakeTT(self.calls), Chips()
        tt.MeshShape, tt.open_mesh_device = (lambda *shape: shape), (lambda **options: FakeMesh(chips, 'mesh'))
        with (patch.dict(sys.modules, ttnn=tt), patch.dict(os.environ), self.assertRaisesRegex(MemoryError, 'L1'),
              patch('rapidtt.ports.alike') as alike, patch('rapidtt.v41.weight_stream.allocate_expert_mailbox', side_effect=MemoryError('L1'))):
            Blackhole(NS())
        alike.assert_called_once_with(tt, [0, 1])    # of both cards. The real one would ask the driver of this host
        self.assertEqual(self.closed(), ['mesh', 'card0', 'card1'])
        self.assertTrue(chips.closed)
        with (patch('rapidtt.v41.card_weights.load_calibration', side_effect=FileNotFoundError), self.assertRaises(FileNotFoundError),
              patch('rapidtt.v41.card_weights.Blackhole.__init__') as opened):
            Resident(NS(), chunked=False)
        opened.assert_not_called()


class Release(unittest.TestCase):
    def test_release_engine_frees_the_model_and_link(self):
        events = []
        td = Teardown(emit=lambda kind, **f: events.append((kind, f)))

        class Engine:
            pass
        model = Engine()
        model.cycle = model                          # freed only by the collector
        ref = weakref.ref(model)
        td.model, td.link = model, object()
        del model
        self.assertTrue(td.release_engine())
        self.assertIsNone(ref())
        self.assertIsNone(td.model)
        self.assertIsNone(td.link)
        self.assertEqual(events[-1], ('teardown', {'phase': 'released', 'freed': True}))

    def test_release_engine_reports_a_survivor(self):
        td = Teardown()

        class Engine:
            pass
        keep = Engine()
        td.model = keep
        self.assertFalse(td.release_engine())
        self.assertIsNone(td.release_engine())       # nothing left to release

    def test_release_engine_frees_a_frozen_engine(self):
        """rapidtt.v41.gc_quiet freezes the engine, and gc.collect() skips frozen objects: a cycle through the engine then keeps it alive."""
        self.addCleanup(gc.unfreeze)
        events = []
        td = Teardown(emit=lambda kind, **f: events.append((kind, f)))

        class Engine:
            pass
        model = Engine()
        model.me = model
        ref = weakref.ref(model)
        td.model = model
        del model
        gc.freeze()                                  # gc_quiet.captured() / retired()
        frozen = gc.get_freeze_count()               # (CPython 3.12 keeps a few hundred immortal objects there)
        self.assertTrue(td.release_engine())
        self.assertIsNone(ref())
        self.assertLess(gc.get_freeze_count(), frozen)
        self.assertEqual(events[-1], ('teardown', {'phase': 'released', 'freed': True}))

    def test_drop_tracebacks(self):
        class Engine:
            pass
        ref = None

        def main():
            nonlocal ref
            engine = Engine()
            ref = weakref.ref(engine)
            try:
                raise KeyError('inner')
            except KeyError as exc:
                raise RuntimeError('outer') from exc
        try:
            main()
        except RuntimeError as exc:
            failure = exc
        gc.collect()
        self.assertIsNotNone(ref())                  # the traceback's frame still holds the engine
        drop_tracebacks(failure)
        gc.collect()
        self.assertIsNone(ref())
        self.assertIsNone(failure.__traceback__)
        self.assertIsNone(failure.__cause__.__traceback__)
        drop_tracebacks(None)


class LoopLink:
    """Single-process stand-in for the engine link: every recv returns the last frame sent (the peer agrees)."""
    agree = Link.agree

    def __init__(self, rank, source):
        self.rank, self.source, self.last = rank, source, b''

    def send(self, kind, layer, count, *bufs):
        self.last = b''.join(bytes(b) for b in bufs)

    def recv(self, kind, layer, count, size, minimum=None):
        return memoryview(self.last)

    def drained(self):
        pass


class Worker(unittest.TestCase):
    """serve_worker.main on an engine without cards: the engine is freed BEFORE the rank reports ``closed``."""

    def run_worker(self, fail, freeze=False):
        seen = {}

        class FakeExecutor(executor.Executor):       # the real class's methods, no device
            def __init__(self, link):
                layout(self)
                self.input_rows, self.slots, self.draft_block, self.device = 0, {}, 5, NS(cards=(), tt=None)
                self.plans, self.link = NS(dual=True), link
                self.warm = True
                self.me = self                       # a reference cycle, like the real engine's

            def run(self, seq, chunks, predict, full=False, **kw):
                raise AssertionError('no engine step expected')

        @contextmanager
        def engine(args, **options):
            model = FakeExecutor(LoopLink(1, io.BytesIO(encode_request({'op': 'shutdown'}))))
            seen['model'] = weakref.ref(model)
            if fail:
                raise RuntimeError('engine failed')
            yield model
            if freeze:
                gc.freeze()                          # rapidtt.v41.gc_quiet after a plan capture / request retirement
                seen['frozen'] = gc.get_freeze_count()

        if freeze:
            self.addCleanup(gc.unfreeze)
        with tempfile.TemporaryDirectory() as d, patch.object(run, 'engine', engine), \
                patch('sys.stderr', io.StringIO()) as err:
            rc = serve_worker.main(['--graph', '--rank', '1', '--control', os.path.join(d, 'c.fifo'),
                                    '--release-timeout', '5'], process=False)
            seen['err'] = err.getvalue()
        return rc, seen

    def events(self, text):
        return [json.loads(line.split(' ', 1)[1]) for line in text.splitlines() if line.startswith('RAPIDTT_EV ')]

    def test_graceful_engine_is_freed_before_closed(self):
        rc, seen = self.run_worker(fail=False)
        self.assertEqual(rc, 0, seen['err'][-2000:])
        self.assertIsNone(seen['model']())
        evs = self.events(seen['err'])
        kinds = [(e['ev'], e.get('phase')) for e in evs if e['ev'] in ('teardown', 'closed')]
        self.assertIn(('teardown', 'released'), kinds)
        self.assertLess(kinds.index(('teardown', 'released')), kinds.index(('closed', None)))
        released = next(e for e in evs if e['ev'] == 'teardown' and e.get('phase') == 'released')
        self.assertIs(released['freed'], True)
        closed = next(e for e in evs if e['ev'] == 'closed')
        self.assertIn('released', [p for p, _ in closed['timeline']])

    def test_frozen_engine_is_freed_before_closed(self):
        rc, seen = self.run_worker(fail=False, freeze=True)
        self.assertEqual(rc, 0, seen['err'][-2000:])
        self.assertIsNone(seen['model']())
        released = next(e for e in self.events(seen['err']) if e['ev'] == 'teardown' and e.get('phase') == 'released')
        self.assertIs(released['freed'], True)
        self.assertLess(gc.get_freeze_count(), seen['frozen'])

    def test_failed_engine_is_freed_too(self):
        rc, seen = self.run_worker(fail=True)
        self.assertEqual(rc, 1)                      # EXIT_ERROR
        self.assertIsNone(seen['model']())           # the exception's frames no longer hold it
        closed = next(e for e in self.events(seen['err']) if e['ev'] == 'closed')
        self.assertIn('engine failed', closed['error'])


if __name__ == '__main__':
    unittest.main()
