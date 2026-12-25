from collections import defaultdict
import mmap
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, call, patch
from weakref import ref

import numpy as np

from rapidtt.v41.graph import Graph, Storage
from rapidtt.v41.host_pages import WeightPages
from rapidtt.v41.weight_stream import host_u32


class WeightPageTests(unittest.TestCase):
    def setUp(self):
        self.shm = SimpleNamespace(f_bavail=(64 << 30)//4096, f_frsize=4096)
        self.enterContext(patch('rapidtt.v41.host_pages.os.statvfs', return_value=self.shm))
        self.driver = self.enterContext(patch('rapidtt.weight_dma._driver'))
        self.enterContext(patch('rapidtt.weight_dma.device_file', return_value='/dev/tenstorrent/3'))

    def test_exact_segments_bulk_writes_and_one_core_publication(self):
        tt, card = MagicMock(), MagicMock()
        card.compute_with_storage_grid_size.return_value = SimpleNamespace(x=11, y=10)
        tt.RuntimeArgs.side_effect = lambda: defaultdict(dict)
        tt.KernelDescriptor.side_effect = tt.ProgramDescriptor.side_effect = SimpleNamespace
        sockets = [MagicMock(), MagicMock()]
        tt.H2DSocket.side_effect = sockets
        for i, s in enumerate(sockets):
            s.get_config_buffer_address.return_value = 4096 + i*64
        ctrl, meta, status, configs = [MagicMock() for _ in range(4)]
        ctrl.buffer_page_size.return_value = 1024
        for tensor in (meta, status, configs):
            tensor.buffer_page_size.return_value = 64
        status.cpu.return_value.to_numpy.return_value = np.array([[2]], 'I')
        tt.empty.side_effect = [ctrl, meta, status]
        tt.host_tensor_from_bytes.return_value.to.return_value = configs
        pages = WeightPages(tt, card)
        # The three IQ expert formats share a 92,160 B factor. A small chunk
        # on the next socket must not shrink the first socket's bulk page.
        chunks = [np.arange(46080*block, dtype='B') for block in (66, 74, 56)]
        limit = sum(x.nbytes for x in chunks)
        chunks.extend([np.arange(65, dtype='B')[1:], np.arange(64, dtype='H').reshape(8, 8)])
        chunks[3].flags.writeable = False
        pages.reserve((x.nbytes for x in chunks), segment_bytes=limit)
        self.assertEqual(pages.stats(), dict(segments=2, payload_bytes=limit+192))
        tt.MeshCoordinate.assert_called_once_with(0, 0)
        tt.MeshCoreCoord.assert_called_once_with(tt.MeshCoordinate.return_value, tt.CoreCoord.return_value)
        self.assertEqual(tt.H2DSocket.call_args_list, [
            call(card, tt.MeshCoreCoord.return_value, tt.BufferType.L1, n, tt.H2DMode.DEVICE_PULL)
            for n in (limit, 192)])
        self.assertEqual([pages.add(x) for x in chunks],
                         [(0, 0), (0, 46080*66), (0, 46080*140), (1, 0), (1, 64)])
        self.assertEqual(tt.Shape.call_args_list[1:], [call([66, 46080]), call([74, 46080]),
                                                       call([56, 46080]), call([1, 64]), call([2, 64])])
        config, *writes = tt.host_tensor_from_bytes.call_args_list
        for x, args in zip(chunks, writes, strict=True):
            self.assertTrue(np.shares_memory(x, args.args[0]))
        sockets[0].set_page_size.assert_called_once_with(46080)
        sockets[1].set_page_size.assert_called_once_with(64)
        self.assertEqual([s.write_tensor.call_count for s in sockets], [3, 2])

        self.assertIs(pages.finish(), meta)
        self.assertIs(pages.finish(), meta)
        tt.generic_op.assert_called_once()
        tensors, program = tt.generic_op.call_args.args
        self.assertEqual(tensors, [configs, status, meta])
        kernel, = program.kernels
        self.assertEqual(list(kernel.runtime_args), [0])
        self.assertEqual(list(kernel.runtime_args[0]), [0])
        self.assertEqual(kernel.runtime_args[0][0][:3], [0, 1, 1])
        self.assertEqual(kernel.runtime_args[0][0][-2:], [2, 0])
        table = config.args[0].view('I').reshape(2, 16)
        np.testing.assert_array_equal(table[:, :3], [[4096, limit, 46080], [4160, 192, 64]])
        self.assertFalse(table[:, 3:].any())
        meta.cpu.assert_not_called()
        with self.assertRaises(RuntimeError):
            pages.add(chunks[0])
        self.assertIs(pages.meta, meta)
        for s in sockets:
            s.barrier.assert_not_called()
        tt.reset_mock()
        pages.close()
        pages.close()
        release = tt.generic_op.call_args.args[1]
        self.assertEqual(release.kernels[0].runtime_args[0][0][-2:], [2, 1])
        self.assertEqual(tt.method_calls, [call.synchronize_device(card), call.generic_op(tensors, release),
                                           call.synchronize_device(card)])
        for s in sockets:
            s.barrier.assert_called_once_with(timeout_ms=1000)
        self.assertIsNone(pages.meta)
        self.assertEqual(pages.stats()['payload_bytes'], 0)

    @patch.object(WeightPages, '_control_ops', return_value=())
    def test_validate_before_pinning_and_plan_32_gib_without_data(self, _controls):
        tt = MagicMock()
        for sizes, limit in (([], 64), ([0], 64), ([128], 64), ([64, 65], 128),
                             ([64], 65), ([64], (1 << 30)+64), ([64]*129, 64)):
            with self.assertRaises(ValueError):
                WeightPages(tt, None).reserve(sizes, segment_bytes=limit)
        tt.H2DSocket.assert_not_called()
        for limit in (256 << 20, 512 << 20, 1 << 30):
            pages = WeightPages(tt, None)
            kwargs = {} if limit == 512 << 20 else {'segment_bytes': limit}
            pages.reserve([16 << 20]*2048, **kwargs)
            self.assertEqual(pages.stats(), dict(segments=(32 << 30)//limit, payload_bytes=32 << 30))
            pages.close()

    def test_no_space_for_control_socket(self):
        self.shm.f_bavail = 0
        tt = MagicMock()
        with self.assertRaises(MemoryError):
            WeightPages(tt, None).reserve([64])
        tt.H2DSocket.assert_not_called()
        self.driver.assert_not_called()

    def dma_pages(self, *, private=False):
        tt, card, status, meta = [MagicMock() for _ in range(4)]
        card.get_device_ids.return_value = [3]
        status.cpu.return_value.to_numpy.return_value = np.array([[1]], 'I')
        meta.cpu.return_value.to_numpy.return_value = np.array([[0, 0, 42]], 'I')
        ops = ((tt.lookup, [None, status, meta], None), (tt.release, [], None))
        self.enterContext(patch.object(WeightPages, '_control_ops', return_value=ops))
        lib = self.driver.return_value
        lib.tt_device_open.return_value = lib.tt_unpin_pages.return_value = lib.tt_device_close.return_value = 0
        addresses = iter([0x100002000, 0x200003000])

        def pin(dev, ptr, size, flags, dma, unused):
            self.assertEqual((size, flags), (mmap.PAGESIZE, 8))
            dma._obj.value = next(addresses)
            return 0

        lib.tt_pin_pages.side_effect = pin
        pages = WeightPages(tt, card, private=private)
        self.addCleanup(pages.close)
        return pages, lib

    def test_small_shm_uses_private_dma_for_payload_only(self):
        self.shm.f_bavail = (2 << 20)//4096
        pages, lib = self.dma_pages()
        pages.reserve([64, 64, 64], segment_bytes=128)
        pages.tt.H2DSocket.assert_called_once()
        data = np.arange(192, dtype='B')
        pages.add(data[:64])
        lib.tt_pin_pages.assert_not_called()
        pages.add(data[64:128])
        lib.tt_pin_pages.assert_called_once()
        pages.add(data[128:])
        data.fill(0)
        self.assertEqual(pages._dma.data[0][:128], bytes(range(128)))
        pages.finish()
        table = pages.tt.host_tensor_from_bytes.call_args.args[0].view('I').reshape(2, 16)
        np.testing.assert_array_equal(table[:, :4], [[8192, 1, 42, 128], [12288, 2, 42, 64]])
        lib.tt_unpin_pages.assert_not_called()
        pages.close()
        pages.close()
        self.assertCountEqual(lib.tt_unpin_pages.call_args_list,
                              [call(*args.args[:3]) for args in lib.tt_pin_pages.call_args_list])
        lib.tt_device_close.assert_called_once()

    def test_the_memory_has_no_name_once_it_is_mapped(self):
        """So nothing stays behind a process that is killed. TT-Metal gives the names, and a process takes away only its own."""
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        mine, other = (f'tt_h2d_{pid}_4138750934_{{}}'.format for pid in (os.getpid(), 1))
        (folder/other(0)).touch()
        seen = []

        def socket(*args):
            seen.append(sorted(p.name for p in folder.iterdir()))
            (folder/mine(len(seen))).touch()
            return MagicMock()
        tt = MagicMock()
        tt.H2DSocket.side_effect = socket
        with patch('rapidtt.v41.host_pages.SHM', folder), patch.object(WeightPages, '_control_ops', return_value=((MagicMock(), [], None),)*2):
            pages = WeightPages(tt, MagicMock())
            pages.reserve([64, 64, 64], segment_bytes=128)
        self.assertEqual((seen, [p.name for p in folder.iterdir()]), ([[other(0)]]*2, [other(0)]))
        pages._closed = True

    def test_two_processes_share_the_shm(self):
        """What there is suffices for one of them, so both ask at the same time and leave it alone."""
        self.shm.f_bavail = (4 << 20)//4096
        for processes, private in (1, False), (2, True):
            with self.subTest(processes=processes), patch('rapidtt.v41.host_pages.MACHINE', SimpleNamespace(processes=processes)):
                pages, _ = self.dma_pages()
                pages.reserve([64, 64, 64], segment_bytes=128)
                self.assertEqual(pages._dma is not None, private)

    def test_chunks_that_threads_have_filled(self):
        """In a private segment they are where they stay, and add() copies nothing. A socket gets them from arrays."""
        for private in (True, False):
            with self.subTest(private=private):
                pages, lib = self.dma_pages(private=private)
                pages.reserve([64, 64, 64], segment_bytes=128)
                rooms = [pages.room() for _ in range(3)]
                with self.assertRaises(StopIteration):
                    pages.room()
                for i, room in enumerate(rooms):
                    self.assertEqual((room.dtype, room.shape), (np.dtype('u1'), (64,)))
                    room[:] = i+1
                self.assertEqual([pages.add(room) for room in rooms], [(0, 0), (0, 64), (1, 0)])
                if private:
                    base = lib.tt_pin_pages.call_args_list[0].args[1]
                    self.assertEqual([room.ctypes.data for room in rooms[:2]], [base, base+64])
                    self.assertEqual(pages._dma.data[0][:128], bytes([1]*64+[2]*64))
                    pages.close()                               # after a failure a thread may still have one
                    self.assertEqual([*rooms[1]], [2]*64)
                else:
                    sent = pages.tt.host_tensor_from_bytes.call_args_list[-3:]
                    self.assertEqual([args.args[0].tolist() for args in sent], [[1]*64, [2]*64, [3]*64])

    def test_failed_pin_releases_earlier_segments(self):
        pages, lib = self.dma_pages(private=True)
        pages.reserve([64, 64], segment_bytes=64)
        pages.add(np.zeros(64, 'B'))
        first = pages._dma.data[0]
        lib.tt_pin_pages.side_effect = lambda *_: -12
        with self.assertRaises(OSError):
            pages.add(np.zeros(64, 'B'))
        lib.tt_unpin_pages.assert_called_once_with(*lib.tt_pin_pages.call_args_list[0].args[:3])
        lib.tt_device_close.assert_called_once()
        self.assertTrue(first.closed)
        self.assertEqual(pages.stats()['segments'], 0)

    @patch.object(WeightPages, '_control_ops')
    def test_partial_preload_is_released_on_error(self, control_ops):
        class Socket:
            def set_page_size(self, _size):
                pass

            def write_tensor(self, _data):
                pass

            def barrier(self, timeout_ms):
                barriers.append((self is live[0](), timeout_ms))

        tt = MagicMock()
        control_ops.return_value = (None, (tt.generic_op, [], None))
        live, barriers = [], []

        def allocate(*_args):
            if live and fail == 'reserve':
                raise MemoryError
            socket = Socket()
            live.append(ref(socket))
            return socket

        tt.H2DSocket.side_effect = allocate
        for fail, exc in [('reserve', MemoryError), ('size', ValueError), ('strides', ValueError),
                          ('finish', ValueError)]:
            with self.subTest(fail=fail), self.assertRaises(exc):
                live.clear()
                barriers.clear()
                pages = WeightPages(tt, None)
                pages.reserve([64, 64], segment_bytes=64)
                pages.add(np.zeros(16, 'I'))
                if fail == 'finish':
                    pages.finish()
                else:
                    pages.add(np.zeros(32, 'I')[::2 if fail == 'strides' else 1])
            self.assertTrue(live and all(s() is None for s in live))
            self.assertEqual(barriers, [] if fail == 'reserve' else [(True, 1000)])
            self.assertIsNone(pages.meta)

    @patch.object(WeightPages, '_control_ops')
    def test_first_fence_failure_keeps_pins_for_retry(self, control_ops):
        tt, status, meta = MagicMock(), MagicMock(), object()
        status.cpu.return_value.to_numpy.return_value = np.array([[1]], 'I')
        control_ops.return_value = ((tt.lookup, [None, status, meta], None), (tt.release, [], None))
        pages = WeightPages(tt, None)
        pages.reserve([64])
        pages.add(np.zeros(16, 'I'))
        pages.finish()
        tt.synchronize_device.side_effect = [TimeoutError, None, None]
        with self.assertRaises(TimeoutError):
            pages.close()
        self.assertIs(pages.meta, meta)
        self.assertEqual(pages.stats(), dict(segments=1, payload_bytes=64))
        tt.release.assert_not_called()
        tt.H2DSocket.return_value.barrier.assert_not_called()
        pages.close()
        pages.close()
        tt.release.assert_called_once()
        tt.H2DSocket.return_value.barrier.assert_called_once_with(timeout_ms=1000)
        self.assertIsNone(pages.meta)
        self.assertEqual(pages.stats()['segments'], 0)

    @patch.object(WeightPages, '_control_ops')
    def test_teardown_failure_clears_once(self, control_ops):
        tt = MagicMock()
        control_ops.return_value = (None, (tt.generic_op, [], None))
        pages = WeightPages(tt, None)
        pages.reserve([64])
        pages.add(np.zeros(16, 'I'))
        tt.H2DSocket.return_value.barrier.side_effect = TimeoutError
        with self.assertRaises(TimeoutError):
            pages.close()
        self.assertEqual(pages.stats()['segments'], 0)
        tt.reset_mock()
        pages.close()
        self.assertFalse(tt.mock_calls)


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN'), 'requires a free Blackhole device')
class WeightPageDeviceTests(unittest.TestCase):
    def test_grid_replay_and_ack_only_at_teardown(self):
        self.replay(private=False)

    def test_private_dma_replay(self):
        self.replay(private=True)

    def replay(self, private):
        import ttnn as tt

        card = tt.open_mesh_device(mesh_shape=tt.MeshShape(1, 1), trace_region_size=32 << 20)
        self.addCleanup(tt.close_mesh_device, card)
        pages = WeightPages(tt, card, private=private)
        self.addCleanup(pages.close)
        sizes = [64, 2 << 20, 92160*6, 92160*7, (1 << 20)+64]
        pages.reserve(sizes, segment_bytes=(2 << 20)+128)
        rng = np.random.default_rng(1017)
        chunks = [rng.integers(0, 1 << 32, n//4, dtype='I') for n in sizes]
        expected = [np.concatenate(chunks[:2]), np.concatenate(chunks[2:4]), chunks[4].copy()]
        locations = [(0, 0), (0, 64), (1, 0), (1, 92160*6), (2, 0)]
        for data, loc in zip(chunks, locations, strict=True):
            self.assertEqual(pages.add(data), loc)
            data.fill(0)  # no caller-owned storage may be used at replay
        meta = pages.finish()
        self.assertEqual(tuple(meta.shape), (3, 16))
        self.assertEqual(pages.stats()['payload_bytes'], sum(sizes))

        # The first pass covers all bytes, crossing both chunk boundaries. Each
        # core also returns to ordinary DRAM reads after multi-burst PCIe pulls.
        pitch = (16 << 10)+64
        full = [(i, start, min(pitch, x.nbytes-start)) for i, x in enumerate(expected)
                for start in range(0, x.nbytes, pitch)]
        varied = []
        for i in range(len(full)):
            segment = i % len(expected)
            length = (1 + i*31 % (pitch//64))*64
            start = int(rng.integers((expected[segment].nbytes-length)//64 + 1))*64
            varied.append((segment, start, length))
        invalid = [(0, 1, 64), (1, 0, 65), (2, expected[2].nbytes-64, 128),
                   (0, 0xffffffc0, 128), (3, 0, 64), (0, 0, 0)]
        count = len(full)+len(invalid)
        storage = Storage(SimpleNamespace(tt=tt, cards=[card]), 0, 1)
        self.addCleanup(storage.close)
        g = Graph(storage, 0, 1, [])
        try:
            table = np.zeros((count, 16), 'I')
            table[:, 2] = 64
            requests, out = g.const(table), g.empty(count, pitch//4)
            g.op('v41_host_pages', [meta, requests, out], [3, pitch], work=count,
                 scratch=pitch+128, defines={'WEIGHT_READ_SLICES': 1})
            fn, tensors, program = g.ops[0]
            kernel, = program.kernels
            kernel.config = tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_0, tt.NOC.NOC_0)
            program.kernels = [kernel]
            fn(tensors, program)
            tt.synchronize_device(card)
            g.capture()
            for reads in (full, varied, full[::-1]):
                table[:, :3] = reads+invalid
                sentinel = np.full((count, pitch//4), 0xdeadbeef, 'I')
                want = sentinel.copy()
                for i, (segment, offset, size) in enumerate(reads):
                    want[i, :size//4] = expected[segment][offset//4:(offset+size)//4]
                src = [host_u32(tt, x) for x in (table, sentinel)]
                for host, dst in zip(src, (requests, out)):
                    tt.copy_host_to_device_tensor(host, dst)
                tt.execute_trace(card, g.trace, blocking=False)
                np.testing.assert_array_equal(out.cpu().to_numpy(), want)
        finally:
            tt.synchronize_device(card)
            g.close()
        pages.close()
        self.assertEqual(pages.stats()['segments'], 0)

        # Return credits for one full ring and one partial ring, not the empty tail.
        partial = WeightPages(tt, card)
        self.addCleanup(partial.close)
        partial.reserve([8192, 4096, 4096, 4096], segment_bytes=8192)
        partial.add(np.zeros(2048, 'I'))
        partial.add(np.zeros(1024, 'I'))
        with self.assertRaises(ValueError):
            partial.finish()
        self.assertEqual(partial.stats()['segments'], 0)
