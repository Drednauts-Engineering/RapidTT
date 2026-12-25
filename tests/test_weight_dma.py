"""expert2 (WT006): PMD-sized private DMA segments are 2 MiB aligned, advised
MADV_HUGEPAGE before the first write, fully populated before the read-only pin,
and publish the same table rows and payload bytes as the 4 KiB path. They are made of pages of 2 MiB, as far as the kernel can make them."""
import ctypes as c
import mmap
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from rapidtt import weight_dma
from rapidtt.v41.host_pages import WeightPages

HUGE = 2 << 20


class DeviceTests(unittest.TestCase):
    """TT-Metal calls the only card that a process sees 0, whichever it is."""
    def test_by_the_address(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for n, address in enumerate(('0000:01:00.0', '0000:02:00.0')):
                (folder/'devices'/address).mkdir(parents=True)
                (folder/f'class/tenstorrent!{n}').mkdir(parents=True)
                (folder/f'class/tenstorrent!{n}/device').symlink_to(folder/'devices'/address)
            seen = {(0,): '/dev/tenstorrent/0', (1,): '/dev/tenstorrent/1'}
            for cards, want in {**seen, (0, 1): '/dev/tenstorrent/0'}.items():
                text = ''.join(f'{section}:\n'+''.join(f'  {i}: {value(card)}\n' for i, card in enumerate(cards)) for section, value in (
                    ('arch', lambda card: 'blackhole'), ('chip_unique_ids', lambda card: 141176419124512+card),
                    ('chip_pci_bdfs', lambda card: f'0000:0{card+1}:00.0')))
                (folder/'cluster.yaml').write_text(text+'chips_with_mmio:\n  - 0: 0\n')
                tt = SimpleNamespace(cluster=SimpleNamespace(serialize_cluster_descriptor=lambda: str(folder/'cluster.yaml')))
                self.assertEqual(weight_dma.device_file(tt, 0, folder/'class'), want)
                self.assertEqual(weight_dma.chips(tt)[0], (141176419124512+cards[0], f'0000:0{cards[0]+1}:00.0'))
                self.assertEqual(len(weight_dma.chips(tt)), len(cards))
            self.assertEqual(weight_dma.device_file(tt, 1, folder/'class'), '/dev/tenstorrent/1')
            with self.assertRaises(ValueError):             # a chip of the other host
                weight_dma.device_file(tt, 2, folder/'class')


class PageTests(unittest.TestCase):
    def test_whole(self):
        """Memory with 4 KiB pages gets 2 MiB ones, and keeps what others have written."""
        n = 8
        room = mmap.mmap(-1, (n+1)*HUGE, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        self.addCleanup(room.close)
        base = c.addressof(c.c_char.from_buffer(room))
        shift = -base % HUGE
        data = np.random.default_rng(3).integers(0, 256, n//2*HUGE, 'B').tobytes()
        room[shift:shift+len(data)] = data                  # the second half has nobody touched yet
        pages = range(base+shift, base+shift+n*HUGE, HUGE)
        left = weight_dma.whole(pages, n)
        self.assertEqual(room[shift:shift+n*HUGE], data+bytes(n//2*HUGE))
        self.assertLessEqual(set(left), set(pages))
        huge = here = 0
        for line in Path('/proc/self/smaps').read_text().splitlines():
            head = line.split(None, 1)[0]
            if '-' in head and not head.endswith(':'):
                a, b = (int(x, 16) for x in head.split('-'))
                here = a < pages[-1]+HUGE and pages[0] < b
            elif here and head == 'AnonHugePages:':
                huge += int(line.split()[1]) << 10
        self.assertGreaterEqual(huge, (n-len(left))*HUGE)

    def test_patience(self):
        """If nothing can be made, it says where, and does not go on trying."""
        libc = MagicMock()
        libc.madvise.side_effect = lambda at, size, what: -(what.value if hasattr(what, 'value') else what == weight_dma.COLLAPSE)
        self.assertEqual(weight_dma.whole(range(0, 20*HUGE, HUGE), 3, libc), list(range(0, 20*HUGE, HUGE)))
        self.assertEqual(libc.madvise.call_count, 6)

    def test_forget(self):
        with tempfile.TemporaryDirectory() as folder, patch('os.posix_fadvise') as told:
            for name, size in ('a', HUGE), ('b/c', 3*HUGE), ('b/d', HUGE-1):
                path = Path(folder, name)
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(bytes(size))
            weight_dma.forget(folder)
            weight_dma.forget(folder+'/nothing')
        self.assertEqual([x.args[1:] for x in told.call_args_list], [(0, 0, os.POSIX_FADV_DONTNEED)]*2)


class HugeSegmentTests(unittest.TestCase):
    def setUp(self):
        shm = SimpleNamespace(f_bavail=(2 << 20)//4096, f_frsize=4096)
        self.enterContext(patch('rapidtt.v41.host_pages.os.statvfs', return_value=shm))
        self.driver = self.enterContext(patch('rapidtt.weight_dma._driver'))
        self.enterContext(patch('rapidtt.weight_dma.device_file', return_value='/dev/tenstorrent/3'))

    def pages(self):
        tt, card, status, meta = [MagicMock() for _ in range(4)]
        card.get_device_ids.return_value = [3]
        status.cpu.return_value.to_numpy.return_value = np.array([[1]], 'I')
        meta.cpu.return_value.to_numpy.return_value = np.array([[0, 0, 42]], 'I')
        ops = ((tt.lookup, [None, status, meta], None), (tt.release, [], None))
        self.enterContext(patch.object(WeightPages, '_control_ops', return_value=ops))
        lib = self.driver.return_value
        lib.tt_device_open.return_value = lib.tt_unpin_pages.return_value = lib.tt_device_close.return_value = 0
        self.pinned = []
        addresses = iter([0x100000000, 0x200000000, 0x300000000])

        def pin(dev, ptr, size, flags, dma, unused):
            # Snapshot the pinned bytes: every page must already hold data.
            view = (c.c_char*size).from_address(ptr)
            self.pinned.append((ptr, size, flags, bytes(view)))
            dma._obj.value = next(addresses)
            return 0
        lib.tt_pin_pages.side_effect = pin
        pages = WeightPages(tt, card, private=True)
        self.addCleanup(pages.close)
        return pages, lib

    def test_huge_segments_are_aligned_populated_and_unchanged_in_table(self):
        pages, lib = self.pages()
        rng = np.random.default_rng(6)
        # Segment 0: two chunks, not a PMD multiple. Segment 1: exactly one PMD.
        # Segment 2: below one PMD keeps the original 4 KiB path.
        sizes = [HUGE+64, 192, HUGE, 4096+64]
        chunks = [rng.integers(0, 256, n, dtype='B') for n in sizes]
        pages.reserve(sizes, segment_bytes=HUGE+256)
        for x in chunks:
            pages.add(x.copy())
        self.assertEqual(len(self.pinned), 3)
        lengths = [HUGE+256, HUGE, 4096+64]
        for (ptr, size, flags, raw), length in zip(self.pinned, lengths, strict=True):
            self.assertEqual(flags, 8)
            if length >= HUGE:
                self.assertEqual(ptr % HUGE, 0)
                self.assertEqual(size, -(-length//HUGE)*HUGE)
                self.assertFalse(any(raw[length:]))
            else:
                self.assertEqual(size, 8192)
        self.assertEqual(self.pinned[0][3][:HUGE+256], chunks[0].tobytes()+chunks[1].tobytes())
        self.assertEqual(self.pinned[1][3], chunks[2].tobytes())
        self.assertEqual(self.pinned[2][3][:4096+64], chunks[3].tobytes())
        pages.finish()
        table = pages.tt.host_tensor_from_bytes.call_args.args[0].view('I').reshape(3, 16)
        np.testing.assert_array_equal(table[:, :4], [[0, 1, 42, HUGE+256], [0, 2, 42, HUGE],
                                                     [0, 3, 42, 4096+64]])
        pages.close()
        self.assertCountEqual([x.args[1:3] for x in lib.tt_unpin_pages.call_args_list],
                              [(p, n) for p, n, *_ in self.pinned])

    def test_the_page_cache(self):
        """Only what is too much for the free memory drops the weights that others have read."""
        for many, times in (weight_dma.MANY, 0), (HUGE, 1):
            with patch.object(weight_dma, 'MANY', many), patch.object(weight_dma, 'forget') as forget:
                pages, _ = self.pages()
                pages.reserve([HUGE])
                pages.add(np.zeros(HUGE, 'B'))
            self.assertEqual(forget.call_count, times)

    def test_hugepage_advice_precedes_first_write(self):
        events = []
        real_madvise = mmap.mmap.madvise

        class Probe(mmap.mmap):
            def madvise(self, *args):
                events.append(('madvise', args))
                return real_madvise(self, *args)

            def __setitem__(self, key, value):
                events.append(('write', key.start))
                return super().__setitem__(key, value)

        with patch('rapidtt.weight_dma.mmap.mmap', Probe):
            pages, lib = self.pages()
            pages.reserve([HUGE+64], segment_bytes=HUGE+64)
            pages.add(np.ones(HUGE+64, 'B'))
        kind, args = events[0]
        self.assertEqual(kind, 'madvise')
        self.assertEqual(args[0], mmap.MADV_HUGEPAGE)
        shift, size = args[1], args[2]
        self.assertEqual(size, 2*HUGE)
        self.assertEqual(events[1], ('write', shift))
        ptr, n, _, raw = self.pinned[0]
        self.assertEqual(n, 2*HUGE)
        self.assertEqual(raw, b'\1'*(HUGE+64)+bytes(HUGE-64))


@unittest.skipIf('RAPIDTT_SIMULATED' in os.environ, 'the simulator has no RAM of a host to pin')
class OnCards(unittest.TestCase):
    """On any cards: bin/rapidtt python -m tests.on_cards tests.test_weight_dma.OnCards"""
    def test_own_memory(self):
        """Every card reads what has been pinned for it, and each has got something else."""
        from rapidtt.nn.launch import Launch
        from rapidtt.nn.rows import everywhere
        from tests.on_cards import cards
        c, size = cards(), 64 << 10
        self.addCleanup(c.close)
        tt, table, want = c.tt, np.zeros((c.n, 16), '<u4'), []
        for i in range(c.per_host):
            card = SimpleNamespace(get_device_ids=lambda: [c.mesh.get_device_ids()[i]])
            memory = weight_dma.DMASegments(tt, card, [size], 0)
            self.addCleanup(memory.close)
            want.append(np.random.default_rng(c.first+i).integers(0, 256, size, 'B'))
            memory.add(0, 0, want[-1])
            table[c.first+i, :2] = memory.table[0, :2]
            print(f'card {c.first+i}: {weight_dma.device_file(tt, *card.get_device_ids())}, {weight_dma.chips(tt)}', flush=True)
        like, out, p = everywhere(c, 16), everywhere(c, size//4), Launch(c)
        where = c.put(np.repeat(table, like.shape[0], 0), tt.uint32, split=0, layout=tt.ROW_MAJOR_LAYOUT, memory=like.memory_config())
        p.move('../../tests/host_copy', [0], common=[where.buffer_address(), out.buffer_address()], bytes=size)
        p.run(where, out)
        for got, data in zip(c.read(out), want, strict=True):
            np.testing.assert_array_equal(got[0].view('B'), data)


if __name__ == '__main__':
    unittest.main()
