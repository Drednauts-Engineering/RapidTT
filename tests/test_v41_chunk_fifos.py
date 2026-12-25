"""What the chunks have to send between the cards. CPU only.

1. The FIFOs on each card (chunk_fifos.py): 128 KiB, all cards are told where they are, and which links reserve() opens.
2. No kernel uses the calls of the fabric that lose credits on Blackhole.
3. The exchanges (chunk_edges.Edges): both directions at once, all pages or only the rows that somebody needs, with another program in the same
   launch. Programs that share cores are refused."""
import gc
import struct
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np


class Links(unittest.TestCase):
    def test_fifos(self):
        from rapidtt.v41 import chunk_fifos as f, weight_stream, chunk_run
        self.assertEqual(f.SIZE, 131072)
        self.assertEqual(chunk_run.cb_guard(), 1_015_808)
        self.assertEqual(f.STUB, 128)

        free = [1133248, 1199680]
        opened_mesh = []
        opened_pairs = []

        class Pin:
            def __init__(self, c):
                self.c = c
                free[c] -= f.SIZE

            def buffer_address(self):
                return 0x150000 + 0x4000 * self.c

        def mk_sock(dev, cfg):
            opened_mesh.append((dev, cfg))
            return NS(dev=dev, cfg=cfg)

        def mk_pair(c0, c1, cfg):
            opened_pairs.append((c0, c1, cfg))
            return (NS(src=c0, cfg=cfg), NS(dst=c1, cfg=cfg))

        tt = NS(
            BufferType=NS(L1=1),
            CoreGrid=lambda x, y: (x, y),
            CoreCoord=lambda x, y: (x, y),
            MeshCoordinate=lambda x, y: (x, y),
            MeshCoreCoord=lambda d, c: (d, c),
            SocketConnection=lambda a, b: (a, b),
            SocketMemoryConfig=lambda bt, sz: (bt, sz),
            SocketConfig=lambda links, mem, **kw: (links, mem, kw),
            MeshSocket=mk_sock,
            create_socket_pair=mk_pair,
            ShardStrategy=NS(HEIGHT='height'),
            ShardOrientation=NS(ROW_MAJOR='rows'),
            create_sharded_memory_config=lambda shape, grid, st, orientation: ('sharded', shape),
            synchronize_device=lambda c: None,
            get_memory_view=lambda c, k: NS(largest_contiguous_bytes_free_per_bank=free[c]),
        )

        def fake_host(t, data):
            self.assertEqual(data.shape, (3520, 1024))
            self.assertEqual(data.nbytes, 110 * 131072)
            return NS(to=lambda c, cfg: Pin(c))

        e = NS(
            device=NS(tt=tt, cards=[0, 1]),
            storage=NS(fixed=[{'dec': 1}, {'dec': 2}]),
            link=NS(rank=0, dest=BytesIO(), source=BytesIO(struct.pack('<2I', 0x160000, 0x164000))),
        )
        with patch.object(weight_stream, 'host_u32', fake_host):
            pins, prior = f.reserve(e)
        self.assertEqual(prior, [1133248, 1199680])
        self.assertEqual([p.c for p in pins], [0, 1])
        self.assertEqual(f.l1(e), [n - f.SIZE for n in (1133248, 1199680)])
        self.assertEqual(len(opened_mesh), 2)
        self.assertEqual(len(opened_pairs), 1)
        self.assertEqual(set(e.chunk_duplex.keys()), {0, 1})
        self.assertIsNotNone(e.chunk_duplex_local)
        # The other rank gets the places of this one, and every graph those of all four cards.
        self.assertEqual(e.link.dest.getvalue(), struct.pack('<2I', 0x150000, 0x154000))
        for pool in e.storage.fixed:
            self.assertEqual(pool['links.rx'], (0x150000, 0x154000, 0x160000, 0x164000))

    def test_credits_are_waited_for(self):
        from rapidtt.v41.graph import KERNELS
        forbidden = (
            'send_current_slot_stateful_non_blocking',
            'send_current_slot_non_blocking',
            'send_payload_flush_non_blocking_from_address',
            'setup_stateful_send_cmd_bufs',
        )
        for name in ('v41_chunk_send.cpp', 'v41_chunk_send_sparse.cpp', 'v41_chunk_exchange.cpp'):
            src = (Path(KERNELS) / name).read_text()
            for tok in forbidden:
                self.assertNotIn(tok, src, f'{name} must not use {tok}')
        # What was written before is on its way when the router gets a credit.
        src = (Path(KERNELS)/'v41_chunk_exchange.cpp').read_text()
        for name in ('dupx_fabric_send_hdr_and_data', 'dupx_fabric_send_hdr_only'):
            body = src[src.index(f'void {name}('):]
            body = body[:body.index('#else')]
            self.assertLess(body.index('noc_async_writes_flushed(noc_index)'), body.index('noc_inline_dw_write<InlineWriteDst::REG>(credit_noc_addr'))

    def test_exchanges(self):
        from rapidtt.v41 import chunk_send, chunk_exchange, chunk_edges

        class FakeTT:
            FabricConfig = NS(FABRIC_2D='2D')
            SocketEndpoint = NS(SENDER='S', RECEIVER='R')
            DataMovementProcessor = NS(RISCV_0='R0', RISCV_1='R1')
            NOC = NS(NOC_0='N0', NOC_1='N1')
            uint32 = 'u32'

            @staticmethod
            def get_fabric_config(dev): return '2D'
            @staticmethod
            def get_tt_fabric_max_payload_size_bytes(): return 4352
            @staticmethod
            def get_fabric_kernel_defines(dev, kind): return [('FABRIC_2D', '1'), ('ROUTING_MODE', '162')]
            @staticmethod
            def setup_fabric_connection(dev, a, b, lane, sem, core): return [10 + lane, 20 + lane, 30 + lane]
            @staticmethod
            def CoreCoord(x, y): return NS(x=x, y=y)
            @staticmethod
            def CoreRange(a, b): return NS(start=a, end=b)
            @staticmethod
            def CoreRangeSet(rs): return NS(ranges=lambda: list(rs))
            @staticmethod
            def RuntimeArgs():
                class RA(dict):
                    def __getitem__(self, k):
                        return self.setdefault(k, {})
                return RA()
            @staticmethod
            def TensorAccessorArgs(t):
                return NS(get_compile_time_args=lambda: [2, 2048], get_common_runtime_args=lambda: [])
            @staticmethod
            def DataMovementConfigDescriptor(p, n): return NS(proc=p, noc=n)
            @staticmethod
            def KernelDescriptor(**kw): return NS(**kw)
            @staticmethod
            def CBFormatDescriptor(i, dt, sz): return NS(id=i, dtype=dt, size=sz)
            @staticmethod
            def CBDescriptor(tot, cores, fmts): return NS(total_size=tot, core_ranges=cores, fmts=fmts)
            @staticmethod
            def ProgramDescriptor(kernels=(), cbs=(), semaphores=()):
                return NS(kernels=list(kernels), cbs=list(cbs), semaphores=list(semaphores))
            @staticmethod
            def generic_op(io, desc): pass

        tt = FakeTT()

        def mk_sock(lanes, cfg_addr):
            return NS(
                get_active_cores=lambda: [NS(core_coord=NS(x=x, y=y), device_coord=0) for x, y in lanes],
                get_connection_config=lambda: list(lanes),
                get_fabric_node_id=lambda role, dev: (role, dev),
                get_config_buffer_address=lambda: cfg_addr,
            )

        def mk_buf(shape, addr, page=2048):
            return NS(shape=shape, buffer_address=lambda: addr, buffer_page_size=lambda: page)

        def mk_graph(rank, card):
            ops = []
            order = []
            g = NS(
                tt=tt, device=f'c{card}', rank=rank, card=card, ops=ops, order=order,
                weights={'links.rx': (0x140000, 0x141000, 0x142000, 0x143000)},
                empty=lambda r, w: mk_buf((r, w), 0x800000 + len(ops) * 64, 64),
                const=lambda data: mk_buf(data.shape, 0x820000, 64),
                temp=lambda nm, r, w: mk_buf((r, w), 0x810000 + len(ops) * 64, 64),
            )
            def append(fn, io, desc):
                order.append((g, len(ops)))
                ops.append((fn, io, desc))
            g.append = append
            return g

        e = NS(
            edges=NS(tt=tt, rank=0, local={}),
            chunk_sockets={(0, 0): mk_sock(chunk_send.WIDE[0], 0x5600), (1, 0): mk_sock(chunk_send.WIDE[0], 0x5600)},
            chunk_local={(1, 2048): (mk_sock(chunk_send.LOCAL[1], 0x5500), mk_sock(chunk_send.LOCAL[1], 0x5500))},
            chunk_duplex={0: mk_sock(chunk_send.WIDE[0], 0x5700), 1: mk_sock(chunk_send.WIDE[0], 0x5700)},
            chunk_duplex_local=(mk_sock(chunk_send.LOCAL[1], 0x5800), mk_sock(chunk_send.LOCAL[1], 0x5800)),
        )
        edges = chunk_edges.Edges(e)
        g0 = mk_graph(0, 0)

        # Fake v41_chunk_expert_partial combine on x<=9 (disjoint from col 10!)
        comb_cores = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(0, 0), tt.CoreCoord(7, 7))])
        comb_desc = tt.ProgramDescriptor(
            kernels=[tt.KernelDescriptor(kernel_source='v41_chunk_expert_partial_compute.cpp', core_ranges=comb_cores)],
            cbs=[tt.CBDescriptor(4096, comb_cores, [tt.CBFormatDescriptor(0, tt.uint32, 4096)])],
        )
        comb_io = [mk_buf((16, 16), 0x10000)]

        # 3-way fusion (@pf-ep 8-step EP return): duplex_sparse(co=v41_chunk_expert_partial, defer=True) -> duplex(pipe=...)
        y = mk_buf((1536, 5120), 0x20000, 20480)
        inv = mk_buf((256, 16), 0x30000, 64)
        sp_in = mk_buf((8 * (1 + 320 * 6), 512), 0x40000, 2048)
        sp_io, sp_desc = edges.duplex_sparse(g0, y, inv, sp_in, co=(comb_io, comb_desc), defer=True)
        # Verify sparse defines + EXPERTS_PIPE=1 + 128 KiB FIFO + Dual-NoC
        sp_k_defs = [dict(k.defines) for k in sp_desc.kernels if 'v41_chunk_exchange' in str(k.kernel_source)]
        self.assertEqual(len(sp_k_defs), 2)
        self.assertTrue(all(d['RAPIDTT_WIRE_SPARSE'] == '1' and d['RAPIDTT_WIRE_FIFO'] == '131072' and d['EXPERTS_PIPE'] == '1' for d in sp_k_defs))

        # Now fuse cross-host duplex on WIDE[0] with sp_desc (LOCAL[1] + x<=7)!
        x_out = mk_buf((2560, 512), 0x50000, 2048)
        x_in = mk_buf((2560, 512), 0x60000, 2048)
        edges.duplex(g0, x_out, x_in, pipe=(sp_io, sp_desc))
        self.assertEqual(len(g0.ops), 1)
        _, merged_io, merged_desc = g0.ops[0]
        # 5 kernels: v41_chunk_expert_partial (x<=7) + 2 sparse duplex (LOCAL[1]) + 2 cross duplex (WIDE[0])
        self.assertEqual(len(merged_desc.kernels), 5)
        self.assertTrue(len(merged_io) >= 6)

        # Verify core overlap is rejected!
        bad_cores = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(10, 0), tt.CoreCoord(10, 1))])
        bad_desc = tt.ProgramDescriptor(kernels=[tt.KernelDescriptor(kernel_source='bad.cpp', core_ranges=bad_cores)])
        with self.assertRaises(ValueError):
            edges.duplex(g0, x_out, x_in, co=([mk_buf((16, 16), 0x71000)], bad_desc))
        with self.assertRaises(ValueError):
            chunk_send.program(g0, e.chunk_sockets[0, 0], x_out, 0, 2, co=([mk_buf((16, 16), 0x72000)], bad_desc))
        self.assertEqual(len(g0.ops), 1)


if __name__ == '__main__':
    unittest.main()
