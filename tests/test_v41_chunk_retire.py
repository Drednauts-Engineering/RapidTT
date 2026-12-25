"""The results of the experts of a chunk on their way between the cards (chunk_layer_four.py), as a model of all four cards, and the program that
says which rows every expert gets (v41_chunk_expert_jobs.cpp), compiled for the host. CPU only."""
import ctypes as ct
import subprocess as sp
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np


class Experts(unittest.TestCase):
    def test_results_between_the_cards(self):
        """Simulate all 4 cards (rank 0,1 x card 0,1) executing chunk_layer_four._retire_duplex.

        A combine shares the program of the wires. It runs while they move data, so it may only use what earlier steps delivered.
        The owner has three packet slots and sends one step later. A short chunk: the steps of the frames whose rows exist, all on
        the first card."""
        from rapidtt.v41 import chunk_layer_four

        used = set()                                 # (rank, card, first, end) of every slot, addresses per bank

        def address(rank, q, t):
            start = t.buffer_address()
            used.add((rank, q.card, start, start + (t.shape[0] + 7) // 8 * t.buffer_page_size()))
            return start

        class Buf:
            free = 0

            def __init__(self, name, rows, cols, pitch=2048, offset=0, backing=None):
                self.name = name
                self.shape = (rows, cols)
                self.dtype = 'u32'
                self.pitch = pitch
                self.offset = offset
                self.backing = backing or self
                self.addr = Buf.free
                Buf.free += (rows + 7) // 8 * pitch

            def buffer_address(self):
                return self.addr

            def buffer_page_size(self):
                return self.pitch

        class MockTT:
            uint32 = 'u32'
            float32 = 'f32'

            def ProgramDescriptor(self, kernels=(), cbs=(), semaphores=()):
                return NS(kernels=list(kernels), cbs=list(cbs), semaphores=list(semaphores))

        n = 4096
        for home, rows in ((home, rows) for home in (0, 1) for rows in (n, *chunk_layer_four.SHORTS)):
            used.clear()
            # Record per-(rank, card) chronological op log
            ops_log = {(r, c): [] for r in (0, 1) for c in (0, 1)}
            layer = 0 if home == 0 else 20

            for rank in (0, 1):
                tt = MockTT()
                owner = (rank == home)
                qs = []
                xs = []
                replies = []
                for c in (0, 1):
                    q = NS(rank=rank, card=c, tt=tt)
                    qs.append(q)
                    mid = Buf(f'mid_r{rank}c{c}', 474 * 72, 512, 2048)
                    rot = Buf(f'rot_r{rank}c{c}', n, 5120, 10240)
                    y = Buf(f'y_r{rank}c{c}', 9216, 5120, 20480)
                    route = Buf(f'route_r{rank}c{c}', n, 32, 128)
                    index = Buf(f'index_r{rank}c{c}', n, 16, 64)
                    xs.append(NS(q=q, mid=mid, rotated=rot, y=y, route=route, index=index))
                    replies.append(NS(reply=Buf(f't_reply_r{rank}c{c}', 1024, 5120, 20480)))

                def mk_edges(r_cur):
                    class MockEdges:
                        def duplex_sparse(self, q, y, inv, in_packet, *, co=None, defer=False):
                            ev = ('sp', inv.first // 256, address(r_cur, q, in_packet))
                            if defer:
                                return [], NS(ev=ev)
                            ops_log[(r_cur, q.card)].append(('wire', ev, None, co and co[1]))

                        def duplex(self, q, out_packet, in_packet, *, pages, pipe=None, co=None):
                            sp_ev = pipe[1].ev if pipe else None
                            xf_ev = ('xf', address(r_cur, q, out_packet), pages[0], address(r_cur, q, in_packet), pages[1])
                            ops_log[(r_cur, q.card)].append(('wire', sp_ev, xf_ev, co and co[1]))

                    return MockEdges()

                def combine(q, ts):
                    # ts = [route_slice, idx_slice, pkt, y, (reply if owner), out]
                    return ('combine', ts[0].first // 256, address(rank, q, ts[2]),
                            address(rank, q, ts[4]) if owner else None, address(rank, q, ts[-1]))

                def fake_program(q, name, ts, **kw):
                    self.assertEqual(name, 'v41_chunk_expert_partial')
                    ops_log[(rank, q.card)].append(combine(q, ts))

                with patch.object(chunk_layer_four, 'program', fake_program), \
                        patch.object(chunk_layer_four, '_partial_beside', lambda q, ts, r, own: ([], combine(q, ts))):
                    p = NS(layer=layer, owner=owner, edges=mk_edges(rank), t=replies, rows=rows)
                    chunk_layer_four.retire(p, xs, 0, n)
                if owner:                            # its first step only waits
                    for c in (0, 1):
                        ops_log[rank, c].insert(0, ('wire', None, None, None))

            # Verify exact wire lockstep & dataflow across all 4 cards!
            w_steps = [len([x for x in ops_log[(r, c)] if x[0] == 'wire']) for r in (0, 1) for c in (0, 1)]
            self.assertEqual(len(set(w_steps)), 1, f'mismatched wire step counts: {w_steps}')
            self.assertEqual(w_steps[0], {n: (10, 10), 512: (4, 6), 1024: (6, 8)}[rows][home], (home, rows, w_steps))

            # Execute step-by-step symbolic dataflow across all 4 cards:
            # Track exact symbolic content at every buffer address on every card!
            mem = {(r, c): {} for r in (0, 1) for c in (0, 1)}
            # Cursor per card into ops_log
            cur = {(r, c): 0 for r in (0, 1) for c in (0, 1)}

            def result(r, c, op):
                _, f_idx, pkt_addr, rep_addr, _ = op
                # The packet slot holds the exact sparse data for (r, f_idx)!
                self.assertEqual(mem[(r, c)].get(pkt_addr), ('sp_data', r, f_idx), (home, step, r, c, f_idx))
                if r != home:
                    return 'fold', r, f_idx
                # Owner MUST read exact non-owner fold for f_idx!
                self.assertEqual(mem[(r, c)].get(rep_addr), ('fold', 1 - home, f_idx), (home, step, r, c, f_idx))
                return 'final', f_idx

            for step in range(w_steps[0]):
                # 1. Execute Wire step on all 4 cards simultaneously
                wires = {}
                for r in (0, 1):
                    for c in (0, 1):
                        op = ops_log[(r, c)][cur[(r, c)]]
                        self.assertEqual(op[0], 'wire')
                        cur[(r, c)] += 1
                        wires[(r, c)] = op
                # A combine sees the memory before this step and shares no buffer with its wires.
                combined = {}
                for (r, c), (_, sp, xf, op) in wires.items():
                    if op is not None:
                        combined[r, c] = op[-1], result(r, c, op)
                        busy = {sp[2]} if sp else set()
                        if xf is not None:
                            busy |= {a for a, pages in (xf[1:3], xf[3:5]) if pages}
                        self.assertTrue(busy.isdisjoint(op[2:]), (home, step, r, c, op, busy))
                # Check local duplex_sparse symmetry (c0 <-> c1 on each rank)
                for r in (0, 1):
                    sp0, sp1 = wires[(r, 0)][1], wires[(r, 1)][1]
                    self.assertEqual(sp0 is None, sp1 is None)
                    if sp0 is not None:
                        # c0 sends frame sp0[1] to c1's pkt sp1[2]; c1 sends frame sp1[1] to c0's pkt sp0[2]
                        mem[(r, 1)][sp1[2]] = ('sp_data', r, sp0[1])
                        mem[(r, 0)][sp0[2]] = ('sp_data', r, sp1[1])
                # Check cross-host duplex symmetry (r0c <-> r1c for each card c)
                for c in (0, 1):
                    xf0, xf1 = wires[(0, c)][2], wires[(1, c)][2]
                    self.assertEqual(xf0 is None, xf1 is None)
                    if xf0 is not None:
                        _, o0, n_o0, i0, n_i0 = xf0
                        _, o1, n_o1, i1, n_i1 = xf1
                        self.assertEqual(n_o0, n_i1)
                        self.assertEqual(n_o1, n_i0)
                        val0 = mem[(0, c)][o0] if n_o0 else None
                        val1 = mem[(1, c)][o1] if n_o1 else None
                        if n_o0:
                            mem[(1, c)][i1] = val0
                        if n_o1:
                            mem[(0, c)][i0] = val1
                for card, (out_addr, value) in combined.items():
                    mem[card][out_addr] = value
                # 2. Execute any immediately following combine op on each card
                for r in (0, 1):
                    for c in (0, 1):
                        if cur[(r, c)] < len(ops_log[(r, c)]) and ops_log[(r, c)][cur[(r, c)]][0] == 'combine':
                            op = ops_log[(r, c)][cur[(r, c)]]
                            cur[(r, c)] += 1
                            mem[(r, c)][op[-1]] = result(r, c, op)

            # Verify every op consumed and every final frame landed in its owner's t.reply panels!
            for r in (0, 1):
                for c in (0, 1):
                    self.assertEqual(cur[(r, c)], len(ops_log[(r, c)]))
                    vals = [v for v in mem[(r, c)].values() if isinstance(v, tuple) and v[0] == 'final']
                    # Every shard owned by (r, c) has 4 frames (each with a unique f_idx)
                    owned = [4 * b + k for b in range(n // 1024) if (b // 2, b % 2) == (r, c) for k in range(4) if 256*(4 * b + k) < rows]
                    if rows < n:
                        self.assertEqual(owned, [*range(rows//256)] if (r, c) == (0, 0) else [])
                    got_f = sorted(v[1] for v in vals if v[1] in owned)
                    self.assertEqual(got_f, sorted(owned), (home, r, c, got_f, owned))
                    # Slots are the same memory or do not overlap at all.
                    slots = sorted(s[2:] for s in used if s[:2] == (r, c))
                    for (_, end), (start, _) in zip(slots, slots[1:]):
                        self.assertLessEqual(end, start, (home, r, c, slots))

    def test_the_program_of_the_jobs(self):
        """Experts that have a home on the card, and experts of host RAM with a replaceable home and without: their jobs, and the counts."""
        from rapidtt.v41.chunk_expert_products import caps
        import rapidtt

        kern = Path(rapidtt.__file__).resolve().parent / 'kernels' / 'v41_chunk_expert_jobs.cpp'
        prelude = r'''
#include <cassert>
#include <cstdint>
#include <cstring>
#define tt_l1_ptr
using u=uint32_t;
struct Tensor{u page; uint8_t* bank[8];};
static Tensor T[16];
static u rtargs[512];
alignas(64) static uint8_t L1[1<<21];
template<typename X> X get_arg_val(int i){return (X)rtargs[i];}
struct Acc{u id,bytes;
  uint64_t get_noc_addr(u page,u off=0) const{
    const Tensor& t=T[id]; assert(t.page==bytes);
    return (uint64_t)(uintptr_t)(t.bank[page%8]+(uint64_t)(page/8)*bytes+off);}};
inline u graph_first(){return rtargs[0];}
inline u graph_arg(u i){return rtargs[3+i];}
inline Acc graph_addr(u base,u bytes){return {base,bytes};}
inline Acc graph_mem(u i,u bytes){return graph_addr(graph_arg(i),bytes);}
inline u* graph_buf(){return (u*)L1;}
inline u* route_buf(){uintptr_t b=(uintptr_t)graph_buf();return (u*)((b+63)&~(uintptr_t)63);}
inline void invalidate_l1_cache(){}
inline void noc_async_read_barrier(){}
inline void noc_async_write_barrier(){}
inline void noc_async_read(uint64_t src,uintptr_t dst,u n){memcpy((void*)dst,(void*)(uintptr_t)src,n);}
inline void noc_async_write(uint64_t src,uint64_t dst,u n){memcpy((void*)(uintptr_t)dst,(void*)src,n);}
'''
        epilogue = r'''
extern "C" void bind(u id,u page,uint8_t* b0,uint8_t* b1,uint8_t* b2,uint8_t* b3,uint8_t* b4,uint8_t* b5,uint8_t* b6,uint8_t* b7){
  T[id].page=page;uint8_t* b[8]={b0,b1,b2,b3,b4,b5,b6,b7};for(int i=0;i<8;++i)T[id].bank[i]=b[i];}
extern "C" void args(const u* a,u n){memcpy(rtargs,a,n*4);}
extern "C" void run(){memset(L1,0xA5,sizeof L1);kernel_main();}
'''

        class Mem:
            def __init__(self, page, data):
                data = np.ascontiguousarray(data).view(np.uint8).reshape(-1)
                n = -(-len(data) // page)
                self.page, self.n = page, n
                flat = np.zeros(n * page, np.uint8); flat[:len(data)] = data
                pages = flat.reshape(n, page)
                self.banks = [np.concatenate([np.ascontiguousarray(pages[b::8]).reshape(-1).copy()
                                              if len(pages[b::8]) else np.zeros(page, np.uint8),
                                              np.zeros(page * 2, np.uint8)]) for b in range(8)]

            def bind(self, f, tid):
                f.bind(tid, self.page, *[x.ctypes.data for x in self.banks])

            def pages(self):
                out = np.zeros((self.n, self.page), np.uint8)
                for b in range(8):
                    k = len(out[b::8]); out[b::8] = self.banks[b][:k * self.page].reshape(k, self.page)
                return out

        m = 4096
        _, terms = caps(m)
        with tempfile.TemporaryDirectory() as td:
            src_txt = kern.read_text().replace('#include "v41_line_buffer.hpp"', '').replace('#include "v41_chunk_expert_bins.hpp"', '')
            cpp = Path(td) / 'disp_stg.cpp'
            so = Path(td) / 'disp_stg.so'
            cpp.write_text(prelude + src_txt + epilogue)
            defs = dict(CHUNK_ROWS=m, EXPERTS_TERMS=terms, GRAPH_SIDE=0, RAPIDTT_PANEL_CACHE=1)
            sp.run(['c++', '-std=c++20', '-O1', '-shared', '-fPIC', '-w',
                    *[f'-D{k}={v}' for k, v in defs.items()], str(cpp), '-o', str(so)], check=True)
            f = ct.CDLL(str(so))
            f.bind.argtypes = [ct.c_uint32] * 2 + [ct.c_void_p] * 8
            f.args.argtypes = [ct.c_void_p, ct.c_uint32]

            ids = np.argsort(np.random.default_rng(1214).random((m, 384)), axis=1)[:, :6]  # six different experts per row
            coeff = (1 + np.arange(6 * m) % 107).astype(np.float32) / 512
            route = np.zeros((m, 32), np.uint32)
            route[:, :6] = ids; route[:, 6:12] = coeff.view(np.uint32).reshape(m, 6)
            # Pick 30 active rank-0 experts: 10 in replaceable homes, and 20 in host RAM: a chunk puts none of them into the two empty homes
            active = sorted(int(e) for e in np.unique(ids) if e % 2 == 0)
            cached = set(active[:10])
            bank = np.zeros((384, 4), np.uint32)
            for idx, e in enumerate(active[:30]):
                bank[e] = (5 | 0xf0, (1 << 24) | (100 + idx), 64 * (4000 + e), 64 * (5000 + e))
            cap = 12
            addr = [(64 * (9000 + 3 * i), 64 * (9001 + 3 * i), 64 * (9002 + 3 * i)) for i in range(cap)]
            state = np.zeros(672, np.uint32); state[5] = cap
            tbl = state[16:272].reshape(64, 4); tbl[:, 3] = 384
            for i in range(cap):
                tbl[i, :3] = addr[i]
            for i, e in enumerate(sorted(cached)):
                tbl[i, 3] = e; state[272 + e] = (10 << 7) | (i + 1)
            state[4] = 20; state[656:660] = 0xffffffff

            pages = 192 + (6 * m + 46) // 40
            tens = [Mem(128, route), Mem(384 * 16, bank), Mem(64, np.zeros(16, np.uint32)),
                    Mem(64, np.zeros(16, np.uint32)), Mem(64, np.zeros(16, np.uint32)),
                    Mem(64, np.zeros((m, 16), np.uint32)), Mem(320, np.zeros((pages, 80), np.uint32)),
                    Mem(64, np.zeros(16, np.uint32)), Mem(2688, state), Mem(64, np.zeros(16, np.uint32))]
            for i, t in enumerate(tens):
                t.bind(f, i)
            extra = [m, 50, 0, cap, *[a for x in addr for a in x], *([0] * (3 * (64 - cap)))]
            a_arr = np.array([0, 1, 1, *range(10), *extra], np.uint32)
            f.args(a_arr.ctypes.data, len(a_arr))
            f.run()

            jobs = tens[6].pages().view(np.uint32).reshape(-1, 80)
            n_jobs = int(jobs[0, 77])
            self.assertEqual(n_jobs, 30)
            n_hit = n_filled = n_cold_pcie = 0
            for j in range(n_jobs):
                gu, dn, seg, f1 = int(jobs[j, 69]), int(jobs[j, 70]), int(jobs[j, 71]), int(jobs[j, 72])        # f1: the home that it gets
                self.assertEqual((gu, dn), (1, 1))                      # compact, or as packets
                if seg == 0:
                    n_hit += 1
                else:
                    n_cold_pcie += 1
                    n_filled += f1 != 0
            self.assertEqual(n_hit, 10)
            self.assertEqual(n_filled, 0)
            self.assertEqual(n_cold_pcie, 20)
            # Verify supply.stats rocket counter consistency: sum(pulls) == 3 * ram_jobs!
            st_out = tens[7].pages().view(np.uint32).reshape(-1)
            ram_jobs = int(st_out[2]) | (int(st_out[3]) << 32)
            pulls = sum(int(st_out[4 + 2 * k]) | (int(st_out[5 + 2 * k]) << 32) for k in range(3))
            self.assertEqual(ram_jobs, 20)
            self.assertEqual(pulls, 3 * ram_jobs)
            self.assertEqual(st_out[:2].tolist(), [10, 10])                 # on the card, compact


if __name__ == '__main__':
    unittest.main()
