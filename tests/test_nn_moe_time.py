"""Where the time of the experts (nn/moe.py) goes, core by core:

    bin/rapidtt python -m tests.on_cards tests.test_nn_moe_time

It runs the kernels of the experts with stamps: copies of them, made here, in which a core writes down when things happen. They stay as they are.
The stamps cost less than 1 %: the first line of a table says how long the program takes with and without them."""
import json
import os
from pathlib import Path
import time
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.nn import moe
from rapidtt.nn.launch import KERNELS, Launch
from rapidtt.nn.moe import Experts, Shape
from rapidtt.nn.rows import Rows, everywhere
from rapidtt.nn.weights import TILE_BYTES
from tests import test_nn_moe

SIMULATED = 'RAPIDTT_SIMULATED' in os.environ
CLOCK = 1350                        # in a us
SIDE, UNITS = 128, 24               # words of a processor, and how many units of a core have a place there
# What a processor writes, and where. Movers: start, z collected (the last core), z there, sums ready, the place of the parts free, sums sent, all
# parts there, end; then when each group of weights was handed over
START, HAVE, Z, SUMS, FREE, SENT, ALL, END, GROUPS = range(9)
# Compute, PACK: start, and end of the adding up; then of every unit when the second tiles of up are ready (mxfp4), h, those of down, and the sums.
# UNPACK: when all parts were there, and for every unit how long it waited for weights of up, and of down
HELP = '''
namespace stamps {
inline volatile uint32_t* word(uint32_t side, uint32_t i) { return reinterpret_cast<volatile uint32_t*>(get_common_arg_val<uint32_t>(2))+side*%d+i; }
inline uint32_t now() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }
[[maybe_unused]] uint32_t unit = 0, waited = 0;
}
''' % SIDE
MOVER = '*stamps::word(side, {}) = stamps::now();'
PACK = '    PACK((ckernel::tensix_sync(), *stamps::word(3, {}) = stamps::now()));\n'
WAITED = '    UNPACK((*stamps::word(2, 8+2*stamps::unit+{}) = stamps::waited, stamps::waited = 0));\n'
# {0} is what stood there
CHANGES = dict(
    nn_experts_io=[
        ('#include "nn_experts.hpp"\n', '{0}'+HELP),
        ('    const uint32_t me = this_core(), z =', '    '+MOVER.format(START)+'\n{0}'),
        ('            mcast::write(to, nn::over(0, cores-1, to), width*z_bytes, cores-1);\n', '            '+MOVER.format(HAVE)+'\n{0}'),
        ('            cb_push_back(cb_z, width);\n            z = nullptr;\n', '{0}            '+MOVER.format(Z)+'\n'),
        ('    if (z) cb_push_back(cb_z, width);\n', '    if (z) '+MOVER.format(Z)+'\n{0}'),
        ('            cb_push_back(r.cb, group);\n', '{0}            if (handed <= 3*%d) ' % UNITS+MOVER.format(f'{GROUPS-1}+handed')+'\n'),
        ('        cb_wait_front(cb_sum, width);\n', '{0}        '+MOVER.format(SUMS)+'\n'),
        ('        if (works) nn::until(nn::words(go), 1);\n', '{0}        '+MOVER.format(FREE)+'\n'),
        ('        for (uint32_t i = side; i < lines; i += 2) nn::raise(i, arrived);\n', '{0}        '+MOVER.format(SENT)+'\n'),
        ('        nn::until(nn::words(arrived), workers);\n', '{0}        '+MOVER.format(ALL)+'\n'),
        ('    noc_async_write_barrier();\n    noc_async_atomic_barrier();\n', '{0}    '+MOVER.format(END)+'\n')],
    nn_experts_compute=[
        ('#include "nn_mxfp4.hpp"\n', '{0}'+HELP),
        ('''    cb_wait_front(cb, n);
    cb_wait_front(experts::twin(cb), n);
''', '    UNPACK((stamps::waited -= stamps::now()));\n{0}    UNPACK((stamps::waited += stamps::now()));\n'),
        ('    Format::prepare(cb, 0, up_tiles);\n', '{0}'+PACK.format('8+4*stamps::unit')),
        ('    cb_push_back(cb_hidden, columns);\n', '{0}'+PACK.format('9+4*stamps::unit')+WAITED.format(0)),
        ('    Format::prepare(cb, up_tiles, tiles-up_tiles);\n', '{0}'+PACK.format('10+4*stamps::unit')),
        ('    cb_pop_front(twin(cb), tiles);\n',
         '{0}'+PACK.format('11+4*stamps::unit')+WAITED.format(1)+'    if (stamps::unit < %d) ++stamps::unit;\n' % (UNITS-1)),
        ('    cb_wait_front(cb_parts, each*heap);\n', '{0}    UNPACK((*stamps::word(2, 0) = stamps::now()));\n'),
        ('    cb_pop_front(cb_parts, each*heap);\n', '{0}'+PACK.format(1)),
        ('    const uint32_t workers = units.total < cores ? units.total : cores;\n    compute_kernel_hw_startup',
         '    PACK((*stamps::word(3, 0) = stamps::now()));\n{0}')])


def stamped(folder):
    """Makes the copies there. Returns their names for Launch."""
    names = {}
    for name, changes in CHANGES.items():
        s = (KERNELS/f'{name}.cpp').read_text()
        for old, new in changes:
            if s.count(old) != 1:
                raise ValueError(f'{name}.cpp has changed: {s.count(old)} times {old!r}')
            s = s.replace(old, new.replace('{0}', old))
        names[name] = f'{Path(folder).resolve()}/{name}'
        Path(names[name]+'.cpp').write_text(s)
    return names


class Where(test_nn_moe.Cards):
    trace_bytes = 64 << 20

    def clocks(self):
        """How far the clock of every core is ahead of that of core 0."""
        both = []
        for noc in 0, 1:
            p, table = Launch(self.cards), everywhere(self.cards, 2*len(Launch(self.cards).all)//16*16+16)
            p.buffer(noc, range(1), 'uint32', 1, page=128)
            p.move('../../tests/nn_clocks', range(1), noc, common=[table.buffer_address()], all=len(p.all))
            p.run(table, table)                     # it wants something to read, too
            both.append(self.read(table)[0][0, noc*len(p.all):][:len(p.all)].astype('<i4').astype(float))
        return (both[0]+both[1])/2, np.abs(both[0]-both[1]).max()/2

    def replay(self, run, times=20):
        """Runs it in a trace. Returns us of one, and the tables of the last runs of some replays."""
        tt, mesh = self.cards.tt, self.cards.mesh
        run()
        trace = tt.begin_trace_capture(mesh, cq_id=0)
        for _ in range(times):
            run()
        tt.end_trace_capture(mesh, trace, cq_id=0)
        tt.execute_trace(mesh, trace, cq_id=0, blocking=True)
        start = time.monotonic()
        for _ in range(5):
            tt.execute_trace(mesh, trace, cq_id=0, blocking=True)
        us, tables = 1e6*(time.monotonic()-start)/times/5, []
        for _ in range(0 if self.stamps is None else 5):
            tt.execute_trace(mesh, trace, cq_id=0, blocking=True)
            tables.append(self.read(self.stamps)[0].copy())
        tt.release_trace(mesh, trace)
        return us, tables

    def test_nano(self):
        """The part of Mistral 5 Nano that one of two cards has, 1 row and more."""
        names, (ahead, unsure) = stamped(self.folder), (np.zeros(110), 0) if SIMULATED else self.clocks()
        print(f'the clocks of the cores are up to {np.abs(ahead).max()/CLOCK:.1f} us apart, known to {unsure/CLOCK:.3f} us')
        inner, experts, cases = (256, 32, [(1, True)]) if SIMULATED else (2048, 320, [(1, True), (8, False), (32, False)])
        s = Shape(hidden=768, experts=experts, chosen=10, inner=inner, gated=False, activation='relu2')
        for format in 'bfp4', 'mxfp4':
            w = test_nn_moe.Random(self.rng)
            w.add('experts.up', (s.experts*s.io, inner), format)
            w.add('experts.down', (s.experts*inner, s.io), format)
            part = Experts(self.cards, w, 'experts', s)
            for most, same in cases:
                self.rng = np.random.default_rng(most)
                rows = Rows(self.cards, most)
                z = self.put(test_nn_moe.bf16(self.rng.standard_normal((rows.tile, s.io), 'f')))
                ids = np.broadcast_to(self.rng.permutation(s.experts)[:10*(1 if same else most)].reshape(-1, 10), (most, 10))
                table = self.table(s, part, most, ids, self.rng.random((most, 10), 'f')+.1, None)
                self.stamps = None
                plain, _ = self.replay(lambda: part.step(z, table, rows))
                self.stamps = stamps = everywhere(self.cards, 4*SIDE)

                class Stamped(Launch):
                    def kernel(self, config, name, cores, args, common, constants):
                        super().kernel(config, names[name], cores, args, (*common, stamps.buffer_address()), constants)
                with patch.object(moe, 'Launch', Stamped):
                    us, tables = self.replay(lambda: part.step(z, table, rows))
                units = len(set(ids.ravel()))*part.units
                what = dict(format=format, rows=most, inner=inner, units=units, us=round(us, 2), plain=round(plain, 2),
                            bytes=units*192*TILE_BYTES[format])
                print(f'{format}, inner {inner}, {most} rows, {units} units: {plain:.1f} us, with stamps {us:.1f}', flush=True)
                for t in tables[:5 if units < 500 else 2]:
                    print('RAW', json.dumps(what | self.events(t, ahead, min(UNITS, -(-units//len(t)))), separators=(',', ':')), flush=True)

    def events(self, table, ahead, units):
        """The clocks of all cores since the first one started, -1 for what did not happen, and how long UNPACK waited for weights."""
        t = table.astype(np.int64)
        when = t-np.round(ahead).astype(np.int64)[:, None] & 0xffffffff
        first = when[:, START].min()

        def of(side, *words):
            words = [side*SIDE+i for w in words for i in np.atleast_1d(w)]
            return np.where(t[:, words] == 0, -1, when[:, words]-first).tolist()
        return dict(io=[of(side, np.arange(GROUPS+3*units)) for side in (0, 1)], unpack=of(2, 0), pack=of(3, 0, 1, np.arange(8, 8+4*units)),
                    waited=t[:, 2*SIDE+8:][:, :2*units].tolist())


if __name__ == '__main__':
    unittest.main()
