"""Steps of the rank with the draft model: the engine that other tests use (engine, build_step), and simulators of its programs. CPU only.

1. The movers of the products of Gate/Up and Down in v41_weight_stream_io.cpp, in a randomized simulator (tests/sim/stream_pipe.cpp), with the defines of
   the descriptor.
2. The state update with the results of the experts on the real kernels (tests/sim/state_split.py).
3. A plan for a short last step stays beside the usual ones, also with the keys of a scan on every card.
4. No full garbage collection in a block (rapidtt/v41/gc_quiet.py): freeze after a capture, collect when a request retires."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

from rapidtt.spec import LAYOUT
from rapidtt.v41 import draft, executor, weight_stream
from tests import v41_graph, v41_draft
from tests.v41_graph import Census
from tests.v41_transfers import Addresses

ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT/'tests/sim'
PAGE = {2: 2560, 4: 4608, 8: 8704}


def engine(rank):
    """The engine that serves, with a draft model on its rank."""
    e = v41_graph.engine(rank)
    e.coverage = None
    e.dspark = True
    e.context = e.storage.context
    return v41_draft.attach(e) if rank == LAYOUT.draft_rank else e


def build_step(e, b, predict, graph=Addresses().of(Census)):
    with patch.object(executor, 'Graph', graph), patch.object(draft, 'Graph', graph):
        return executor.Step(e, b, 8, predict)


# ======================================================================================== 1. the movers of the shared expert
class SharedPipe(unittest.TestCase):
    """v41_weight_stream_io.cpp through the production descriptor (tests/sim/stream_pipe.cpp)."""
    GATE = [(5, 0, 0), (6, 0, 71), (7, 0, 2), (8, 0, 67)]              # rows, matrix, core
    DOWN = [(6, 1, 0), (6, 1, 49), (6, 1, 50), (8, 1, 109)]

    def test_movers(self):
        """As the engine runs them: core 0 multicasts the input. And without, when both movers of a core turn the rows into tiles,
        as in the projections that have no multicast."""
        kernels = ROOT/'rapidtt/kernels'
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp/'api/dataflow').mkdir(parents=True)
            (tmp/'internal').mkdir()
            for name in 'api/dataflow/dataflow_api.h', 'internal/firmware_common.h':
                (tmp/name).touch()

            def buf(tt, shape, words=False):
                return NS(buffer_address=lambda: 4096, shape=shape, dtype=tt.uint32 if words else tt.bfloat16,
                          buffer_page_size=lambda: shape[1]*(4 if words else 2))

            def run(item):
                from collections import defaultdict
                cast, bits, b, i, first = item
                tt = MagicMock()
                tt.RuntimeArgs.side_effect = lambda: defaultdict(dict)
                tt.CBDescriptor.side_effect = lambda n, r, formats: (n, formats)
                tt.ProgramDescriptor.side_effect = tt.KernelDescriptor.side_effect = NS
                tt.ComputeConfigDescriptor.side_effect = NS
                tt.TileDescriptor.side_effect = tt.CBFormatDescriptor.side_effect = lambda *a: a
                dev = NS(compute_with_storage_grid_size=lambda: NS(x=11, y=10))
                shape = weight_stream.midtile_shape(weight_stream.EXPERT[0], 8)
                x = buf(tt, shape if i else (b, 5120))
                y = buf(tt, (b, 5120) if i else shape, bool(i))
                jobs = buf(tt, (1, 80), True)
                dims = weight_stream.EXPERT[i]
                n, k, _, mode = dims
                shared = dict(target_shared=True, shared_cast=4096, shared_width=weight_stream.EXPERT[0][0]) if cast else {}
                plan = weight_stream.descriptor(tt, dev, dims, x, y, jobs, 1, y, 8, midtile=True, bits=bits, **shared)
                d = dict(plan.kernels[0].defines)
                assert ('RAPIDTT_CAST' in d) == cast, d
                assert d['RAPIDTT_PROJ'] == '1' and int(d['RAPIDTT_WEIGHT_PAGE']) == PAGE[bits], d
                assert d['RAPIDTT_PROJ_LAG'] == '0'
                pp = lambda a: a.buffer_page_size()
                defs = dict(BLOCKS=k//256, MODE=mode, GROUPS=1, M=8, ROWS=b, PITCH=int(d['RAPIDTT_WEIGHT_PAGE']),
                            BF16_CB=int(d['RAPIDTT_BF16_CB']), BURST=int(d['RAPIDTT_BURST']),
                            MIDTILES_PER_PAGE=int(d['RAPIDTT_MIDTILES']), XPAGE=pp(x), XPAGE_Y=pp(y), X_PAGES=x.shape[0],
                            Y_BYTES=y.shape[0]*pp(y), YROW_Y=pp(y), YROW_BYTES=pp(y), JOINED_BYTES=0,
                            FIRST=first, LENGTH=len(range(first, n//32, int(d['RAPIDTT_WORKERS']))), GROUP=0)
                label = f'Shared_FP{bits}_B{b}_{i}_{first}{"_cast"*cast}'
                text = ['#include <cstdint>', 'using U=uint32_t;', f'#define CASE_NAME "{label}"',
                        '#define MIDTILE_INPUT 1' if i else '#define MIDTILE_OUT 1',
                        *[f'#define {key} {val}' for key, val in d.items()],
                        *[f'constexpr U {key}={v};' for key, v in defs.items()],
                        'constexpr U PAGES[]={0,0,0,0,XPAGE,XPAGE_Y,320};', '#define ARG_PAGE_OF(n) PAGES[n]',
                        'struct CBDef { U id,size,page,share; };']
                cbs = [(form[0], size, form[2], formats[0][0] if j else 255) for size, formats in plan.cbs
                       for j, form in enumerate(formats)]
                text.append('constexpr CBDef CBS[] = {'+', '.join('{%d,%d,%d,%d}' % entry for entry in cbs)+'};')
                (tmp/f'{label}.hpp').write_text('\n'.join(text)+'\n')
                subprocess.run(['c++', '-w', '-O1', '-std=c++20', '-I.', '-I'+str(kernels),
                                f'-DCASE="{label}.hpp"', f'-DKSTREAM="{kernels}/v41_weight_stream_io.cpp"', str(SIM/'stream_pipe.cpp'), '-o', label],
                               check=True, cwd=tmp)
                r = subprocess.run(['./'+label, '9'], cwd=tmp, timeout=300, capture_output=True, text=True)
                return label, r.returncode, r.stdout[-400:] + r.stderr[-400:]
            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(run, [(True, 4, *case) for case in self.GATE+self.DOWN] +
                                        [(False, bits, *case) for bits in (4, 8) for case in self.GATE]))
        for label, code, out in results:
            self.assertEqual(code, 0, f'{label}: {out}')


# ======================================================================================== 2. the state update
class StateSim(unittest.TestCase):
    """hyper_streams and expert_fold (tests/sim/state_split.py)."""
    def test_residual_with_the_results_of_the_experts(self):
        script = SIM/'state_split.py'
        with tempfile.TemporaryDirectory() as tmp:
            os.symlink(ROOT/'rapidtt', Path(tmp)/'rapidtt')
            r = subprocess.run([sys.executable, '-B', str(script)], cwd=tmp, capture_output=True, text=True, timeout=900)
        self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-2000:])
        lines = [ln for ln in r.stdout.splitlines() if 'identical' in ln]
        self.assertGreaterEqual(len(lines), 12, r.stdout[-2000:])


# ======================================================================================== 3. short tails
class TailPlans(unittest.TestCase):
    """With the keys of the usual scans, and with those of a scan on every card."""
    def test_a_short_last_step_is_kept(self):
        from tests.test_v41_plan_cache import PlanCacheTests
        for scan in (False, True):
            for broken in (None, 'trace0', 'dram1', 'unfinished', 'prediction', 'unpriced'):
                with self.subTest(scan=scan, broken=broken):
                    t = PlanCacheTests()
                    t.setUp()
                    tag = ('tp4.scan',) if scan else ()
                    t.capacity = 8
                    initial = t.used.copy()
                    t.costs = {(8, False): ((34, 50), (26, 21)), (7, False): ((33, 41), (24, 19)),
                               (7, True): ((44, 58), (40, 19)), (6, True): ((41, 51), (39, 16))}
                    if broken != 'unpriced':
                        t.run_step(8, False, *tag)
                    hot = t.run_step(6, True, *tag)
                    if broken == 'trace0':
                        t.limit[0, 'trace'] = 34+32+32-1
                    if broken == 'dram1':
                        t.limit[1, 'dram'] = 21+256+32-1
                    if broken == 'unfinished':
                        hot.early = NS(segments=hot.commands.segments[:1])
                    t.run_step(7, broken == 'prediction', *tag)
                    self.assertEqual(bool(hot.commands.segments), broken is None)
                    if broken is None:
                        self.assertIs(t.run_step(6, True, *tag), hot)
                        # The plan of eight rows has gone, and what it costs is known. That of six rows and the short one stay.
                        self.assertEqual(set(t.cache.plans), {(6, True)+tag, (7, False)+tag})
                        self.assertIn((8, False)+tag, t.cache._charges)
                    t.cache.close()
                    self.assertEqual(t.used, initial)


# ======================================================================================== 4. garbage collection
class GCQuiet(unittest.TestCase):
    """What a captured plan consists of is frozen out of the automatic collections. A request that retires collects once."""
    def test_freeze_collect_refreeze(self):
        import gc
        import weakref
        from rapidtt.v41 import gc_quiet
        gc_quiet.install()
        self.addCleanup(gc_quiet.close)

        class Node:
            pass
        a, b = Node(), Node()
        a.peer, b.peer = b, a                 # a reference cycle: only the cyclic collector frees it
        alive = weakref.ref(a)
        del a, b
        gc_quiet.captured()
        self.assertGreater(gc.get_freeze_count(), 0)
        gc.collect()
        self.assertIsNotNone(alive())         # frozen objects are outside every collection
        gc_quiet.retired()
        self.assertIsNone(alive())            # retirement unfreezes and collects the cycle
        self.assertGreater(gc.get_freeze_count(), 0)      # the survivors are frozen again
        s = gc_quiet.stats()
        self.assertGreaterEqual(s['retired'], 1)
        self.assertIn('auto_max_ms', s)

    def test_executor_hooks(self):
        import inspect
        from rapidtt.v41 import gc_quiet
        e = executor.Executor.__new__(executor.Executor)
        e.slots, e.draft = {}, None
        with patch.object(gc_quiet, 'retired') as retired:
            e.retire([])                      # the per-step EOS sweep of run.generate retires nothing
            retired.assert_not_called()
            e.retire([object()])
            retired.assert_called_once_with()
        text = inspect.getsource(executor.Step.execute)
        self.assertIn('engine.recorded += 1\n            gc_quiet.captured()', text)
        self.assertIn('gc=gc_quiet.stats()', inspect.getsource(executor.Executor.stats))
        self.assertIn('gc_quiet.install()', inspect.getsource(executor.Executor.__init__))


if __name__ == '__main__':
    unittest.main()
