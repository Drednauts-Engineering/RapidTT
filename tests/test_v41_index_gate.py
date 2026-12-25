"""The projections and the rotation of the index queries end early in a step whose rows rank nothing."""
from collections import defaultdict
from itertools import product
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from rapidtt.kernel_files import KERNELS
from rapidtt.v41.executor import controls
from rapidtt.v41.index import _index
from rapidtt.v41.kv_plan import LONG_CONTEXT, configure, plan, slot_count
from tests.test_v41_compressor_inputs import Plan
from tests.v41_graph import engine


def graph(layer, b):
    """The index of one lookup layer on the hub of its rank."""
    st = engine(layer//20).storage
    st.slots = slot_count(LONG_CONTEXT)
    tt = st.dev.tt
    tt.CBFormatDescriptor = lambda *args: args
    tt.CBDescriptor = lambda size, cores, formats: (size, formats)
    g = Plan(st, 0, b, [])
    g.layer = layer
    g.index_scan = 'hub'
    # Prebound panels as in FlyPlanTests.
    for name, t in g.dev.store.tensors.items():
        if name.startswith(f'blk.{layer}.') and 'indexer' in name:
            g.weights['vector',name] = g.empty(np.prod(t.shape)//1024, 1024)
            g.dev.pinned[name] = (0,*t.shape,0x9000)
    if layer>20:
        g.temp('attn.blocks', b, 2048)
    spec = plan(layer, b)
    _index(g, spec, g.empty(b,5120), g.empty(b,1280), g.empty(b,512) if layer<=20 else None, g.temp('attn.selected', b, 512))
    return g


def steps(first, rows, slots):
    """(positions, slots) of steps whose farthest row is just before position `first`, there, or behind it: of one sequence, and of several."""
    for end in (rows-1, first-1, first, first-1, first+rows, LONG_CONTEXT//slots-1, first-2):
        yield range(end+1-rows, end+1), [0]*rows
        if slots > 1 and rows > 1:
            for far in 0, rows//2, rows-1:                      # each of the people can be the farthest
                yield [end if i == far else 3*i for i in range(rows)], range(rows)
            yield [7, *range(end+2-rows, end+1)], [3]+[5]*(rows-1)
            yield [*range(end+2-rows, end+1), 0], [5]*(rows-1)+[0]


def kind(op):
    return Path(op[2].kernels[0].kernel_source).stem


def guarded(g):
    return [op for op in g.ops if 'RAPIDTT_INDEX_FIRST' in dict(op[2].kernels[0].defines)]


class EarlyQueryTests(unittest.TestCase):
    def test_query_only(self):
        for layer in (2, 8, 14, 20, 24, 28, 32, 36):
            for b in (1, 6, 8):
                g = graph(layer,b)
                ops = guarded(g)
                self.assertEqual(list(map(kind, ops)), ['v41_sfpu_rows_io', 'v41_sfpu_grid_io', 'v41_index_query_io'])
                self.assertEqual(list(map(kind, g.ops)).count('v41_index_score_io'), 1)
                for op, name in zip(ops, ('attn.query','attn.weights','dsa.rotated'), strict=True):
                    _, edges, desc = op
                    self.assertIs(edges[-1], g.locals[name])
                    cbs = {i:(size,page,dtype) for size,formats in desc.cbs for i,dtype,page in formats}
                    for idx in (8,9): self.assertEqual(cbs[idx], (64,64,g.tt.uint32))
                    for k in desc.kernels:
                        self.assertEqual(int(dict(k.defines)['RAPIDTT_INDEX_FIRST']),1025 if layer<20 else 512)
                    if name!='dsa.rotated':
                        self.assertIs(edges[2],g.ctrl)
                        for k in desc.kernels:
                            words = k.common_runtime_args if kind(op)=='v41_sfpu_rows_io' else k.runtime_args[1][1]
                            self.assertEqual(words[-1],g.ctrl.buffer_address())
                if layer<=20:
                    uses = [(kind(op),i) for op in g.ops for i,v in enumerate(op[1]) if v is g.pages[f'attn.keys.{layer}']]
                    self.assertEqual(uses,[('v41_compressor_io',3), ('v41_index_keys_io',1)])
                # The generic FP32 projection stays unconditional, even for
                # precisely the same weight on the same graph.
                g.linear(g.empty(b,1280), f'blk.{layer}.indexer.attn_q_b.weight', g.empty(b,4096))
                self.assertEqual(len(guarded(g)),3)
                self.assertEqual(len(g.ops[-1][1]),3)

    @unittest.skipUnless(shutil.which('c++'), 'requires C++ for CPU dataflow fixture')
    def test_replay_guards(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for header in ('api/dataflow/dataflow_api', 'api/compute/common', 'api/compute/compute_kernel_hw_startup',
                       'api/compute/tile_move_copy', 'api/compute/eltwise_binary_sfpu',
                       'api/compute/reconfig_data_format', 'internal/firmware_common'):
            p = tmp/(header+'.h')
            p.parent.mkdir(exist_ok=True,parents=True)
            p.touch()
        cases = defaultdict(bytearray)
        self.addCleanup(configure)
        for slots, (layer, first), b in product((1, 8), ((2, 1025), (20, 512)), (1, 2, 6, 7, 8)):
            configure(slots)
            g = graph(layer,b)
            for _,edges,op in guarded(g):
                reader, writer, compute = op.kernels
                args = []
                for x,col in reader.runtime_args.items():
                    for y,row in col.items():
                        self.assertEqual(row,writer.runtime_args[x][y])
                        for rt in (row,compute.runtime_args[x][y]):
                            args.append(rt+[0]*(16-len(rt)))
                args = args or [[0]*16]*2               # v41_sfpu_rows_io has none: all of its cores have the same
                flags = tuple((k,v) for k,v in reader.defines if k.startswith(('RAPIDTT_VECTOR_', 'RAPIDTT_INDEX_', 'RAPIDTT_DSA_Q_', 'RAPIDTT_SLOTS')))
                out = cases[flags]
                for positions, who in steps(first, b, slots):
                    ctrl = controls(positions,who,LONG_CONTEXT)
                    live = any(r.selection for r in plan(layer,b).rows(ctrl))
                    self.assertEqual(live,max(positions)>=first)
                    out.extend(np.array([len(args)//2,b,live,g.ctrl.buffer_address()],'I').tobytes())
                    out.extend(ctrl.tobytes())
                    out.extend(np.array(args,'I').tobytes())
        for flags, rows in cases.items():
            exe = tmp/'earlydsa'
            subprocess.run(['c++','-std=c++20','-O2','-no-pie','-fpermissive','-I',tmp,'-I',KERNELS,
                            *(f'-D{k}={v}' for k,v in flags),Path(__file__).with_name('earlydsa.cpp'),'-o',exe],check=True)
            subprocess.run([exe],input=rows,check=True)
