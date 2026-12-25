"""Contracts at the boundary between sequence management and the EP queues."""
from contextlib import redirect_stderr
import io
import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from rapidtt.run import generate, session
from rapidtt.v41.executor import controls, schedule
from rapidtt.v41.reference_model import Sequence
from rapidtt.v41.step_commands import Commands
from tests.fake_engine import bare


class GraphDriverTests(TestCase):
    def engine(self, micro=4):
        return bare(None, None, slots=32, positions=512, micro=micro)

    def test_causal_links_never_cross_streams(self):
        a = controls([127,128,129,0,1,511],[3,3,3,2,2,31])
        np.testing.assert_array_equal(a[:,2], [0,1,2,0,4,0])
        np.testing.assert_array_equal(a[:,3], [2,3,0,5,0,0])
        for pos, slots in (([0,2], [1,1]), ([0,0,1], [0,1,0]), ([512], [0]), ([2],[32])):
            with self.assertRaises(ValueError):
                controls(pos, slots)

    def test_wave_and_drain(self):
        self.assertEqual(schedule(3, 2), ((2,1), ((0,None),(1,0),(None,1))))
        self.assertEqual(schedule(1, 1), ((1,), ((0,None),(None,0))))

    def test_explicit_retirement_and_reuse(self):
        e = self.engine()
        live = [Sequence() for _ in range(32)]
        e.reserve(live)
        new = Sequence()
        with self.assertRaises(ValueError):
            e.reserve([new])
        live[7].tokens = [2,3]
        e.retire([live[7]])
        e.reserve([new,live[3]])
        self.assertEqual((e.slots[new],e.slots[live[3]]),(7,3))
        with self.assertRaises(ValueError):
            e.reserve([live[7]])
        with self.assertRaises(ValueError):
            e.reserve([new,new])

    def test_prefill_tiles_advance_chronologically(self):
        e = self.engine()
        a,b = Sequence(),Sequence()
        with patch.object(e,'run') as call:
            e.prefill([a,b],[[1,2,3,4,5],[6,7,8,9]])
            self.assertEqual([c.args for c in call.call_args_list], [
                ([a], [[1,2,3,4]], False), ([a,b], [[5],[6,7,8]], False), ([b], [[9]], False)])
        with self.assertRaises(ValueError):
            e.prefill([a],[[0]*513])

    def test_million_id_session(self):
        e = bare(None, None, micro=32)
        ids = np.random.default_rng(1017).integers(2, 256, e.context).tolist()
        ids[-1] = 129279
        link = Mock(source=io.BytesIO((json.dumps({'ids': [ids]})+'\n').encode()), sent=0, received=0)
        with redirect_stderr(io.StringIO()):
            prompts, count = next(session(link, 1))
        e.link = link

        def submit(sequences, chunks, predict, full=False):
            seq, = sequences
            chunk, = chunks
            pos = len(seq.tokens)
            self.assertLessEqual(len(chunk), e.micro)
            self.assertEqual(chunk, ids[pos:pos+len(chunk)])
            seq.tokens.extend(chunk)
            if predict:
                self.assertEqual(len(seq.tokens), e.context)
                e.last_ids = chunk
                return chunk

        with patch.object(e, 'run', submit):
            with self.assertRaises(ValueError):
                next(generate(e, prompts, 2, chunk=4095, ids_only=True))
            result = generate(e, prompts, count, chunk=4095, ids_only=True)
            self.assertEqual(next(result)[:2], ([0], [129279]))
            live, = e.slots
            with self.assertRaises(ValueError):
                e.prefill([live], [[2]])
            fresh = Sequence()
            with self.assertRaises(ValueError):
                e.reserve([fresh])
            self.assertEqual(list(result), [])
            e.reserve([fresh])
            self.assertEqual(e.slots[fresh], 0)

    def test_capture_failure_releases_earlier_traces(self):
        tt = Mock()
        q0,q1 = [SimpleNamespace(card=c,device=c,tt=tt,record=Mock(return_value=c+100),
                                 ops=[(print,None,None)]) for c in range(2)]
        q0.record.side_effect = ValueError('bad descriptor')
        commands = Commands((q0,q1), [(q0,0),(q1,0)])
        with self.assertRaisesRegex(ValueError,'bad descriptor'):
            commands.capture()
        tt.release_trace.assert_called_once_with(1,101)
        self.assertFalse(commands.segments)
