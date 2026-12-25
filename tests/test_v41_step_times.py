"""Where the time of a step goes, on cards with the weights of the release (v41_measure.py). "layout" in config/active.json
says on which cards: 1x2 two of one host, 2x1 one of each of two, 1x1 one card of a host on which nobody else should work.

    bin/rapidtt python -m tests.on_cards tests.test_v41_step_times.StepTimes --cards 2    # config/active.json: compact, "layout": "1x2"

ChunkTimes is the same for the chunks of long texts. On two hosts each one prints the tables of its own cards.
"""
import contextlib
import hashlib
import json
from pathlib import Path
import time
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from rapidtt.spec import ACTIVE, LAYOUT, MODEL, PRECISION
from tests import v41_measure, texts
from tests.fake_engine import Fake
from tests.v41_engine import EngineCase, needs_weights
from tools.measure import floors, overview
from tools.measure.table import Chunk

TEXT = json.loads((Path(__file__).parent/'fixtures/decoded_text.json').read_text())         # what the engine made of a prompt, with 'compact'


@needs_weights('1x1', '1x2', '2x1', '2x2')
class StepTimes(EngineCase):
    @classmethod
    def setUpClass(cls):
        cls.notes = cls.enterClassContext(v41_measure.Notes())
        super().setUpClass()

    def test_drafted(self):
        """The engine writes the text again: a step has the last token and what the draft proposes behind it."""
        from rapidtt.run import generate
        said = []

        def run():
            said[:] = [token for _, (token,), *_ in generate(self.model, [TEXT['prompt']], 200, ids_only=True)]
        v41_measure.measure(self.model, self.notes, 'drafted', run)
        self.say('of', len(said), 'tokens', sum(a == b for a, b in zip(said, TEXT['answer'])), 'as before')

    def test_known(self):
        """The engine reads the text, in steps of one row and of eight."""
        ids = TEXT['prompt']+TEXT['answer']
        for rows in 1, 8:
            def run():
                seq, _ = self.begin(len(ids))
                for i in range(0, 56, 8):
                    self.model.run([seq], [ids[i:i+8]], True)
                for i in range(56, 56+40*rows, rows):
                    self.model.run([seq], [ids[i:i+rows]], True)
                self.end(seq)
            with self.subTest(rows=rows):               # what is wrong with the tables of one keeps nobody from the steps of the next
                v41_measure.measure(self.model, self.notes, 'known', run)


@needs_weights('1x1', '1x2', '2x1', '2x2')
class StepFlow(EngineCase):
    """Which buffers are empty or full when in a step, and who waits for them (tools/measure/flow.py): of one person with one row and with drafts, and of eight
    people, each with a text of its own."""
    OPTIONS = '--kv-pool=1m --kv-slots=8 --batch=8'

    @classmethod
    def setUpClass(cls):
        cls.notes = cls.enterClassContext(v41_measure.Notes())
        super().setUpClass()

    def test_flow(self):
        from rapidtt.run import generate
        known = TEXT['prompt']+TEXT['answer']
        others = [texts.ids(kind, ACTIVE['model'])[at:at+256].tolist() for at in (4000, 20000) for kind in texts.REAL]

        def along(some, steps):
            """Every text gets eight rows at a time, and then so many steps of one."""
            people = [self.begin(len(ids))[0] for ids in some]
            for i in range(0, 56, 8):
                for seq, ids in zip(people, some):
                    self.model.run([seq], [ids[i:i+8]], True)
            for i in range(56, 56+steps):
                self.model.run(people, [ids[i:i+1] for ids in some], True)
            self.end(*people)

        def drafted():
            for _ in generate(self.model, [TEXT['prompt']], 200, ids_only=True):
                pass
        quick = {'2x2': 1, '1x1': .35}.get(LAYOUT.name, .6)                         # how fast these cards are, for 15 s of each
        for name, times, run in (('1 row', 6, lambda: along([known], 150)), ('drafts', 12, drafted), ('8 people', 3, lambda: along(others, 180))):
            with self.subTest(name):
                run()
                start = time.monotonic()
                with v41_measure.flow(self.model, self.notes, f'{LAYOUT.name} {PRECISION.name}, {name}'):
                    for _ in range(max(1, round(times*quick))):
                        run()
                self.say(name, f'{time.monotonic()-start:.1f} s with what comes behind it')


@needs_weights('1x1', '1x2', '2x1', '2x2')
class ChunkTimes(EngineCase):
    """Where the time goes while the engine reads a long text of texts.py: the chunk at its beginning, and the one behind 16,384 tokens. How long they take
    depends on the text: a layer whose rows choose the same experts too often is computed twice.

    The lines with ANSWERS have the ms of all chunks while nobody listens, and the hashes of what they leave: the residual streams of the rows before the
    last layer, a quarter of a whole chunk each, and the scores of the row behind the text. Another version of the programs that computes the same leaves
    the same ones."""
    OPTIONS = '--kv-pool=1m --kv-slots=4 --batch=4 --chunked-prefill'

    @classmethod
    def setUpClass(cls):
        cls.hearing = lambda self, notes=cls.enterClassContext(v41_measure.Notes()): v41_measure.Hearing(self.model, notes, at=(0, 16384))
        super().setUpClass()

    def test_english(self):
        self.read('english')

    def test_japanese(self):
        self.read('japanese')

    def test_code(self):
        self.read('code')

    def test_tools(self):
        self.read('tools')

    def test_words(self):
        self.read('words')

    def test_short(self):
        """The first token of a question: one chunk of few rows. Small ones come behind larger ones, too, whose plans have other sizes."""
        for kind, rows in (('english', 500), ('english', 1000), ('tools', 500), ('tools', 1000), ('code', 512), ('code', 1024), ('japanese', 130)):
            with self.subTest(kind=kind, rows=rows):
                self.read(kind, rows)

    def read(self, kind, rows=None):
        from rapidtt.engine import complete
        ids = texts.ids(kind, ACTIVE['model'])[:(rows or 5*self.chunked.rows)+1].tolist()
        rank, answers = self.model.link.rank, {}
        with self.hearing():
            for left in reversed(range(2 if self.chunked.primed else 3)):        # the very first one records the programs, the last but one is as in the server
                seq, slot = self.begin(len(ids))
                chunks, took = self.chunked.plan_chunks(len(ids), 0, least=1), []
                self.model.chunk_quiet = True
                self.chunked.start(ids, chunks)
                for i, (first, fill) in enumerate(chunks):
                    self.model.sync_page_table()
                    start = time.perf_counter()
                    complete(self.chunked.run_chunk(ids, first, fill, slot=slot, following=chunks[i+1:]))
                    took.append(round(1e3*(time.perf_counter()-start)))
                    seq.tokens.extend(ids[:-1][first:first+(fill or self.chunked.rows)])
                    for card, t in enumerate(self.chunked.chunk.t) if not left else ():
                        part = getattr(t, 'part', LAYOUT.shard(rank, card))*self.chunked.rows//LAYOUT.parts
                        if part < (fill or self.chunked.rows):
                            streams = t.h.cpu().to_numpy()[:(fill or len(ids))-part]
                            answers[f'{first+part}'] = digest(streams)
                            if not first+part:
                                answers['of 500'] = digest(streams[:500])           # the same ones in a chunk of any size
                self.chunked.finish()
                if left == 1:
                    answers = dict(ms=took)
                if not left:
                    scores = self.logits([seq], [ids[-1:]])
                    self.say('ANSWERS', json.dumps(dict(text=kind, tokens=len(ids), rank=rank, **answers, **({} if scores is None else dict(scores=digest(scores))))))
                self.end(seq)


@needs_weights('1x1', '1x2', '2x1', '2x2')
class ChunkAnswers(ChunkTimes):
    """The lines with ANSWERS alone, without the tables: whether another version of the programs computes the same, and how long its chunks take. Four
    texts and the short prompts take a minute, once the engine is there."""
    hearing = contextlib.nullcontext

    @classmethod
    def setUpClass(cls):
        super(ChunkTimes, cls).setUpClass()


def digest(words):
    return hashlib.sha1(np.ascontiguousarray(words)).hexdigest()[:16]


class Model(Fake):
    """An engine on a card that reports nothing. A step takes 2 ms and one more for each row, and a second when it is recorded. Each row gets three
    experts from the RAM of the host."""
    def __init__(self):
        self.now, self.steps, self.counters = 0., [], np.zeros((MODEL.depth, 16), 'u4')
        fixed = {('supply.stats', layer): mock.Mock(**{'cpu.return_value.to_numpy.side_effect': lambda i=layer: self.counters[i:i+1].copy()})
                 for layer in range(MODEL.depth)}
        super().__init__(device=mock.Mock(cards=[None]), storage=SimpleNamespace(fixed=[fixed]))
        self.link.tt = self.device.tt

    def run(self, sequences, chunks, predict, full=False, **_):
        (seq,), (chunk,) = sequences, chunks
        rows, known = len(chunk), {n for _, n in self.steps}
        self.steps.append((len(seq.tokens), rows))
        seq.tokens += chunk
        self.now += .002+.001*rows+(rows not in known)
        self.recorded = len({rows, *known})
        self.counters[7, 2] += 3*rows


class Steps(unittest.TestCase):
    """What StepTimes asks of the engine."""
    def run_(self, name):
        model, said = Model(), []
        case = type('Case', (StepTimes,), dict(__unittest_skip__=False, model=model, notes=v41_measure.Notes(),
                                               say=lambda _, *what: said.extend(what)))
        result = unittest.TestResult()
        with (mock.patch('time.perf_counter', lambda: model.now), mock.patch('time.sleep'),
              mock.patch.multiple(v41_measure, host=mock.MagicMock(), probe=mock.MagicMock(), Sensors=mock.MagicMock(), say=said.append)):
            case(name).run(result)
        return model, result, '\n'.join(said)

    def test_a_rank_without_tables(self):
        """The cards of a rank have reported nothing. It does all steps nevertheless, as the other one does."""
        model, result, _ = self.run_('test_known')
        self.assertEqual([error.splitlines()[-1] for _, error in result.errors], ['RuntimeError: a card of this host has reported nothing']*2)
        first = [(i, 8) for i in range(0, 56, 8)]
        self.assertEqual(model.steps, 4*[*first, *((i, 1) for i in range(56, 96))]+4*[*first, *((i, 8) for i in range(56, 376, 8))])


class KnownChunk(unittest.TestCase):
    """What v41_measure makes of the reports of a card while it reads a chunk of three layers."""
    def test_hearing(self):
        """The reports have clocks, which become us with the clock that each card has meanwhile. Only the cards are waited for, one by one: the engine sends to
        each for itself, and so the mesh that they are in would never answer."""
        def report(chip, number, start, end, kernel):
            return SimpleNamespace(chip_id=chip, runtime_id=number, start_timestamp=start, end_timestamp=end, kernel_sources=[kernel])
        tt = mock.Mock(**{'device.IsProgramRealtimeProfilerActive.return_value': True, 'device.RegisterProgramRealtimeProfilerCallback.side_effect': lambda take: take(
            SimpleNamespace(dropped=0, records=[report(8, 6, 1000, 3000, 'b.cpp'), report(7, 5, 2700, 5400, 'a.cpp')]))})
        model = SimpleNamespace(device=SimpleNamespace(tt=tt, mesh=mock.Mock(**{'get_device_id.side_effect': [7, 8]}), cards=['one', 'other']))
        with mock.patch.multiple(v41_measure, LAYOUT=SimpleNamespace(cards=2), clocks=lambda cards: lambda: [1350, 1000]):
            with v41_measure.hearing(model) as heard:
                pass
        (a, b), kernels = heard()
        self.assertEqual([[float(x[0]) for x in card] for card in (a, b)], [[5, 2, 4], [6, 1, 3]])
        self.assertEqual(kernels, {5: ('a.cpp',), 6: ('b.cpp',)})
        self.assertEqual(tt.synchronize_device.call_args_list, [mock.call('one'), mock.call('other')]*2)
        self.assertEqual(tt.record_event.call_args_list, [])

    def test_recorded_lists(self):
        """The graphs of a chunk have TT-NN from objects that hand on what they are asked for, one for each card. A list that one of them has recorded is
        seen when another one sends it, also if it is the first list of all."""
        done, tt = [], ModuleType('ttnn')
        tt.begin_trace_capture, tt.end_trace_capture = lambda device: 5, lambda device, trace: None
        tt.execute_trace = plain = lambda device, trace, blocking: done.append(trace)
        tt._ttnn = SimpleNamespace(get_device_operation_id=lambda: 7+len(done))

        class HandOn:
            def __getattr__(self, name):
                return getattr(tt, name)
        graph = SimpleNamespace(tt=HandOn(), device='a card', card=1, layer=3)
        with mock.patch.dict('sys.modules', {'ttnn': tt, 'ttnn._ttnn': tt._ttnn}):
            with v41_measure.Notes() as notes:
                v41_measure.Graph.record(graph, [(lambda data, desc: done.append(data), n, None) for n in 'ab'])
                notes.sent = [[], []]
                HandOn().execute_trace('a card', 5, blocking=False)
            self.assertEqual((done, [n for n, _ in notes.sent[1]], notes.sent[0]), (['a', 'b', 5], [7, 8], []))
            self.assertIs(tt.execute_trace, plain)

    def test_matched(self):
        """What a card reports is what it was sent, in the same order, but for others in between, for the number 0, and for what gets lost."""
        sent = [5, 6, 0, 7, 5, 6, 8, 9, 10, 11]
        self.assertEqual(v41_measure.matched(sent, [5, 6, 7, 5, 6, 8, 9, 10, 11]), [0, 1, 3, 4, 5, 6, 7, 8, 9])
        self.assertEqual(v41_measure.matched(sent, [77, 5, 6, 9, 7, 5, 78, 6, 8, 9, 10, 11, 12]), [None, 0, 1, None, 3, 4, None, 5, 6, 7, 8, 9, None])
        self.assertEqual(v41_measure.matched(sent, [5, 6, 5, 6, 8, 9, 10, 11]), [0, 1, 4, 5, 6, 7, 8, 9])                    # 7 is lost
        self.assertEqual(v41_measure.matched([], [1, 2]), [None, None])

    def test_chunk(self):
        rows, sent, now = [], [], 5000.
        ours, theirs = 'rapidtt/kernels/{}_io.cpp', 'ttnn/cpp/ttnn/operations/x/recv_async/device/kernels/r.cpp'
        kernels = {1: (ours.format('front'),), 2: (ours.format('front'),), 3: (ours.format('front'),), 7: (ours.format('tail'), ours.format('tail2')),
                   8: (theirs,), 9: (ours.format('step'),), 10: (ours.format('new'),)}
        front, tail = ('chunk', 'a.py:1  front()', 'front'), ('chunk', 'a.py:9  tail()', 'tail+tail2')
        notes = {name: v41_measure.Note(0, 0, *what, 0) for name, what in dict(
            first=(0, *front), second=(1, *front), third=(2, *front), tail=(0, *tail), wire=(0, 'chunk', 'a.py:5  receive()', ''), step=(4, 'attention', 'b.py:3', 'step'),
            zero=(1, *front)).items()}
        # The tail was recorded once for all layers. Before the front of the last layer the card waits for the host, and then it works for others.
        # The front of the last layer has the number that the wire had, which is why the kernels of that number are not its own.
        for number, gap, us, what in ((1, 0, 100, 'first'), (7, 2, 50, 'tail'), (2, 1, 100, 'second'), (0, 0, 0, 'zero'), (8, 3, 20, 'wire'), (7, 2, 50, 'tail'),
                                      (9, 40, 500, 'step'), (8, 300, 100, 'third'), (7, 2, 60, 'tail'), (10, 1, 7, None)):
            now += gap
            if number:                                          # the cards do not report the other one
                rows.append((number, now, now+us))
            if what:
                sent.append((number, notes[what]))
            now += us
        np.random.default_rng(1).shuffle(rows)
        card = v41_measure.Chunk([*np.array(rows, float).T], kernels, sent)
        self.assertEqual(card.lost, 0)
        self.assertEqual(card.layers, [0, 0, 1, 1, 1, 1, 2, 2, 2])
        self.assertEqual({k: v[:2] for k, v in card.kinds().items()}, {('front', 'a.py:1  front()'): [3, 300], ('tail+tail2', 'a.py:9  tail()'): [3, 160],
                         ('recv_async', 'a.py:5  receive()'): [1, 20], ('steps of other people', ''): [1, 500], ('anybody else', ''): [1, 7]})
        self.assertEqual(card.waits(), {('steps of other people', ''): [(40, 1)], ('front', 'a.py:1  front()'): [(300, 2)]})
        with mock.patch.object(v41_measure, 'say') as said:
            data = v41_measure.show_chunk(Chunk(4096, 16384, 'code'), 1024e3, 1338., [card])
        text = said.call_args_list[0].args[0]
        lines = {cells[1].strip(): [c.strip() for c in cells[2:-1]] for cells in (line.split('|') for line in text.splitlines()) if len(cells) > 3}
        self.assertIn('a chunk of 4,096 rows of code behind 16,384: 1024 ms (1 while somebody listens), 4,000 tokens a second', text)
        for what, ms in (('programs of the chunk', '0.48'), ('steps of other people', '1'), ('waiting for the host or for another card, longer gaps', '0.34'), ('sum', '1.34'),
                         ('by the clock of the host', '1.34')):
            self.assertEqual(lines[what][0], ms, what)
        self.assertEqual(lines['2'], ['0.17', '0.30'])
        self.assertEqual(data['cards'][0]['waits'], 340)
        step = overview.of_v41(data)
        self.assertEqual((step['name'].split(', ', 1)[1], step['host']), ('a chunk of 4,096 rows of code behind 16,384', 340))
        self.assertAlmostEqual(step['us'], 1338)                # the quicker one of the two times: the other one had waited for something
        self.assertEqual(v41_measure.short([1, 2, 3, 7, 9, 10]), '1-3, 7, 9-10')

    def test_what_programs_are_for(self):
        """On one or two cards the lines of chunk_layer_few.py say it. What Links sends is for whoever asked for it."""
        names, notes = {}, v41_measure.Notes()
        exec(compile('def heads(call):\n    return call()\nclass Links:\n    def swap(self, call):\n        return call()\nclass Rows:\n    def between(self, call):\n'
                     '        return Links().swap(call)\n', v41_measure.ENGINE+'chunk_layer_few.py', 'exec'), names)
        for call, line in (names['heads'], 'chunk_layer_few.py:2 heads()  '), (names['Rows']().between, 'chunk_layer_few.py:8 between()  '):
            layer, part, made = call(lambda: notes.origin(SimpleNamespace(layer=7)))
            self.assertEqual((layer, part, made[:len(line)]), (7, 'chunk', line))
        for name, line, what in (('chunk_matrix', 'chunk_layer_few.py:9 heads()  chunk_matrix.dense(q, QB_SLICE, x)', 'Q_b'), ('chunk_exchange', 'chunk_layer_few.py:9 between()  self.swap(q, t)', 'between the cards'),
                                 ('u4, Down', 'chunk_experts_few.py:9 __init__()  x.stream(rotate=True)', 'experts: Down'), ('chunk_expert_rotate+expert_rotate', 'chunk_experts_few.py:9 __init__()  x.stream()', 'experts: the rotation'),
                                 ('chunk_expert_partial', 'chunk_experts_few.py:9 fold()  program(q)', 'experts: the sums'), ('expert_router', 'chunk_layer_few.py:9 tap()  x', 'for the draft'),
                                 ('chunk_expert_add', 'chunk_layer_few.py:9 swim()  x', 'other'), ('chunk_matrix', 'chunk_attention.py:9  chunk_matrix_shapes.dense(q, QB_SLICE)', '')):
            self.assertEqual(v41_measure.group(name, line), what)

    def test_one_card(self):
        """Two programs in every layer, 30 us for Q_b and 20 for the experts, with 5 us before each. The layers that search the index have another one, of 40 us."""
        sent, rows, now, kernels = [], [], 0., {}
        for layer in range(MODEL.depth):
            for i, (name, line, us) in enumerate((('chunk_matrix', 'heads()  chunk_matrix.dense(q, QB_SLICE, x)', 30), ('u4, Down', '__init__()  x.stream()', 20),
                                                  ('chunk_index_score', 'search()  chunk_index.rank(rows)', 40))):
                if i < 2 or layer in MODEL.selectors:
                    n = 3*layer+i+1
                    sent.append((n, v41_measure.Note(0, 0, layer, 'chunk', f'{"chunk_experts_few" if i == 1 else "chunk_layer_few"}.py:1 {line}', name, 0)))
                    kernels[n] = f'rapidtt/kernels/{name.split(",")[0]}_io.cpp',
                    rows.append((n, now+5, now+5+us))
                    now += 5+us
        card = v41_measure.Chunk([*np.array(rows, float).T], kernels, sent)
        search, plain = len(MODEL.selectors), MODEL.depth-1-len(MODEL.selectors)
        want = {'index: search and rank': (search, 0, .04, .04*search, .005*search), 'Q_b': (MODEL.depth, .03, .03, .03*MODEL.depth, .005*(MODEL.depth-1)),
                'experts: Down': (MODEL.depth, .02, .02, .02*MODEL.depth, .005*MODEL.depth)}
        self.assertEqual([what for what, *_ in card.by_group()], [*want])
        for what, *numbers in card.by_group():
            np.testing.assert_allclose(numbers, want[what], atol=1e-9)
        told = [dict(l=l, batches=[[0, 4096]]*(1+(l == 3)), stats=[dict(jobs=100+l, cold=l, panels=9, pairs=1)]*(l < MODEL.depth-1)) for l in range(MODEL.depth)]
        with mock.patch.object(v41_measure, 'say') as said:
            data = v41_measure.show_chunk(Chunk(4096, 0, 'code'), 7e3, 7e3, [card], told=told, number=1)
        lines = [[c.strip() for c in line.split('|')[1:-1]] for line in said.call_args_list[0].args[0].splitlines() if line.startswith('|')]
        self.assertIn(['layer', '1: programs', '1: waiting', '1: experts', '1: from RAM', '1: panels', 'runs'], lines)
        self.assertIn(['3', '0.05', '0.00', '103', '3', '9', '2'], lines)
        self.assertIn(['39', '0.05', '0.00', '', '', '', '0'][:6], [line[:6] for line in lines])
        self.assertEqual((data['told'][3], plain), ([3, [[0, 4096]]*2, told[3]['stats']], 31))
        step = dict(overview.of_v41(data), date='2026-12-24 12:00')
        self.assertAlmostEqual(step['floors']['RAM'], sum(range(MODEL.depth-1))*overview.EXPERT/floors.RAM)
        page = '\n'.join(overview.first({'v41': [step]}, {'v41': dict(chunks={'9x9': [100, 200]})}))         # nobody has said how fast this layout shall be
        self.assertRegex(page, rf'\| v41 +\| {PRECISION.name} *\| {LAYOUT.name} +\| +0 \| 4,096 \| コード +\| +7.0† \|')


class KnownTimes(unittest.TestCase):
    """What v41_measure makes of the reports of a card of which everything is known: nine steps of three layers, each with the draft behind it."""
    def setUp(self):
        self.report(dict(draft='the draft', beside='leaves'))

    def report(self, others):
        """others: OTHERS of v41_measure. On two hosts a step also has a message of 3 us to the other one behind it, and one for which the card waits
        30 us."""
        self.enterContext(mock.patch.object(v41_measure, 'OTHERS', others))
        rng, self.sent, self.starts, self.kernels = np.random.default_rng(1225), [], [], {}
        layer = (('attention', 'x', 'dsa', 300), ('attention', 'y', '', 0), ('experts', 'z', f'expert_products, {v41_measure.GATE}', 900),
                 ('experts', 'z', f'expert_products, {v41_measure.DOWN}', 900), ('sum', 'w', 'hyper_streams', 0))          # part, line, name, words
        lists = [[(i, *what) for i in range(3) for what in layer], [(0, 'draft', 'd', 'draft_graph', 40)]*2,
                 *([(0, part, '', '', 0)] for part in list(others)[2:])]
        notes = {100*k+i+1: v41_measure.Note(k, i, *what) for k, programs in enumerate(lists) for i, what in enumerate(programs)}
        for n, note in notes.items():
            self.kernels[n] = (note.name.split(',')[0]+'_io.cpp' if note.name else 'ttnn/cpp/ttnn/operations/x/recv_async/device/kernels/r.cpp',)
        self.loads = np.zeros((9, MODEL.depth, 16), int)
        self.loads[:, :3, 0], self.loads[:, :3, 2] = rng.integers(5, 20, (2, 9, 3))
        self.loads[:, :, 4] = 3*self.loads[:, :, 2]
        self.wait, rows, now = rng.integers(0, 30, (9, 3)), [], 1000
        for step in range(9):
            self.starts.append(len(self.sent))
            for k, programs in enumerate(lists):
                now += (48, 5, 6, 6)[k]                         # us before a list, besides the 2 before every program
                for i, (layer, *_) in enumerate(programs):
                    near, far = self.loads[step, layer, [0, 2]]
                    us = (0, 100, 3, 30)[k] or (30, 10+self.wait[step, layer], 200+5*near+40*2*far, 150+3*near+30*far, 20)[i % 5]
                    rows.append((100*k+i+1, now+2, now+2+us))
                    self.sent.append((100*k+i+1, notes[100*k+i+1]))
                    now += 2+us
        self.reports, self.shapes = [*np.array(rows).T], [(6, True)]*9

    def card(self):
        card = v41_measure.Card(self.reports, self.kernels, self.sent, self.starts)
        return card.take(v41_measure.alike([card], self.shapes, (6, True)))

    def test_tables(self):
        text = self.tables(0, {})
        self.assertNotIn('messages', text)
        self.report(dict(draft='the draft', beside='leaves', sent='messages there', received='messages from there'))
        text = self.tables(1, {' messages there': .003, ' messages from there': .03, ' before a list: the host has not sent it yet': .073})
        self.assertIn('| card 1 |', text)
        self.assertNotIn('card 0', text)

    def tables(self, first, more):
        """The page about the first card of a rank, after a look at its numbers. more: ms of a step that are there on two hosts only."""
        card, loads = self.card(), self.loads[1:]
        experts = v41_measure.Experts(card, loads)
        for name, each, near, base in (v41_measure.GATE, 40, 5, 200), (v41_measure.DOWN, 30, 3, 150):
            np.testing.assert_allclose(experts.fits[name], (base+near*loads[:, :3, 0].mean(), each, near, 1))
        far, waited = loads[..., 2].sum(1).mean(), (self.wait[1:]-self.wait[1:].min()).sum(1).mean()
        self.assertAlmostEqual(experts.ms, far*110/1e3)
        self.assertAlmostEqual(v41_measure.waits(card), waited/1e3)
        wall = (self.reports[2][-1]-self.reports[2][len(self.reports[2])//9-1])/8/1e3
        text = v41_measure.page(SimpleNamespace(name='known', shape=(6, True), wall=wall, heard=wall, first=first, cards=[card], experts=[experts]))
        busy = card.time.sum(1).mean()/1e3
        said = {line.split('|')[1].rstrip(): line.split('|')[2:-1] for line in text.splitlines() if line.startswith('|')}
        for what, ms in {' programs (15)': busy, '   for experts from the RAM of the host': far*.11, '   waiting for the other card': waited/1e3,
                         ' between them': .028, ' the draft': .202, ' before a list: the host has not sent it yet': .057, ' sum': wall,
                         ' not explained': 0, **more}.items():
            self.assertAlmostEqual(float(said[what][0]), ms, delta=.0051, msg=what)
        self.assertEqual([x.strip() for x in said[' hyper_streams']], ['3', '0.07', '1.3', '20.0', '20.0', '20.0', '2.0', 'w'])
        self.assertEqual([x.strip() for x in said[' draft_graph']], ['2.0', '0.200', '100.0', '1.0', 'd'])
        return text

    def test_other_programs(self):
        """A step does not count that has other programs than most, and nothing is known before the first one. A leaf that moves behind a step is no part of it."""
        self.assertEqual(self.card().steps, [*range(1, 9)])
        at = self.starts[4]+3
        self.sent[at] = self.sent[at][0], self.sent[at][1]._replace(line='another recording')
        self.shapes[6] = 8, True
        self.assertEqual(self.card().steps, [1, 2, 3, 5, 7, 8])
        leaf = self.starts[3]-1                                     # what was the draft behind step 2
        self.sent[leaf] = self.sent[leaf][0], v41_measure.BESIDE
        self.assertEqual(self.card().steps, [1, 2, 3, 5, 7, 8])

    def test_numbers(self):
        """The cards report the kernels of each number: those of another program are an error, but not if programs share the number."""
        v41_measure.agree([self.sent], self.kernels)
        self.kernels[4] = 'something_else.cpp',
        with self.assertRaisesRegex(RuntimeError, 'program 4 is something_else, not expert_products'):
            v41_measure.agree([self.sent], self.kernels)
        v41_measure.agree([self.sent, [(4, self.sent[0][1])]], self.kernels)


if __name__ == '__main__':
    unittest.main()
