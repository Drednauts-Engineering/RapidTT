"""Where the time of a step of DeepSeek V4.1 goes: on every card by kind of program and by layer, and what the experts in the RAM of the
host cost.

tools/measure is for the models on rapidtt/nn/. Their cards all run the same programs, and each is sent by the line that says what it is
for. V4.1 sends every card its own ones, in lists that were made long before. So Notes remembers what each of them was made for:

    with Notes() as notes:                          # before the engine makes a step
        ...
        measure(model, notes, 'a text', run)        # run(): steps of the engine, every time the same ones

It prints tables, and all numbers in a line that begins with MEASURED: json.loads(zlib.decompress(base64.b85decode(line.split()[1]))).

On two hosts both ranks do the same, and each prints what its own cards did: nothing that was measured goes over the cards. tools/measure/overview.py
puts the two logs of a run together.

The chunks of a long text have other programs, and between two layers the engine may do steps for other people. Hearing listens while a text is read,
to the chunks that begin at some positions:

    with Notes() as notes:
        ...
        with Hearing(model, notes, at=(0, 16384)):          # now all that call Prefill.run_chunk() are heard, such as the server
            ...
"""
import base64
from collections import Counter, defaultdict
import json
from contextlib import ExitStack, contextmanager
import linecache
from pathlib import Path
import re
import sys
import threading
import time
from types import SimpleNamespace
from typing import NamedTuple
import zlib

import numpy as np

from rapidtt import ports, record
from rapidtt.spec import ACTIVE, HUB, LAYOUT, MODEL, PRECISION
from rapidtt.v41 import executor, step_commands, chunk_log, chunk_prime, chunk_run, prefill
from rapidtt.v41.chunk_fences import NAMES
from rapidtt.v41.draft_tree_commit import Relocator
from rapidtt.v41.expert_packets import TI, matrix_bytes
from rapidtt.v41.fabric import Fabric
from rapidtt.v41.graph import Graph
from rapidtt.v41.kv_copies import DeviceKVTransfer
from tests import texts
from tools.measure import around, flow as streams, host, probe, programs
from tools.measure.floors import CLOCK
from tools.measure.programs import matched
from tools.measure.sensors import Sensors
from tools.measure.table import Chunk as Place, host as on_host, table
from tools.measure.telemetry import Telemetry

ENGINE = str(Path(executor.__file__).parent)+'/'
# The methods of execution.Group that make the programs of a step, and which part of a layer that is.
PARTS = dict(__init__='attention', begin_layer='attention', _start_ffn='routes', distribute='routes', experts='experts', finish_layer='sum',
             handoff='sum', head='head')
# Programs are made through these. The line that says what one is for is further out.
PLUMBING = {'graph', 'attention_heads.attention', 'index.program', 'compressor._append', 'compressor_inputs._stream', 'attention_inputs._rotate', 'index_top.level',
            'direct_wire._append', 'direct_wire.begin', 'direct_wire.send', 'direct_wire.wait', 'edges.across', 'edges.begin',
            'edges.between', 'edges.gather', 'edges.move', 'edges.swap', 'hyper_streams._collapse', 'hyper_streams._program', 'chunk_router.rows_program', 'chunk_attention._emit_cross',
            'chunk_edges.across', 'chunk_edges.between', 'chunk_edges.duplex', 'chunk_edges.duplex_local', 'chunk_edges.duplex_sparse', 'chunk_edges.edge',
            'attention_products._product', 'parallel._dual_op', 'parallel._fan', 'parallel._project', 'parallel.copy', 'l1_slab.combine', 'chunk_send', 'chunk_exchange', 'fpu_products.project',
            'sfpu_products.vector'}
# What the programs that belong to no layer are for, by the part of their notes. The ranks of two hosts send each other what the hosts have to tell
# (fabric.py): the tokens, and that all is ready for a step. The program that receives it runs from when this host asks until it is there.
OTHERS = dict(draft='the draft', beside='leaves that move, and copies of slots',
              **dict(sent='messages to the other host', received='waiting for its messages') if LAYOUT.ranks > 1 else {})
GATE, DOWN = 'Gate and Up', 'Down'          # the two programs with the experts of a card. The first one multiplies by two matrices of each
FEWEST = 8                                  # steps of a shape that are worth a page
CHUNKS = re.compile(r'chunk_')          # files whose programs read long texts
BUILDERS = 'chunk_layer_few', 'chunk_experts_few'   # those of one or two cards. Their own lines say what a program is for
BRIDGED = {(kind, str(i)): name for name, (kind, i) in NAMES.items()}           # kernels that chunk_fences.py puts another one around
LATE = 5                                    # us between two programs from which on a card has waited for something


class Note(NamedTuple):
    """What a program is for."""
    list: int                       # its number: the programs in it are sent at once
    place: int                      # in the list
    layer: int
    part: str                       # of the layer: PARTS. Or one of OTHERS, or 'chunk'
    line: str                       # that made it
    name: str                       # of its kernels. Empty for operations of TT-NN
    own: int                        # words of arguments that belong to one core each


# What else the steps of other people need: messages between the ranks, the move of an accepted leaf, and copies of slots. These functions send for themselves.
BESIDE = Note(0, 0, 0, 'beside', '', '', 0)


def named(kernels):
    """fpu_products+hyper_gates+direct_wait: the kernels, without what each of them does there."""
    return '+'.join(dict.fromkeys(re.sub('_(io|compute|vector)$', '', Path(k).stem) for k in kernels))


def detailed(desc):
    """The kernels of a program, and behind a comma what tells it from others that have the same ones: 'u4, Down', or 'chunk_fenced, chunk_index_keys'."""
    kernels, more = getattr(desc, 'kernels', ()), []
    for k in kernels:
        name, defines = Path(k.kernel_source).stem, dict(k.defines)
        if name == 'v41_expert_products_compute':
            more.append(GATE if k.compile_time_args[1] else DOWN)
        elif 'U3_GATE' in defines:
            more.append(GATE if defines['U3_GATE'] == '1' else DOWN)
        elif 'FENCED_BRIDGE' in defines:
            more.append(named([BRIDGED[name.removeprefix('v41_chunk_fenced_'), defines['FENCED_BRIDGE']]]))
    return ', '.join([named(k.kernel_source for k in kernels), *dict.fromkeys(more)])


class Notes:
    def __init__(self):
        self.lists, self.made = 0, {}                           # made: (layer, part, line) by the operation
        self.cards, self.alone = {}, {}                         # by the operation: its card, and its note if it is sent without a recording
        self.traces, self.execute = {}, None                    # of a recorded list: its card and [(number, note)...]
        self.sent = None                                        # [(number, note)...] of each card in the order in which it gets them, while somebody wants them
        self.parts = {getattr(executor.Group, name).__code__: part for name, part in PARTS.items()} | {executor.Step.__init__.__code__: 'attention'}

    def __enter__(self):
        append, capture, submit = Graph.append, Graph.record, step_commands.Commands.submit
        message, move, copy = Fabric.transfer, Relocator._capture_card, DeviceKVTransfer._launch_op

        def appended(graph, *op):
            append(graph, *op)
            op = id(graph.ops[-1])
            self.made[op], self.cards[op] = self.origin(graph), graph.card
            self.alone.pop(op, None)

        def recorded(graph, ops):
            made = [self.made.get(id(op)) or self.origin(graph) for op in ops]          # some lists of the draft have operations that nobody appended
            self.lists, found = self.lists+1, []
            trace = capture(graph, [self.noted(op, self.lists, i, m, found) for i, (op, m) in enumerate(zip(ops, made))])
            self.traces[int(trace)] = graph.card, found
            self.watch()
            return trace

        def sent(ops):
            """Programs that were not recorded: each gets another number whenever it is sent."""
            for op in ops:
                fn, a, b = op
                if fn is None:
                    a(*b)
                    continue
                if id(op) not in self.alone:
                    self.alone[id(op)] = Note(0, 0, *self.made.get(id(op), (0, 'chunk', '')), detailed(b), 0)
                some = self.numbered(fn, self.alone[id(op)], a, b)
                if self.sent is not None:
                    self.sent[self.cards.get(id(op), 0)] += some

        def submitted(commands):
            if commands.segments:
                return submit(commands)
            sent(g.ops[i] for g, i in commands.order)
            return True

        def told(link, sender, *what):
            note = BESIDE._replace(part='sent' if sender == link.rank else 'received')
            if some := self.numbered(message, note, link, sender, *what):   # the first one of this size: it is sent, and then recorded
                self.traces[int(link.traces[sender, what[0]])] = HUB, some[1:]
                if self.sent is not None:
                    self.sent[HUB] += some[:1]

        def moved(mover, card, *what):
            if some := self.numbered(move, BESIDE, mover, card, *what):
                self.traces[int(mover.card_traces[card, *what][-1])] = card, some

        def copied(transfer, card, *what, **how):
            some = self.numbered(lambda: copy(transfer, card, *what, **how), BESIDE)
            if self.sent is not None:
                self.sent[card] += some
        new = {(Graph, 'append'): appended, (Graph, 'record'): recorded, (step_commands.Commands, 'submit'): submitted, (chunk_prime, '_submit_ops'): sent,
               (Fabric, 'transfer'): told, (Relocator, '_capture_card'): moved, (DeviceKVTransfer, '_launch_op'): copied}
        self.plain = {place: getattr(*place) for place in new}
        for place, function in new.items():
            setattr(*place, function)
        return self

    def __exit__(self, *_):
        for place, function in self.plain.items():
            setattr(*place, function)
        if self.execute:
            self.tt.execute_trace = self.execute

    def watch(self):
        """From now on it also sees the recorded lists when they are sent. TT-NN is loaded only when the cards are opened. In its place the graphs of a chunk have
        an object for each card, that hands on what it is asked for (chunk_views.Device): what is put into one of these the others do not see."""
        if self.execute:
            return
        tt = sys.modules['ttnn']
        self.tt, self.execute = tt, tt.execute_trace

        def executed(device, trace, *args, **how):
            if self.sent is not None and int(trace) in self.traces:
                card, some = self.traces[int(trace)]
                self.sent[card] += some
            return self.execute(device, trace, *args, **how)
        tt.execute_trace = executed

    def numbered(self, send, note, *args):
        """send(*args), and [(number, note)...]: under these numbers the cards will report what it has sent."""
        count = sys.modules['ttnn._ttnn'].get_device_operation_id
        before = count()
        send(*args)
        return [(n & 0xffff, note) for n in range(before, count())]

    def origin(self, graph):
        """(layer, part, line) of a program that is being made."""
        frame, line, chunk = sys._getframe(2), '', False
        while frame:
            code = frame.f_code
            module = code.co_filename.removeprefix(ENGINE).removesuffix('.py')
            text = ' '.join(linecache.getline(code.co_filename, frame.f_lineno).split())
            if module in BUILDERS and code.co_qualname.split('.')[0] != 'Links' and code.co_qualname != 'Rows.swap':
                return graph.layer, 'chunk', f'{module}.py:{frame.f_lineno} {code.co_name}()  {text}'
            if not line and '/' not in module and not PLUMBING & {module, f'{module}.{code.co_name}'}:
                line = f'{module}.py:{frame.f_lineno}  {text}'
            if code in self.parts:
                return getattr(frame.f_locals['self'], 'g', graph).layer, self.parts[code], line
            chunk = chunk or bool(CHUNKS.match(module))
            frame = frame.f_back
        return graph.layer, 'chunk' if chunk else 'draft', line

    def noted(self, op, number, place, made, found):
        """An operation that also remembers under which number the cards will report it. found: (number, note) goes there, too."""
        fn, data, desc = op
        own = sum(len(words or ()) for k in getattr(desc, 'kernels', ()) for words in record._vectors(k)[1:])
        note = Note(number, place, *made, detailed(desc), own)
        return lambda *args: found.extend(self.numbered(fn, note, *args)), data, desc


# ---- what happens ------------------------------------------------------------------------------------------------------------
class Watch:
    """with Watch(model, notes) as seen: the steps that the engine does meanwhile. loads: count also which experts each of them took from where."""
    def __init__(self, model, notes, loads=False):
        self.model, self.notes, self.loads = model, notes, [] if loads else None
        self.at, self.shapes = [], []                           # when each was asked for, and (rows, whether it has a result)
        self.starts = []                                        # how many programs every card had been sent then, if notes.sent has them

    def __enter__(self):
        run = self.model.run
        self.count()

        def step(seq, chunks, predict, *args, **kw):
            self.at.append(time.perf_counter())
            self.shapes.append((sum(map(len, chunks)), bool(predict)))
            self.starts.append([len(some) for some in self.notes.sent or ()])
            result = run(seq, chunks, predict, *args, **kw)
            self.count()
            return result
        self.model.run = step
        return self

    def __exit__(self, *_):
        del self.model.run

    def count(self):
        """The counters of the programs that hand out the experts (expert_loading.counters): [cards, layers, words]."""
        if self.loads is not None:
            self.loads.append([[fixed['supply.stats', layer].cpu().to_numpy()[0].astype(np.int64) for layer in range(MODEL.depth)]
                               for fixed in self.model.storage.fixed])

    def ms(self, steps):
        """Of one of these by the clock of the host, until the next one is asked for."""
        return 1e3*float(np.mean([self.at[k+1]-self.at[k] for k in steps if k+1 < len(self.at)]))


LAG = .04                                                   # s: so old is what the driver shows of the clock, 35 to 55 ms (tests/test_card_clock.py)


def of_this_host(device):
    """The cards of this host for tools/measure."""
    return SimpleNamespace(tt=device.tt, mesh=device.mesh, shape=(1, LAYOUT.cards), first=0, per_host=LAYOUT.cards)


@contextmanager
def hearing(model):
    """What the cards of this host run meanwhile: of every card (numbers, starts, ends in us), and {number: kernels}, from the function that it gives,
    when it is over."""
    device = model.device
    if not device.tt.device.IsProgramRealtimeProfilerActive():
        raise RuntimeError('the real-time profiler of TT-Metal does not run on these cards')
    cards = of_this_host(device)
    clock, shown, over = clocks(cards), [], threading.Event()

    def look():
        while not over.wait(.05):
            shown.append(clock())
        time.sleep(LAG)
        shown.append(clock())
    with programs.Listener(cards, lambda: wait(device)) as listener:
        thread = threading.Thread(target=look, name='clocks')
        thread.start()

        def heard():
            rows, kernels = listener.rows()
            return [(r[:, 0], *(r[:, 1:]/mhz).T) for r, mhz in zip(rows, np.mean(shown, 0))], kernels
        try:
            yield heard
        finally:
            over.set()
            thread.join()


def clocks(cards):
    """A function that gives the MHz of the cards of this host, now. A card that computes a lot lowers its clock."""
    if not hasattr(cards.tt, 'cluster'):                    # cards that only pretend
        return lambda: [CLOCK]*cards.per_host
    sensors = Sensors([address for _, address in probe.chips(cards)])
    return lambda: [card['mhz'] for card in sensors.read()]


def wait(device):
    """Until the cards of this host have done all that was sent. The engine sends to each of them for itself, never to the mesh that they are in."""
    for card in device.cards:
        device.tt.synchronize_device(card)


def listen(model, notes, run, loads=False):
    """run(), and what the cards tell of it: a Watch, what each card was sent, and the function of hearing()."""
    device = model.device
    wait(device)
    try:
        with hearing(model) as heard, Watch(model, notes, loads) as seen:
            notes.sent = sent = [[] for _ in range(LAYOUT.cards)]
            run()
            wait(device)
    finally:
        notes.sent = None
    return seen, sent, heard


@contextmanager
def flow(model, notes, name):
    """tools/measure/flow.py for this engine: which buffers are empty or full, and when, in the steps that the block does."""
    cards = of_this_host(model.device)
    cards.meet = model.link.tt.distributed_context_barrier
    wait(model.device)
    cards.meet()
    notes.sent = sent = [[] for _ in range(LAYOUT.cards)]
    try:
        with streams(cards, name, model, sent, lambda note: f'{note.name or "?"}  {note.part}  {note.line}', lambda: wait(model.device), LAYOUT.cards*model.link.rank):
            yield
    finally:
        notes.sent = None


def agree(sent, kernels):
    """Whether the programs that the cards of this host were sent have the kernels that were reported under their numbers."""
    names = defaultdict(set)
    for some in sent:
        for n, note in some:
            names[n].add(note.name.split(',')[0])
    for n, (name, *others) in names.items():                    # others: programs that share the number, and kernels has only one of them
        if name and not others and n in kernels and set(name.split('+')) != set(named(kernels[n]).split('+')):
            raise RuntimeError(f'program {n} is {named(kernels[n])}, not {name}')


class Card:
    """What a card did in the steps of one shape.

    sent: Notes.sent of the card. starts: how much of it was there when each step was asked for. steps: those that count, see alike().
    notes, names: of the programs of a step, in their order. time, gap: [steps, programs], us that each took, and that were between the end of
    the one before it and its start. lead: it begins a list, so that the card may have waited for the host. others: {who: [steps, 3]}, us of
    the programs that came behind a step, of the gaps between them and of those before their lists. draft: {(name, line): [how many, us, us before them]}
    of a step."""
    def __init__(self, reports, kernels, sent, starts):
        self.number, start, end = reports
        self.kernels, places = kernels, matched([n for n, _ in sent], self.number.tolist())
        self.found = [None if i is None else sent[i][1] for i in places]
        self.who = np.array(['anybody else' if note is None else OTHERS.get(note.part, 'step') for note in self.found])
        self.leads = np.array([note is not None and note.place == 0 for note in self.found])
        self.step = np.searchsorted(starts, np.maximum.accumulate([-1 if i is None else i for i in places]), 'right')-1          # who has sent it
        self.took, self.gaps = end-start, np.r_[0, start[1:]-end[:-1]]

    def programs(self, k):
        """Where in its reports those of step k are."""
        return np.flatnonzero((self.step == k) & (self.who == 'step'))

    def take(self, steps):
        at, took, gap, lead = [self.programs(k) for k in steps], self.took, self.gaps, self.leads
        self.steps, self.notes = steps, [self.found[i] for i in at[0]]
        self.time, self.gap, self.lead = took[np.array(at)], gap[np.array(at)], lead[at[0]]
        self.names = [note.name or programs.name(self.kernels[int(self.number[i])]) for i, note in zip(at[0], self.notes)]
        self.others = {w: np.array([[took[m].sum(), gap[m & ~lead].sum(), gap[m & lead].sum()] for k in steps
                                    for m in [(self.step == k) & (self.who == w)]]) for w in (*OTHERS.values(), 'anybody else')}
        self.draft = defaultdict(lambda: np.zeros(3))
        for i in np.flatnonzero(np.isin(self.step, steps) & (self.who == OTHERS['draft'])):
            self.draft[self.found[i].name or programs.name(self.kernels[int(self.number[i])]), self.found[i].line] += np.array([1, took[i], gap[i]*(not lead[i])])/len(steps)
        return self

    def places(self, test):
        return [i for i, note in enumerate(self.notes) if test(note)]

    def kinds(self):
        """{(name, line): places}: programs with the same kernels from the same line."""
        found = defaultdict(list)
        for i, (name, note) in enumerate(zip(self.names, self.notes)):
            found[name, note.line].append(i)
        return found

    def between(self, at):
        """us of the gaps before these programs, [steps, programs]. Not those before a list."""
        return np.where(self.lead[at], 0, self.gap[:, at])


class Experts:
    """What the experts cost a card, from steps whose counters were read. near, far: [steps, layers], how many it had in GDDR and how many came
    from the RAM of the host. fits: {program: (us without RAM, us for a matrix from there, us for an expert in GDDR, r2)}. ms: of a step, for RAM."""
    def __init__(self, card, loads):
        self.near, self.far, kinds = loads[..., 0], loads[..., 2], loads[..., 4:10:2].sum((0, 1))
        self.bytes = float(kinds @ [matrix_bytes(f) for f in (TI, 2, 4)])/max(1, kinds.sum())           # of a matrix
        self.time, self.fits, self.ms = {}, {}, 0.
        for name, matrices in (GATE, 2), (DOWN, 1):
            at = card.places(lambda note: note.name.endswith(name))
            layers = [card.notes[i].layer for i in at]
            y, near, far = card.time[:, at], self.near[:, layers], matrices*self.far[:, layers]
            (base, each, near_), r2 = fit(y.ravel(), far.ravel(), near.ravel())
            self.time[name], self.fits[name] = (far, y), (base+near_*near.mean(), each, near_, r2)
            self.ms += each*far.sum(1).mean()/1e3


def alike(cards, shapes, shape):
    """The steps of a shape in which the cards of this host ran the same programs, as in most of them: the engine has several recordings of some steps.
    Nothing is known of the time before the first one."""
    if not cards or not all(card.found for card in cards):
        raise RuntimeError('a card of this host has reported nothing')
    ways = defaultdict(list)
    for k, s in enumerate(shapes):
        if k and s == shape:
            ways[tuple(card.found[i] for card in cards for i in card.programs(k))].append(k)
    return max(ways.values(), key=len)


def fit(y, *columns):
    """Least squares for y = a + b*column + ...: these numbers, 0 for a column that never varies, and how much of the variance they explain."""
    use = [c for c in columns if np.ptp(c)]
    x = np.stack([np.ones(y.size), *use], 1)
    found = np.linalg.lstsq(x, y, rcond=None)[0]
    rest, spread = iter(found[1:].tolist()), ((y-y.mean())**2).sum()
    return [float(found[0]), *(next(rest) if np.ptp(c) else 0. for c in columns)], float(1-((y-x @ found)**2).sum()/spread) if spread else 1.


# ---- a chunk of a long text ------------------------------------------------------------------------------------------------------
# What the programs of BUILDERS are for: the first of these that fits to 'function kernels line'
GROUPS = {
    'between the cards': r'chunk_(send|exchange)',
    'the n-gram rows': r'^ngram ',
    'for the draft': r'^tap ',
    'the input of attention': r'^begin ',
    'index: how much each head counts': r'^head_weights ',
    'Q_a, the keys and values': r'^project ',
    'index: the queries': r'^search .*(chunk_index_products\.|compress\.query)',
    'index: the new records': r'^search .*chunk_attention\.records',
    'index: the candidates': r'^search .*prefix_block',
    'index: search and rank': r'^search ',
    'the windows of the panels': r'^records |^heads .*delta_hold',
    'the records in their order': r'^heads .*chunk_records\.prepare',
    'Q_b': r'^heads .*QB_SLICE',
    'the rotation of the queries': r'^heads .*_rotate',
    'attention': r'^heads .*(attend|append)',
    'O_a': r'^heads .*OA_SLICE',
    'O_b': r'^block .*OB_SLICE',
    'O_b to its rows': r'^between .*tp\.copy',
    'the streams behind attention': r'^between .*postattn',
    'the router': r'^between .*chunk_router',
    'the shared expert': r'^between ',
    'experts: who gets which rows': r'^__init__ chunk_expert_jobs',
    'experts: the rotation': r'^__init__ chunk_expert_rotate',
    'experts: split': r'^__init__ chunk_expert_lists',
    'experts: pack': r'^__init__ chunk_expert_rows',
    'experts: Gate and Up': rf'^__init__ .*, {GATE}',
    'experts: Down': rf'^__init__ .*, {DOWN}',
    'experts: the sums': r'^fold ',
    'behind the experts': r'^finish ',
    'other': ''}


def group(name, line):
    """Of a program of BUILDERS. The others have none."""
    made = re.match(rf'({"|".join(BUILDERS)})\.py:\d+ (\w+)\(\)  (.*)', line)
    return next(what for what, test in GROUPS.items() if re.search(test, f'{made[2]} {name} {made[3]}')) if made else ''


@contextmanager
def telling():
    """[what the engine says of each layer of the chunks that it reads meanwhile: which experts its cards have used (chunk_run.apply)]."""
    plain, told = chunk_log.emit, []

    def emit(e, kind, **what):
        if kind == 'layer_done':
            told.append(what)
        plain(e, kind, **what)
    chunk_log.emit = emit
    try:
        yield told
    finally:
        chunk_log.emit = plain


class Power:
    """with Power() as p: something runs. Then str(p) says what the cards of this host took, and their clock, as their firmware has it: when the mean of 1,000
    of its samples of the whole card is above 300 W it lowers the clock (tools/measure/telemetry.py). A look takes .3 ms of a thread of the host."""
    def __init__(self, every=.02, devices='/dev/tenstorrent'):
        self.every, self.looks, self.over, self.trouble = every, {}, threading.Event(), None
        self.numbers = sorted(int(path.name) for path in Path(devices).glob('[0-9]*'))
        self.thread = threading.Thread(target=self._look, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.over.set()
        self.thread.join()

    def _look(self):
        import ttnn
        library = Path(ttnn.__file__).parent/'build/lib/libtt-umd.so.0'
        try:
            with ExitStack() as opened:
                cards = {n: opened.enter_context(Telemetry(library, n)) for n in self.numbers}
                while not self.over.wait(self.every):
                    for n, card in cards.items():
                        self.looks.setdefault(n, []).append(card.read())
        except (OSError, KeyError) as exc:
            self.trouble = exc

    def __str__(self):
        said = [f'(trouble: {self.trouble})'] if self.trouble else []
        for n, looks in self.looks.items():
            mean, most = ({name: f(look[name] for look in looks) for name in ('card', 'cores', 'ampere', 'mhz')} for f in (lambda x: np.mean(list(x)), max))
            held = Counter(look['held'] for look in looks if look['held'])
            said.append(f"card {n}: {mean['card']:.0f} W, at most {most['card']} of {looks[0]['card_max']}, its cores {mean['cores']:.0f} W and {mean['ampere']:.0f} A, "
                        f"{mean['mhz']:.0f} MHz, at least {min(look['mhz'] for look in looks)}"
                        + ''.join(f', held down by the {who} in {count}' for who, count in held.items())+f' ({len(looks)} looks)')
        return '; '.join(said) or 'no looks'


class Hearing:
    """with Hearing(model, notes, at=(0, 16384)): the whole chunks that begin at these positions, in every text that somebody reads, and the short ones
    (chunk_layer_four.SHORTS). The first one of a size at a position in a text of one kind (texts.py) is as before: nobody listens, and its time is what the others
    are compared with."""
    def __init__(self, model, notes, at=(0,)):
        self.model, self.notes, self.at, self.alone = model, notes, at, {}

    def __enter__(self):
        plain = self.plain = prefill.Prefill.run_chunk

        def run_chunk(chunked, prompt, first, fill=None, **kw):
            if not (chunk_run.short(fill) or fill is None and first in self.at) or not chunked.primed:
                yield from plain(chunked, prompt, first, fill, **kw)
                return
            rows = fill or chunked.rows
            place = Place(rows, first, texts.which(prompt[first:first+rows], ACTIVE['model']))
            if place not in self.alone:
                with Power() as power:
                    start = time.perf_counter()
                    yield from plain(chunked, prompt, first, fill, **kw)
                    self.alone[place] = 1e6*(time.perf_counter()-start)
                print(f'POWER of {place}: {power}', file=sys.stderr, flush=True)
            else:
                try:
                    with hearing(self.model) as heard, telling() as told:
                        self.model.link.tt.distributed_context_barrier()            # nobody waits for the one who began to listen later
                        self.notes.sent = sent = [[] for _ in range(LAYOUT.cards)]
                        device = self.model.device          # cards that only pretend have no processors
                        watch = around.Watch.begin(of_this_host(device)) if hasattr(device.tt, 'cluster') else None
                        start = time.perf_counter()
                        yield from plain(chunked, prompt, first, fill, **kw)
                        took = 1e6*(time.perf_counter()-start)
                        there = watch and watch.end()
                finally:
                    self.notes.sent = None
                reports, kernels = heard()
                show_chunk(place, self.alone[place], took, [Chunk(r, kernels, s) for r, s in zip(reports, sent)], turns(self.model.device), told,
                           LAYOUT.cards*self.model.link.rank)
                if there:
                    names = [{n: f'{note.name}  {note.line}' if note.part == 'chunk' else WHO['draft' if note.part == 'draft' else 'step'] for n, note in s} for s in sent]
                    title = f'{PRECISION.name}, {place}'
                    where, said = around.report(title, there, names, took, first=LAYOUT.cards*self.model.link.rank)
                    say(said+'\n')
                    around.keep(title, where, watch.seconds, 1)
                self.model.link.tt.distributed_context_barrier()                    # the tables may take the other host longer than a card waits for it
        prefill.Prefill.run_chunk = run_chunk
        return self

    def __exit__(self, *_):
        prefill.Prefill.run_chunk = self.plain


class Chunk:
    """What a card did while a chunk was read, in the order of time. who: chunk, step (of other people), draft, or else. gap: us since the program before.
    lost: programs that were sent, and that it has not reported.

    sent: Notes.sent of the card. A number alone does not tell which program it is: it has 16 bits, and a server makes more of them than that."""
    def __init__(self, reports, kernels, sent):
        order = np.argsort(reports[1], kind='stable')
        number, start, end = (np.asarray(r)[order] for r in reports)
        self.time, self.gap = end-start, np.r_[0, start[1:]-np.maximum.accumulate(end)[:-1]].clip(0)
        numbers = number.astype(int).tolist()
        notes = [None if k is None else sent[k][1] for k in matched([n for n, _ in sent], numbers)]
        times, found, layer = Counter(map(id, notes)), [], 0
        for n, note in zip(numbers, notes):
            if note is None:
                found.append((programs.name(kernels[n]), '', 'anybody else', layer))
                continue
            who = note.part if note.part in ('chunk', 'draft') else 'step'
            if who == 'chunk' and times[id(note)] == 1:
                layer = max(layer, note.layer)              # what several layers have in common was recorded once, for the first one
            found.append((note.name or programs.name(kernels[n]), note.line, who, layer))
        self.names, self.lines, self.who, self.layers = (list(x) for x in zip(*found)) if found else ([], [], [], [])
        self.lost = sum(n > 0 for n, _ in sent)-sum(note is not None for note in notes)

    def kinds(self):
        """{(name, line): [how many, us, us of the short gaps before them]} of the chunk."""
        out = defaultdict(lambda: [0, 0., 0.])
        for name, line, who, us, gap in zip(self.names, self.lines, self.who, self.time, self.gap):
            k = out[(name, line) if who == 'chunk' else (WHO[who], '')]
            k[0], k[1], k[2] = k[0]+1, k[1]+us, k[2]+(gap if gap <= LATE else 0)
        return out

    def waits(self):
        """{(the program that comes then, its line): [(us, layer)...]}: the longer gaps."""
        out = defaultdict(list)
        for name, line, who, layer, gap in zip(self.names, self.lines, self.who, self.layers, self.gap):
            if gap > LATE:
                out[(name, line) if who == 'chunk' else (WHO[who], '')].append((gap, layer))
        return out

    def by_group(self):
        """What the programs are for, on one or two cards: how many there are, ms of a layer that only reads the records, of one that searches them, too,
        and of all layers, and of the gaps before them."""
        found, known = defaultdict(lambda: np.zeros(5)), {}
        for name, line, who, layer, us, gap in zip(self.names, self.lines, self.who, self.layers, self.time, self.gap):
            if (name, line) not in known:
                known[name, line] = group(name, line) if who == 'chunk' else ''
            if what := known[name, line]:
                search, last = layer in MODEL.selectors, layer == MODEL.depth-1
                found[what] += 1, us*(not search and not last), us*search, us, gap
        each = 1, 1e3*(MODEL.depth-1-len(MODEL.selectors)), 1e3*len(MODEL.selectors), 1e3, 1e3
        return [[what, *(found[what]/each)] for what in GROUPS if what in found]


WHO = {'step': 'steps of other people', 'draft': 'the draft', 'anybody else': 'anybody else'}


def show_chunk(place, alone, took, cards, even=(), told=(), number=0):
    """The tables of a chunk, and its numbers for the page of all models. even: of turns(). told: of telling(). number: of the first of these cards."""
    def ms(us):
        return f'{us/1e3:.2f}'
    title = str(place)
    kinds, waits = [c.kinds() for c in cards], [c.waits() for c in cards]
    parts = {'programs of the chunk': [sum(us for (name, _), (_, us, _) in k.items() if name not in WHO.values()) for k in kinds],
             **{who: [k[who, ''][1] if (who, '') in k else 0. for k in kinds] for who in WHO.values()},
             f'between two programs, up to {LATE} us': [sum(gap for *_, gap in k.values()) for k in kinds],
             'waiting for the host or for another card, longer gaps': [sum(us for w in ws.values() for us, _ in w) for ws in waits]}
    total = np.sum(list(parts.values()), 0)
    body = [[what, *map(ms, v)] for what, v in parts.items()]+[['sum', *map(ms, total)], ['by the clock of the host', *[ms(took)]*len(cards)]]
    text = [f'### {LAYOUT.name} {PRECISION.name}, {title}: {alone/1e3:.0f} ms ({took/1e3:.0f} while somebody listens), {1e6*place.rows/alone:,.0f} tokens a second',
            table(['ms', *(f'card {i}' for i, _ in enumerate(cards, number))], body, left=(0,))]
    if any(c.lost for c in cards):
        text.append(f'**The cards did not report {" and ".join(str(c.lost) for c in cards)} of the programs that were sent: some of the names can be wrong.**')
    for i, (card, k, w) in enumerate(zip(cards, kinds, waits), number):
        if groups := card.by_group():
            text += [f'card {i}, ms of a layer and of the chunk, by what the programs are for:', table(
                ['', 'programs', 'a layer', 'one that searches the index', 'the chunk', '%', 'gaps before them'],
                [[what, f'{n:.0f}', *(f'{x:.2f}' for x in some), f'{1e5*some[-1]/took:.1f}', f'{gap:.1f}'] for what, n, *some, gap in groups], left=(0,))]
        large = sorted(k.items(), key=lambda x: -x[1][1])[:25]
        text += [f'card {i}, the longest programs:', table(['program', 'x', 'ms', '%', 'us', 'line'], [
            [name, n, ms(us), f'{100*us/took:.1f}', f'{us/n:.1f}', line[:110]] for (name, line), (n, us, _) in large], left=(0, 5))]
        where = sorted(w.items(), key=lambda x: -sum(us for us, _ in x[1]))[:15]
        text += [f'card {i}, before which programs it waits:', table(['program', 'x', 'ms', 'longest, us', 'in layers', 'line'], [
            [name, len(v), ms(sum(us for us, _ in v)), f'{max(v)[0]:.0f}', short(sorted({layer for _, layer in v})), line[:90]] for (name, line), v in where],
            left=(0, 4, 5))]
    layers, used = sorted({layer for c in cards for layer in c.layers}), {t['l']: t for t in told}
    per = [[[sum(us for us, l, g in zip(x, c.layers, c.gap) if l == layer and (x is c.time or g > LATE)) for x in (c.time, c.gap)] for c in cards] for layer in layers]
    what = ('programs', 'waiting', *('experts', 'from RAM', 'panels')*bool(used))

    def experts(layer, i):
        """What the engine says of them. The last layer has none here."""
        stats = used[layer]['stats'] if layer in used else ()
        return [stats[i][k] if stats else '' for k in ('jobs', 'cold', 'panels')]*bool(used)
    text += ['ms of the layers on each card, and their experts; how many runs of rows they took:'*bool(used) or 'ms of the layers on each card:', table(
        ['layer', *(f'{i}: {w}' for i, _ in enumerate(cards, number) for w in what), *['runs']*bool(used)],
        [[layer, *(x for i, us in enumerate(row) for x in (*map(ms, us), *experts(layer, i))), *[len(used[layer]['batches']) if layer in used else '']*bool(used)]
         for layer, row in zip(layers, per)])]
    say('\n'+'\n\n'.join(text)+'\n')
    data = dict(layout=LAYOUT.name, precision=PRECISION.name, name=title, shape=None, wall=alone/1e3, heard=took/1e3, ports=[*even],
                cards=[dict(kinds=[[*key, n, us, gap] for key, (n, us, gap) in k.items()], waits=sum(us for w in ws.values() for us, _ in w), lost=c.lost,
                            groups=c.by_group(), cold=sum(t['stats'][i]['cold'] for t in told if t['stats'])) for i, (c, k, ws) in enumerate(zip(cards, kinds, waits))],
                told=[[t[k] for k in ('l', 'batches', 'stats')] for t in told])
    say('MEASURED '+base64.b85encode(zlib.compress(json.dumps(data).encode(), 9)).decode())
    return data


def short(numbers):
    """1, 2, 3, 7 as 1-3, 7."""
    out = []
    for n in numbers:
        if out and out[-1][1] == n-1:
            out[-1][1] = n
        else:
            out.append([n, n])
    return ', '.join(f'{a}-{b}' if b > a else str(a) for a, b in out)


# ---- tables ------------------------------------------------------------------------------------------------------------------
def waits(card):
    """ms of a step that programs which only receive take longer than the shortest one of their kind: the other card was not ready."""
    return sum(float((card.time[:, at]-card.time[:, at].min()).sum(1).mean()) for (name, _), at in card.kinds().items()
               if name in ('recv_async', 'direct_wait'))/1e3


def books(result):
    cards, others = result.cards, (*OTHERS.values(), 'anybody else')
    parts = {f'programs ({", ".join(str(len(c.notes)) for c in cards)})': [c.time.sum(1).mean() for c in cards],
             'between them': [c.between(range(len(c.notes))).sum(1).mean() for c in cards],
             **{who: [c.others[who][:, :2].sum(1).mean() for c in cards] for who in others},
             'before a list: the host has not sent it yet': [
                 c.gap[:, c.lead].sum(1).mean()+sum(c.others[w][:, 2].mean() for w in others) for c in cards]}
    total = np.sum(list(parts.values()), 0)/1e3
    rows = [[what, *(x/1e3 for x in v)] for what, v in parts.items()]
    rows[1:1] = [['  for experts from the RAM of the host', *(e.ms for e in result.experts)],
                 ['  waiting for the other card', *map(waits, cards)]]
    rows += [['sum', *total], ['a step by the clock of the host', *[result.wall]*len(cards)], ['not explained', *(result.wall-total)]]
    return table(['ms of a step', *(f'card {i}' for i, _ in enumerate(cards, result.first))],
                 [[what, *(f'{x:.2f}' for x in v)] for what, *v in rows], left=(0,))


def by_arguments(card):
    """The time between two programs, by whether the cores of the second one have arguments of their own."""
    rows, own = [], np.array([note.own for note in card.notes])
    for what, those in ('of each core', own > 0), ('common ones only', own == 0):
        at = np.flatnonzero(those & ~card.lead)
        if len(at):
            gap = card.gap[:, at]
            rows.append([what, len(at), f'{own[at].mean():.0f}',
                         *(f'{x:.2f}' for x in (gap.mean(), np.median(gap), gap.sum(1).mean()/1e3))])
    return table(['arguments', 'programs', 'words', 'us before it', 'median', 'ms of a step'], rows, left=(0,))


def by_kind(card):
    rows, whole = [], (card.time.sum(1)+card.between(range(len(card.notes))).sum(1)).mean()
    for (name, line), at in card.kinds().items():
        t, gap = card.time[:, at], card.between(at)
        all_ = (t.sum(1)+gap.sum(1)).mean()
        rows.append((all_, [name, len(at), f'{all_/1e3:.2f}', f'{100*all_/whole:.1f}', *(f'{x:.1f}' for x in (t.mean(), t.min(), t.max(), gap.mean())),
                            line if len(line) < 110 else line[:107]+'...']))
    return table(['program', 'x', 'ms', '%', 'us', 'min', 'max', 'gap', 'line'], [r for _, r in sorted(rows, key=lambda r: -r[0])], left=(0, 8))


def by_draft(card):
    rows = sorted(card.draft.items(), key=lambda k: -k[1][1])
    return table(['program', 'x', 'ms', 'us', 'gap', 'line'], [
        [name, f'{n:.1f}', f'{us/1e3:.3f}', f'{us/n:.1f}', f'{gap/n:.1f}', line[:107]] for (name, line), (n, us, gap) in rows], left=(0, 5))


def by_layer(result):
    parts, rows = list(dict.fromkeys(PARTS.values())), []
    for layer in range(MODEL.depth):
        rows.append([layer])
        for c, e in zip(result.cards, result.experts):
            places = [c.places(lambda note: (note.layer, note.part) == (layer, part)) for part in parts]
            us = [(c.time[:, at]+c.between(at)).sum(1).mean() for at in places]
            rows[-1] += [*(f'{x:.0f}' for x in (*us, sum(us))), *(f'{n[:, layer].mean():.1f}' for n in (e.near, e.far))]
    return table(['layer', *(f'{i}: {what}' for i, _ in enumerate(result.cards, result.first) for what in (*parts, 'us', 'GDDR', 'RAM'))], rows)


def by_experts(e):
    rows = [[name, *(f'{x:.1f}' for x in (base, each, near, e.bytes/each/1e3 if each > 0 else 0)), f'{r2:.3f}']
            for name, (base, each, near, r2) in e.fits.items()]
    fits = table(['least squares', 'us without RAM', 'us a matrix from RAM', 'us an expert in GDDR', 'GB/s from RAM', 'r2'], rows, left=(0,))
    (twice, gate), (far, down) = e.time.values()
    rows = [[n, (far == n).sum(), *(f'{f(y):.0f}' for y in (gate[twice == 2*n], down[far == n]) for f in (np.mean, np.min, np.max))]
            for n in np.unique(far)]
    return fits+'\n\n'+table(['experts from RAM', 'x', GATE+', us', 'min', 'max', DOWN+', us', 'min', 'max'], rows)


def page(result):
    rows, predict = result.shape
    text = [f'### {LAYOUT.name} {PRECISION.name}, {result.name}: {rows} row{"s"*(rows > 1)}{"" if predict else " without a result"}, {result.wall:.2f} ms '
            f'a step ({result.heard:.2f} while somebody listens), {len(result.cards[0].steps)} steps', books(result)]
    for i, (card, e) in enumerate(zip(result.cards, result.experts), result.first):
        text += [f'card {i}, between two programs:', by_arguments(card), f'card {i}, programs of a kind:', by_kind(card),
                 *[f'card {i}, programs of the draft:', by_draft(card)]*bool(card.draft),
                 f'card {i}, {e.near.sum(1).mean():.0f} experts from its GDDR in a step, and {(n := e.far.sum(1).mean()):.0f} from the RAM of the host '
                 f'({3*n*e.bytes/1e6:.0f} MB):', by_experts(e)]
    return '\n\n'.join([*text, 'us of a layer, and its experts, on each card:', by_layer(result)])


def numbers(result):
    """What the tables are made of."""
    def short(x):
        return np.round(x, 2).tolist()
    cards = [dict(programs=[(name, *note) for name, note in zip(c.names, c.notes)], others={w: short(x.mean(0)) for w, x in c.others.items()},
                  draft=[[*key, *short(x)] for key, x in c.draft.items()],
                  **{f'{what}_{how}': short(getattr(np, how)(getattr(c, what), 0)) for what in ('time', 'gap') for how in ('mean', 'min', 'max')},
                  near=e.near.tolist(), far=e.far.tolist(), **{name: short(y) for name, (_, y) in e.time.items()})
             for c, e in zip(result.cards, result.experts)]
    return dict(layout=LAYOUT.name, precision=PRECISION.name, name=result.name, shape=result.shape, wall=result.wall, heard=result.heard, cards=cards)


def turns(device):
    """Of the cards of this host: whether all ports of the memory have equal turns (rapidtt/ports.py)."""
    chips = [chip for card in device.cards for chip in card.get_device_ids()]
    others = ports.alike(device.tt, chips, only_look=True)
    return [chip not in others for chip in chips]


def say(text):
    print(text, file=sys.stderr, flush=True)


def measure(model, notes, name, run):
    """run() does steps of the engine, every time the same ones, of one shape or several. It is called four times: the first one records what is
    new, in the second one nobody listens, and in the last one the host also reads the counters of the experts behind every step."""
    model.link.tt.distributed_context_barrier()             # the last tables may take the other host longer than a card waits for it: 30 s
    run()
    with Watch(model, notes) as plain, host.Watch() as others:
        run()
    say('\n'+on_host(others.rows)+'\n')                     # they share the RAM with the experts there
    # All steps first: if a rank finds something wrong with the reports of its cards, the other one does not wait for it in the middle of them.
    first, last = ((seen, sent, *heard()) for seen, sent, heard in [listen(model, notes, run), listen(model, notes, run, loads=True)])
    both = []
    for seen, sent, all_, kernels in first, last:
        agree(sent, kernels)
        both.append((seen, [Card(reports, kernels, *some) for reports, *some in zip(all_, sent, zip(*seen.starts))]))
    results = []
    for shape in dict.fromkeys(plain.shapes):
        if plain.shapes.count(shape) < FEWEST:
            continue
        (steps, cards), (_, counted) = ((steps, [card.take(steps) for card in cards]) for seen, cards in both for steps in [alike(cards, seen.shapes, shape)])
        if (others := plain.shapes.count(shape)-len(steps)) > 1:
            say(f'{name}, {shape[0]} rows: {others} steps had other programs, and do not count')
        loads = np.diff(np.array(last[0].loads), axis=0)[counted[0].steps]                  # [steps, cards, layers, words]
        result = SimpleNamespace(name=name, shape=shape, wall=plain.ms(steps), heard=first[0].ms(steps), first=LAYOUT.cards*model.link.rank,
                                 cards=cards, experts=[Experts(card, loads[:, i]) for i, card in enumerate(counted)])
        say('\n'+page(result)+'\n')
        say('MEASURED '+base64.b85encode(zlib.compress(json.dumps(dict(numbers(result), ports=turns(model.device))).encode(), 9)).decode())
        results.append(result)
    return results
