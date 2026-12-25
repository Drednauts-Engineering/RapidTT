"""The engine of the models on nn/cards.py: engine.Engine, once for all of them. What a model computes is a Net.

StepEngine gives the sequences their slots and pages, sends the rows of a step, replays what was recorded for so many rows, and
reads the answers. A Net puts the weights of one model on the cards and computes rows. Its programs are recorded when the engine is
made, for a few numbers of rows, and only replayed afterwards. What changes from step to step they find in tables (rows.Rows).

What a Net has to observe:
  Every rank makes the same calls in the same order. Nothing of a step may decide which operations run.
  What outlives a program is allocated in __init__: weights, KV, and what a chunk keeps over a yield. The memory of anything else
  belongs to the next program as well.
  What a sequence leaves for its later steps goes to State.keep(). A buffer that is not there is lost when a prefix is used again.
"""
from abc import ABC, abstractmethod
from bisect import bisect_left, insort
import gc
import hashlib
import time
from weakref import WeakKeyDictionary

import numpy as np

from ..engine import Engine
from ..image_rows import ImageRows
from ..paged_kv import PAGE_TOKENS, PagedKVAllocator, pool_target, short_pool
from ..spec.state import PAGES, State as Kept, declare
from . import draw
from .cards import KERNELS, Recording
from .copies import Copies
from .head import pick
from .launch import Held
from .mail import Usual
from .rows import Rows, Run, everywhere
from .turns import Turns

TILE = 32
SPARE = 512 << 20                   # bytes of GDDR on every card for the programs and for what they make, also of the largest image. On cards that compute nothing it
                                    # is 52 to 297 MB (tests/test_nn_whole.py). The KV gets all else that is left
LENT = 4                            # pages of the KV that are lent and come back together: Net.lend()
READY = 60                          # ms before the cards are through with a chunk it is time to think of the next one


def packed(holes, sizes):
    """What is left of these holes when buffers of these sizes are in them, the largest one last. TT-Metal takes the smallest hole that is large
    enough. None if there is none for one of them."""
    holes = sorted(holes)
    for size in sizes:
        i = bisect_left(holes, size)
        if i == len(holes):
            return None
        insort(holes, holes.pop(i)-size)
    return holes


class State:
    """What a Net keeps for `slots` sequences, whose KV shares `pages` pages of PAGE_TOKENS positions."""
    def __init__(self, cards, slots, pages, context, kinds=None, asked=0, spare=SPARE, beside=0):
        """StepEngine only knows how many pages there is room for when all else is on the cards. So the Net is made with one, and grow() gives it
        the others before any program is made. kinds: the declared planes (spec/state.py). asked: positions to leave free before optional weights. spare: bytes
        of GDDR on every card that nobody takes, for the programs. beside: bytes of L1 that a Net has to leave on every core, for the encoder of images,
        when it takes what there is for a ring or the like."""
        self.cards, self.slots, self.pages, self.context, self.kinds, self.asked = cards, slots, pages, context, kinds, asked
        self.spare, self.beside = spare, beside
        # In the L1 of all cores [slots, context/PAGE_TOKENS]: the page of the positions p*PAGE_TOKENS... of a slot, or rows.NONE.
        self.table = everywhere(cards, slots*(PagedKVAllocator(1, 1).page_table_host.shape[1]))
        self.planes = {}

    def keep(self, name, tensor):
        """name: that of its Plane in spec/state.py. The tensor is interleaved in GDDR. Its first dimension is that of the slots, or of
        the pages, or a multiple of it: what belongs to one of them can be copied without knowing what it is (copies.py)."""
        if name in self.planes:
            raise ValueError(f'{name} is there twice')
        self.planes[name] = Held(tensor)
        return self.planes[name]

    def paged(self):
        return [x for name, x in self.planes.items() if self.kinds and self.kinds[name].kind == PAGES]

    def page_bytes(self):
        """Bytes of GDDR on every card for a page of the KV."""
        return sum(x.buffer_num_pages()*x.buffer_aligned_page_size() for x in self.paged())//self.pages

    def sizes(self, pages, banks):
        """Those of all its buffers with so many pages."""
        return [-(-x.buffer_num_pages()*pages//self.pages//banks)*banks*x.buffer_aligned_page_size() for x in self.paged()]

    def missing(self):
        """Allow one extra page: buffers do not fill the holes to the end."""
        return max(0, self.asked//PAGE_TOKENS+1-self.pages)*self.page_bytes()

    def room(self):
        """Bytes of GDDR on every card for what only makes a Net faster, when all that it needs is there: the KV and the programs have theirs besides.
        Net.extra() gets it, and __init__ can ask for it."""
        return max(0, sum(self.cards.holes())-self.spare-self.missing())

    def grow(self, pages):
        """The KV gets so many pages, with whatever others have left in this memory."""
        tt, planes = self.cards.tt, self.paged()
        specs = [tt.TensorSpec(tt.Shape([x.shape[0]//self.pages*pages, *list(x.shape)[1:]]), x.dtype, x.layout, x.memory_config()) for x in planes]
        for plane in planes:
            plane.tensor.deallocate(True)
        for plane, spec in zip(planes, specs):
            plane.tensor = tt.allocate_tensor_on_device(spec, self.cards.mesh)
        self.pages = pages


class Net(ABC):
    """The graph of a model."""
    widths = 1, 8, 16, 32           # rows of the steps that are recorded. A step takes the next larger one, with empty rows
    people = 32                     # sequences that a step can have rows of
    chunks = 2048,                  # rows of the chunks, multiples of 32 above 32. Empty: prompts are fed in steps
    grain = TILE                    # the first position of a chunk is a multiple of this. The engine computes rows before it again for that (Run.again)
    block = 0                       # tokens that draft() proposes at a time. 0: there is no draft model
    rounds = False                  # it makes them one after the other: fewer of them take less time
    copy_first = 7                  # drafts from the text itself at first (Driver._copy). After all were right they fill the step
    draft_table = None              # (Head of the drafts, L1 per core to leave beside it for steps of up to eight rows)
    order = None                    # a head.Order, if the logits that the engine gets do not stand in the order of the words
    more = 0                        # words that feed() gives for every row of a step
    tails = False                   # it has tail(): the last chunk of a prompt says which token comes next
    back = False                    # a chunk leaves the rows of its last tile as a step does. If it has read n rows from `start` on, the slot, or a copy
                                    # of it, can go on from any position from start+(n-1)//32*32 on, not only from its end
    turns = False                   # its RoPE sees images (ImageRope): the rows have a `turn` for it besides their position
    spreads = ()                    # those of the chunks whose rows of images feed() spreads over tables of its own: Rows.given of the engine has none
    cap = None                      # the SoftCap of its logits (spec/model.py)
    lends = False                   # settle() has found a use for pages of the KV that nobody needs: lend() says which. So the first ones are taken first
    trace_bytes = 64 << 20          # of GDDR on every card for the recordings, set aside when the cards are opened
    ring = KERNELS                  # bytes of the L1 of every core for the kernels of the next programs (cards.py)
    vocab: int
    context: int                    # positions of a sequence at most

    @classmethod
    def of(cls, model, **options):
        """The class for StepEngine, with the numbers of a ModelSpec. options: other values of what stands here."""
        return type(cls.__name__, (cls,), dict(dict(model=model, vocab=model.vocab, context=model.context), **options))

    @classmethod
    def require(cls, weights, hosts, cards, beside=0):
        """ValueError if there is no room for the model on so many cards of each of `hosts` hosts, and in their RAM, as MACHINE has it. Before a card is
        opened, and before weights are read. beside: bytes of every card for the encoder of images."""

    @classmethod
    def planes(cls):
        """What __init__ gives to State.keep(): a State of spec/state.py."""
        return declare(cls.model)

    @abstractmethod
    def __init__(self, cards, weights, state):
        """Put the weights on the cards, and allocate everything that stays."""

    @abstractmethod
    def step(self, rows):
        """Compute a step. Returns what logits() needs of its rows. An empty row can compute anything, but it writes nothing."""

    def behind(self):
        """What the last step() leaves for later steps alone, like the keys of a draft layer. It comes behind the answer: the cards do it while the host
        reads that and decides what comes next."""

    @abstractmethod
    def logits(self, x):
        """[1, 1, rows, vocab of this card] in tiles, each card with its part of the vocabulary (Weights.part), zeros behind
        the end. Only their order counts here."""

    def pick(self, x):
        """The most likely token of every row, the first of equal ones: uint32 [1, 1, rows, 1] in rows, the same on all cards. x: from step()"""
        return pick(self.cards, self.logits(x))

    @abstractmethod
    def scores(self, x):
        """The logits for the sampler (draw.py): a line (rows.py) in FP32 whose first columns are the words of this card, whole tiles. Before
        the soft cap, if the model has one: self.cap. The largest of them has to be what pick() chooses."""

    def extra(self, room):
        """Called once, when all that the model needs is on the cards, and before any program is made. Here it can put what only makes it faster,
        like copies of matrices for the chunks, if that takes no more than `room` bytes of GDDR on every card: the KV has its least besides, and
        gets what is left. Then step() and prefill() do what they do with it, or without. If one of the `chunks` makes no sense any more, it
        can take it away: self.chunks = ..."""

    def lend_images(self, encoder):
        """When the encoder is ready, before the KV gets its pages: its weights can make room for experts between images."""

    def settle(self, state):
        """Called once, when the KV has all of its pages: State. Whoever has something for those that nobody uses can set `lends`."""

    def lend(self, count):
        """If it `lends`: a program for the cards. From now on it has the pages of the KV from number `count` on, and no others. Those that it gives back are 0."""
        raise NotImplementedError('this model has no use for them')

    def prefill(self, rows):
        """Compute a chunk. A generator: it yields where the step of another sequence may run in between, at least every 50 ms."""
        raise NotImplementedError('this model has no chunks')

    def tail(self, rows, chunk):
        """What step() gives, for the last row of the chunk that prefill() has just computed. chunk: the Rows of that one. rows: a table with this row
        alone, as a step has it."""
        raise NotImplementedError('this model has no tail')

    def longer(self, part, rows, first):
        """How many ms more a part of a chunk of so many rows, from one yield to the next, takes behind `first` positions than at the beginning of
        a text, where the warm-up has timed it."""
        return 0

    def least(self, rows):
        """The fewest rows that a chunk of so many can be."""
        return 1

    def drafting(self, token, depth):
        """The tokens of the rows that draft() has for a sequence: the one that comes next, and what this model wants to see behind it."""
        return [token]

    def draft(self, rows, depth):
        """`depth` proposals for each of some sequences, whose rows are runs of drafting(): uint32 [1, 1, sequences or more, depth] in rows, the
        same on all cards. Or other tensors, from which chosen() makes them."""
        raise NotImplementedError('this model has no draft')

    def chosen(self, found, tokens, depth):
        """On the host: the proposals for the sequences whose next tokens these are, a list for each. found: what draft(rows, depth) gave, on
        one card."""
        return found[0].reshape(-1, found[0].shape[-1])[:len(tokens)].tolist()

    def feed(self, rows, runs):
        """Before every step and chunk: send what else the rows need from the host. runs: [rows.Run]. Returns the words of `more` for the table of a
        step [rows, more], or None."""

    def follow(self, rows, runs):
        """The same, but the step may have begun. So this is only for parcels (mail.py), like n-grams for one of the layers."""

    def send(self, rows, runs):
        """Before step() or prefill(), if nobody has recorded them: all that they need from the host."""
        rows.send(runs, self.feed(rows, runs))
        self.follow(rows, runs)

    def close(self):
        """After the last step, while the cards are still open: give back what is not memory of the cards."""


class Program:
    """Operations that were recorded: replay() runs them with what their inputs hold then, and read() gives their result."""
    def __init__(self, cards, run, behind=None):
        """run: calls the operations and returns some tensors in rows. A generator is recorded in parts, from yield to yield, and can return some at
        its end. behind: calls operations that the result does not need. They come when the host has it."""
        self.cards, self.run, self.behind, self.answer, self.parts, self.ms = cards, run, behind or (lambda: None), None, [], []
        self.post, self.number = [], 0      # the letter and the parcels that it takes (mail.py), and which letter it had last

    def _parts(self):
        """Run it up to each yield, which gives None, and to the end, which gives the result."""
        result = self.run()
        if hasattr(result, '__next__'):
            result = (yield from result) or ()
        yield result

    def compile(self):
        """Run it once: a recording cannot send new programs to the cards."""
        self.post = self.cards.mail.landed = []
        self.cards.settle()
        for result in self._parts():
            if result:
                self.answer = (self.cards.mail if self.post else Usual(self.cards)).answer(result)
                self._tell(result)
            if result is not None:
                self.behind()
            self.cards.settle()
        self.cards.mail.landed = []

    def _tell(self, result):
        self.answer.tell(result, self.post[0] if self.post else None)

    def record(self):
        parts, result = self._parts(), None

        def go_on():
            nonlocal result
            result = next(parts)
            if result:
                self._tell(result)
            if result is not None:
                self.behind()
        while result is None:
            self.parts.append(Recording(self.cards, go_on))
        self.ms = self.time()

    def time(self, times=3):
        """Replay it, and wait for every part: how many ms each takes at best. The first time something else may still be going on. All parts in their
        order: each finds the states as the one before it has left them, and a linear attention that finds another one waits forever."""
        def once(part):
            start = time.monotonic()
            part.run(blocking=True)
            return 1e3*(time.monotonic()-start)
        return [min(ms) for ms in zip(*([once(part) for part in self.parts] for _ in range(times)))]

    def replay(self, first=None):
        """first: of Recording.run(), for the first part"""
        for i, part in enumerate(self.parts):
            self.play(part, None if i else first)

    def play(self, part, first=None):
        for post in self.post:
            post.due = post.number
        self.number = self.post[0].number if self.post else 0
        part.run(first=first)

    def read(self):
        """Wait for it. Of every tensor of the result an array for each card of this host, until the next replay()."""
        return self.answer.wait(self.number) if self.answer else []

    def close(self):
        for part in self.parts:
            part.close()
        self.parts, self.answer, self.run = [], None, None


class StepEngine(Engine):
    """On two hosts both ranks run it, and nothing goes between them for a step but what its programs send over the wires of the cards.
    So whoever uses the engine does the same on both ranks. Each gets the tokens and the logits, and samples for itself, from the same
    seed. What one of them alone knows, that there are news, goes with a step to the other one: news, told. There too goes a hash of
    all that both should have done alike (note). If it is another one, the engine has failed on both."""
    news = None                     # called at the start of a step: whether this rank has something that the others do not know
    told = True                     # whether a rank had, at the start of the last step. True as well where nobody could say so
    clock, clocks = 0., (0.,)       # a number of this rank, a time, for all of them, and those that all had said at the start of the last step
    images = None                   # ImageRows, if there is an encoder
    reading = False                 # a chunk is under way: steps can run between its parts, but no other chunk
    begun = None                    # what end() has to know of the step that is under way
    chunk = 0                       # rows of the last chunk
    parcel_steps = parcel_clocks = 0    # waits for parcels of steps that answer, on the cards of this host

    def __init__(self, cards, link, net, weights, *, slots=8, pool_tokens=None, draft=True, encoder=None, minimum=0, maximum=None):
        """net: the class of the model. pool_tokens: positions of all sequences together, reserved before optional weights. None: all that fits,
        at least minimum. draft: with its draft model, if it has one.
        encoder: the class of that of images, made of cards and weights, too: it has rows() and close() of vision.Encoder, the width
        `hidden` of these rows, `tokens`, their number for an image at most, `beside`, the L1 of every core that its programs take, and
        bytes(cards, weights): the GDDR of every card that it keeps. None: this engine takes no images."""
        self.cards, self.link, self.story, self.slot_count, declared = cards, link, b'', slots, net.planes().planes
        asked = pool_target(pool_tokens, net.context, maximum)
        pool_tokens = asked if pool_tokens is not None else None
        self.minimum = pool_tokens or minimum
        spare, beside = (SPARE+encoder.bytes(cards, weights), encoder.beside) if encoder and net.chunks != () else (SPARE, 0)      # only chunks take images
        self.storage = State(cards, slots, 1, min(net.context, asked), declared, asked, spare, beside)
        self.net = net = net(cards, weights, self.storage)
        self.kept = Kept({name: p for name, p in declared.items() if net.block or not name.startswith('draft.')})
        if wrong := self.kept.planes.keys() ^ self.storage.planes.keys():
            raise ValueError(f'the graph has kept other planes than those that are declared: {", ".join(sorted(wrong))}')
        self.copies, self.turns = Copies(cards, self.storage, self.kept), Turns() if net.turns else None
        self.widths, self.chunk_rows, self.vocab = sorted(net.widths), sorted(net.chunks), net.vocab
        self.micro = self.max_rows = self.widths[-1]
        self.draft_block = min(net.block, self.micro-1) if draft else 0
        self.slots, self.last_ids = WeakKeyDictionary(), []
        self.words = -(-self.vocab//(32*cards.n))*32        # of a card
        self.drawing, self.landed = None, None  # of the last step that tells of its rows: its draw.Told and width; and all logits, if they are here
        self.ahead = None           # the drafts that are under way: (key of their program, their inputs)
        try:
            self._record(weights, encoder if net.chunks else None, pool_tokens)
        except BaseException:
            net.close()
            raise

    # ---- programs ------------------------------------------------------------------------------------------------------
    def _record(self, weights, encoder, pool_tokens):
        net = self.net
        self.rows, self.programs = {}, {}

        def program(key, run, width=0, letter=True):
            width = width or key[0]
            if width not in self.rows:
                self.rows[width] = Rows(self.cards, width, net.more, net.turns, encoder.hidden if encoder and width not in net.spreads else 0)
            rows = self.rows[width]

            def whole():
                rows.land()
                return run(rows)
            self.programs[key] = Program(self.cards, whole if letter else lambda: run(rows), net.behind)

        def heard(rows):
            return (rows.heard(),) if self.cards.hosts > 1 else ()

        def write(rows):
            net.step(rows)
            return heard(rows)

        def ids(rows, step=net.step):
            ids = net.pick(step(rows))
            return *heard(rows), ids

        self.rests, forms = {}, {}              # of the steps of each width: all logits on the cards, and the form of what the host is told of them

        def told(rows, step=net.step):
            y = net.scores(step(rows))
            if rows.most not in self.rests:
                self.rests[rows.most], forms[rows.most] = draw.room(self.cards, y), draw.shape(y)
            return *heard(rows), self.to_hosts(draw.tell(self.cards, y, rows, self.words, self.vocab, self.rests[rows.most], net.cap))
        for n in self.widths:
            for kind, run in ((None, write), ('ids', ids), ('logits', told)):
                program((n, kind), run)
            program((n, 'rest'), lambda rows: (self.to_hosts(self.rests[rows.most]),), letter=False)
        for n in self.chunk_rows:
            program((n, 'chunk'), net.prefill)
            for kind, run in (('ids', ids), ('logits', told)) if net.tails else ():
                program((n, 'tail', kind), lambda rows, n=n, run=run: run(rows, lambda rows: net.tail(rows, self.rows[n])), self.widths[0])
        self.depths = {}            # sequences that draft together -> how many proposals of each there are programs for, the fewest first
        if self.draft_block:
            for k in (1, 2, 4, 8, 16):
                if k <= self.slot_count and self.micro//k > 1:
                    most = min(self.draft_block, self.micro//k-1)
                    # Fewer, where they take less time: if they are made one after the other, or if their rows fit into a smaller step
                    fewer = (1, 2, 4, 8) if net.rounds else [w//k-1 for w in self.widths if w >= 4*k]
                    self.depths[k] = *(d for d in fewer if d < most), most
                    for depth in self.depths[k]:
                        program((k, 'draft', depth), lambda rows, depth=depth: out if isinstance(out := net.draft(rows, depth), tuple) else (out,),
                                k*len(net.drafting(0, depth)))
        if encoder:                 # behind all that stays in L1: its programs, too, have to fit beside that
            self.images, self.image_tokens = ImageRows(encoder(self.cards, weights)), encoder.tokens
            net.lend_images(self.images.encoder)
        self.storage.spare = SPARE
        net.extra(self.storage.room())
        self.programs = {key: p for key, p in self.programs.items() if key[1] not in ('chunk', 'tail') or key[0] in net.chunks}
        self.chunk_rows = sorted(net.chunks)
        gc.collect()                            # else it frees something later, and nothing says that it is at the same time on both hosts
        self._fill(pool_tokens)
        # They run with rows like those of the first requests. So the slots have to have pages.
        for slot in range(self.slot_count):
            self.paged_kv.allocate_for_slot(slot, 1 if slot else max(self.rows))
        self.copies.compile()
        head, beside = net.draft_table or (None, 0)
        keep, place = head.fitting(beside) if head and self.depths else 0, None
        self.head_ready, self.head_shared = False, bool(keep and head.shared)
        if keep:
            self.programs[0, 'refill'] = Program(self.cards, head.refill)

        def order(step):
            # Only the wide steps, chunks and tails can use that space. During compilation TT-NN keeps some semaphores
            # of the collectives. The address that matters is that of the recording, for the refill and for the drafts.
            nonlocal place
            if not keep:
                yield from self.programs.items()
                return
            with head.keep(keep) as address:
                place, programs = address, self.cards.programs()
                step(self.programs[0, 'refill'])
                yield from ((k, p) for k, p in self.programs.items() if 0 < k[0] <= 8)
                if step is Program.record and (head.where() != place or self.cards.programs() != programs):
                    raise RuntimeError('the draft weights moved or new programs were loaded during recording')
            yield from ((k, p) for k, p in self.programs.items() if k[0] > 8)

        self.seconds = {}                       # that it took to compile and to record them
        for step in Program.compile, Program.record:
            gc.collect()
            start = time.monotonic()
            for p in self.link.programs:
                step(p)
            for (n, kind, *depth), p in order(step):
                if kind == 'draft':
                    self._send_drafts(n, *depth, [(slot, 1, 0) for slot in range(n)])
                elif kind == 'tail':
                    self._send_words(self.widths[0], 1, computed=False)
                elif kind != 'rest':            # it takes nothing: the next step would wait forever for somebody to take a parcel with n-grams (Qwen4)
                    self._send_words(n, n)
                step(p)
            self.seconds[step.__name__] = time.monotonic()-start
        self.tolds = {p: draw.Told(p.answer.arrays[-1], self.cards.hosts, forms[self.widths[0] if key[1] == 'tail' else key[0]], self.words, net.cap, net.order)
                      for key, p in self.programs.items() if key[-1] == 'logits'}
        if self.depths:
            self._time_drafts()
        self.step_ms = {kind: self._time_steps(kind) for kind in (None, 'ids', 'logits')}      # [ms of a step of 0, 1, 2... rows]
        if getattr(net, 'homes', None):         # and of a prompt, whose words are new: their experts have to come from RAM
            self.step_ms['new'] = self._time_steps('ids', new=True)
        # Each chunk has been timed three times in a row. With two hosts the network between them can be busy for just that long: 34 ms seemed to be 46, and 160 ms 205, and the driver took
        # chunks of another size until the end of the server, which read 12 % slower (measured). So once more now, some seconds later.
        for (n, kind, *_), p in self.programs.items() if self.cards.hosts > 1 else ():
            if kind == 'chunk':
                self._send_words(n, n)
                p.ms = [*map(min, p.ms, p.time(2) or p.ms)]
        for slot in range(self.slot_count):
            self.paged_kv.free_slot(slot)
        # By these times the driver decides who comes next, so both ranks need the same ones.
        times = [*(p.ms for p in self.programs.values()), *self.step_ms.values()]
        own = np.concatenate([np.array(ms, '<f4') for ms in times])
        # Between the hosts TT-NN writes to where this one has the same tensor. If what is free differs, so do the places
        places = hashlib.sha256(repr((self.cards.holes(), keep, place)).encode()).digest()
        said = self.link.both(0, len(own)+len(places)//4, own.tobytes()+places)
        if any(s[len(own)*4:] != places for s in said):
            raise RuntimeError('the two hosts have their tensors at different places of the cards: other pieces of the GDDR are free')
        longest = np.max([np.frombuffer(s, '<f4', len(own)) for s in said], 0).tolist()
        for ms in times:
            ms[:], longest = longest[:len(ms)], longest[len(ms):]
        self.warmed()

    def _fill(self, pool_tokens):
        """All that stays is on the cards: now the KV gets its pages. Both ranks find the same number, since they have done the same."""
        holes, page, spare, grid = self.holes(), self.storage.page_bytes(), self.storage.spare, self.cards.mesh.dram_grid_size()
        most = pool_tokens//PAGE_TOKENS if pool_tokens else sum(holes)//max(page, 1)
        # So many pages that the programs still have one hole of their own.
        pages = bisect_left(range(most), True, key=lambda n: (packed(holes, self.storage.sizes(n+1, grid.x*grid.y)) or [0])[-1] < spare)
        if pages*PAGE_TOKENS < self.minimum:
            raise MemoryError(short_pool(self.minimum, pages*PAGE_TOKENS, page))
        if pages < self.slot_count:
            raise MemoryError(f'{sum(holes)/1e9:.2f} GB are left on every card. The programs need {spare/1e9:.2f} of them in one piece, and each of '
                              f'{self.slot_count} sequences at least one KV page of {page/1e6:.1f} MB')
        self.storage.grow(pages)
        self.copies.clear(self.storage.paged())         # in BFP some bits of others are infinite
        self.net.settle(self.storage)
        self.lent = pages
        self.paged_kv = PagedKVAllocator(pages, self.slot_count, lowest=self.net.lends, taken=self._lend if self.net.lends else None)
        self.slot_positions = self.short_limit = min(self.storage.context, pages*PAGE_TOKENS)

    def _send_words(self, width, n, computed=True, turn=0):
        """n rows for a program of this width, whose tokens are all over the vocabulary: with experts it takes longer than for n equal ones. turn: others."""
        words = [(i*self.vocab//n+7919*turn) % self.vocab for i in range(n)]
        self._send(width, [self._run(0, 0, words, words)], computed=computed)

    def _often(self):
        """How many times a short program runs to know how long it takes. With one host the best of three is the same at every start. With two each run also has
        the time that one waits for the other, whose start is a ms later or earlier: a draft of 1.5 ms seemed to take up to 2.9, and the driver asked for fewer
        proposals then, until the end of the server. Both hosts have to run it equally often."""
        return 3 if self.cards.hosts == 1 else 24

    def _time_drafts(self):
        """Each behind a few words that the model itself has written. The drafts look again at every word that is nearly as good as the first one, and behind a token that nobody would write there these
        are many: a draft that takes .22 ms seemed to take .35 (measured), and the driver would ask for fewer proposals."""
        most = max(self.depths)
        width, texts = next(w for w in self.widths if w >= most), [[7919*(s+1) % self.vocab] for s in range(most)]
        program = self.programs[width, 'ids']
        for _ in range(16):
            if self.head_shared:
                self._refill(width)
            self._send(width, [self._run(s, len(t)-1, t[-1:], t) for s, t in enumerate(texts)], program)
            for t, word in zip(texts, program.read()[-1][0].ravel().tolist()):
                t.append(word % self.vocab)
        self._refill(self.widths[0])
        for (n, kind, *depth), p in self.programs.items():
            if kind == 'draft':
                self._send_drafts(n, *depth, [(s, len(t)-1, t[-1]) for s, t in enumerate(texts[:n])])
                p.ms = p.time(self._often())

    def _time_steps(self, kind, new=False):
        """A program has a time for one row more than the smaller one can take, and a time for all that it can take itself. new: with other words every time."""
        at, ms = [], []
        for before, width in zip((0, *self.widths), self.widths):
            for n in sorted({before+1, width}):
                program, some = self.programs[width, kind], []
                for turn in range(1, 6) if new else (0,):
                    self._send_words(width, n, turn=turn)
                    some.append(sum(program.time(1 if new else self._often())))
                at.append(n), ms.append(float(np.median(some)))
        return np.interp(range(self.micro+1), at, ms).tolist()

    def _run(self, slot, start, tokens, text=None, heat=None):
        return Run(slot, start, tokens, text, self.turns.rows(slot, start, len(tokens), text or ()) if self.turns else None, heat=heat)

    def _send(self, width, runs, program=None, kind=None, computed=True):
        """The rows of the next program of this width. program: run it. kind: of a step, whose ranks say what they know. computed: whether it computes these
        rows. Not that of a tail: it takes nothing that the Net has for them, and the next step would wait forever for somebody to take that parcel."""
        self.sync_page_table()
        rows = self.rows[width]
        words = rows.write(runs, self.net.feed(rows, runs) if computed else None)
        rows.post(self._say(kind, words[:rows.at['said']]) if kind and self.cards.hosts > 1 else ())

        def follow():
            if computed:
                self.net.follow(rows, runs)

        if width > 8 or not computed:           # a wide step or a tail
            self.head_ready = False
        if program and self.cards.mail.late:
            program.replay(follow)
        else:
            follow()
            if program:
                program.replay()

    def to_hosts(self, x):
        """[1, 1, ...] in rows: the cards of every host have between them what all cards have, [hosts, 1, ...], so that each rank can read it."""
        return x if self.cards.hosts == 1 else self.cards.tt.all_gather(x, dim=0, cluster_axis=0)

    # ---- two ranks -----------------------------------------------------------------------------------------------------
    def note(self, *facts):
        """This must be the same on both ranks. The next step that begins compares all that was noted since the engine was made."""
        if self.cards.hosts > 1:
            self.story = hashlib.sha256(self.story+repr(facts).encode()).digest()

    def _say(self, kind, words):
        """Both ranks have to run the same program with the same table."""
        self.story = hashlib.sha256(b'%b %b %b' % (self.story, kind.encode(), words.tobytes())).digest()
        self.said = np.frombuffer(self.story, '<u4')        # more can be noted before the step is over
        return bool(self.news and self.news()), *self.said, int(np.float32(self.clock).view('<u4'))

    def _hear(self, words):
        """words: of each host what _say() gave there."""
        if (words[:, 1:9] != self.said).any():
            raise RuntimeError('the ranks have not done the same')
        self.told, self.clocks = bool(words[:, 0].any()), tuple(np.ascontiguousarray(words[:, 9]).view('<f4').tolist())

    # ---- slots ---------------------------------------------------------------------------------------------------------
    def reserve(self, sequences, *, preferred=None):
        fresh = [s for s in dict.fromkeys(sequences) if s not in self.slots]
        free = [i for i in range(self.slot_count) if i not in set(self.slots.values())]
        if self.failed or any(s.failed for s in sequences) or any(s.tokens for s in fresh) or len(free) < len(fresh):
            raise ValueError('a sequence without its KV, or no slot is free')
        wanted = {s: preferred[s] for s in fresh if preferred and preferred.get(s) in free}
        rest = iter(i for i in free if i not in wanted.values())
        for s in fresh:
            self.slots[s] = wanted[s] if s in wanted else next(rest)
            if self.turns:
                self.turns.forget(self.slots[s])

    def retire(self, sequences):
        self.discard_drafts()
        for s in sequences:
            self.slots.pop(s, None)

    def sync_page_table(self):
        if self.paged_kv.dirty:
            if self.net.lends:
                self._lend()
            everywhere(self.cards, self.paged_kv.page_table_host.ravel(), self.storage.table)
            self.paged_kv.dirty = False

    def _lend(self):
        """The Net has the pages of the KV from `lent` on, as long as nobody else needs them. As soon as one of them is taken it gives them back: that is a program of its
        own, before the first one that writes there. Both ranks do it at the same time, for they take the same pages. A few that are free are not lent, so that they do
        not go to and fro."""
        used = self.paged_kv.end
        most = min(self.paged_kv.total_pages, -(-(used+2)//LENT)*LENT)
        if used > self.lent or most < self.lent-LENT:
            self.net.lend(most)
            self.lent = most
            self.note('lent', most)

    # ---- steps ---------------------------------------------------------------------------------------------------------
    def step_key(self, rows, predict, sequences=1, group=0, short=False):
        return next(w for w in self.widths if w >= rows), 'ids' if predict else None

    def logits(self, rows, out=None):
        """FP32 [rows, vocab] of these rows of the last step, which ran with `full` or `heats`. out: an array for more of them, so that nobody
        has to find new memory every time: that takes longer than all else."""
        if self.landed is None:
            program = self.programs[self.drawing[1], 'rest']
            program.replay()
            self.landed = program.read()[0]
        # Card i of a host has the parts i, i+per_host... of the vocabulary behind each other.
        parts, tall, cap = self.landed, self.drawing[0].tall, self.net.cap
        out = np.empty((len(rows), self.vocab), '<f4') if out is None else out[:len(rows)]
        for y, row in zip(out, rows):
            for i, part in enumerate(parts):
                for host, lines in enumerate(part):
                    line, card = draw.row_of(lines, tall, row), host*len(parts)+i
                    if self.net.order:
                        self.net.order.arrange(line, card, y)
                        continue
                    here = y[card*self.words:][:self.words]
                    here[:] = line[:len(here)]
        if cap:
            out *= cap.scale/cap.limit
            np.tanh(out, out)
            out *= cap.limit
        return out

    def draw(self, row, options, u):
        """The token that the random number u draws from a row of the last step, which ran with `heats`. None: only its logits() say it."""
        return self.drawing[0].draw(row, options, u)

    def run(self, sequences, chunks, predict, full=False, *, heats=None, group=0, tree=None, short=None):
        """heats: for every sequence 1/T, if tokens are to be drawn from its rows at the temperature T, or None. full: give all logits."""
        if tree is not None:
            raise ValueError('no trees')
        self.begin(sequences, chunks, predict, heats or ([1.]*len(sequences) if full else None))
        self.end()
        return self.logits(range(sum(map(len, chunks)))) if full else self.last_ids

    def begin(self, sequences, chunks, predict, heats=None):
        """Start a step. No other one before its end()."""
        n = sum(map(len, chunks))
        if self.failed or self.begun:
            raise RuntimeError('cannot reuse a failed engine' if self.failed else 'the step before this one is not over')
        if not 0 < n <= self.micro:
            raise ValueError(f'a step has 1..{self.micro} rows')
        width, kind = self.step_key(n, predict)
        if heats:
            kind = 'logits'
        program = self.programs[width, kind]
        self.failed = True
        runs = []
        for s, chunk, heat in zip(sequences, chunks, heats or [None]*len(sequences), strict=True):
            s.failed = True
            start = len(s.tokens)
            if start+len(chunk) > self.slot_positions or max(chunk) >= self.vocab:
                raise ValueError('a position beyond the slot, or a row of an image in a step')
            s.tokens.extend(chunk)
            # Of a row from which nobody draws the best word is enough.
            runs.append(self._run(self.slots[s], start, chunk, s.tokens, (heat or draw.COLD) if heats else None))
        if self.head_shared and kind == 'ids':
            self._refill(width)
        self._send(width, runs, program, kind or 'write')
        self.begun = program, sequences, n, width, kind
        if self.cards.hosts == 1:
            self.clocks = self.clock,
        self.failed = False
        for s in sequences:
            s.failed = False

    def tail(self, sequence, heats=None):
        """begin() for a step that need not be computed: the last chunk ended with the last token of this sequence. What comes behind it? heats: as there"""
        s, width, kind = sequence, self.widths[0], 'logits' if heats else 'ids'
        program = self.programs[self.chunk, 'tail', kind]
        self.failed = True
        run = self._run(self.slots[s], len(s.tokens)-1, s.tokens[-1:], s.tokens, (heats[0] or draw.COLD) if heats else None)
        self._send(width, [run], program, kind, computed=False)
        self.begun, self.failed = (program, [s], 0, width, kind), False

    def end(self):
        """Wait for the step. Then last_ids has what comes behind each of its rows, and draw() and logits() know them."""
        program, sequences, n, width, kind = self.begun
        self.failed, self.begun = True, None
        for s in sequences:
            s.failed = True
        out = program.read()
        if len(program.post) > 1 and program.answer:     # the receipts were written before the answer
            self.parcel_steps += 1
            for parcel in program.post[1:]:
                self.parcel_clocks += max(int(c[0]) for c in parcel.clocks)
        if self.cards.hosts > 1:
            self._hear(out[0][0])
        self.landed, self.drawing = None, (self.tolds[program], width) if kind == 'logits' else None
        rows = n or 1               # a tail has a row that is no input any more
        self.last_ids = [] if kind is None else self.drawing[0].best(rows) if self.drawing else out[-1][0].ravel()[:rows].tolist()
        self.failed = False
        self.input_rows += n
        self.link.step += 1
        for s in sequences:
            s.failed = False

    def prefill(self, sequences, chunks):
        self.reserve(sequences)
        feeder = Chunks(self) if self.chunk_rows else None
        for s, chunk in zip(sequences, chunks, strict=True):
            self.paged_kv.allocate_for_slot(self.slots[s], len(s.tokens)+len(chunk))
            while chunk:
                start = len(s.tokens)
                if feeder and start % TILE == 0 and len(chunk) >= feeder.MIN_TOKENS:
                    n = feeder.best(len(chunk), start)
                    for _ in feeder.run_chunk([*s.tokens, *chunk], start, n, slot=self.slots[s]):
                        pass
                    s.tokens.extend(chunk[:n])
                else:
                    n = min(len(chunk), -start % TILE or self.micro, self.micro)
                    self.run([s], [chunk[:n]], False)
                chunk = chunk[n:]

    # ---- images --------------------------------------------------------------------------------------------------------
    def add_image(self, base, grid, pixels):
        self.images.add(base, grid, pixels)
        if self.turns:
            self.turns.add(base, grid)

    def drop_image(self, base):
        self.images.drop(base)

    def encode_image(self, ids):
        for ms in self.images.encode(ids):
            yield ms
            self.head_ready = False             # other sequences may have drafted during the yield

    # ---- drafts --------------------------------------------------------------------------------------------------------
    def drafts(self, sequences, depth):
        """The key of the program that makes `depth` proposals or more for each of so many sequences, None if there is none."""
        return next(((k, 'draft', d) for k, depths in self.depths.items() for d in depths if k >= sequences and d >= depth), None)

    def _send_drafts(self, k, depth, entries, program=None):
        """The rows of the program that makes `depth` proposals for each of k sequences."""
        blocks = [self.net.drafting(token, depth) for _, _, token in entries]
        self._send(k*len(blocks[0]), [self._run(slot, position, block) for (slot, position, _), block in zip(entries, blocks)], program)

    def _refill(self, width):
        if not self.head_ready and width <= 8 and (refill := self.programs.get((0, 'refill'))):
            refill.replay()
            self.head_ready = True

    def _draft(self, entries, depth):
        """Start the drafts of [(slot, position, token)]. Gives the key of their program, None if there is none for them."""
        key = self.drafts(len(entries), depth)
        if key is None or not all(position for _, position, _ in entries):
            return None
        self._refill(key[0])
        self._send_drafts(key[0], key[2], entries, self.programs[key])
        return key

    def draft_multi(self, entries, depth):
        asked = list(map(tuple, entries)), depth
        ahead, self.ahead = self.ahead, None
        key = ahead[0] if ahead and ahead[1] == asked else self._draft(*asked)
        if key is None:
            return None
        found = [parts[0] for parts in self.programs[key].read()]
        return [tokens[:depth] for tokens in self.net.chosen(found, [token for _, _, token in entries], key[2])]

    def draft_multi_ahead(self, entries, depth):
        asked = list(map(tuple, entries)), depth
        key = self._draft(*asked)
        self.ahead = None if key is None else (key, asked)

    def draft_proposal(self, pos, token, limit, slot=0):
        return (self.draft_multi([(slot, pos, token)], limit) or [[]])[0] if limit else []

    def draft_ahead(self, pos, history, slot=None):
        if self.draft_block:
            self.draft_multi_ahead([(next(iter(self.slots.values())) if slot is None else slot, pos, history[-1])],
                                   self.draft_block)

    def drafting_ahead(self):
        return self.ahead is not None

    def discard_drafts(self):
        self.ahead = None

    # ---- the end, and logs ---------------------------------------------------------------------------------------------
    @property
    def recorded(self):
        """Programs that were made since warmed(). There should be none: all people wait while one is compiled."""
        return self.cards.programs()-self.made

    @recorded.setter
    def recorded(self, count):
        self.made = self.cards.programs()-count

    def holes(self):
        """The pieces of GDDR that are free on every card, in bytes. What is smaller goes to the programs."""
        return [n for n in self.cards.holes() if n >= SPARE//4]

    def traces(self):
        """Bytes of GDDR that the recordings take on every card."""
        view = self.cards.tt.get_memory_view(self.cards.mesh, self.cards.tt.BufferType.TRACE)
        return view.total_bytes_allocated_per_bank*view.num_banks

    def drain(self):
        self.cards.tt.synchronize_device(self.cards.mesh)
        return self.cards.per_host

    def gauges(self):
        return self.cards.gauges()

    def close(self):
        self.cards.mail.release()
        for program in self.programs.values():
            program.close()
        if self.images:
            self.images.close()
        if self.net:
            self.net.close()
        self.programs, self.rows, self.net, self.copies, self.images = {}, {}, None, None, None
        self.storage.planes.clear()
        self.storage.table = None


class Chunks:
    """The chunks of a StepEngine, for nn/driver.py. A chunk takes the same time whatever is in it. So how many rows it is worth it for,
    and which chunks are the best for so many, follows from the times of the programs."""
    def __init__(self, engine):
        self.engine, micro, most = engine, engine.micro, engine.chunk_rows[-1]
        self.ms = {n: sum(engine.programs[n, 'chunk'].ms) for n in engine.chunk_rows}
        self.least = {n: engine.net.least(n) for n in self.ms}
        # Of a prompt. If experts live in RAM its steps take three times as long as those that have theirs on the cards: with these numbers Mistral 5 Flash read 280
        # tokens in steps, and beside seven others that took 15 s. A chunk of 2,048 rows takes .8 s.
        new = engine.step_ms.get('new')
        tails, full, last = engine.net.tails, new[micro] if new else engine.step_ms[None][micro], new or engine.step_ms['ids']
        # For so many rows the time until the first token with steps alone. The last of them reads the last token, which is one of the rows if chunks
        # have tails, and otherwise comes behind them.
        steps = [before//micro*full+last[before % micro+1] for before in range(-tails, 2*most+1-tails)]
        end = {n: sum(engine.programs[n, 'tail', 'ids'].ms) if tails else last[1] for n in self.ms}
        # The least time for so many, and the first chunk for it, 0: only steps.
        spent, self.first = steps[:1], [0]
        for rows in range(1, 2*most+1):
            ms, n = min(((steps[rows], 0), *((ms+(spent[rows-n] if rows > n else end[n]), n) for n, ms in self.ms.items() if rows >= self.least[n])),
                        key=lambda way: (way[0], -way[1]))
            spent.append(ms), self.first.append(n)
        # From so many rows on, some chunk is always faster than steps.
        self.MIN_TOKENS = max(micro+1, 1+max(rows for rows, n in enumerate(self.first) if not n)) if self.first[-1] else 1 << 40

    def best(self, rows, start=0):
        """Rows of the first chunk for these, from position `start` on: so many, or the first ones of them. Where steps would be faster, too: images
        need a chunk. If chunks have tails the last token of the prompt is one of these rows."""
        again = start % self.engine.net.grain
        n = self.first[min(rows+again, len(self.first)-1)]
        if n <= again:
            n = next((n for n in self.ms if n >= rows+again), max(self.ms))
        return self.fitting(min(rows, n-again), start)

    def fitting(self, rows, start=0):
        """So many rows, from position `start` on, or fewer: as many as one chunk can have."""
        have = rows+start % self.engine.net.grain
        n = next(n for n in self.ms if n >= have)
        return rows if have >= self.least[n] else max(k for k in self.ms if k < n)-(have-rows)

    def finish(self):
        """The prompt is read, or nobody wants it any more."""

    close = finish

    def rest(self):
        """Wait until the cards are nearly through with the last chunk. Nothing else holds the host back: it would decide long before their turn which chunks
        come next, and somebody with a short question would wait for all of these."""
        for letter in self.engine.programs[self.engine.chunk, 'chunk'].post[:1]:
            letter.taken.wait(letter.number)        # it has begun
            time.sleep(max(0, self.lasts-READY)/1e3)

    def run_chunk(self, prompt, first, fill=None, *, slot=0, following=(), news=lambda: False):
        """A generator. It gives the ms that its next part will take: before that, a step of other sequences may run. news is
        not asked: who comes in while a prompt is read alone waits for the end of the chunk."""
        e = self.engine
        again = first % e.net.grain
        if e.failed or e.reading or first % TILE or not 0 < fill <= e.chunk_rows[-1]-again or first+fill > e.slot_positions:
            raise ValueError('no such chunk, or another one is not at its end')
        first, fill = first-again, fill+again
        width = e.chunk = next(n for n in e.chunk_rows if n >= fill)
        program = e.programs[width, 'chunk']
        e.failed = e.reading = True
        run = e._run(slot, first, prompt[first:first+fill], prompt)
        e.note(fill, run[:3])
        e.told = True
        ids, given = prompt[first:first+fill+1], None
        if e.images:
            ids, given = e.images.behind(ids)
        e._send(width, [run._replace(tokens=ids[:fill], after=ids[fill] if len(ids) > fill else None, given=given,
                                      again=again)])
        e.link.step += 1
        times = [ms+e.net.longer(i, width, first) for i, ms in enumerate(program.ms)]
        self.lasts = sum(times)
        try:
            for part, ms in zip(program.parts, times):
                e.failed = False
                yield ms
                e.failed = True
                e.head_ready = False           # even between two parts of this chunk a draft can have filled it
                program.play(part)
        finally:                    # nobody else's chunk may come before this one is over: it still reads its rows
            e.reading = False
        e.failed = False
        e.input_rows += fill-again
