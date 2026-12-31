"""The scheduler of the models on nn/. BatchDriver admits requests and finds their slots, pages and cached prefixes. Here is

- which rows a step has, for an engine that takes any (engine.StepEngine): how many drafts are worth it for each sequence,
- where its drafts come from: from the draft model, or, if its text ends as it did before, from what followed there (lookup.Copies),
- how two ranks go on together without a frame for every step: they see the same tokens and logits, so each draws for itself,
- where a prompt leaves copies of its slot for later requests. A slot with a state (spec/state.py, LATEST) goes on only from where it
  is. So a chunk ends at such a place, and what comes later begins with the copy,
- which of several long prompts is read: a question does not wait until somebody's book is over,
- what becomes of a sequence whose logits are no numbers: its answer ends with an error, and the others go on."""
from __future__ import annotations

from collections import Counter, defaultdict, deque, namedtuple
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import sys
import threading
import time

import numpy as np

from ..batch_driver import INDEXED, BatchControl, BatchDriver, Reading, Request
from ..batch_sched import PANEL
from ..host_sampler import EOS, VOCAB
from ..lookup import Copies, accepted
from ..prefix_cache import REWIND_LIMIT, common_prefix
from ..radix_kv import BLOCK_TOKENS
from ..serve_engine import HEAD
from .draw import NOTHING

TURN = 2                            # The next turn of a conversation has another text in place of so many tokens at the end of a prompt, or fewer
MEMORY = .95                        # what a sequence remembers after a step of how its drafts have done before
PAUSE = 32                          # steps without drafts until a sequence tries again
LONG = 512                          # tokens of a prompt from which on a copy at its end is worth it
HEADS = 16                          # prompts whose beginnings are remembered
LESS = 4                            # a prompt goes before another one that has so many times more rows left, or more
QUIET = 16                          # tokens with the number 0 in a row, until somebody looks whether the logits are numbers
SLOW = .2                           # s without a token for somebody whose answer is under way: if it is longer than ever, the log says why
LEARN = .15                         # how much the last step counts for what a row costs beside what its programs take (Driver.dear)
# A step that the cards compute. Of each sequence: its rows, their first position, and if new tokens come of it, the numbers of the rows that say which:
# that of its last token, and those of the drafts behind it. clock: when it began, with its drafts. watched: (when the cards began with it or its drafts, its
# rows, the ms that its programs took when they were recorded), or None if they had something else to do meanwhile. quoted: the sequences whose drafts are
# from their own text.
Step = namedtuple('Step', 'chunks starts ends drafts clock watched quoted', defaults=(None, ()))


class Asked(Request):
    """marks: positions of its prompt where a copy of the slot shall be made. since: the first position that its slot can go on from now, if that has a
    state. parted: where others have gone another way (Driver._parted). right, wrong: drafts of the last steps. rests: steps since then. heat: 1/T, if
    its tokens are drawn. quiet: how many tokens in a row had the number 0.
    quoted: the drafts of the last step were from its own text (Driver._copy), and all of them were right (1), or none (-1). Else 0. hit, missed: such
    drafts, as right and wrong."""
    __slots__ = 'marks', 'since', 'parted', 'right', 'wrong', 'rests', 'heat', 'quiet', 'quoted', 'hit', 'missed'

    def __init__(self, *args, parted, right, wrong):
        super().__init__(*args)
        self.marks, self.since, self.parted, self.right, self.wrong, self.rests, self.quiet = None, 0, parted, right, wrong, 0, 0
        self.heat = min(1/self.params.temperature, 1e6) if self.sampled and self.params.temperature else None
        self.quoted, self.hit, self.missed = 0, 9., 1.

    def index(self, n):
        """Bring `others` and the first n tokens of the prompt and the answer into `copies`, INDEXED of them at a time. Whether all of them are there."""
        if self.copies is None:
            self.copies = Copies()
        have, other = len(self.copies.text), len(self.others)
        end = min(other+n, have+INDEXED)
        for first, tokens in ((0, self.others), (other, self.prompt), (other+len(self.prompt), self.live.generated)):
            if have < first+len(tokens) and first < end:
                self.copies.add(tokens[max(0, have-first):end-first])
        return len(self.copies.text) == other+n

    def learn_quote(self, right, proposed):
        self.quoted = 1 if right == proposed else -1 if not right else 0
        self.hit, self.missed = MEMORY*self.hit+right, MEMORY*self.missed+(right < proposed)

    def learn(self, right, proposed):
        """The first drafts were right, and then none any more."""
        if not proposed:
            self.rests += 1
            return
        self.right, self.wrong, self.rests = MEMORY*self.right+right, MEMORY*self.wrong+(right < proposed), 0

    @property
    def rate(self):
        """How likely the next draft is right, if those before it are."""
        return .9 if self.rests >= PAUSE else self.right/(self.right+self.wrong)


class RowTimes:
    """A step of one row each, or of two: ms per token that these people really got, including the time for drafts."""
    def __init__(self):
        self.times = deque(maxlen=16), deque(maxlen=16)
        self.last, self.run = 0, 0

    def add(self, draft, ms, tokens):
        self.times[draft].append((ms, tokens))
        self.last, self.run = draft, self.run+1 if draft == self.last else 1

    def choose(self):
        """Try both at first, and the other again if it has been a while: the texts change, and so does the room for experts."""
        for draft, steps in enumerate(self.times):
            if len(steps) < 4:
                return draft
        if self.run >= 64:
            return 1-self.last

        def cost(steps):
            ms, tokens = zip(*steps)
            return sum(ms)/sum(tokens)
        return int(cost(self.times[1]) < cost(self.times[0]))


class Driver(BatchDriver):
    cached_from = 2*PANEL           # tokens of a prompt that can have something in the tree: more than these. The copy takes as long as a step or two
    offload_early = False           # it takes longer than a step, and most slots are never missed
    paused, ahead = None, 0         # the Reading that others have gone before, and how many rows of others may still do so
    copying = True                  # a text that ends as it did before drafts what followed there, instead of the draft model (_copy)
    asked = None                    # for draft_multi(), of the drafts that were begun behind the last step
    begun = None                    # or the next Step, if no drafts are worth it
    later = None                    # how many drafts the next step should have for each sequence, if nobody comes or goes
    drafting = 0.                   # when the drafts that wait for the next step were begun
    broken = 0                      # answers that _break_off() has ended
    dear, watched = 0., None        # the ms that a row costs beside what its programs take, and (rows, ms of the programs) of the last step: _learn()

    def __init__(self, model, link, *, rewind_limit=REWIND_LIMIT, **options):
        super().__init__(model, link, rewind_limit=min(model.kept.rewind, rewind_limit), **options)
        self.radix_stager = self._stager()
        self.threads, self.room = ThreadPoolExecutor(4, thread_name_prefix='draw'), threading.local()
        self.drafted = [3., 1.]     # right and wrong ones of all requests so far: with this a new one begins
        self.heads = deque(maxlen=HEADS)
        # How many s somebody whose answer is under way waits from the tokens of a step to those of the next one. took: what has taken how many s so far.
        # beat: when he had the last ones, and `took` then. over: when the last step was: the next one may have begun before that
        self.pauses, self.longest, self.took, self.beat, self.over = deque(maxlen=1 << 14), SLOW, Counter(), {}, 0.
        # Experts in the RAM of the hosts (tiers.py) come while a step computes. When it was timed the same rows ran again and again, and theirs were there. How
        # many are missing for the rows of these texts only the steps say. Until then it is half of what other words wanted.
        self.learns = 'new' in model.step_ms
        self.comparisons, self.observed = defaultdict(RowTimes), None
        if self.learns:
            self.dear = max(0., model.step_ms['new'][-1]-model.step_ms['ids'][-1])/self.micro/2
        if self.rank == HEAD:
            model.news = self._has_news

    # ---- two ranks -----------------------------------------------------------------------------------------------------
    def _has_news(self):
        """On the rank that has the requests: whether decide() would have something to say. Each look for stops takes all out of the FIFO, a request that has
        just come, too. It is still with `control` then: once somebody waited until the next one came."""
        control = self.control
        return bool(self.teardown.stop_requested or isinstance(control, BatchControl) and (control.news() or control.asked())
                    or any(rid in control.stopped for rid in (*self.reqs, *(s['rid'] for s in self.swapped)))
                    or self.backlog and not self.swapped and len(self.reqs) < self.max_batch)

    def decide(self):
        """Nothing new, if the last step has said so. Without a step since then the ranks ask each other."""
        told, self.model.told = self.model.told, True
        if not told and (self.reqs or self.swapped):
            return 0, [], [], []
        return super().decide()

    def _request(self, rid, prompt, count, mode, params, stop_ids, seq, images):
        if params.seed is None:
            params.seed = int.from_bytes(hashlib.sha256(f'{rid}/{self._admit_seq}'.encode()).digest()[:8], 'little')
        # All that end it, the token at the end of a turn too: nothing is drafted behind them.
        right, wrong = (4*n/sum(self.drafted) for n in self.drafted)
        return Asked(rid, prompt, count, mode, params, stop_ids if params.ignore_eos else stop_ids | {EOS}, seq, HEAD, images,
                     parted=self._parted(prompt), right=right, wrong=wrong)

    def admit(self, admits):
        with self._doing(f'to take in {len(admits)} requests'):
            super().admit(admits)

    # ---- one step ------------------------------------------------------------------------------------------------------
    @contextmanager
    def _doing(self, what):
        begin = time.monotonic()
        yield
        self.took[what] += time.monotonic()-begin

    def _pause(self, seconds, people, rows, step, meanwhile):
        """These people have waited for the tokens of a step, one of them for so long, and this is what took the time."""
        self.pauses.append(seconds)
        if seconds > self.longest and self.rank == HEAD:
            self.longest = seconds
            parts = [f'{1e3*s:.0f} {what}' for what, s in meanwhile.items() if s > .001]+[f'{1e3*step:.0f} for this step of {rows} rows']
            print(f'{people} people have waited for {1e3*seconds:.0f} ms: {", ".join(parts)}', file=sys.stderr, flush=True)

    def info(self):
        """And the ms of the programs, as they were when they were recorded: {rows: of a step that says the next tokens}, {drafts: of one person}, {rows: of a
        chunk}. A server that is slower than they are waits for something else. If these are slower than elsewhere, it has other programs. row_ms: Driver.dear"""
        model = self.model
        return super().info() | dict(step_ms={n: round(model.step_ms['ids'][n], 2) for n in sorted({1, *model.widths})}, row_ms=round(self.dear, 2),
                                     draft_ms={n: round(sum(model.programs[1, 'draft', n].ms), 2) for n in model.depths.get(1, ())},
                                     chunk_ms={n: round(sum(model.programs[n, 'chunk'].ms), 1) for n in model.chunk_rows})

    def _drafting(self, lives):
        """([(slot, position, token)], how many proposals for each there can be) for draft_multi(): the drafts of all that decode."""
        slots = self.model.slots
        entries = [(int(slots[l.seq]), l.fed, int((l.generated or l.prompt)[-1])) for l in lives if l.fed]
        if not entries or not self._dspark or len(lives) > 1 and not self.dspark_multi:
            return [], ()
        depths = next((depths for k, depths in self.model.depths.items() if k >= len(entries)), ())
        return entries, tuple(dict.fromkeys(min(depth, int(self.lookahead)) for depth in depths))

    def _copy(self, l):
        """The drafts that the text of this sequence has for its next step: what followed where it ended in the same way before, or []. At first a few, and
        a whole step after all were right; after none was right the draft model has a turn, unless the same run is long. Both ranks find the same, for
        nothing but the tokens and what came of the steps before goes into it."""
        req = l.key
        if not (self.copying and self._dspark and l.fed and l.pending == 1):
            return []
        most = min(self.micro-1 if req.quoted > 0 else self.model.net.copy_first, self.micro-1, l.limit-len(l.generated)-1, self._limit-l.fed-1)
        if most < 1:
            return []
        if not req.index(len(l.prompt)+len(l.generated)-1):
            return []
        drafts, same = req.copies.propose(l.inputs(1)[0], most)
        if req.quoted < 0 and same < 16:
            return []
        return drafts[:next((i for i, t in enumerate(drafts) if t in req.stop_ids or t >= self.model.vocab), None)]

    def _copies(self, lives):
        """{sequence: _copy() of it}, of those that have some."""
        return {l: drafts for l in lives if (drafts := self._copy(l))}

    def _compare(self, lives):
        """With many people a second row for each can cost much less than the first: often both choose the same experts."""
        k = len(lives)
        if k >= 8 and self.learns and self.model.net.rounds and 1 in self.model.depths.get(k, ()) and not self._reading and not self.paused:
            return self.comparisons[k, any(l.key.sampled for l in lives)]

    def _worth(self, lives, depths, room, copies={}, started=False):
        """(how many proposals to ask for, {sequence: how many of them get a row}): those that bring the most tokens in the time of the step
        and of the draft, by the times of the programs and what a row costs beside them. depths: what can be asked for, the fewest first. room: for rows of these
        sequences. If it is not the whole step, others fill up the rest. copies: of those that draft from their own text and ask the model for nothing."""
        if copies and len(lives) == 1:          # nobody else wants the rows
            return 0, {l: min(len(drafts), room-1) for l, drafts in copies.items()}
        gains = []                  # how likely a proposal is right, and so brings a token, how many the model has to be asked for, and the sequence
        for l in lives:
            if l in copies:
                most, rate = len(copies[l]), l.key.hit/(l.key.hit+l.key.missed)
            else:
                most = min(max(depths, default=0), l.limit-len(l.generated)-1, self._limit-l.fed-1) if l.fed else 0
                rate = l.key.rate
            gain = rate
            for i in range(most):
                gains.append((gain, 0 if l in copies else i+1, l))
                gain *= rate
        gains.sort(key=lambda g: -g[0])
        model, k, drafting = self.model, len(lives), sum(bool(l.fed) and l not in copies for l in lives)
        step = [ms+self.dear*n for n, ms in enumerate(self._times(lives))]
        if room < self.micro:       # all of them have a step of all rows
            step = step[-1:]*len(step)
        best, asked, chosen = k/step[k], 0, ()
        for depth in (0, *depths) if gains else ():
            some, tokens = [g for g in gains if g[1] <= depth][:max(0, room-k)], k
            draft = sum(model.programs[model.drafts(drafting, depth)].ms) if depth else 0
            for n, (gain, _, _) in enumerate(some, 1):
                tokens += gain
                if (speed := tokens/(step[k+n]+draft)) > best:
                    best, asked, chosen = speed, depth, some[:n]
        if (asked <= 1 and room == self.micro and 1 in depths and (compare := self._compare(lives))
                and sum(i == 1 for _, i, _ in gains) == k):         # all of them draft with the model
            # If a draft ran ahead, use it. choose() is already deciding what to start behind this step.
            asked = 1 if started else compare.choose()
            return asked, dict.fromkeys(lives, asked)
        rows = dict.fromkeys(lives, 0)
        for _, _, l in chosen:
            rows[l] += 1
        return asked, rows

    def _times(self, lives):
        """The ms of a step of 0, 1, 2... rows for these, when it was recorded."""
        return self.model.step_ms['logits' if any(l.key.sampled for l in lives) else 'ids']

    def _watch(self, since, lives, rows, drafts=None):
        """Step.watched, if nothing else runs. drafts: the key of their program."""
        if self.learns and not self._reading and not self.paused:
            return since, rows, self._times(lives)[rows]+(sum(self.model.programs[drafts].ms) if drafts else 0.)

    def _learn(self, step):
        """This step is over. All ranks have to choose the same rows, and their clocks differ. So each tells the others with the next step what it has seen (the
        engine has `clock` and `clocks` for that), and when that is over they learn from it."""
        if self.watched:
            rows, ms = self.watched
            took = max(self.model.clocks)
            self.dear += LEARN*(max(0., (took-ms)/rows)-self.dear)
            if self.observed:
                compare, draft, tokens = self.observed
                compare.add(draft, took, tokens)
                self.observed = None
        self.watched = step.watched and step.watched[1:]
        if step.watched:
            self.model.clock = 1e3*(time.monotonic()-step.watched[0])

    @staticmethod
    def _share(read, free):
        """{prompt: how many of the free rows it gets}. The one that came first gets half of them or more, and the others the rest, the shortest
        one first. So a question does not wait until somebody's long text is read, and that goes on however many questions come."""
        share = {l: min(l.pending, (free+1)//2 if len(read) > 1 else free) for l in read[:1]}
        for l in sorted(read[1:], key=lambda l: l.pending):
            share[l] = min(l.pending, free-sum(share.values()))
        for l in read[:1]:
            share[l] = min(l.pending, share[l]+free-sum(share.values()))
        return {l: n for l, n in share.items() if n}

    def _step(self, lives, *, backlog=0, shield_rids=()):
        """All that decode have a row for their last token and one for each token drafted behind it. Prompts, or what a chunk has left
        of them, get the rows that are free: half of a step, if others draft."""
        model, lives = self.model, [l for l in lives if not l.done]
        if not lives:
            return
        decode, read = ([l for l in lives if (l.pending == 1) == one] for one in (True, False))
        for l in decode:
            self._reserve_paged(l.seq)
        copies = self._copies(decode)
        others = [l for l in decode if l not in copies]         # they draft with the model
        entries, depths = self._drafting(others)
        draft_lives = [l for l in others if l.fed]
        # How many drafts the next step has is decided now, by what was right until now: at the end of this one the cards would wait for that.
        self.later = None if read else self._worth(decode, self._drafting(decode)[1], self.micro)[0]
        (begun, those), self.asked = self.asked or (None, 0), None
        ahead = begun == entries and those
        depth, drafted = self._worth(decode, (those,) if ahead else depths, self.micro//2 if read else self.micro, copies, started=ahead)
        rows = {l: 1+n for l, n in drafted.items()}
        recorded = self._draft_recorded_depth(len(entries), depth) if depth and draft_lives else 0
        if recorded and any(l.fed+recorded > self._limit for l in draft_lives):
            depth, recorded = 0, 0
            for cand in sorted(depths, reverse=True):
                rec_c = self._draft_recorded_depth(len(entries), cand)
                if rec_c and all(l.fed+rec_c <= self._limit for l in draft_lives):
                    depth, recorded = cand, rec_c
                    break
            for l in draft_lives:
                rows[l] = min(rows[l], 1+depth)
            if ahead and depth != those:
                model.discard_drafts()
        for l, n in self._share(read, self.micro-sum(rows.values())).items():
            if n := self._until_mark(l.key, n, chunk=False):
                rows[l] = n
        demand = {l.key: l.fed+n for l, n in rows.items()}
        if depth and recorded:
            for l in draft_lives:
                demand[l.key] = max(demand[l.key], l.fed+recorded)
        if not self._ensure_pages(demand, shield_rids):
            return self._step([l for l in lives if l.key.rid in self.reqs], shield_rids=shield_rids)
        # What is known, for a prompt the next rows, and then the drafts behind it.
        chunks, drafts, clock = {l: l.inputs(min(n, l.pending)) for l, n in rows.items()}, {}, time.monotonic()
        last = {l for l, chunk in chunks.items() if l.pending == len(chunk)}            # of a prompt only the last row predicts something new
        if depth:
            found = model.draft_multi(entries, depth)
            for l, draft in zip([l for l in others if l.fed], found):
                draft = draft[:rows[l]-1]
                drafts[l] = draft[:next((i for i, t in enumerate(draft) if t in l.key.stop_ids), None)]
                chunks[l] += drafts[l]
        copies = {l: draft[:rows[l]-1] for l, draft in copies.items() if rows.get(l, 0) > 1}
        for l, draft in copies.items():
            drafts[l] = draft
            chunks[l] += draft
        watched = None
        if not read:
            drafted = model.drafts(len(entries), ahead or depth) if ahead or depth else None
            watched = self._watch(self.drafting if ahead else clock, decode, sum(map(len, chunks.values())), drafted)
        self._finish(self._begin(chunks, drafts, last, clock, watched, {*copies}))

    def _begin(self, chunks, drafts, last, clock, watched=None, quoted=()):
        ends, at = {}, 0
        for l, chunk in chunks.items():
            at += len(chunk)
            if l in last:
                ends[l] = range(at-1-len(drafts.get(l, ())), at)
        step = Step(chunks, {l: l.fed for l in chunks}, ends, drafts, clock, watched, quoted)
        logits = any(l.key.sampled or l.key.quiet >= QUIET for l in ends)
        self.model.begin([l.seq for l in chunks], list(chunks.values()), bool(ends), [l.key.heat if l in ends else None for l in chunks] if logits else None)
        return step

    def tick(self):
        if self.begun is None:
            return super().tick()
        self.ticks += 1
        step, self.begun = self.begun, None
        self._finish(step)

    def _finish(self, step):
        """Wait for a step, and start what comes next if nothing else is to be done before it. All that the cards need not wait for comes behind that."""
        self.model.end()
        self._learn(step)
        chunks, starts = {l: chunk for l, chunk in step.chunks.items() if not l.done}, step.starts     # who has left meanwhile has no slot any more
        ends, at = {l: rows for l, rows in step.ends.items() if not l.done}, sum(map(len, step.chunks.values()))
        drawn, finished = self._draw(ends, step.drafts), []
        for l in [l for l in ends if drawn[l] is None]:
            del ends[l]
            chunks.pop(l, None)
            self._break_off(l)
            finished.append(l.key)
        for l in ends:
            tokens, _ = drawn[l]
            del l.seq.tokens[l.fed-len(ends[l])+len(tokens):]
            # If the logits are no numbers the cards choose the word 0, for ever. Only a step with logits says what it is: _begin() asks for one.
            l.key.quiet = 0 if any(tokens) else -1 << 40 if self.model.drawing else l.key.quiet+len(tokens)
            for token in tokens:
                if self._commit(l.key, token):
                    finished.append(l.key)
                    break
            if l in step.quoted:
                l.key.learn_quote(len(tokens)-1, len(ends[l])-1)
            else:
                l.key.quoted = 0
        if self.watched and not finished and not step.quoted and len(ends) == len(step.ends) and (compare := self._compare(ends)):
            draft = int(bool(step.drafts))
            if all(len(rows) == 1+draft for rows in ends.values()):
                self.observed = compare, draft, sum(len(drawn[l][0]) for l in ends)     # the clocks come with the next step
        fed = {l: l.fed for l in chunks}
        # Copies of a slot have it as this step has left it.
        copied = [l for l in chunks if l.key.marks or starts[l]//BLOCK_TOKENS != fed[l]//BLOCK_TOKENS]
        for l in copied:
            self._settle(l, starts[l], starts[l]+len(chunks[l]), fed[l])
        if finished or self.later is None or len(ends) < len(self.reqs) or not all(starts.values()):        # a prompt of one token: only now it drafts, too
            pass
        else:
            copies = self._copies(ends)
            others = [l for l in ends if l not in copies]
            if self.later and others:
                draft_lives = [l for l in others if l.fed]
                entries = self._drafting(others)[0]
                recorded = self._draft_recorded_depth(len(entries), self.later) if entries else 0
                if recorded and self._have_pages({l: range(recorded) for l in draft_lives}):
                    self.asked, self.drafting = (entries, self.later), time.monotonic()
                    self.model.draft_multi_ahead(*self.asked)
                    if getattr(self.model.net, 'ngrams', None):   # the first row of each is known before its drafts
                        self.model.net.table.ahead_of((l.seq.tokens, l.generated[-1]) for l in others)
            else:               # nobody waits for the draft model: the next step can begin
                rows = self._worth(ends, (), self.micro, copies)[1] if copies else {}
                drafts = {l: draft[:rows[l]] for l, draft in copies.items() if rows[l]}
                more = {l: l.inputs(1)+drafts.get(l, []) for l in ends}
                if self._have_pages(more):
                    clock = time.monotonic()
                    self.begun = self._begin(more, drafts, ends, clock, self._watch(clock, ends, sum(map(len, more.values()))), {*drafts})
        for l in chunks:
            if l not in copied:
                self._settle(l, starts[l], starts[l]+len(chunks[l]), fed[l])
        if self.begun:
            for l, start in self.begun.starts.items():
                self._wrote(int(self.model.slots[l.seq]), start, start+len(self.begun.chunks[l]), start+1)
            self.later = self._worth(ends, self._drafting(ends)[1], self.micro)[0]
        now = time.monotonic()
        elapsed = now-step.clock
        if people := [self.beat[l] for l in ends if l in self.beat]:
            last, took = min(people, key=lambda beat: beat[0])
            self._pause(now-last, len(people), at, elapsed, self.took-took)
        self.took['for steps of others'] += now-max(step.clock, self.over)
        self.over = now
        if ends:
            self.beat = {l: beat for l, beat in {**self.beat, **dict.fromkeys(ends, (now, self.took.copy()))}.items() if not l.done}
        self.steps += 1
        for l in ends:
            req, (tokens, scores), proposed = l.key, drawn[l], len(ends[l])-1
            right = len(tokens)-1
            if l not in step.quoted:            # how the draft model does
                req.learn(right, proposed)
                self.drafted[0] += right
                self.drafted[1] += right < proposed
            req.blocks += 1
            req.last_t = elapsed
            if req.ttft is None:
                req.ttft = time.monotonic()-req.started
            cached, reason, total, kept = self._req_meta[req.rid]
            self._req_meta[req.rid] = cached, reason, total+proposed, kept+right
            self._emit_tok(req, tokens, elapsed, scores, proposed=proposed)
        self._tell()                                    # not with the next decision: there is none as long as nobody comes or leaves
        self._retire(finished)

    def _draft_recorded_depth(self, n_entries, depth):
        if not n_entries or not depth:
            return 0
        key = self.model.drafts(n_entries, depth)
        return key[2] if key is not None else 0

    def _have_pages(self, chunks):
        """For these rows of each."""
        pool, slots = self.paged_kv, self.model.slots
        if pool is None:
            return all(l.fed+len(chunk) <= self._limit for l, chunk in chunks.items())
        return all(l.fed+len(chunk) <= self._limit and pool.needed_pages(l.fed+len(chunk)) <= len(pool.pages_of(int(slots[l.seq])))
                   for l, chunk in chunks.items())

    def _settle(self, l, start, end, fed):
        """A step has written the positions start...end-1 of this sequence, and `fed` are right."""
        slot = int(self.model.slots[l.seq])
        self.prefix_pool.invalidate(slot)
        self._wrote(slot, start, end, fed)
        if l.key.marks or start//BLOCK_TOKENS != fed//BLOCK_TOKENS:
            self._register_radix_blocks(l.key, start=start)

    def _page_stats(self):
        """With what /health says, too: how long people wait from step to step (median, 99 of 100, the longest), and that nothing new had to be
        compiled for them."""
        ms = [round(1e3*float(p), 1) for p in np.percentile(self.pauses, (50, 99, 100))] if self.pauses else []
        net, more = self.model.net, {}
        if net.lends:
            more['pages_lent'] = self.paged_kv.total_pages-self.model.lent      # to something of the model (Net.lend)
        if homes := getattr(net, 'homes', None):
            more['experts_from_ram'] = homes.copied()       # until now
        if self.model.parcel_steps:
            more['parcel_wait_us'] = round(self.model.parcel_clocks/(1350*self.model.parcel_steps), 2)    # nominal MHz
        return dict(super()._page_stats(), step_to_step_ms=ms, programs_made=self.model.recorded, broken=self.broken, **more)

    def _wrote(self, slot, start, end, fed):
        """A step has written the positions start...end-1 of a slot, and `fed` are right. A state goes on from any of these rows, a ring
        has lost those that they have replaced."""
        self._slot_hw[slot] = fed if self.model.kept.latest else max(self._slot_hw.get(slot, 0) if start else 0, end)

    def _draw(self, ends, drafts):
        """{sequence: (the tokens that it goes on with, their logprobs or None), or None if its logits are no numbers}. ends: the rows of the last token
        and of the drafts of each."""
        def greedy(l):
            ids = self.model.last_ids[ends[l].start:ends[l].stop]
            ids = list(map(int, ids[:accepted(ids, drafts.get(l, ()))]))
            return None if ids[-1] == NOTHING else (ids, None)

        def sample(l):
            if not hasattr(self.room, 'rows'):
                self.room.rows = np.empty((1, VOCAB), '<f4')
            first = ends[l].start
            try:
                return l.key.sampler.follow(drafts.get(l, ()), lambda i, options, u: self.model.draw(first+i, options, u),
                                            lambda i: self.model.logits([first+i], self.room.rows)[0])
            except FloatingPointError:
                return None
        drawn = {l: sample(l) for l in ends if l.key.sampled and l.key.sampler.plain}
        others = [l for l in ends if l.key.sampled and l not in drawn]
        if others:                      # they need whole rows. Each has a generator of its own, so they can draw at the same time
            self.model.logits([])
            drawn.update(zip(others, self.threads.map(sample, others) if len(others) > 1 else map(sample, others)))
        for l in ends:
            found = drawn[l] = drawn[l] if l in drawn else greedy(l)
            if found is None:
                continue
            tokens, scores = found
            stop = next((i+1 for i, t in enumerate(tokens) if t in l.key.stop_ids), None)
            drawn[l] = tokens[:stop], scores and scores[:stop]
            if l.key.sampled:
                self.model.note(l.key.rid, tokens[:stop])
        return drawn

    def _break_off(self, l):
        """The logits of this sequence are no numbers, and nor is what its slot keeps: all later ones would be none, either. No model does that, so
        something is wrong. The answer ends with an error. Nobody goes on from what it leaves, nor from what it has found when it came."""
        req, tokens, found = l.key, l.seq.tokens, self._req_meta[l.key.rid][0]
        text = f'behind {len(req.prompt)} tokens of the prompt and {len(l.generated)} of the answer the logits are no numbers'
        self.broken += 1
        self.model.note('broken', req.rid)
        if self.rank == HEAD:
            print(f'{req.rid} is broken off: {text}. Slot {int(self.model.slots[l.seq])}, {found} tokens were there when it came',
                  file=sys.stderr, flush=True)
        l.stop('error')
        req.marks = set()
        if self.radix_tree is not None:
            self.radix_tree.forget(tokens, self.paged_kv)
        if found:
            for slot in self._idle_slots():
                if common_prefix(self.prefix_pool.entries[slot][0], tokens) >= found:
                    self.prefix_pool.invalidate(slot)
                    self._slot_hw.pop(slot, None)
            if self.kv_offload is not None:
                self.kv_offload.forget(tokens, found)
        self.emit1('error', id=req.rid, fatal=False, broken=self.broken, message=f'the model broke down: {text}. Nothing of it is kept: send it again')

    # ---- prompts -------------------------------------------------------------------------------------------------------
    def _read_prompts(self, lives):
        """Between two chunks of a long prompt come those that are much shorter: as many of them as have about the rows of one chunk. Then the long
        one has its next chunk."""
        if self.paused and (self.paused.req.live.done or self.reqs.get(self.paused.req.rid) is not self.paused.req):
            self.paused.work.close()
            self.paused = None
        now, long = self._reading, self.paused
        if long is None and now and now.ms is None and now.req.chunks:              # at the end of a chunk
            long, self.ahead = now, max(self.model.chunk_rows)
        if long and (now is None or now is long):                                   # nobody is before it at the moment
            short = min((l for l in lives if not l.done and l.key is not long.req and self._takes_chunks(l)), key=lambda l: l.pending, default=None)
            if short and self.ahead > 0 and LESS*short.pending <= long.req.live.pending:
                self.ahead -= short.pending
                self._reading, self.paused = Reading(short.key, self._read(short.key)), long
                short.key.waited = time.monotonic()-short.key.started
            else:
                self._reading, self.paused = long, None
        return super()._read_prompts(lives)

    def _cool(self):
        with self._doing('for the cards to rest'):
            return super()._cool()

    def _read(self, req):
        """For BatchDriver: read a prompt up to its last position, or until too little is left for a chunk: its images, then the text with
        them. A generator, which yields the ms of the next piece, or None where the tick should end in any case."""
        model, live, shield = self.model, req.live, {req.rid, *([self.paused.req.rid] if self.paused else ())}
        for first, stop in req.images:
            if stop > live.fed:
                yield from model.encode_image(req.prompt[first:stop])
        while live.fed < len(req.prompt) and (n := self._piece(req)):
            first = live.fed
            if not self._ensure_pages({req: first+n}, shield_rids=shield):
                return
            if n <= self.micro and max(req.prompt[first:first+n]) < VOCAB:      # a step has no rows of images
                yield sum(model.programs[model.step_key(n, False)].ms)
                self._run_step_runs([[(live, n)]], shield_rids=shield, prefill_only=True)
                continue
            slot = int(model.slots[live.seq])
            model.sync_page_table()
            # From the first operation on the slot is no longer that of position `first`, so nobody may copy it.
            self._wrote(slot, first, first+n, first+n)
            self.prefix_pool.take(slot)
            for ms in self.chunked_prefill.run_chunk(req.prompt, first, n, slot=slot):
                yield ms
                self.took['for chunks'] += ms/1e3
            live.seq.tokens.extend(req.prompt[first:first+n])
            req.since = first+(n-1)//PANEL*PANEL if model.net.back else live.fed
            self.chunks_read += 1
            req.send(n)
            if self.copying and self._dspark:           # while the cards read, not at the first step of the answer
                req.index(min(live.fed, len(req.prompt)))
            clock, last = time.monotonic(), not live.pending        # who reads his text again has the first tokens of the answer already
            if last:                                # this chunk knows the first one. The cards say it before they make copies
                model.tail(live.seq, [req.heat] if req.sampled else None)
            self._on_chunk_committed(req)
            self.emit1('prefill', id=req.rid, done=min(live.fed, len(req.prompt)-1), total=len(req.prompt)-1)
            if last:
                self.later = None
                self._finish(Step({}, {}, {live: range(1)}, {}, clock))
            elif self._piece(req):
                if not self._others(req):           # a step of theirs waits for the cards, too
                    self.chunked_prefill.rest()
                yield None

    def _left(self, live):
        """Rows of its prompt that chunks can read. The last token is one of them if they can say what comes behind it (Net.tail)."""
        return len(live.key.prompt)-live.fed-(not self.model.net.tails)

    def _takes_chunks(self, live):
        return live.fed < live.key.images_end or self._left(live) >= self.chunked_prefill.MIN_TOKENS

    def _piece(self, req):
        """How many rows of a prompt come next, in a step or a chunk. 0: no chunk is worth it for the rest."""
        start = req.live.fed
        if not self._takes_chunks(req.live):
            return 0
        return min(-start % PANEL, self.micro) or self.chunked_prefill.fitting(self._until_mark(req, self.chunked_prefill.best(self._left(req.live), start)), start)

    def _until_mark(self, req, n, chunk=True):
        """The next n rows of a prompt in a chunk or a step, or fewer: up to the first place for a copy that could not be made any more behind all
        of them."""
        start = req.live.fed
        marks = [at for at in self._marks(req) if at > start]
        if not self.model.kept.latest:
            lost = [at for at in marks if at < start+n-self.prefix_pool.limit]
            return min(lost)-start if lost else n
        # With a state a copy for a page is made where that ends. The others can be made behind any step that goes over their place, and behind a chunk
        # whose last tile begins there, if it leaves its rows as a step does.
        over = n if not chunk else PANEL if self.model.net.back else 0
        return min([n, *(at-start+(over if at % BLOCK_TOKENS else 0) for at in marks)])

    # ---- what a prompt leaves for others -------------------------------------------------------------------------------
    def _parted(self, prompt):
        """Where, in its first page, two or more of the last prompts have gone another way: a chat begins with the same words for everybody."""
        head = np.array(prompt[:BLOCK_TOKENS])
        at = Counter(common_prefix(head, other)//PANEL*PANEL for other in self.heads)
        self.heads.append(head)
        return [n for n, times in at.items() if times > 1 and self.cached_from <= n < BLOCK_TOKENS]

    def _marks(self, req):
        """Positions where a copy of its slot will be of use: shortly before its end, for the next turn of the conversation; where other
        prompts have gone another way before; and behind 1, 2, 3, 4, 6, 8, 12... pages, for those that will. A state has to be copied where a chunk ends. So if
        the largest chunk has the rows of two pages, these are 2, 4, 6, 8, 12...: one that ends earlier takes as long as a full one."""
        if req.marks is None:
            n, start = (len(req.prompt)-TURN)//PANEL*PANEL, req.live.fed
            req.marks = set()
            if self.radix_tree is not None and req.cache_ok:
                known = self.radix_tree.known(req.prompt)//BLOCK_TOKENS
                every = max(1, self.model.chunk_rows[-1]//BLOCK_TOKENS) if self.model.kept.latest and self.model.chunk_rows else 1
                pages = [i for i in range(1, n//BLOCK_TOKENS+1) if i == known or i % every == 0 and (not i & i-1 or i % 3 == 0 and not i//3 & i//3-1)]
                req.marks.update(at for at in (*([n] if n >= LONG else ()), *(i*BLOCK_TOKENS for i in pages)) if at > start)
                # Who comes after others often goes on in the slot of the last one, behind what they have in common. For several at once there has to be a copy.
                req.marks.update(at for at in req.parted if at <= n and not self.radix_tree.copied(req.prompt[:at]))
        return req.marks

    def _shared(self, leader, common):
        marks, page = self._marks(leader), common-common % BLOCK_TOKENS
        if marks and leader.live.fed < page < max(marks):
            marks.add(page)
        return max((at for at in marks if at <= common), default=0)

    def _register_radix_blocks(self, req, *, start=None):
        """start: of the step that this request has just had. None: it was a chunk, or it was here before."""
        if start is not None:
            req.since = start+1
        with self._doing('for copies'):
            super()._register_radix_blocks(req, start=start)
            self._copy_tails(req)

    def _copy_tails(self, req):
        if not req.marks:
            return
        live, slot, latest = req.live, self.model.slots.get(req.live.seq), self.model.kept.latest
        since = req.since if latest else self._slot_hw.get(slot, live.fed)-self.prefix_pool.limit
        # The first token comes before the copies that can be made as well behind it, unless somebody waits for them. It is on its way if nothing of the
        # prompt is left. A state goes on from none of these places any more behind the next step.
        soon = latest or req.ttft is not None or not live.pending or any(r.radix_wait and r.radix_wait[0] is req for r in self.reqs.values())
        for at in sorted(at for at in req.marks if at <= live.fed and (soon or at-2*self.micro < since)):
            req.marks.remove(at)
            if at % BLOCK_TOKENS and at >= since:
                self.model.note('tail', slot, at)
                page = self.paged_kv.pages_of(slot)[at//BLOCK_TOKENS]
                self.radix_tree.add_tail(live.seq.tokens[:at], self.radix_stager.pack_tail(slot, page, at))

    def _capture_boundary(self, slot, n):
        req = next(r for r in self.reqs.values() if self.model.slots.get(r.live.seq) == slot)
        if n not in (req.marks or ()):
            return None
        self.model.note('page', slot, n)
        return super()._capture_boundary(slot, n)

    # ---- copies of a slot ----------------------------------------------------------------------------------------------
    def _attach_radix(self, seq, prompt, *match, **more):
        hit = super()._attach_radix(seq, prompt, *match, **more)
        if hit:                                 # from a copy for this position it cannot go back
            self._slot_hw[int(self.model.slots[seq])] = hit[0]+self.prefix_pool.limit
        return hit

    def _stager(self):
        return self.model.copies
    _transfer = _stager

    def _snapshot_bytes(self):
        return self.model.copies.size(1, 2*BLOCK_TOKENS-1)      # of a text that is long enough, with a page that is nearly full

    def _fork(self, source, target, n):
        self.model.note('fork', source, target, n)
        self.model.copies.fork(source, target)
