"""Deterministic continuation lookup for greedy decoding, and Copies: drafts from the text itself, for every driver."""
from array import array
from collections import defaultdict
from itertools import islice
import time

import numpy as np

from .link import IDS
from .spec import MODEL


EOS, VOCAB = MODEL.eos, MODEL.vocab
PROPOSALS = getattr(MODEL.draft, 'block', 0)        # of a drafted block. Other drafts than DSpark have no fixed number
# tokens[HISTORY] and the next token are what the n-gram lookup of that token reads.
HISTORY = slice(1-MODEL.ngram.order, None) if MODEL.ngram_layers else slice(0)
_WINDOW = 8192


class _Positions:
    """One request-owned posting list per token, with 32-bit end positions."""
    def __init__(self):
        self.ends = defaultdict(lambda: array('I'))
        self.indexed = 0

    def matches(self, source, stop, suffix):
        # Called between graph steps, after the rejected inputs have been removed.
        for i in range(self.indexed, stop):
            self.ends[source[i]].append(i+1)
        self.indexed = stop
        hits = self.ends.get(suffix[-1])
        if not hits:
            return
        yield hits[-1]
        if len(suffix) < 2:
            return
        previous = self.ends.get(suffix[-2])
        if not previous:
            return
        # Only a longer match can beat the newest hit. Anchor on the rarer
        # of its last two tokens, bounding work even for repeated separators.
        anchors, offset = (previous, 1) if len(previous) < len(hits) else (hits, 0)
        for pos in islice(reversed(anchors), _WINDOW):
            end = pos+offset
            if end < hits[-1] and source[end-1] == suffix[-1]:
                yield end


def propose(history, last, limit, hint=(), indexes=None):
    """Prefer the longest suffix, breaking ties by hint and then recency."""
    if not limit:
        return []
    reference, prefix = indexes or (None, None)
    recent = history if prefix else history[-_WINDOW:]
    depth = 32 if prefix else 16
    suffix = recent[1-depth:] + [last]
    best = 0
    proposal = []
    for source, index, pending in ((hint, reference, False), (recent, prefix, True)):
        stop = len(source) if pending else len(source)-1
        if stop < 1:
            continue
        ends = (index.matches(source, stop, suffix) if index and stop <= MODEL.context
                else range(stop, 0, -1))
        for end in ends:
            if source[end-1] != last:
                continue
            n = 1
            while n < min(end, len(suffix)) and source[end-1-n] == suffix[-1-n]:
                n += 1
            if n <= best or (pending and n == 1 and end <= stop-_WINDOW):
                continue
            best = n
            if pending and prefix:
                period = stop+1-end
                end -= min(n//period, (limit-1)//period)*period
            proposal = list(source[end:end+limit])
            if pending and len(proposal) < limit:
                proposal.append(last)
            if best == len(suffix):
                return proposal
    return proposal


class Copies:
    """Drafts from the text itself: whoever writes a file again that he has read says for long what stands there.

        copies = Copies()
        copies.add(prompt)                          # in pieces of any size, best while the cards read them
        drafts, same = copies.propose(last, 7)      # last: the token that goes in next, which add() does not have yet
        copies.add(kept)                            # behind every step what it has kept, and never what was rejected

    others: texts from which he may copy, too, though they are not in his own, as lists of tokens. Two hosts that add the same find the same.

    Every run of LEAST tokens has a number, that of its bytes as a polynomial. `newest` knows the last place behind each number, `before` the one before every place."""
    LEAST, MOST = 8, 32                             # tokens that have to be the same, and beyond which nobody counts
    PLACES = 32                                     # that are looked at, the newest ones first
    BETWEEN = -1                                    # no token: nothing goes on from one text to the next
    _TIMES, _BITS = 0x9E3779B97F4A7C15, 2**64-1
    _OUT = pow(_TIMES, LEAST, 2**64)

    def __init__(self, others=()):
        self.text, self.before, self.newest, self.number = [], array('i'), {}, 0
        for other in others:
            self.add(other)
            self.add([self.BETWEEN])

    def add(self, tokens):
        text, before, newest, least = self.text, self.before, self.newest, self.LEAST
        if len(tokens) > 256:
            return self._add_many(tokens)
        number = self.number
        for token in tokens:
            number = (number*self._TIMES+token-(text[-least]*self._OUT if len(text) >= least else 0)) & self._BITS
            text.append(token)
            before.append(newest.get(number, 0))
            if len(text) >= least:
                newest[number] = len(text)
        self.number = number

    def _add_many(self, tokens):
        """The same, .2 us a token."""
        least, start, newest = self.LEAST, len(self.text), self.newest
        self.text.extend(tokens)
        back = min(least-1, start)
        words = np.array(self.text[start-back:], np.int64).astype(np.uint64)
        numbers = np.zeros(len(words), np.uint64)
        for i in reversed(range(least)):                            # numbers[i]: of the run that ends with words[i], or of what there is of it at the very beginning
            numbers = numbers*np.uint64(self._TIMES)+np.concatenate([np.zeros(i, np.uint64), words[:len(words)-i]])
        self.number = int(numbers[-1])
        short = max(0, least-1-start)                               # of the first ones, which have no whole run
        numbers, ends = numbers[back+short:], np.arange(start+1+short, len(self.text)+1)
        order = np.argsort(numbers, kind='stable')
        again = numbers[order[1:]] == numbers[order[:-1]]
        before = np.zeros(short+len(ends), np.int32)
        before[short+order[1:][again]] = ends[order[:-1][again]]
        first = order[np.concatenate([[True], ~again])]             # for these the place before is in an older piece
        if newest:
            before[short+first] = [newest.get(n, 0) for n in numbers[first].tolist()]
        self.before.frombytes(before.tobytes())
        newest.update(zip(numbers.tolist(), ends.tolist()))

    def propose(self, last, limit):
        """([limit tokens], how many were the same), or ([], 0): what stood behind the longest run that ends as the text does with `last` behind it, and of equally long ones
        the newest. Behind the end of the text its own words go on."""
        text, least, most = self.text, self.LEAST, self.MOST
        size = len(text)
        if size < least or limit < 1:
            return [], 0
        number = (self.number*self._TIMES+last-text[-least]*self._OUT) & self._BITS
        end, run = self.newest.get(number, 0), [*text[1-most:], last]
        best = place = 0
        for _ in range(self.PLACES):
            if not end:
                break
            there = text[max(0, end-most):end]
            if there == run:
                best, place = most, end
                break
            same = 0
            for a, b in zip(reversed(there), reversed(run)):
                if a != b or a == self.BETWEEN:
                    break
                same += 1
            if same > best:
                best, place = same, end
            end = self.before[end-1]
        if best < least:
            return [], 0
        drafts = text[place:place+limit]
        if len(drafts) < limit:
            drafts.append(last)
            while len(drafts) < limit:
                drafts.append(drafts[len(drafts)-(size+1-place)])
        return (drafts, best) if self.BETWEEN not in drafts else (drafts[:drafts.index(self.BETWEEN)], best)


def accepted(predictions, proposal):
    for i, token in enumerate(predictions):
        if token == EOS or i == len(proposal) or proposal[i] != token:
            return i+1
    raise ValueError('missing verifier prediction')


def _emit(metrics, block, outputs, drafted):
    elapsed, keep, draft, proposals, wire, start, tree = block
    for j, (rows, tokens, out) in enumerate(outputs):
        if metrics is not None:
            metrics.update(block_seconds=elapsed, block_start=start, block_offset=j, block_emitted=keep,
                           block_rows=[0], emitted_by_row=[keep], proposed=len(draft),
                           step_tps=keep/elapsed, per_row_tps=keep/elapsed,
                           wire_bytes=wire if not j else 0)
            if drafted:
                metrics.update(drafted=list(draft[:proposals]))
            if tree is not None:
                metrics.update(tree=list(tree))
        yield rows, tokens, out, elapsed/keep


def _outputs(ids, logits, rows=None):
    # logits[j:j+1] is a view, and logits[[j]] would be a copy.
    rows = range(len(ids)) if rows is None else rows
    if logits is None:
        return [([0], [t], None) for t in ids]
    return [([0], [t], logits[j:j+1]) for j, t in zip(rows, ids, strict=True)]


def graph_greedy(model, seqs, last, count, lookahead, hint, metrics, ids_only):
    """Verify one causal chunk per graph step and commit its greedy prefix."""
    if len(seqs) != 1 or len(last) != 1:
        raise ValueError('graph lookup requires a single sequence')
    seq = seqs[0]
    ctx_limit, micro = model.slot_positions, model.micro
    if not 1 <= count <= ctx_limit-len(seq.tokens):
        raise ValueError('graph lookup exceeds the available input positions')
    slot = int(model.slots.get(seq, 0))
    link = model.link
    neural = bool(model.draft_block)
    if neural and (hint or not 1 <= lookahead <= model.draft_block):
        raise ValueError(f'neural drafting requires 1–{model.draft_block} unhinted proposals')
    indexes = None if neural else (_Positions(), _Positions())
    next_draft = 1
    tree_tail = model.tree and lookahead < micro
    defer = not ids_only and link is not None
    verify = model.defer_logits() if defer else None
    held = None
    try:
        while count:
            before = time.monotonic()
            traffic = link.sent+link.received if link else 0
            start = len(seq.tokens)
            proposals = 0
            comb = None
            if neural:
                draft = []
                eos_cap = None
                can_draft = (lookahead < min(count, micro)
                             or (tree_tail and not model.draft_cold
                                 and count >= 2 and start + lookahead + 1 <= ctx_limit))
                if start >= next_draft and can_draft:
                    was_cold = model.draft_cold
                    draft, comb = model.draft_tree(start, last[0], lookahead, slot=slot)
                    if EOS in draft:
                        eos_idx = draft.index(EOS)
                        if tree_tail and not was_cold and eos_idx >= 1 and len(draft) == PROPOSALS:
                            if comb is not None and comb.k <= eos_idx and EOS not in comb.tokens:
                                # EOS-free parity comb verifies prefix [0..eos_idx] in one cached B6 block.
                                pass
                            else:
                                # Inside BANDS (tree disallowed): verify prefix [0..eos_idx] as EOS-free B6 chain.
                                comb = None
                                draft = [0 if i >= eos_idx else draft[i] for i in range(len(draft))]
                                eos_cap = eos_idx
                        else:
                            next_draft = start+eos_idx+1
                            draft = []
                            comb = None
                    proposals = len(draft)
                    if comb is not None and not ((comb.is_tree or comb.k < proposals) and proposals == PROPOSALS):
                        comb = None
            else:
                limit = min(lookahead, micro-1, count-1)
                draft = propose(seq.tokens, last[0], limit, hint, indexes)
                if EOS in draft:
                    del draft[draft.index(EOS):]
            chunk = [last[0], *(comb.tokens if comb is not None else draft)]
            if not 1 <= len(chunk) <= micro or any(not 0 <= t < VOCAB for t in chunk):
                raise ValueError('invalid graph lookup inputs')

            model.reserve(seqs)
            ids, keep = [], 0
            rows = leaf = None
            try:
                result = model.run(seqs, [chunk], True, full=not ids_only, tree=comb)
                ids = model.last_ids
                if len(ids) != len(chunk) or any(not 0 <= t < VOCAB for t in ids):
                    raise FloatingPointError('invalid graph verifier predictions')
                if comb is not None:
                    keep, rows, leaf = comb.accept(ids)
                else:
                    keep = accepted(ids, draft[:eos_cap] if neural and eos_cap is not None else draft)
                if keep > count:
                    keep = count
                    rows = tuple(range(count)) if rows is not None else None
                    leaf = None
            finally:
                if leaf is not None:
                    del seq.tokens[start+keep-1:]
                    seq.tokens.append(leaf[2])
                else:
                    del seq.tokens[start+keep:]
            kept = [ids[r] for r in rows] if rows is not None else ids[:keep]
            count -= keep
            last[0] = kept[-1]
            if leaf is not None and leaf[0] != leaf[1]:
                model.relocate(start+leaf[0], start+leaf[1], slot=slot)
            tree = None if comb is None else (comb.k, len(comb.leaves), leaf[1] if leaf is not None else 0,
                                              leaf[0]-leaf[1] if leaf is not None else 0)
            can_ahead = (lookahead < min(count, micro)
                         or (tree_tail and not model.draft_cold
                             and count >= 2 and len(seq.tokens) + lookahead + 1 <= ctx_limit))
            if neural and count and last[0] != EOS and len(seq.tokens) >= next_draft and can_ahead:
                model.draft_ahead(len(seq.tokens), seq.tokens[HISTORY]+[last[0]], slot=slot)
            logits = None if ids_only else result
            previous = None
            if held is not None:
                previous = held[2], _outputs(held[1], verify.take(held[0]), held[3])
                held = None
            deferred = verify is not None and verify.is_ticket(logits)
            outputs = None if deferred else _outputs(kept, logits, rows)
            wire = link.sent+link.received-traffic if link else 0
            elapsed = time.monotonic()-before
            block = elapsed, keep, draft, proposals, wire, before, tree
            if previous is not None:
                yield from _emit(metrics, *previous, neural)
            if deferred:
                held = logits, kept, block, rows
            else:
                yield from _emit(metrics, block, outputs, neural)
            if last[0] == EOS:
                break
        if defer:
            model.flush_logits()
        if held is not None:
            ticket, ids, block, rows = held
            begin = time.monotonic()
            outputs = _outputs(ids, verify.take(ticket), rows)
            block = (block[0]+time.monotonic()-begin, *block[1:])
            held = None
            yield from _emit(metrics, block, outputs, neural)
    finally:
        if defer:
            if not model.failed:
                try:
                    model.flush_logits()
                except BaseException:
                    pass
            model.undefer_logits()


def verify_greedy(model, seqs, last, count, lookahead, hint, trace, metrics):
    """Flatten unequal draft lengths into one sweep. Keep one KV cursor per user."""
    link = model.link
    active = list(range(len(seqs)))
    remaining = [count]*len(seqs)
    while active:
        before = time.monotonic()
        traffic = link.sent+link.received if link else 0
        chunks = [[last[i]] + propose(seqs[i].tokens, last[i], min(lookahead, remaining[i]-1), hint)
                  for i in active]
        width = sum(map(len,chunks))
        states = [seqs[i] for i in active]
        if width > len(states):
            logits = model.verify_batch(states, chunks, trace)
        else:
            logits = model.step(states, [c[0] for c in chunks], trace)
        if link and link.rank == 0:
            predictions = np.frombuffer(link.recv(IDS,40,width,4*width),'<i4').tolist()
        else:
            predictions = logits.argmax(axis=-1).tolist()
            if link:
                link.send(IDS,40,width,np.asarray(predictions,'<i4').tobytes())
        groups = []
        kept = []
        offset = 0
        for i,chunk in zip(active,chunks,strict=True):
            n = len(chunk)
            keep = accepted(predictions[offset:offset+n],chunk[1:])
            kept.append(keep)
            if n > 1:
                seqs[i].cache.accept(n,keep)
                if keep < n:
                    del seqs[i].tokens[keep-n:]
            remaining[i] -= keep
            last[i] = predictions[offset+keep-1]
            for j in range(keep):
                if len(groups) <= j:
                    groups.append(([],[]))
                groups[j][0].append(i)
                groups[j][1].append(offset+j)
            offset += n
        elapsed = time.monotonic()-before
        if getattr(model,'profiles',None):
            model.profiles[-1].update(seconds=elapsed,emitted=sum(kept),verified=width)
        for j,(rows,indices) in enumerate(groups):
            if metrics is not None:
                metrics.update(block_seconds=elapsed,block_offset=j,block_emitted=sum(kept),
                               block_rows=active,emitted_by_row=kept,proposed=width-len(active),
                               step_tps=sum(kept)/elapsed,per_row_tps=sum(kept)/len(active)/elapsed,
                               wire_bytes=link.sent+link.received-traffic if link and not j else 0)
            out = None if logits is None else logits[indices]
            yield rows,[predictions[p] for p in indices],out,elapsed/len(groups)
        active = [i for i in active if remaining[i] and last[i] != EOS]
