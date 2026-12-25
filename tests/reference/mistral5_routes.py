"""Which experts Mistral 5 uses in a corpus, and how often its draft block is right.

    python -m tests.reference.mistral5_routes capture RELEASE CORPUS PARTS OUT    about an hour for 64,000 tokens of Nano, 8 GB of memory
    python -m tests.reference.mistral5_routes experts OUT                         how much of the experts a step finds on a card
    python -m tests.reference.mistral5_routes rings OUT FIXED+RING ...            how many it fetches from the RAM, when the card has FIXED of them always and
                                                                                  RING others that change
    python -m tests.reference.mistral5_routes drafts OUT                          how many tokens a step yields with the draft block. OUT can also
                                                                                  be a folder of mistral5_answers.py

CORPUS is a JSON file: `seqs`, lists of tokens, and in `names` the kind of each. PARTS is a directory for what is done of them, TOGETHER
sequences at a time, and OUT an .npz of all that is done:

    ids, ends, kinds        the tokens of all sequences behind one another, the end of each and its kind
    experts, share          [layers, rows, 10] in uint16 and FP16: what the router chose and how much it counts. The last three layers are
                            the stages of the draft after every row, from the tokens of the text. The three have the same experts
    count                   experts of a layer
    early                   [layers but the first, 2, count] how many of the chosen experts are the first, the second, ... choice of the same router
                            with the residual streams of one block earlier: at the beginning of that block, and behind its mixer
    asked                   [groups] every 8th row of a sequence. The drafts after these rows are judged:
    first                   [rows] the first choice of the trunk after the rows asked and the three behind each, -1 for others
    proposal, sure          [stages, groups] the first choice of the draft and its probability there
    right, overlap          [stages, groups] the probability that the trunk gives this token at its place, and the sum over all tokens of the
                            smaller one of the two probabilities: what is accepted of first choices, and of samples, when the trunk samples
"""
from ctypes import c_int, c_int64, c_void_p
import json
from pathlib import Path
import sys
import time

import numpy as np

TOGETHER = 4                        # sequences: 10 minutes for 8,000 tokens


# ---- the capture -----------------------------------------------------------------------------------------------------
def capture(release, corpus, parts, out):
    import torch
    from .mistral5 import Sequence
    from .mistral5_fast import Fast, FastRelease, save
    torch.set_grad_enabled(False)
    corpus, parts, routes, start = json.loads(Path(corpus).read_text()), Path(parts), {}, time.time()
    parts.mkdir(parents=True, exist_ok=True)
    unfinished, begun = parts/'streams.npz', parts/'routes.npz'                 # of the sequences that are being done

    class Early(Fast):
        """It also asks the router of the next block when a block begins, and again behind the mixer of that."""
        def block(self, i, streams, cuts, states):
            out, b, n = super().block(i, streams, cuts, states), self.c.blocks[i], i+1
            if n < len(self.c.blocks) and self.c.blocks[n].ffn == 'E':
                at = self.c.blocks[n].at
                self.scores = []
                for before in (streams, self.write(streams, b.at+'attention_connection.', self.mixed)):
                    logits = self.linear(at+'gate', self.read(before, at+'shortcut_moe_reader.read_logit', at+'shortcut_moe_pre_norm'))
                    self.scores.append((logits if self.c.bias_on_logits else torch.sigmoid(logits))+self.w(at+'router_biases'))
            return out

    def note(name, value):
        if name.endswith('.mixer'):
            model.mixed = value
        elif name.endswith('.route'):
            if name[:3] == 'mtp':                       # one more stage
                name += str(sum(name in key for key in routes)//2)
            elif model.scores:                          # how many experts the early scores put before each that was chosen
                places = [s.argsort(-1, descending=True).argsort(-1).gather(1, value[0]).flatten() for s in model.scores]
                routes[name+'.early'], model.scores = torch.stack([torch.bincount(p, minlength=model.c.experts) for p in places]).numpy(), None
            else:                                       # the block before was done by another process
                routes.setdefault(name+'.early', np.zeros((2, model.c.experts), int))
            routes[name+'.experts'], routes[name+'.share'] = value[0].numpy().astype(np.uint16), value[1].numpy().astype(np.float16)
        elif name.startswith('streams.'):
            save(begun, **routes)
            print(f'{time.time()-start:6.0f} s  block {name.split(".")[1]}', flush=True)
    model = Early(FastRelease(release), rounded=False, note=note)
    model.scores, stages = None, model.c.depth

    def judge(trunk, drafts):
        """Of some groups of rows: the rows of the trunk [groups, stages+1, dim], and what the stages gave after the first of each."""
        p, q = (torch.softmax(model.logits(x.flatten(0, 1)), -1).unflatten(0, x.shape[:2]) for x in (trunk, drafts))
        sure, proposal = q.max(-1)
        return p.argmax(-1), proposal, sure, p[:, 1:].gather(-1, proposal[..., None])[..., 0], torch.minimum(p[:, 1:], q).sum(-1)
    done, rows, batches = [], 0, -(-len(corpus['seqs'])//TOGETHER)
    for i in range(batches):                            # each with sequences of different kinds
        names, part = corpus['names'][i::batches], parts/f'{i}.npz'
        if not part.exists():
            ids = [torch.tensor(s) for s in corpus['seqs'][i::batches]]
            sequences, ends = [Sequence(model.c) for _ in ids], np.cumsum([len(s) for s in ids])
            routes.clear()
            if unfinished.exists():
                routes |= np.load(begun)
            x = model(sequences, ids, unfinished)
            drafts = model.drafts(sequences, ids, x, stages).transpose(0, 1)
            asked = torch.cat([torch.arange(end-len(s), end-stages, 8) for s, end in zip(ids, ends)])
            groups = asked[:, None]+torch.arange(stages+1)
            first, *rest = (torch.cat(t) for t in zip(*(judge(x[g], drafts[g[:, 0]]) for g in groups.split(128))))
            made = dict(zip(('proposal', 'sure', 'right', 'overlap'), (t.T.numpy() for t in rest)), asked=asked.numpy(), ids=torch.cat(ids).numpy(), ends=ends)
            made['first'] = torch.full((len(x),), -1).scatter_(0, groups.flatten(), first.flatten()).numpy()
            for what in ('experts', 'share', 'early'):
                made[what] = np.stack([value for name, value in routes.items() if name.endswith(what)])
            save(part, kinds=np.array(names), **made)
            unfinished.unlink()
        made = dict(np.load(part))
        made['ends'] += rows
        made['asked'] += rows
        rows += len(made['ids'])
        done.append(made)
        np.savez(out, count=model.c.experts, early=sum(d['early'] for d in done),
                 **{k: np.concatenate([d[k] for d in done], 1 if k in ('experts', 'share') else -1) for k in made if k != 'early'})
        print(f'{time.time()-start:6.0f} s  {rows} rows', flush=True)


# ---- the experts -----------------------------------------------------------------------------------------------------
def steps_of(z):
    """What a step can be: its name, and the rows of every step in the order of time, -1 for none."""
    starts, ends = np.append(0, z['ends'][:-1]), z['ends']

    def ahead(n):                                       # n rows of one sequence, one sequence after the other
        return np.concatenate([np.arange(a, b-n+1, n)[:, None]+np.arange(n) for a, b in zip(starts, ends)])

    def beside(users, n):                               # n rows of each of so many sequences, all at the same place
        out = []
        for i in range(len(ends)//users):
            a, b = (t[i::len(ends)//users][:users] for t in (starts, ends))     # of different kinds
            at = np.arange(0, (b-a).max()-n+1, n)[:, None, None]+np.arange(n)
            out.append(np.where(at < (b-a)[:, None], a[:, None]+at, -1).reshape(len(at), -1))
        return np.concatenate(out)
    yield from ((f'1 user, {n} row{"s"[:n > 1]}', ahead(n)) for n in (1, 4, 8, 32))
    yield from ((f'{users} users, {n} row{"s"[:n > 1]} each', beside(users, n)) for users, n in ((4, 1), (8, 1), (32, 1), (8, 4))
               if users <= len(ends))
    yield 'a chunk of 2,048 rows', ahead(2048)


def used(experts, rows, count):
    """The experts [layers, rows, chosen] that every step uses, each once: their numbers, layer*count+expert, and the ends of the steps."""
    numbers, ends = [], []
    layers = np.arange(len(experts))[:, None]*count
    for step in rows:
        numbers.append(np.unique(experts[:, step[step >= 0]].reshape(len(experts), -1)+layers))
        ends.append(len(numbers[-1]))
    return np.concatenate(numbers), np.cumsum(ends)


RULES = 'in turn', 'in turn, but one round more after a use', 'the longest unused'


def fetched(numbers, order, fixed, room, rule=2):
    """Which of the experts, in the order of their use, are neither the first `fixed` of `order`, which stay on the card, nor in the room beside
    them. That begins with the next ones of `order`, and which one goes for another is one of RULES."""
    from .mistral5_fast import LIB
    LIB.fetches.argtypes = c_void_p, c_int64, c_void_p, c_int64, c_void_p, c_int64, c_int64, c_int, c_void_p
    out, home, numbers = np.zeros(len(numbers), np.uint8), np.zeros(len(order), np.uint8), numbers.astype(np.int32)
    home[order[:fixed]], ring = 1, order[fixed:fixed+room][::-1].astype(np.int32)
    LIB.fetches(numbers.ctypes.data, len(numbers), home.ctypes.data, len(order), ring.ctypes.data, len(ring), room, rule, out.ctypes.data)
    return out


def experts(out):
    z = np.load(out)
    ids, kinds, count = z['experts'][:-3].astype(np.int32), np.repeat(z['kinds'], np.diff(z['ends'], prepend=0)), int(z['count'])
    layers, rows, chosen = ids.shape

    def tally(which):
        return np.stack([np.bincount(layer[which].ravel(), minlength=count) for layer in ids])

    def best(uses, share, by_layer=False):              # the most used ones: of every layer the same number, or of all
        home = np.zeros(uses.size, bool)
        order = np.argsort(-uses, 1, kind='stable')+np.arange(layers)[:, None]*count if by_layer else np.argsort(-uses.ravel(), kind='stable')
        home[order[:, :round(share*count)] if by_layer else order[:round(share*uses.size)]] = True
        return home
    uses, everywhere, shares = tally(np.ones(rows, bool)), np.arange(layers)[:, None]*count, (.25, .5, .75)
    print(f'{rows} rows, {layers} layers: the experts of a layer that no row uses {(uses == 0).sum(1).mean():.1f}; the most used one takes part in '
          f'{uses.max(1).mean()/rows:.1%} of the rows, 10/{count} = {chosen/count:.1%} would be the mean')
    print('\nOf all choices, how many are not on the card when it has so many of the experts')

    def off(home, which):
        return np.concatenate([~home[(layer[which]+e).ravel()] for layer, e in zip(ids, everywhere[:, 0])]).mean()
    odd = np.repeat(np.arange(len(z['ends'])) % 2 == 1, np.diff(z['ends'], prepend=0))
    print(f'{"the most used of":44s}', *(f'{s:7.0%}' for s in shares))
    print(f'{"all layers, counted in the same rows":44s}', *(f'{off(best(uses, s), slice(None)):7.1%}' for s in shares))
    print(f'{"every layer, counted in the same rows":44s}', *(f'{off(best(uses, s, True), slice(None)):7.1%}' for s in shares))
    print(f'{"all layers, counted in the other sequences":44s}', *(f'{(off(best(tally(odd), s), ~odd)+off(best(tally(~odd), s), odd))/2:7.1%}' for s in shares))
    for kind in dict.fromkeys(kinds):
        which = kinds == kind
        print(f'{"  "+str(kind)+", counted in all others":44s}', *(f'{off(best(tally(~which), s), which):7.1%}' for s in shares),
              '   counted in itself', *(f'{off(best(tally(which), s), which):7.1%}' for s in shares))
    print('\nExperts of a step, each once, and how many of them come from the RAM: the most used ones on the card, or half of the room, or none of '
          'it, and the rest for the last ones used')
    print(f'{"":26s} {"choices":>8s} {"experts":>8s} ', *(f'{f"{s:.0%} on the card":>26s}' for s in shares))
    order = np.argsort(-uses.ravel(), kind='stable')
    for name, steps in steps_of(z):
        numbers, ends = used(ids, steps, count)
        cells = []
        for s in shares:
            fixed = [round(s*part*uses.size) for part in (1, .5, 0)]
            cells.append(' '.join(f'{fetched(numbers, order, n, fixed[0]-n).sum()/len(ends):8.1f}' for n in fixed))
        print(f'{name:26s} {(steps >= 0).sum()*layers*chosen/len(steps):8.0f} {len(numbers)/len(ends):8.1f} ', *(f'{c:>26s}' for c in cells), flush=True)


def rings(out, *rooms):
    """rooms: FIXED+RING, how many experts of the trunk stay on the card, and how many others it has room for beside them."""
    z = np.load(out)
    ids, count, rooms = z['experts'][:-3].astype(np.int32), int(z['count']), [tuple(map(int, room.split('+'))) for room in rooms]
    layers, (starts, ends) = len(ids), (np.append(0, z['ends'][:-1]), z['ends'])
    uses = np.stack([[np.bincount(layer[a:b].ravel(), minlength=count) for layer in ids] for a, b in zip(starts, ends)]).reshape(len(ends), -1)
    halves = np.array([(a+(b-a)//2*i, a+(b-a)//2*(i+1)) for a, b in zip(starts, ends) for i in range(2)])
    print('Experts that a step has to fetch. Its rows follow each other in every sequence, and the first eighth of the steps is not counted. order: '
          'those\nthat stay are the most used ones of other texts, or of these texts themselves')
    print(f'{"":60s}'+''.join(f'{f"{fixed}+{ring}":>12s}' for fixed, ring in rooms))
    for users, n in ((1, 1), (1, 4), (8, 1), (8, 4)):
        runs = []                                       # (rows of the steps, uses of other texts, uses of these)
        if users == 1:
            for i, (a, b) in enumerate(zip(starts, ends)):
                runs.append((np.arange(a, b-n+1, n)[:, None]+np.arange(n), uses[z['kinds'] != z['kinds'][i]].sum(0), uses[i]))
        else:                                           # both halves of four sequences
            for i in range(len(ends)//4):
                four = np.arange(i, len(ends), len(ends)//4)[:4]
                at = np.concatenate([halves[2*four], halves[2*four+1]])
                steps = np.arange(0, (at[:, 1]-at[:, 0]).min()-n+1, n)[:, None, None]+np.arange(n)
                runs.append(((at[:, 0, None]+steps).reshape(len(steps), -1), np.delete(uses, four, 0).sum(0), uses[four].sum(0)))
        runs = [(*used(ids, rows, count), others, own) for rows, others, own in runs]
        print(f'{users} user{"s"[:users > 1]}, {n} row{"s"[:n > 1]} each: {np.mean([len(numbers)/len(last) for numbers, last, _, _ in runs]):.0f} experts a step')
        for rule, name in enumerate(RULES):
            for which, text in ((2, 'others'), (3, 'own')):
                cells = []
                for fixed, ring in rooms:
                    each = []
                    for run in runs:
                        lost = np.add.reduceat(fetched(run[0], np.argsort(-run[which], kind='stable'), fixed, ring, rule), np.append(0, run[1][:-1]), dtype=int)
                        each.append(lost[len(lost)//8:].mean())
                    cells.append(f'{np.mean(each):12.1f}')
                print(f'   {name:42s} order: {text:7s}'+''.join(cells), flush=True)


# ---- the draft -------------------------------------------------------------------------------------------------------
def of_answers(folder):
    """What mistral5_answers.py has of the drafts, for all rows and as a capture would have it. It knows 64 tokens of each distribution."""
    texts, draft = np.load(folder/'texts.npz'), np.load(folder/'draft.npz')
    ends, stages = texts['ends'], len(draft['top'])
    asked = np.concatenate([np.arange(a, b-stages) for a, b in zip(np.append(0, ends[:-1]), ends)])
    P, Q = np.exp(texts['exact_logits']-texts['exact_all'][:, None]), np.exp(draft['logits']-draft['all'][..., None])
    right, overlap = np.zeros((2, stages, len(asked)))
    for s in range(stages):
        rows = asked+1+s
        p, q = P[rows], Q[s, asked]
        row, i, j = np.nonzero(texts['exact_top'][rows][:, :, None] == draft['top'][s, asked][:, None])         # where both have a token
        np.add.at(right[s], row[j == 0], p[row, i][j == 0])
        np.add.at(overlap[s], row, np.minimum(p[row, i], q[row, j]))
    return dict(ids=texts['ids'], ends=ends, kinds=np.array([f'text {i}' for i in range(len(ends))]), first=texts['exact_top'][:, 0], asked=asked,
                proposal=draft['top'][:, asked, 0], right=right, overlap=overlap)


def hits(proposal, asked, first, ids):
    """Of the proposals [stages, asked] after some rows: same, whether each is what the trunk chooses there, first [rows]. path [stages+1, asked]:
    whether the text goes on as the trunk would, after the row itself and then behind each stage."""
    places = np.arange(len(proposal)+1)[:, None]+asked                          # the rows after which the trunk chooses the tokens 1, 2, 3 and 4
    return proposal == first[places[1:]], np.append(ids, -1)[places+1] == first[places]


def chain(same, path, which):
    """Stage by stage how often it is right after the right ones, in a text that is what the trunk would write. And the tokens of a step."""
    rates = [s[which & same[:n].all(0) & path[1:n+1].all(0)].mean() for n, s in enumerate(same)]
    return rates, 1+np.cumprod(rates).sum()


def drafts(out):
    z = of_answers(Path(out)) if Path(out).is_dir() else np.load(out)
    kinds = np.repeat(z['kinds'], np.diff(z['ends'], prepend=0))[z['asked']]
    same, path = hits(z['proposal'], z['asked'], z['first'], z['ids'])

    def follow(which):
        rates, tokens = chain(same, path, which)
        return ' '.join(f'{r:6.1%}' for r in rates)+f' {tokens:5.2f}'

    def share(x, which):
        return ' '.join(f'{r:6.1%}' for r in x[:, which].mean(1))
    print('By stage. same: its first choice is that of the trunk. chain: the same after the right stages, and the tokens of a step with that. path: '
          'the chain where\nthe token before was the first choice of the trunk, too. sample: p of the choice of the stage when the trunk samples. overlap: '
          'when both do')
    print(f'{"":12s} {"rows":>6s}  {"same":^20s}  {"chain":^26s}  {"path":^26s}  {"sample":^20s}  {"overlap":^20s}')
    for kind in (*dict.fromkeys(kinds), 'all'):
        which = (kinds == kind) | (kind == 'all')
        print(f'{kind:12s} {which.sum():6d}  {share(same, which)}  {follow(which)}  {follow(which & path[0])}  {share(z["right"], which)}  {share(z["overlap"], which)}')


if __name__ == '__main__':
    dict(capture=capture, experts=experts, rings=rings, drafts=drafts)[sys.argv[1]](*sys.argv[2:])
