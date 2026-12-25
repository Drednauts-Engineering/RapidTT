"""What the formats of the weights cost.

    python -m tests.reference.mistral5_quality answers RELEASE TEXTS OUT [CASE...]              the probabilities of the next tokens
    python -m tests.reference.mistral5_quality drafts RELEASE TEXTS OUT TRUNK CASE...           how often the draft block is right behind TRUNK, a case
                                                                                                that is done

A case is a profile, the path of a file like those of config/precision, or one of cases(), which change one part of BASE. The weights are
packed as tools/convert packs them, unpacked again, and go through the reference, which rounds nothing else, unless the case goes on:

    compact.json                    for Mistral 5 compact, OUT/up must be the --up-cache of tools.convert
    standard.json+*.router=bfp8     the profile with a change
    standard.json+fitted            the matrices of the trunk from OUT/bfp4 and OUT/bfp8, sets of mistral5_moments.py, and not to the nearest
    standard.json+live              the experts as the cards have them without the inner values that do nothing: OUT/live.npz of tools/convert/live.py
    standard.json+mixer+down        what these INPUTS multiply with is in BFP8
    standard.json+loose             what all of them multiply with is in BF16 without its lowest bit, as in Matrix.chunk() with loose=True
    standard.json+lofi              the same for the experts, whose sum is GAIN larger again
    standard.json+loose+lofi+read   only the first half of every text is computed like that, as a chunk would be: the other half goes on from
                                    the states that it leaves, and is what counts

The texts are those of TEXTS (texts.npz of mistral5_answers.py). OUT gets what each case gives after the last norm, which is not made again
when it is there, and quality.npz with [3, rows] for each: the KL divergence from the probabilities of the released weights, over all tokens,
whether the first choice is the same, and -log p of the token that follows. exact.logits.npy, those of the released weights, has a MB a row.

Nano and eight short texts through Flash take 5 to 10 minutes a case, and up to 9 GB of memory. tools/convert/tiles.py needs a RAPIDTT_LIB that this Python can load.
"""
import os
from pathlib import Path
import re
import sys
import time

os.environ['OMP_NUM_THREADS'] = '1'     # the library is called from many threads; PyTorch gets its number from mistral5_fast.py
import numpy as np
import torch

from rapidtt.nn.moe import Shape, fewer_units
from rapidtt.nn.weights import BITS, TILE, TILE_BYTES, Live, Weights
from rapidtt.spec import precision
from tools.convert import mistral5 as convert, tiles

from .mistral5 import Sequence
from .mistral5_fast import LIB, POOL, Fast, FastRelease, at, large, save, spread
from .mistral5_routes import chain, hits

# The matrices of experts as they are released, the small ones and all vectors without loss, and BFP8 for the others
BASE = {'*.mlp.up': 'mxfp4', '*.mlp.down': 'mxfp4', 'embed': 'bf16', '*norm': 'bf16', '*.taps': 'bf16', '*.router': 'bf16',
            '*.mixer.[ab]': 'bf16', '*.mixer.i[qk]': 'bf16', '*.mixer.share': 'bf16', 'read': 'fp32', '*.streams': 'fp32', '*.decay': 'fp32',
            '*.bias': 'fp32', '*': 'bfp8'}


# The matrices of the trunk, by where their inputs come from: the mixer and its last one, the shared expert or dense feed-forward and its last
# one, into and outof around the experts, and the router, which reads what `into` does
INPUTS = dict(mixer='wq wk wv wo_gate w_decay w_beta wq_b weights_proj', out='wo', ffn='w1', down='w2',
              latent='routed_expert_down_proj routed_expert_up_proj', router='gate')
GAIN = 1.0088                       # of an expert, for what its two inputs lose


class Set(convert.Converter):
    """What the converter would do. named: a matrix of the release -> its name in the set and its format. columns: the same -> those of its tiles
    there. experts: the prefix of a block -> the formats of up and down. sizes: the bytes that one row reads of a matrix of the set."""
    def __init__(self, folder, formats):
        super().__init__(convert.Release(folder), None, formats)
        self.named, self.columns, self.experts, self.sizes, self.names = {}, {}, {}, {}, {}
        for i in range(len(self.blocks)):
            self.block(i)
        self.matrix('head', 'output', file='')
        self.draft()

    def matrix(self, name, *sources, file):
        self.named |= {source: (name, self.format(name)) for source in sources}
        shapes, first = [self.r.raw(source+'.weight').shape for source in sources], 0
        for source, (outputs, _) in zip(sources, shapes):
            self.columns[source], first = slice(first//TILE, (first+outputs)//TILE), first+outputs
        self.sizes[name] = sum(map(np.prod, shapes))/TILE**2*TILE_BYTES[self.format(name)]

    def add(self, name, x, file):                       # of the draft block: half of the inputs of its first matrix, or its head
        if name != 'draft.head':
            self.named['mtp_linear'] = name, self.format(name)
        self.sizes[name] = x.size/TILE**2*TILE_BYTES[self.format(name)]

    def vectors(self, name, *rows, file, format=None):
        pass

    def moe(self, name, at, file):
        super().moe(name, at, file)
        self.experts[at], self.names[at] = [self.format(f'{name}.{x}') for x in ('up', 'down')], name

    def place(self, name, shape, made, file, format, step):         # the experts, of which a row reads a few
        moe = self.r.params['moe']
        self.sizes[name] = np.prod(shape)/TILE**2*TILE_BYTES[format]*moe['num_experts_per_tok']/moe['num_experts']


def unpacked(packed, format, shape):
    """The matrix [outputs, inputs] whose tiles, as [inputs, outputs], these are."""
    out = torch.empty(shape)
    LIB.unpack(packed.ctypes.data_as(tiles.c_void_p), BITS[format], *(tiles.c_int64(n//TILE) for n in reversed(shape)), at(out))
    return out


def rounded(x, format):
    """A matrix [outputs, inputs] after pack() and unpack() as [inputs, outputs]."""
    if format not in ('bfp2', 'bfp4', 'bfp8'):
        return x                                        # the release has nothing finer than BF16 and MXFP4
    return unpacked(tiles.pack(x.numpy().T, format), format, x.shape)


def some(made, name, columns):
    """These columns of tiles of a matrix of a set, as [outputs, inputs]."""
    part = np.ascontiguousarray(made.tiles(name)[:, columns])
    return unpacked(part.reshape(-1, part.shape[-1]), made.format(name), (part.shape[1]*TILE, part.shape[0]*TILE))


def bfp8(x):
    """Rows [rows, width] as tiles in BFP8 have them: 16 numbers beside each other have the exponent of the largest one."""
    y = x.unflatten(-1, (-1, 16))
    unit = torch.exp2(torch.floor(torch.log2(y.abs().amax(-1, keepdim=True).clamp_min(1e-30)))-6)
    return ((y/unit).round().clamp(-127, 127)*unit).flatten(-2)


def seven(x):
    """BF16 without its lowest bit, towards zero."""
    return (x.bfloat16().view(torch.int16) & -2).view(torch.bfloat16).float()


class Coarse(Fast):
    """The reference with some of its inputs rounded: how is a function for the last part of the name of a matrix."""
    def __init__(self, weights, rounded, how):
        super().__init__(weights, rounded=rounded)
        self.how = how

    def given(self, name, x):
        return self.how.get(name.rsplit('.', 1)[1], lambda x: x)(x)

    def experts(self, prefix, latent, ids, share):
        return super().experts(prefix, latent, ids, share)*(GAIN if 'up' in self.how else 1)


def way(names):
    """`how` of Coarse for the names behind a profile."""
    how = {}
    for name in names:
        if name in ('read', 'fitted', 'live'):
            continue
        elif name == 'loose':
            how |= {matrix: seven for part, matrices in INPUTS.items() if part != 'router' for matrix in matrices.split()}
        elif name == 'lofi':
            how |= dict(up=seven, down=seven)
        else:
            how |= dict.fromkeys(INPUTS[name].split(), bfp8)
    return how


class Stored(FastRelease):
    """The matrices of a release as a set in these formats has them. fitted: a format -> the Weights whose matrices in it are taken. live: which inner values of the
    experts are left, a weights.Live."""
    def __init__(self, folder, formats, fitted={}, live=None, up=None):
        super().__init__(folder)
        self.up = up
        self.set, self.fitted, self.live, self.moved = Set(folder, formats), fitted, live, {}

    def __call__(self, name):
        source = name.removesuffix('.weight')
        to, format = self.set.named.get(source, ('', ''))
        if format in self.fitted and to in self.fitted[format].tensors:
            columns = self.set.columns[source]
            parts = [slice(i, min(i+16, columns.stop)) for i in range(columns.start, columns.stop, 16)]
            return torch.cat(list(POOL.map(lambda part: some(self.fitted[format], to, part), parts)))
        x = super().__call__(name)
        return spread(lambda part: rounded(part, format), x, 16*TILE) if source in self.set.named else x

    def expert(self, prefix, i):
        whole = [rounded(w, format) for w, format in zip(super().expert(prefix, i), self.set.experts[prefix])]
        if self.live and i in (slots := [self.live.slots(self.set.names[prefix], share) for share in range(self.live.shares)])[0]:
            self.moved[prefix, i] = self.left(prefix, i, whole, [s[i] for s in slots])
        if self.set.experts[prefix][0] == 'bfp2_t':
            if self.up is None or not (self.up/f'{prefix}bin').is_file():
                raise ValueError('Mistral 5 compact needs the --up-cache of tools.convert as OUT/up')
            inner, width = whole[0].shape
            size = TILE_BYTES['bfp2_t']
            data = np.memmap(self.up/f'{prefix}bin', 'u1', 'r').reshape(-1, width//TILE, inner//TILE, size)[i]
            tiles_ = np.ascontiguousarray(data.transpose(1, 0, 2))
            whole[0] = unpacked(tiles_, 'bfp2', (width, inner)).T.contiguous()
        return whole

    def left(self, prefix, i, whole, slots):
        """w1 [inner, latent] and w2 [latent, inner] become what the units of all hosts have of them, each value where it stands in the release. Returns how many values of
        w2 are others now, and the error."""
        found, width = [], len(whole[1])//TILE
        parts = [np.split(x, len(slots), axis) for w, axis in (('w1', 0), ('w2', 1)) for x in self.codes(prefix, i, w)]
        for share, (mine, up, more, down, less) in enumerate(zip(slots, *parts)):
            inner, there = len(up), mine < len(up)
            up, down = tiles.mxfp4(up, more).reshape(width, -1, TILE_BYTES['mxfp4']), tiles.mxfp4(down, less).reshape(-1, width, TILE_BYTES['mxfp4'])
            found.append(np.zeros(2))
            units = fewer_units(up, down, Shape(0, 0, 0, inner, TILE*width, False), mine, found[-1])
            here, (up, down) = torch.from_numpy(mine[there].astype(int)), tiles.slot_values(units, width)
            w1, w2 = (w.narrow(axis, share*inner, inner) for axis, w in enumerate(whole))
            w1.zero_(), w2.zero_()
            w1[here], w2[:, here] = torch.from_numpy(up[there]), torch.from_numpy(down[:, there])
        return np.mean(found, 0)

    def codes(self, prefix, i, w):
        name = f'{prefix}experts.{i}.{w}.weight'
        return self.raw(name).numpy(), self.raw(name+'_scale').numpy()


def changed(change, value=BASE):
    """The formats `value` with a change, whose patterns count first."""
    return precision.Formats('changed', change | {pattern: format for pattern, format in value.items() if pattern not in change}, None)


def read(case, changes):
    """A case: its name, its formats, None for the weights as they are released, and the names of what is coarse. changes: of cases()."""
    profile, *more = case.split('+')
    formats = precision.load(profile, None) if profile.endswith('.json') else changes[profile] is not None and changed(changes[profile]) or None
    if other := dict(m.split('=') for m in more if '=' in m):
        formats = changed(other, formats.value)
    return '+'.join([Path(profile).stem, *more]).replace('*.', ''), formats, [m for m in more if '=' not in m]


def head_of(release, format, tokens=None, made=None):
    """The head for the first so many tokens after pack() and unpack(), or that of the set `made`. It is in BF16, which holds what BFP8 and BFP4
    make of it, too."""
    head = release.raw('output.weight')[:tokens]
    if made:
        return torch.cat(list(POOL.map(lambda i: some(made, 'head', slice(i, i+64)).bfloat16(), range(0, len(head)//TILE, 64))))
    return head if format == 'bf16' else spread(lambda part: rounded(part.float(), format).bfloat16(), head, 2048)


def cases(config):
    """The changes to BASE. None: no profile, the weights as they are released."""
    def mixers(kind, parts):
        return {f'layers.{i}.mixer.{part}': 'bfp4' for i, block in enumerate(config.blocks) if block.mixer == kind for part in parts.split()}
    one = dict(delta=mixers('M', 'q k v z'), delta_out=mixers('M', 'out'), ffn={'layers.*.shared.*': 'bfp4', 'layers.*.dense.*': 'bfp4'},
               head={'head': 'bfp4'}, sparse=mixers('*', 'q kv out'))
    return dict(exact=None, release=None, base={}, experts={'layers.*.mlp.up': 'bfp4', 'layers.*.mlp.down': 'bfp4'}, **one,
                all={name: format for change in one.values() for name, format in change.items()})


def last_rows(model, ids, read, unfinished):
    """What the model gives for the texts after the last norm. read: it is only coarse in the first half of each."""
    sequences = [Sequence(model.c) for _ in ids]
    if not read:
        x = model(sequences, ids, unfinished)
        unfinished.unlink()
        return x
    halves = [[i[:len(i)//2] for i in ids], [i[len(i)//2:] for i in ids]]
    first = model(sequences, halves[0])
    model.how = {}
    parts = [x.split([len(i) for i in half]) for x, half in zip((first, model(sequences, halves[1])), halves)]
    return torch.cat([part for text in zip(*parts) for part in text])


def answers(folder, texts, out, *wanted):
    torch.set_grad_enabled(False)
    folder, out, texts = Path(folder), Path(out), np.load(texts)
    out.mkdir(parents=True, exist_ok=True)
    ids = [torch.from_numpy(i).long() for i in np.split(texts['ids'], texts['ends'][:-1])]
    release, todo, stored = FastRelease(folder), {}, {}
    fitted = {format: Weights(out/format) for format in ('bfp4', 'bfp8') if (out/format).is_dir()}
    changes = cases(release.config)
    for case in wanted or changes:
        name, formats, inputs = read(case, changes)
        live = Live(np.load(out/'live.npz')) if 'live' in inputs else None
        stored[name] = Stored(folder, formats, fitted if 'fitted' in inputs else {}, live, out/'up') if formats else release
        file = out/f'{"base" if name == "head" else re.sub("[+]head=[a-z0-9]*", "", name)}.npy'         # the head comes after the last norm
        if not file.exists():
            start = time.time()
            np.save(file, last_rows(Coarse(stored[name], name == 'release', way(inputs)), ids, 'read' in inputs, out/f'{name}.streams.npz').numpy())
            print(f'{name}: {time.time()-start:.0f} s', flush=True)
            if live:
                moved, wrong = np.mean(list(stored[name].moved.values()), 0)
                print(f'{len(stored[name].moved)} experts have fewer units: of the values of their w2 {moved:.4f} are others, an error of {wrong:.1e} of the sum of '
                      'their squares', flush=True)
        todo[name] = torch.from_numpy(np.load(file)), (stored[name].set.named['output'][1] if formats else 'bf16', 'fitted' in inputs)
    following, rows = torch.cat([torch.cat([i[1:], i[:1]]) for i in ids]), {name: [] for name in todo}
    if not (out/'exact.logits.npy').exists():
        head = release.raw('output.weight')
        logits = np.lib.format.open_memmap(out/'exact.logits.part.npy', 'w+', '<f4', (len(following), len(head)))
        for part in torch.arange(len(following)).split(512):
            logits[part] = large(torch.from_numpy(np.load(out/'exact.npy', 'r')[part]), head)
        logits.flush()
        (out/'exact.logits.part.npy').replace(out/'exact.logits.npy')
        del head, logits
    heads = {head: head_of(release, head[0], made=fitted[head[0]] if head[1] else None) for head in {head for _, head in todo.values()}}
    for part in torch.arange(len(following)).split(512):
        p = torch.from_numpy(np.load(out/'exact.logits.npy', 'r')[part])
        for name, (x, head) in todo.items():
            q = large(x[part], heads[head])

            def compare(few):
                a, b = (torch.log_softmax(logits[few], -1) for logits in (p, q))
                return torch.stack([(a.exp()*(a-b)).sum(-1), a.argmax(-1) == b.argmax(-1), -b.gather(1, following[part[few], None])[:, 0]])
            rows[name] += POOL.map(compare, torch.arange(len(part)).split(32))
    rows = {name: torch.cat(parts, 1).numpy() for name, parts in rows.items()}
    known = dict(np.load(out/'quality.npz')) if (out/'quality.npz').exists() else {}
    np.savez(out/'quality.npz', **known | dict(rows, ends=texts['ends']))
    wide = max(map(len, rows))
    print(f'{"case":{wide}s} {"MB a row":>9s} {"KL":>9s} {"+-":>8s} {"first":>7s} {"loss":>7s}   second halves: KL, first   KL of every text')
    last, later = np.zeros((2, len(following)), bool)
    last[texts['ends']-1] = True                        # no token follows
    for i, end in zip(ids, texts['ends']):
        later[end-len(i)+len(i)//2:end] = True
    for name, (kl, same, loss) in rows.items():
        sizes = stored[name].set.sizes if isinstance(stored[name], Stored) else {}
        blocks = kl[:len(kl)//64*64].reshape(-1, 64).mean(1)                # rows beside each other are not independent
        print(f'{name:{wide}s} {sum(size for part, size in sizes.items() if part[:5] != "draft")/1e6:9.0f} {kl.mean():9.5f} '
              f'{blocks.std()/len(blocks)**.5:8.5f} {same.mean():7.4f} {loss[~last].mean():7.4f}   {kl[later].mean():9.5f} {same[later].mean():7.4f}  ',
              ' '.join(f'{part.mean():.5f}' for part in np.split(kl, texts['ends'][:-1])), flush=True)


def drafts(folder, texts, out, trunk, *wanted):
    torch.set_grad_enabled(False)
    folder, texts, release = Path(folder), np.load(texts), FastRelease(folder)
    ids = [torch.from_numpy(i).long() for i in np.split(texts['ids'], texts['ends'][:-1])]
    name, formats, _ = read(trunk, cases(release.config))
    x = torch.from_numpy(np.load(Path(out)/f'{name}.npy'))

    def choice(x, head):
        return torch.cat([large(part, head).argmax(-1) for part in x.split(512)]).numpy()
    file = Path(out)/'drafts.npz'                       # the choices of the trunk and of every case that is done
    known, trunk = dict(np.load(file)) if file.exists() else {}, f'trunk {name}'
    if trunk not in known:
        known[trunk] = choice(x, head_of(release, formats.of('head')))
        save(file, **known)
    asked = np.concatenate([np.arange(end-len(i), end-release.config.depth) for i, end in zip(ids, texts['ends'])])
    print(f'{len(asked)} rows. By stage: the same first choice as the trunk, and how much more often than in the first case; the same after the right '
          'stages, and the tokens of a step')
    before = None
    for case in wanted:
        name, formats, _ = read(case, {})
        if name not in known:
            model = Fast(Stored(folder, formats, up=Path(out)/'up'), rounded=False)
            head = head_of(release, formats.of('draft.head'), release.config.vocab//2)
            known[name] = np.stack([choice(rows, head) for rows in model.drafts([Sequence(model.c) for _ in ids], ids, x, model.c.depth)])
            save(file, **known)
        same, path = hits(known[name][:, asked], asked, known[trunk], texts['ids'])
        before = same if before is None else before
        more = (same.astype(int)-before)[:, :len(asked)//16*16].reshape(len(same), -1, 16).mean(2)          # rows beside each other go together
        rates, tokens = chain(same, path, np.ones(len(asked), bool))
        print(f'{name}: {same.mean(1).round(4)}, {more.mean(1).round(4)} +- {(more.std(1)/more.shape[1]**.5).round(4)}; {np.round(rates, 4)} {tokens:.3f}',
              flush=True)


if __name__ == '__main__':
    dict(answers=answers, drafts=drafts)[sys.argv[1]](*sys.argv[2:])
