"""Rounds the experts of Qwen4-35B-A3B to 4 bits for the inputs that they get from texts (tools/convert/fit.py).

    python -m tests.reference.qwen4_moments inputs RELEASE TEXTS OUT STATE      what the experts of every layer read: OUT/x-LL.npy, in BF16, and the second
                                                                                moment of what the head reads: OUT/head.npy
    python -m tests.reference.qwen4_moments fit RELEASE OUT,... SET [LAYERS [BESIDE]]       the experts of these layers (0-39), for all texts in these directories
                                                                                together. BESIDE: the directory of the set `standard`, or only its index.json: then
                                                                                SET has all others from there, as with --beside of tools/convert

TEXTS is a JSON file with `seqs`, lists of tokens. They all go through a layer of the reference (qwen4.py, without any rounding) before any goes through the next one,
in groups of about ROWS rows, each in one of OMP_NUM_THREADS processes. A process takes 0.7 GB, and a layer 170 s of a core for 100,000 rows. The streams are in STATE,
a directory on a fast disk, 64 KB a row: the same command goes on behind the last complete layer. No cards are needed. fit takes 230 s of a core for a layer, and 0.3 GB
for each process.

An expert is rounded for the rows that choose it, and for those that nearly do: for which it is one of the MOST best, or if these are few the LEAST rows that
like it best. A row counts as much as what the expert adds there: the square of the weight that it has or would have. `up` has 2,048 inputs, as many as many experts
have rows, so it also gets the rows of all others, as if there were SHARED of them. `down` is rounded for what the rounded `up` gives. More rows than UP and DOWN,
those that count most, change little.

What it is worth, on texts that were not used (12/24; the error of what an expert adds, that to the nearest is 1): in the layers 1 and 2 for 104,000 rows of conversations
.51 to .54 in other conversations and .71 to .78 in manuals, code and other plain texts, with 103,000 rows of those .51 to .54 and .46 to .54. So the kind of the texts
counts, and more of them hardly. In the later layers it is worth less: .69 in layer 20, of which `up` has .32 (.54 to the nearest) and `down` .37 (.47). The inputs of
`down` know nothing of each other there, so nothing can make up for its errors.
"""
import json
import os
from pathlib import Path
import sys
import time

if __name__ == '__main__':          # before NumPy is there, for fit.py
    os.environ.setdefault('OPENBLAS_CORETYPE', 'Haswell')
import numpy as np

from rapidtt.spec import CONFIG, precision
from rapidtt.spec.model import LinearAttention, load
from tests import qwen4_reference as parts
from tools.convert import processes as workers, tiles, turned
from tools.weights import ldlq
from tools.convert.fit import Fit
from tools.convert.release import Release, Set, fp32

from . import qwen4
from .qwen4 import Exact, Model, Sequence, cuts_of, shapes

ROWS = 6144
MOST, LEAST, SHARED, UP, DOWN = 16, 2048, 2048, 4096, 8192              # see above
DAMP = .3, 1.                               # of `up` and `down`
LIMIT = 1800                                # seconds that the processes may take for a layer, and a hundredth of a second for every row


def processes(begin, *given):
    """A Pool of OMP_NUM_THREADS processes with one thread each: threads of one Python would wait for each other. Each makes begin(*given) for itself, and
    finish() has them work on it."""
    return workers.pool(int(os.environ.get('OMP_NUM_THREADS', 6)), _alone, begin, given)


def _alone(begin, given):
    global MINE
    qwen4.THREADS, parts.THREADS = 1, 1
    os.environ['OMP_NUM_THREADS'] = '1'                 # before tiles.workers() is made
    ldlq._blas('openblas_set_num_threads')(1)
    MINE = begin(*given)


def finish(pool, work, tasks, chunk, rows, what):
    return workers.wait(pool.map_async(work, tasks, chunk).get, LIMIT+rows/100, what)


def _itself(x):
    return x


def _read(task):
    MINE.layer(*task)


def _head(group):
    return MINE.head(group)


def _fit(expert):
    return MINE.fit(expert)


class Reader:
    """The texts, and how a group of them goes through a layer."""
    def __init__(self, release, texts, out, state, spec=None):
        class Seen(Model):
            rows = None

            def experts(self, name, s, x):
                bits = np.ascontiguousarray(x, 'f').view('<u4')
                np.load(out/'x.npy', 'r+')[self.rows] = (bits+0x7fff+(bits >> 16 & 1)) >> 16
                return super().experts(name, s, x)
        self.model, self.texts, self.state, self.ends = Seen(Exact(Release(release)), spec), texts, state, np.cumsum([len(t) for t in texts])

    def groups(self):
        """The numbers of the texts of each."""
        out, rows = [[]], 0
        for i, text in enumerate(self.texts):
            if rows+len(text) > ROWS and rows:
                out, rows = [*out, []], 0
            out[-1].append(i)
            rows += len(text)
        return out

    def layer(self, l, group):
        model, some = self.model, [self.texts[i] for i in group]
        cuts, rows = cuts_of(some), slice(int(self.ends[group[0]])-len(some[0]), int(self.ends[group[-1]]))
        h, model.rows = np.array(np.load(self.state/f'h-{l % 2}.npy', 'r')[rows]), rows
        if model.spec.layers[l].ngram:
            h = h+model.ngrams(l, h, cuts, [Sequence(model) for _ in some], some)
        fresh = parts.fresh_delta if isinstance(model.spec.layers[l].mixer, LinearAttention) else parts.fresh_lookup
        h = model.layer(f'layers.{l}', model.shapes[l], h, cuts, [fresh(model.shapes[l][0], 'f') for _ in some])
        np.load(self.state/f'h-{(l+1) % 2}.npy', 'r+')[rows] = h


    def head(self, group):
        """The second moment of what the head reads behind these texts"""
        rows, l = slice(int(self.ends[group[0]])-len(self.texts[group[0]]), int(self.ends[group[-1]])), len(self.model.spec.layers)
        return turned.second(self.model.read(np.array(np.load(self.state/f'h-{l % 2}.npy', 'r')[rows])))


def inputs(release, texts, out, state, spec=None):
    """spec: of a model that is not the official one, as in tests."""
    out, state, texts = Path(out), Path(state), json.loads(Path(texts).read_text())
    for folder in out, state:
        folder.mkdir(parents=True, exist_ok=True)
    (out/'about.json').write_text(json.dumps(dict(names=texts['names'], sizes=[len(t) for t in texts['seqs']])))
    texts, at, make = [np.array(t) for t in texts['seqs']], state/'layer', np.lib.format.open_memmap
    reader = Reader(release, texts, out, state, spec)
    spec, rows = reader.model.spec, int(reader.ends[-1])
    if not at.exists():
        for i in range(2):
            h = make(state/f'h-{i}.npy', 'w+', '<f4', (rows, spec.hc.streams, spec.hidden))
            if not i:
                h[:] = reader.model.w('embed')[np.concatenate(texts)][:, None]
        at.write_text('0')
    with processes(Reader, release, texts, out, state, spec) as pool:
        for l in range(int(at.read_text()), len(spec.layers)):
            start = time.monotonic()
            make(out/'x.npy', 'w+', '<u2', (rows, spec.hidden))
            finish(pool, _read, [(l, group) for group in reader.groups()], 1, rows, f'calibration: what the experts of layer {l} get')
            os.replace(out/'x.npy', out/f'x-{l:02d}.npy')
            at.write_text(str(l+1))
            print(f'{time.monotonic()-start:4.0f} s  layer {l}', flush=True)
        np.save(out/'head.npy', sum(finish(pool, _head, reader.groups(), 1, rows, 'calibration: what the head gets')).astype('f'))


def second(x):
    return x.T @ x


class Layer:
    """What the experts of a layer get, and the experts."""
    def __init__(self, weights, s, l, files):
        """files: arrays [rows, hidden] in BF16, on the disk, as np.load() maps them. weights: Exact of a release."""
        self.w, self.s, self.name, self.files, self.ends = weights, s, f'layers.{l}', files, np.cumsum([0, *map(len, files)])
        router, logits, self.whole = weights(f'layers.{l}.moe.router')[:, :s.experts], [], 0
        for x in files:
            for i in range(0, len(x), 4*ROWS):
                some = fp32(np.array(x[i:i+4*ROWS]))
                logits.append(some @ router)
                self.whole = self.whole+second(some)
        logits = np.concatenate(logits)
        self.whole /= len(logits)
        logits -= logits.max(1, keepdims=True)
        best = -np.partition(-logits, (s.chosen-1, MOST-1), 1)
        self.count = {most: (logits >= best[:, most-1:most]).sum(0) for most in (s.chosen, MOST)}
        self.weight = np.exp(logits)/np.exp(best[:, :s.chosen]).sum(1, keepdims=True)

    # For a process of processes(): it opens the release and the files itself, and what was summed up over all rows it gets
    def store(self, path):
        """The weights of all rows go there, for the processes to map: they grow with the rows."""
        np.save(path, self.weight)
        self.stored = Path(path)

    def __getstate__(self):
        kept = {k: v for k, v in self.__dict__.items() if k not in ('w', 'files', 'weight')}
        return kept|dict(release=self.w.tensors.r.folder, paths=[x.filename for x in self.files])

    def __setstate__(self, state):
        release, paths = state.pop('release'), state.pop('paths')
        self.__dict__.update(state)
        self.w, self.files = Exact(Release(release)), [np.load(p, 'r') for p in paths]
        self.weight = np.load(self.stored, 'r')

    def rows(self, e, most=0):
        """The rows that count for this expert, those first that like it best, and its weight in each. most: only those for which it is one of so many."""
        n = self.count[most][e] if most else max(self.count[MOST][e], LEAST)
        r = np.argsort(-self.weight[:, e], kind='stable')[:n]
        return r, self.weight[r, e, None]

    def x(self, rows):
        out = np.empty((len(rows), self.s.hidden), '<u2')
        for x, first, end in zip(self.files, self.ends, self.ends[1:]):
            mine = (first <= rows) & (rows < end)
            out[mine] = x[rows[mine]-first]
        return fp32(out)

    def matrix(self, which, e):
        return np.ascontiguousarray(fp32(self.w.expert(f'{self.name}.experts.{which}', e)))

    def inner(self, x, up):
        p = x @ up
        return parts.silu(p[:, :self.s.inner])*p[:, self.s.inner:]

    def fit(self, e):
        """The tiles of `up` and `down` of an expert."""
        r, w = self.rows(e)
        up, down, x, v = self.matrix('up', e), self.matrix('down', e), self.x(r[:DOWN]), w[:UP]
        u = Fit(second(x[:UP]*v)*(len(v)/max(np.square(v).sum(), 1e-9))+SHARED*self.whole, DAMP[0])(up, 'bfp4')
        return u, Fit(second(self.inner(x, tiles.unpack(u, 'bfp4', up.shape))*w[:DOWN]), DAMP[1])(down, 'bfp4')


def rounded(weights, s, l, folders):
    """The tiles of up and down of all experts of layer l, rounded for what the folders of inputs() have. s: the shape of the experts."""
    layer, stored = Layer(weights, s, l, [np.load(Path(f)/f'x-{l:02d}.npy', 'r') for f in folders]), Path(folders[0])/'weight.npy'
    layer.store(stored)
    try:
        with processes(_itself, layer) as pool:
            up, down = (np.concatenate(t) for t in zip(*finish(pool, _fit, range(s.experts), 4, int(layer.ends[-1]),
                                                               f'rounding the experts of layer {l}')))
    finally:
        stored.unlink(missing_ok=True)
    return up, down


def fit(release, folders, made, layers=None, beside=None):
    folders, weights = [Path(f) for f in folders.split(',')], Exact(Release(release))
    spec = Model(weights).spec
    first, _, last = (layers or f'0-{len(spec.layers)-1}').partition('-')
    there = [l for l in range(int(first), int(last or first)+1) if all((f/f'x-{l:02d}.npy').exists() for f in folders)]
    about = [json.loads((f/'about.json').read_text()) for f in folders]
    set_ = Set(made, dict(model='qwen4-35b-a3b', level='standard', rounding='fitted', layers=there, moments=dict(
        rows=[sum(a['sizes']) for a in about], kinds=sorted({name for a in about for name in a['names']}), most=MOST, least=LEAST, shared=SHARED, up=UP, down=DOWN,
        damping=DAMP)), beside and Path(beside), precision.load(CONFIG/'precision/qwen4-35b-a3b/standard.json', None).definition)
    for l in there:
        start, s = time.monotonic(), shapes(spec, spec.layers[l])[1]
        up, down = rounded(weights, s, l, folders)
        for which, x, shape in ('up', up, (s.experts*s.hidden, 2*s.inner)), ('down', down, (s.experts*s.inner, s.hidden)):
            set_.add_tiles(f'layers.{l}.experts.{which}', x, shape, 'bfp4', f'layer-{l:02d}-experts')
        print(f'{time.monotonic()-start:4.0f} s  layer {l}', flush=True)
    for name, t in set_.there.items():
        if name not in set_.index['tensors']:
            set_.has(name, t['shape'], t['format'])
    set_.close()


if __name__ == '__main__':
    dict(inputs=inputs, fit=fit)[sys.argv[1]](*sys.argv[2:])
