"""What `python3 -m tools.weights` does: which files a part has, whether there is room for them, making and comparing them."""
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache, partial
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import shutil

import numpy as np

from rapidtt.spec import ACTIVE, LAYOUT, MACHINE, MODEL, PRECISION
from rapidtt.spec.precision import OFFICIAL
from rapidtt.v41 import bfp, release_weights
from rapidtt.v41.dense_pages import PARTS
from tools.convert import processes

from .release import RESERVE, Channel, Release, save

CONFIG = Path(__file__).resolve().parents[2]/'config'
LIMIT = 1800                     # seconds for one part: a matrix of the model or draft, or an expert of the draft


@dataclass(frozen=True)
class File:
    name: str                   # below the weights of the machine
    size: int
    parts: tuple                # functions that make its bytes, in order
    sha256: str | None = None   # if a manifest has it

    @property
    def path(self):
        return MACHINE.weights/self.name


class New:
    """A file that gets its name when it is complete."""
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path, self.size, self.digest = path, 0, sha256()
        self.file = path.with_name(path.name+'.part').open('wb')

    def write(self, data):
        data = memoryview(data).cast('B')
        self.file.write(data)
        self.digest.update(data)
        self.size += len(data)

    def close(self, size=None, digest=None):
        """The SHA-256. Whatever is given must be right."""
        with self.file:
            self.file.flush()
            os.fsync(self.file.fileno())
        if size not in (None, self.size) or digest not in (None, self.digest.hexdigest()):
            raise ValueError(f'{self.path} came out different: {self.size} bytes, SHA-256 {self.digest.hexdigest()}')
        os.rename(self.file.name, self.path)
        return self.digest.hexdigest()


def recorded(kind):
    return MACHINE.place(PRECISION.recordings[kind], f'recordings.{kind} of precision {PRECISION.name}')


def manifest(name):
    path = CONFIG/name
    return json.loads(path.read_text()) if path.is_file() else {}


# The release itself -----------------------------------------------------------------------------------------------------
def archive(source, members):
    out = io.BytesIO()
    np.savez(out, **{m: source.tensor(m) for m in members})
    return out.getbuffer()


def ngram_rows(source, first, last):
    """Rows of the n-gram table with their scales, in whole pages. The tables of the layers follow each other."""
    rows, start = [], 0
    for layer in MODEL.ngram_layers:
        stop = start+MODEL.layers[layer].ngram.table
        a, b = max(first, start)-start, min(last, stop)-start
        if a < b:
            rows.append(np.concatenate([source.tensor(f'layers.{layer}.engram.embed.{n}', a, b) for n in ('weight', 'scale')], 1))
        start = stop
    pages = np.zeros((release_weights.table_bytes(last-first)//release_weights.PAGE, release_weights.PAGE), np.uint8)
    body = np.zeros((len(pages)*release_weights.ROWS_PER_PAGE, release_weights.ROW_BYTES), np.uint8)
    body[:last-first] = np.concatenate(rows)
    pages[:, :release_weights.ROWS_PER_PAGE*release_weights.ROW_BYTES] = body.reshape(len(pages), -1)
    return pages


def official_files(rank, source):
    cfg = manifest('official.json')
    where = lambda e: f'{cfg["directory"]}/{e["file"]}'
    here = lambda e: LAYOUT.ranks == 1 or rank in e['hosts']            # the only host reads all, as in official.Store.require
    for e in cfg['archives'].values():
        if here(e):
            yield File(where(e), e['size'], (partial(archive, source, e['members']),), e['sha256'])
    for e in cfg['draft']:
        if here(e):
            yield File(where(e), e['size'], (lambda name=Path(e['file']).name: source.file(name),), e['sha256'])
    e = cfg['engram_table']
    if here(e):
        step = release_weights.ROWS_PER_PAGE << 16
        yield File(where(e), release_weights.table_bytes(e['rows']), tuple(
            partial(ngram_rows, source, r, min(r+step, e['rows'])) for r in range(0, e['rows'], step)), e['sha256'])


# Beside the experts -----------------------------------------------------------------------------------------------------
@cache
def _store():
    return release_weights.Store()


def _dense(grams, layer, role, bits):
    from . import dense
    return dense.pages(_store(), grams, layer, role, bits)


def dense_files(rank, layers, precision):
    from . import dense
    store, grams = release_weights.Store(), recorded('dense')
    for layer in LAYOUT.layers(rank):
        for role, part in PARTS.items():
            if (layer not in layers or role == 'engram' and not MODEL.layers[layer].ngram or
                    role == 'head' and layer != MODEL.depth-1 or precision.origin(part, layer) == OFFICIAL):
                continue
            name, bits = precision.origin(part, layer), precision.bits(part, layer)
            old, key = manifest(name), f'{role}.{bits}'
            shapes = [store.specs[n]['shape'] for n in dense.tensors(layer, role)]
            yield File(f'{old.get("directory", Path(name).stem)}/L{layer:02d}.{key}.bin',
                       sum(n//32*(k//256 | 1) for n, k in shapes)*bfp.page_bytes(bits),
                       (partial(_dense, grams, layer, role, bits),), old.get('layers', {}).get(str(layer), {}).get(key))


def dense_manifests(rank, hashes):
    """[(manifest, its entries)]. hashes: file name -> SHA-256."""
    names = {PRECISION.origin(part, l) for part in PARTS.values() for l in range(MODEL.depth)} - {OFFICIAL}
    for name in sorted(names):
        directory = manifest(name).get('directory', Path(name).stem)
        layers = {str(l): {} for l in LAYOUT.layers(rank)}
        for path, digest in hashes.items():
            folder, _, file = path.rpartition('/')
            if folder == directory:
                layer, role, bits, _ = file.split('.')
                layers[str(int(layer[1:]))][f'{role}.{bits}'] = digest
        yield name, dict(official=manifest('official.json')['revision'], directory=directory, layers=layers)


def draft_files(rank):
    from . import draft
    if rank != LAYOUT.draft_rank:
        return
    names = {PRECISION.origin('draft.'+part) for part in draft.PARTS}
    if len(names) != 1 or OFFICIAL in names:
        raise ValueError(f'precision {PRECISION.name}: {", ".join(draft.PARTS)} of the draft model come from one converted set')
    old = manifest(name := names.pop())
    for file, size, parts in draft.files(release_weights.CONFIG, recorded('draft')):
        yield File(f'{old.get("store", Path(name).stem)}/{file}', size, parts, old.get('files', {}).get(file, (0, None))[1])


def draft_manifests(files, hashes):
    if files:
        yield PRECISION.origin('draft.experts'), dict(store=files[0].name.rpartition('/')[0], files={
            f.name.rpartition('/')[2]: [f.size, hashes[f.name]] for f in files})


# ------------------------------------------------------------------------------------------------------------------------
def _make(part):
    return part()


@contextmanager
def results(files, workers):
    """Compute in parallel but consume in file order, without collecting all the output in RAM. 0: local, as needed."""
    parts = [p for f in files for p in f.parts]
    if not workers or not parts:
        yield map(_make, parts)
        return
    with processes.pool(min(workers, len(parts))) as pool:
        made = pool.imap(_make, parts)
        yield (processes.wait(made.next, LIMIT, f'{f.name} part {i+1}') for f in files for i in range(len(f.parts)))


def room(tell, size, plan, **fields):
    """Say how much would be written. True if it can be, and is to be."""
    free = shutil.disk_usage(MACHINE.weights).free
    tell(**fields, write=size, free=free)
    if size and free-size < RESERVE:
        raise SystemExit(f'{size/1e9:.1f} GB to write, but {MACHINE.weights} has {free/1e9:.1f} GB free and keeps '
                         f'{RESERVE/1e9:.0f}. Nothing was written')
    return size and not plan


def run(part, rank, layers, plan, check):
    here = Path(MACHINE.releases[ACTIVE['model']])
    source = Release(here) if here.is_dir() else Channel()
    layers = range(MODEL.depth) if layers is None else layers
    if part == 'experts':
        from . import experts
        return experts.run(rank, layers, plan, check, source)
    files = list(dict(official=lambda: official_files(rank, source), dense=lambda: dense_files(rank, layers, PRECISION),
                      draft=lambda: draft_files(rank))[part]())
    missing = files if check else [f for f in files if not f.path.exists()]
    for f in files:
        if f.path.exists() and f.path.stat().st_size != f.size:
            raise ValueError(f'{f.path} has {f.path.stat().st_size} bytes instead of {f.size}')
    go = check or room(source.tell, sum(f.size for f in missing), plan, part=part, rank=rank, files=len(missing), of=len(files))
    hashes, other = {}, []
    if go:
        threads = dict(official=0, dense=2, draft=4)[part]          # and memory for one process on each
        with results(missing, threads and max(1, (os.cpu_count() or 1)//threads)) as made:
            for f in missing:
                if check:
                    digest = sha256()
                    for _ in f.parts:
                        digest.update(memoryview(next(made)).cast('B'))
                    if digest.hexdigest() != (release_weights.file_sha256(f.path) if f.path.exists() else f.sha256):
                        other.append(f.name)
                    continue
                new = New(f.path)
                for _ in f.parts:
                    new.write(next(made))
                hashes[f.name] = new.close(f.size, f.sha256 if part == 'official' else None)
                source.tell(file=f.name, bytes=f.size, same=None if f.sha256 is None else hashes[f.name] == f.sha256)
    if check:                               # also if there was nothing to compare
        of = dict(layers=sorted(set(layers) & set(LAYOUT.layers(rank)))) if part == 'dense' else {}
        source.tell(part=part, rank=rank, **of, compared=len(files), same=len(files)-len(other), differ=other)
    if plan or check or part == 'official':
        return
    for f in files:
        hashes.setdefault(f.name, f.sha256 or release_weights.file_sha256(f.path))
    contents = list(dense_manifests(rank, hashes) if part == 'dense' else draft_manifests(files, hashes))
    if isinstance(source, Release):
        source.tell(manifests=save(contents, CONFIG))
    else:
        source.tell(manifests=contents)
