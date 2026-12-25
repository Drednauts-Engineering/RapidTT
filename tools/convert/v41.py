"""One local card, both shards of DeepSeek V4.1, from the release and texts. No weights of another level are needed.
The packed n-gram table, images and other unmodified weights are shared by all levels. Everything else gets a new
name; the engine sees that precision profile only once all the files are there.
"""
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
import shutil

import numpy as np

from rapidtt.v41 import bfp, release_weights, expert_packets, expert_store
from rapidtt.spec import CONFIG, LAYOUT, MODEL, precision
from tools.weights import calibrate, dense, make, release
from tools.weights.forward import LENGTH
from tools.weights.proposals import seeds
from . import resume, tiles, whole

LIMIT = 150000
RAM = 48 << 30


def sizes(level, base, n):
    """Bytes on disk: with TI packets, with every dictionary overflowing, and while making a set."""
    gate, down = level.experts
    card = expert_packets.card_only(gate, down)
    pages = sum(int(((t == b) & card).sum())*count*expert_store.matrix_bytes(role, b) for b in (2, 4)
                for role, t, count in (('gate', gate, 2), ('down', down, 1)))
    for layer in range(MODEL.depth):
        for role, part in make.PARTS.items():
            if role == 'engram' and layer not in MODEL.ngram_layers or role == 'head' and layer != MODEL.depth-1:
                continue
            for name in dense.tensors(layer, role):
                rows, k = base.specs[name]['shape']
                pages += rows//32*(k//256 | 1)*bfp.page_bytes(level.bits(part, layer))
    pages += sum(size for size, _ in make.manifest('draft_converted.json')['files'].values())
    packed = int((~card).sum())
    # Two copies of the residual and pre-mix, three taps, a compressed prefix. Once they are gone the draft uses less.
    working = max(12_000_000_000, n*(8*(MODEL.streams_dim+MODEL.hc.streams)+6*MODEL.hidden+2*MODEL.attention.kv_dim))
    return pages+packed*expert_packets.PACKED, pages+packed*expert_packets.NATIVE, working


def prepare(root, files):
    """Make just the missing official files, in the same layout and with the checksums of tools/weights."""
    for f in files:
        path = root/f.name
        if path.exists():
            if path.stat().st_size != f.size or release_weights.file_sha256(path) != f.sha256:
                raise ValueError(f'invalid existing official weights: {path}')
            continue
        out = make.New(path)
        for part in f.parts:
            out.write(part())
        out.close(f.size, f.sha256)
        print(f'official: made {path}', flush=True)


def profile(name, level, folder, state):
    """The two manifests and, last, their profile. All names in them are relative to the weights or config directory."""
    profile = json.loads((CONFIG/'precision'/name/f'{level}.json').read_text())
    key = folder.name
    matrices, draft = f'v41-{key}-dense.json', f'v41-{key}-draft.json'
    for part in make.PARTS.values():
        profile['source'][part] = matrices
    for part in ('attention', 'shared', 'experts', 'head'):
        profile['source']['draft.'+part] = draft
    profile['source']['experts'] = str(folder/'pages')
    profile['packing']['files'] = str(folder/'packets')
    profile['recordings'] = dict.fromkeys(('experts', 'dense', 'draft'), str(folder/'working'))
    profile['quality'] = None
    return {matrices: dict(directory=str(folder/'dense'), official=state['about']['release'], layers=state['dense']),
            draft: dict(store=str(folder/'draft'), files=state['draft']), f'precision/{name}/{key}.json': profile}


def install(files):
    # bin/rapidtt python reads a temporary copy. Install in the tree the next serve will copy.
    config = CONFIG.with_name('config-out')
    if not config.is_symlink():
        config = CONFIG
    for name, data in files.items():
        path = config/name
        if path.exists():
            if json.loads(path.read_text()) != data:
                raise ValueError(f'{path} already names a different conversion')
        else:
            resume.save(path, data)


def run(name, level, release_dir, root, chunks, digest, plan, args):
    source, base = release.Release(release_dir), release_weights.Store()
    length = np.asarray(list(map(len, chunks)), '<i8')
    seeds(length)
    rows = int(length.sum())
    chosen = CONFIG/'precision'/name/f'{level}.json'
    pf = precision.load(chosen, MODEL)
    about = dict(version=1, model=name, level=level, release=base.revision, rows=rows, tokens=digest,
                 cuts=sha256(length.tobytes()).hexdigest(), profile=sha256(chosen.read_bytes()).hexdigest(),
                 bits=sha256(b''.join(t.tobytes() for t in pf.experts)).hexdigest())
    key = sha256(json.dumps(about, sort_keys=True).encode()).hexdigest()[:12]
    folder = Path(name)/f'{level}-{key}'
    target = root/folder
    journal, index, work = target/'index.part.json', target/'index.json', target/'working'
    state = dict(about=about, dense={}, draft={})
    if index.exists() or journal.exists():
        state = json.loads((index if index.exists() else journal).read_text())
        if state['about'] != about:
            raise ValueError(f'{target} is for different texts, a different release or another level')
    elif target.exists() and any(target.iterdir()):
        raise ValueError(f'{target} is not empty and has no checkpoint')
    files = [f for rank in range(LAYOUT.ranks) for f in make.official_files(rank, source)]
    files = list({f.name: f for f in files}.values())
    existing = sum(f.size for f in files if (root/f.name).is_file() and (root/f.name).stat().st_size == f.size)
    official_bytes = sum(f.size for f in files)
    stored = sum((source.root/file).stat().st_size for file in set(source.files.values()))
    normal, upper, working = sizes(pf, base, rows)
    need = max(0, official_bytes-existing+upper+working-whole.used(target))
    print(f'{name} {level}: {rows:,} tokens -> {target}\n'
          f'release {stored/1e9:.2f} GB; set {(official_bytes+normal)/1e9:.2f} GB (up to {(official_bytes+upper)/1e9:.2f} GB; '
          f'{existing/1e9:.2f} GB shared); temporary {working/1e9:.2f} GB; RAM {RAM >> 30} GiB\n'
          'estimate for 150,000 tokens: 7–10 hours with one card, NVMe and 12 CPU threads', flush=True)
    if not index.exists():
        if (free := whole.room(root)) < need+whole.SPARE:
            raise ValueError(f'not enough disk: {free/1e9:.1f} GB free below {root}, need {(need+whole.SPARE)/1e9:.1f} GB more including reserve')
        if (ram := whole.free_ram()) is not None and ram < RAM:
            raise ValueError(f'not enough RAM: {ram >> 30} GiB free; {RAM >> 30} GiB needed')
        if plan:
            return
        tiles.own_library()
        whole.with_runtime(args)
        if not whole.cards_here() or find_spec('ttnn') is None:
            raise ValueError('calibrating V4.1 needs one local card and the TT-NN runtime')
        work.mkdir(mode=0o700, parents=True, exist_ok=True)

        def save():
            resume.save(journal, state)
        save()
        prepare(root, files)
        # The engine will read relative paths. The local conversion can put the files in --out for another machine.
        cfg = make.manifest('official.json')
        cfg['directory'] = str((root/cfg['directory']).resolve())
        resume.save(work/'official.json', cfg)
        store = release_weights.Store(work/'official.json')
        calibrate.record(store, source, np.concatenate(chunks), length, pf, target, work, state, save)
        calibrate.finish(work/'official.json', target, work, state, save)
        shutil.rmtree(work)
        journal.replace(index)
    if not plan:
        install(profile(name, level, folder, state))
        print(f'weights: {root}; precision: {folder.name} (calibrated here, quality not measured)')
