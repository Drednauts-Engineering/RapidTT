"""Everything that a host needs of a model, from its official release, in one command (python -m tools.convert MODEL[:LEVEL]):

    OUT/LEVEL/          the set, with its draft model, rounded for the second moments of what its matrices multiply where the level has 4 bits
    OUT/ngrams/         the table of the n-grams, if the model has one
    OUT/vision-N/       the encoder of images, if the model has one

OUT is the folder of the model: <weights>/<model> of the machine, if that is here, else build/weights/<model>. It is what a host has in <weights>/<model>/.
Before it starts it says how long it will take and what it needs, and refuses if RAM or disk are not enough. Stopped at any time, the same command
goes on. The texts are not in the set, only their kinds, sizes and hashes (index.json, about).
"""
from hashlib import sha256
from importlib import import_module
from importlib.util import find_spec
from inspect import signature
import json
import os
from pathlib import Path
import shutil

from rapidtt.nn.weights import BITS
from rapidtt.spec import CONFIG, MACHINE

from . import calibration_inputs, texts as reading
from .fit import DAMP, Moments
from .release import Release
from .resume import Resumable

ROOT = Path(__file__).resolve().parents[2]
FORMATS = dict(muse_glimmer='glimmer', qwen4_moe='qwen4', mistral_large5='mistral5')       # ModelSpec.name -> module of rapidtt/formats
SPARE = 2e9                         # bytes of disk that stay free
# What the parts beside a set take, in bytes (docs/build.md)
NGRAMS = dict(qwen4_moe=21.8e9)
VISION = dict(muse_glimmer=2.1e9, qwen4_moe=.5e9, mistral_large5=1.8e9)


def tokenizer(converter, spec, release):
    """The Tokenizer of the model, with the files of its release."""
    if hasattr(converter, 'tokenizer'):
        return converter.tokenizer(release)
    return import_module(f'rapidtt.formats.{FORMATS[spec.name]}').Tokenizer(release.folder)


def cards_here():
    return any(Path('/dev/tenstorrent').glob('[0-9]*'))


def with_runtime(argv):
    """On a host with a card: go on with the Python of the runtime, which has TT-NN, if this one has not."""
    if find_spec('ttnn') is not None or not cards_here() or not (MACHINE.runtime/'env.sh').is_file():
        return
    print(f'there is a card here: going on with the Python of {MACHINE.runtime}', flush=True)
    script = ('tree=$1 runtime=$2 here=$PWD home=$HOME lib=$RAPIDTT_LIB; shift 2; export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$(nproc)}"; '
              'cd "$runtime"; source ./env.sh; export HOME="$home" PYTHONPATH="$tree:$PYTHONPATH"; [ -z "$lib" ] || export RAPIDTT_LIB="$lib"; '
              'cd "$here"; PWD="$runtime" rapid_python -B -m tools.convert "$@"')
    os.execvp('bash', ['bash', '-c', script, 'convert', str(ROOT), str(MACHINE.runtime), *argv])


class Without:
    """Moments, without the matrices whose format is rounded to the nearest."""
    def __init__(self, moments, formats, nearest):
        self.moments, self.formats, self.nearest, self.about = moments, formats, nearest, moments.about
        self.whole = getattr(moments, 'whole', False)

    def __contains__(self, name):
        return name in self.moments and self.formats.of(name) not in self.nearest

    def __getitem__(self, name):
        return self.moments[name]

    def moment(self, name):
        return self.moments.moment(name)


def calibrate(converter, spec, formats, release, cache, texts, card):
    """(moments, more arguments of convert(), more of `about`)"""
    params = signature(converter.calibrate).parameters
    more = dict(model=spec) if 'model' in params else {}
    if card is not None and 'card' in params:
        more['card'] = card
    made = converter.calibrate(release, cache, texts, **more)
    if spec.name == 'mistral_large5':           # it leaves the moments and the Up in 2 bits in the folder, and returns how it made them
        if formats.of('draft.layers.0.mlp.up') == 'bfp2_t':
            return Moments(cache), dict(up=cache), dict(up=made)
        return Moments(cache), {}, {}
    return made, {}, {}


# ---- DeepSeek V4.1 ---------------------------------------------------------------------------------------------------------
def v41(a, args):
    """Unlike an ordinary run of tools/weights this does not start with recordings, or even an engine that can already run."""
    from rapidtt.spec import ACTIVE
    if a.model != ACTIVE['model']:
        raise ValueError(f'for tools/weights select {a.model} in config/active.json first')
    from rapidtt.formats.deepseek_v41 import Tokenizer
    from . import v41 as local
    source = a.release or Path(MACHINE.releases[a.model])
    encoder = Tokenizer(source)
    texts = reading.read(a.texts, reading.renderer(encoder, 'deepseek_v41')) if a.texts else reading.standard()
    chunks, record = calibration_inputs.inputs(texts, lambda s: encoder.encode(s, add_bos=True), local.LENGTH, local.LIMIT)
    if record['rows'] == local.LIMIT:
        print(f'note: using only the first {local.LIMIT:,} tokens')
    if record['rows'] < 50000:
        print('warning: for V4.1 use at least 50,000 tokens (about 500 selections per expert at the median on the reference texts)')
    local.run(a.model, a.level, source, a.out or MACHINE.weights, chunks, record['sha256'], a.plan, args)


# ---- what it takes ---------------------------------------------------------------------------------------------------------
def estimate(spec, level, fitted, rows, card):
    """(seconds, bytes of RAM, bytes of disk for the set, bytes of disk while it runs). The times are from a busy machine of 20 cores: Qwen4 with 8
    threads (a whole run), Glimmer with 4 (single layers)."""
    profile = json.loads((CONFIG/f'precision/{level}.json').read_text())
    size = sum(profile.get('gb', {}).values())*1e9
    if not fitted:
        return 900, 4e9, size, 0.
    if spec.name == 'muse_glimmer':
        h, inner, heads = spec.hidden, spec.layers[0].ffn.inner, spec.layers[0].mixer.heads*spec.layers[0].mixer.head_dim
        moments = 4*(spec.depth*(2*h*h+heads*heads+inner*inner)+h*h)
        rounding = spec.depth*107
        if card:                                # the set in 8 bits first, then the moments on the card: 4 s a layer for 73,000 rows
            return 400+spec.depth*(1+rows*3/73_000)+rounding, 10e9, size, moments+34e9+2*rows*h*2
        return spec.depth*(12+rows*.0096)+rounding, 10e9, size, moments+2*rows*h*4
    if spec.name == 'qwen4_moe':
        each = 2*spec.hidden*spec.depth+2*4*spec.hidden*spec.hc.streams       # inputs of all experts, and the residuals twice
        return spec.depth*(12+rows*.0004)+spec.depth*43+300, 6e9, size, rows*each
    return 4200, 32e9, size, spec.depth*1.2e9


def time_text(seconds):
    return f'{seconds/60:.0f} min' if seconds < 5400 else f'{seconds/3600:.1f} h'


def used(folder):
    """Bytes that are there already."""
    return sum(f.stat().st_size for f in folder.rglob('*') if f.is_file()) if folder.is_dir() else 0


def free_ram():
    try:
        with open('/proc/meminfo') as f:
            return next(int(line.split()[1])*1024 for line in f if line.startswith('MemAvailable:'))
    except (OSError, StopIteration):
        return None


def room(folder):
    while not folder.exists():
        folder = folder.parent
    return shutil.disk_usage(folder).free


# ---- the command -----------------------------------------------------------------------------------------------------------
def default_out(name):
    if MACHINE.weights.is_dir() and os.access(MACHINE.weights, os.W_OK):
        return MACHINE.weights/name
    return ROOT/'build/weights'/name


def run(a, spec, converter, formats, releases):
    """a: the arguments of __main__. releases: {name: Release} in the order of converter.RELEASES."""
    release = next(iter(releases.values()))
    out = a.out or default_out(a.model)
    target = out/a.level
    compact = spec.name == 'mistral_large5' and formats.of('draft.layers.0.mlp.up') == 'bfp2_t'
    if compact and a.nearest:
        raise SystemExit(f'{a.model} {a.level} has the Up of its experts in 2 bits, which only the calibration makes: not with --nearest')
    fitted = not a.nearest and (converter.fits(formats) if hasattr(converter, 'fits') else True)
    if fitted and not hasattr(converter, 'calibrate'):
        raise SystemExit(f'{a.model} has no calibration here yet. --nearest rounds to the nearest, --set-only --moments DIR takes moments that were made '
                         'elsewhere')
    texts, record, rows = None, None, 0
    if fitted and spec.name == 'mistral_large5' and (lacks := [m for m in ('torch', 'tiktoken') if find_spec(m) is None]):
        raise SystemExit(f'the calibration of {a.model} is computed with PyTorch: this Python lacks {" and ".join(lacks)} '
                         f'(pip install torch tiktoken)' + ('' if compact else '. Or --nearest'))
    if fitted:
        encoder = tokenizer(converter, spec, release)
        format = FORMATS[spec.name]
        texts = reading.read(a.texts, reading.renderer(encoder, format)) if a.texts else reading.standard(format)
        cap = 8192 if spec.name == 'mistral_large5' else 1 << 40
        encode = (lambda s: encoder.encode(s, add_bos=True)) if format == 'glimmer' else encoder.encode
        chunks, record = calibration_inputs.inputs(texts, encode, 2048, cap)
        rows = record['rows']
        record = dict(sha256=sha256(json.dumps(texts).encode()).hexdigest(), documents=len(record['documents']),
                      kinds=sorted({d['kind'] for d in record['documents']}))
        print(f'calibration: {record["documents"]} documents, {rows:,} rows (tokens)' + ('' if a.texts else ', the standard ones of this tree'))
        widest = converter.widest(spec) if hasattr(converter, 'widest') else spec.hidden
        if rows == cap:
            print(f'note: the calibration of {a.model} takes the first {cap:,} rows of the texts, and no more')
        if rows < (wanted := min(3*widest, cap)):
            print(f'warning: few rows. The widest matrix that is rounded for them has {widest:,} inputs, and {wanted:,} rows or more are wanted: '
                  f'with fewer its rounding is little better than to the nearest (--texts)')
    elif a.texts:
        print(f'note: {a.model} {a.level} is rounded to the nearest: the texts are not used')
    elif a.nearest:
        print('every value is rounded to the nearest: without --nearest the answers are closer to the official ones, and it takes hours')

    about = dict(model=a.model, level=a.level, formats=formats.value, rounding='nearest', layers=list(range(spec.depth)),
                 releases={name: r.revision for name, r in releases.items()}, **(dict(share=list(a.share)) if a.share else {}),
                 **(dict(texts=record) if record else {}))
    done = (target/'index.json').exists()
    if done:
        there = json.loads((target/'index.json').read_text())['about']
        differ = [k for k in ('model', 'level', 'formats', 'releases', 'share', 'texts') if there.get(k) != json.loads(json.dumps(about.get(k)))]
        if differ:
            raise SystemExit(f'{target} is there, made with other {" and ".join(differ)}. Name another folder with --out, or remove it')

    # what is there to do, and whether there is room for it
    cache = a.cache or out/f'calibration-{record["sha256"][:12]}' if fitted else None
    card = fitted and spec.name == 'muse_glimmer' and not a.cpu and find_spec('ttnn') is not None and cards_here()
    ngrams = hasattr(converter, 'ngrams') and not (out/'ngrams/ngrams.json').exists()
    seen = vision_folder(out, spec)
    seconds, ram, disk, working = estimate(spec, f'{a.model}/{a.level}', fitted, rows, card) if not done else (0, 1e9, 0., 0.)
    disk += NGRAMS.get(spec.name, 0)*ngrams
    if seen and not (seen/'index.json').exists():
        seconds, disk = seconds+(1200 if a.images else 200), disk+VISION.get(spec.name, 0)
    seconds += 600*ngrams
    need = max(disk+working-used(target)-(used(cache) if cache else 0), 0)
    print(f'{a.model} {a.level} -> {out}')
    print(f'about {time_text(seconds)} on a busy machine' + (', the calibration on a card' if card else '') +
          f'; RAM {ram/1e9:.0f} GB; disk {need/1e9:.0f} GB more ({disk/1e9:.0f} GB for the sets' +
          (f', {working/1e9:.0f} GB while it runs' if working else '') + ')')
    if (free := room(out)) < need+SPARE:
        raise SystemExit(f'not enough disk: {free/1e9:.0f} GB free below {out}, and {need/1e9:.0f} GB are needed (--out, --cache)')
    if (free := free_ram()) is not None and free < ram:
        raise SystemExit(f'not enough RAM: {free/1e9:.0f} GB free, and {ram/1e9:.0f} GB are needed')
    if a.plan:
        return
    out.mkdir(parents=True, exist_ok=True)

    if not done:
        convert(a, spec, converter, formats, releases, target, cache, texts, about)
    else:
        print(f'{target} is there already')
    if ngrams:
        folder = out/'ngrams'
        shutil.rmtree(folder, ignore_errors=True)
        converter.ngrams(folder, *releases.values())
    if seen and not (seen/'index.json').exists():
        vision(seen, spec, release, a.images)
    if cache and cache.exists() and not a.keep_calibration:
        shutil.rmtree(cache)
    print(f'done. A host has these folders in <weights>/{a.model}/: {out}', flush=True)


def convert(a, spec, converter, formats, releases, target, cache, texts, about):
    release = next(iter(releases.values()))
    moments, more, extra = {}, {}, {}
    if cache:
        moments, more, extra = calibrate(converter, spec, formats, release, cache, texts, False if a.cpu else None)
        moments = Without(moments, formats, getattr(converter, 'NEAREST', ()))
        about |= extra
    if a.share:
        more['share'] = a.share
    out = Resumable(target, about, formats.definition)
    converter.convert(out, formats, spec, range(spec.depth), moments, *releases.values(), **more)
    if moments:
        out.index['about'] |= dict(rounding='fitted', damping=DAMP, moments=moments.about, nearest=[
            name for name, t in out.index['tensors'].items() if t['format'] in BITS and t['format'] != 'bfp2_t' and name not in moments])
    out.close()


def vision_folder(out, spec):
    if not getattr(spec, 'vision', None):
        return None
    from rapidtt.nn import patches
    return out/f'vision-{patches.ORDER}'


def vision(folder, spec, release, images):
    """The encoder of images, rounded for these images if there are any."""
    from . import vision as encoder
    files = [file for path in images or () for _, file in reading.files(Path(path))]
    if not files:
        print('the encoder of images is rounded to the nearest, in 8 bits. With --images (photos, pages and drawings, 8,000 patches or more) it gets '
              '5 bits where that costs nothing, and takes about a fifth less time', flush=True)
    shutil.rmtree(folder, ignore_errors=True)
    encoder.convert(folder, spec.vision, Release(release.folder), dict(model=release.revision[0], revision=release.revision[1],
                    rounding='ldlq' if files else 'nearest'), files)
