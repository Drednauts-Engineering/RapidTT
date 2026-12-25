"""Converts a model: from the official release, in one command, everything that a host needs of it.

    python -m tools.convert MODEL[:LEVEL] [--texts PATH ... | --nearest] [--images PATH ...] [--out DIR]

MODEL is a name in config/models/, LEVEL one of config/precision/MODEL/ (default: standard). It takes the second moments of what the matrices multiply
from texts, rounds the matrices for them, and writes the set with its draft model, the table of the n-grams and the encoder of images (whole.py). Without
--texts the texts are the standard ones of this tree (standard.jsonl; Mistral 5 takes a little of each). The published sets used other texts, and what
you make differs a little from them. OMP_NUM_THREADS threads work (default: all cores).

--texts: files of text, files of JSON lines ("text", or "messages"), and folders of such files (texts.py). Take what the model will be used for. The
rows (tokens) should be at least three times the inputs of the widest matrix that is rounded for them: 60,000 for muse-glimmer-1.5, 6,000 for
qwen4-35b-a3b. For DeepSeek V4.1 use at least 50,000 rows. With fewer there is a warning. Mistral 5 takes the first 8,192 rows, which should be there.

--nearest: no calibration, every value rounded to the nearest. That takes minutes instead of hours, and the answers are further from the official ones.

One part alone, straight into DIR, without calibration:

    python -m tools.convert MODEL --out DIR --set-only | --layers 0-3 | --moments DIR | --beside DIR
    python -m tools.convert MODEL --out DIR --ngrams

The converter of the model, a module here, lists what is in a set. A host has it in MODEL/LEVEL/ below the weights of the machine.
With --moments the matrices are rounded for the texts that DIR stands for (fit.py), those that it does not have to the nearest.
With --beside only what differs from another level is made: DIR is named like that one, and has the index.json of its set. On the host the others are hard links:
cd MODEL/LEVEL && ln $(cat links) .

deepseek-v4.1-flash-1214[:LEVEL] makes both ranks on one host with one card, in its weights directory (--out overrides it).

For Mistral 5 compact the release calibrates the Up of every expert from texts, in every case. With a part alone, --up-cache DIR keeps this work for
another host, or to go on after stopping; without it the directory is OUT.up.
OMP_NUM_THREADS threads convert. Each needs up to 500 MB besides calibration.
"""
import argparse
from inspect import signature
import os
from pathlib import Path
import sys

if __name__ == '__main__':          # before NumPy is there, whose BLAS takes a CPU that is newer than itself for one without AVX: see fit.py
    os.environ.setdefault('OPENBLAS_CORETYPE', 'Haswell')

from rapidtt.nn.weights import BITS
from rapidtt.spec import CONFIG, MACHINE, model, precision

from . import fit, glimmer, mistral5, qwen4, tiles, whole
from .fit import Moments
from .release import Set

# By ModelSpec.name. A converter has convert(), Release, and in RELEASES the names of the releases that it reads. If hosts can have the
# experts between them, convert() takes a share, and if the model has a table of n-grams there is ngrams()
CONVERTERS = dict(muse_glimmer=glimmer, mistral_large5=mistral5, qwen4_moe=qwen4)


def span(text):
    first, _, last = text.partition('-')
    return range(int(first), int(last or first)+1)


def part(text):
    i, _, n = text.partition('/')
    if not 0 <= int(i) < int(n):
        raise ValueError
    return int(i), int(n)


def main(args=None):
    args = sys.argv[1:] if args is None else list(args)
    p = argparse.ArgumentParser(prog='python -m tools.convert', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('model', metavar='MODEL[:LEVEL]', help=', '.join(sorted(f.stem for f in (CONFIG/'models').glob('*.json'))))
    p.add_argument('--texts', nargs='+', type=Path, metavar='PATH', help='what the set is calibrated with: text, JSON lines, folders')
    p.add_argument('--images', nargs='+', type=Path, metavar='PATH', help='photos, pages and drawings for the encoder of images')
    p.add_argument('--out', type=Path, metavar='DIR', help='default: <weights>/MODEL of the machine if it is here, else build/weights/MODEL')
    p.add_argument('--cache', type=Path, metavar='DIR', help='for the files of the calibration (default: below --out; removed at the end)')
    p.add_argument('--keep-calibration', action='store_true')
    p.add_argument('--plan', action='store_true', help='only say how long it takes and what it needs')
    p.add_argument('--cpu', action='store_true', help='calibrate on the CPU even if there is a card')
    p.add_argument('--level')
    p.add_argument('--nearest', action='store_true', help='no calibration: every value is rounded to the nearest')
    p.add_argument('--set-only', action='store_true', help='the set alone, straight into --out, without calibration')
    p.add_argument('--layers', type=span, metavar='FIRST-LAST', help='only these. What belongs to no layer is always there')
    p.add_argument('--release', type=Path, metavar='DIR', help='where the release is, if not where the machine has it')
    p.add_argument('--moments', type=Path, metavar='DIR', help='second moments of the inputs of matrices')
    p.add_argument('--share', type=part, metavar='I/N', help='of the experts only what the cards of host I of N compute')
    p.add_argument('--beside', type=Path, metavar='DIR', help='another set of this model, with the same share. Only what it does not have in the same format is made')
    p.add_argument('--up-cache', type=Path, metavar='DIR', help='the calibrated Up of all experts of Mistral 5 compact')
    p.add_argument('--ngrams', action='store_true', help='not a set but the table of the n-grams, which all sets share')
    a = p.parse_args(args)
    a.model, _, level = a.model.partition(':')
    if level and a.level not in (None, level):
        p.error(f'--level {a.level}, but the model says {level}')
    a.level = a.level or level or 'standard'
    if not (CONFIG/f'models/{a.model}.json').is_file():
        p.error(f'there is no model {a.model}')
    if not (CONFIG/f'precision/{a.model}/{a.level}.json').is_file():
        p.error(f'{a.model} has no level {a.level}')
    part_alone = a.set_only or a.ngrams or a.layers is not None or a.moments or a.beside
    if a.nearest and a.texts:
        p.error('--nearest takes no texts')
    if part_alone and a.out is None:
        p.error('--out is needed for a part alone')
    if part_alone and (a.texts or a.images or a.cache or a.plan):
        p.error('--texts, --images, --cache and --plan are not for a part alone')
    if a.up_cache and not part_alone:
        p.error('--up-cache is for a part alone: --cache keeps the calibration')
    spec = model.load(CONFIG/f'models/{a.model}.json')
    if spec.name == 'deepseek_v41':
        if part_alone or a.nearest or a.images or a.cache or a.share or a.cpu or a.keep_calibration:
            p.error(f'{a.model} uses one card and keeps only the set: --texts, --plan, --out and --release are available')
        try:
            return whole.v41(a, args)
        except (OSError, ValueError) as error:
            p.error(str(error))
    tiles.own_library()
    if spec.name not in CONVERTERS:
        p.error(f'there is no converter for {a.model}')
    converter, formats = CONVERTERS[spec.name], precision.load(CONFIG/f'precision/{a.model}/{a.level}.json', spec)
    if a.share and 'share' not in signature(converter.convert).parameters or a.ngrams and not hasattr(converter, 'ngrams'):
        p.error(f'{a.model} has no {"n-grams" if a.ngrams else "experts to share"}')
    compact = converter is mistral5 and formats.of('draft.layers.0.mlp.up') == 'bfp2_t'
    if a.up_cache and not compact:
        p.error('--up-cache is for Mistral 5 compact')
    layers = range(spec.depth) if a.layers is None else a.layers
    if layers.stop > spec.depth:
        p.error(f'{a.model} has the layers 0-{spec.depth-1}')
    folders = MACHINE.releases | ({a.model: a.release} if a.release else {})
    for name in (a.model+more for more in converter.RELEASES):
        if not Path(folders[name]).is_dir():
            p.error(f'the release of {name} is not in {folders[name]} (--release, or "releases" of the machine in config/)')
    releases = {name: converter.Release(folders[name]) for name in (a.model+more for more in converter.RELEASES)}
    if not part_alone:
        if spec.name == 'muse_glimmer' and not (a.cpu or a.nearest or a.plan):
            whole.with_runtime(args)
        try:
            return whole.run(a, spec, converter, formats, releases)
        except ValueError as error:
            raise SystemExit(f'tools.convert: {error}') from None
    if a.ngrams:
        return converter.ngrams(a.out, *releases.values())
    moments, share = Moments(a.moments) if a.moments else {}, dict(share=a.share) if a.share else {}
    about = dict(model=a.model, level=a.level, formats=formats.value, rounding='nearest', layers=list(layers),
                 releases={name: r.revision for name, r in releases.items()}, **share)
    if compact:
        if a.out.exists() and not (a.out/'index.part.json').exists():
            p.error(f'{a.out} already exists: --out must be a new directory')
        cache = a.up_cache or a.out.with_name(a.out.name+'.up')
        about['up'] = mistral5.calibrate(releases[a.model], cache)
        about['rounding'] = 'ldlq-up'
        share['up'] = cache
        if not a.moments:
            moments = Moments(cache)
    out = Set(a.out, about, a.beside, formats.definition, resume=compact)
    converter.convert(out, formats, spec, layers, moments, *releases.values(), **share)
    if moments:
        out.index['about'] |= dict(rounding='fitted', damping=fit.DAMP, moments=moments.about, nearest=[
            name for name, t in out.index['tensors'].items() if t['format'] in BITS and t['format'] != 'bfp2_t' and name not in moments and t['file'] in out.files])
    out.close()


if __name__ == '__main__':
    main()
