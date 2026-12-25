"""How the weights are stored. config/precision/ has a directory for every model, with a profile for each of its levels of
precision, from "compact" to "high". tools/levels.py says which one suits a machine.

The profiles of the models on nn/ are Formats. The rest of this file is about those of DeepSeek V4.1. They have four sections that
the engine reads, and each can be chosen by itself.

value       The number format of every part of the model.
source      The converted weights that hold the numbers in this format, or "official": packed at start from the
            official weights. These two sections decide what the model answers; the other two never do.
packing     Lossless rearrangements of BFP2 experts: in host RAM and on PCIe, and for the compact homes on a card.
placement   policy: the name of the rules by which the planner (expert_homes.py) decides where every expert lives.
            calibration: which experts a recorded workload used, a file of --save-routes. Null before the first one.
recordings  What tools/weights fits converted weights to: inputs of the experts, of the other matrices and of the draft
            model, each a directory. The engine does not read them.
quality     What the answers are worth, measured on the cards against this engine with the released experts: "kl", and "top1",
            the share of rows with the same first choice. Null before that. The engine does not read it.

A part with one matrix per layer can differ between layers: {"bfp8": [0, 1], "bfp4": "*"} instead of "bfp4", with "*"
for the layers that are not listed. Files are named relative to config/, weights relative to Machine.weights.
"""
from dataclasses import dataclass, field
from fnmatch import fnmatch, fnmatchcase
import json
from pathlib import Path

import numpy as np

# Block floating point: 16 neighbours share an exponent, and each keeps so many bits.
BITS = {'bfp2': 2, 'bfp4': 4, 'bfp8': 8}
OFFICIAL = 'official'

# The parts of a model and the formats that they can have: the engine has programs for them in every step.
LAYERED = {'attention.q_a': ('bfp8',),          # stored with the key/value matrix, which has the same input
           'attention.q_b': ('bfp4', 'bfp8'),
           'attention.output_a': ('bfp4', 'bfp8'),
           'attention.output_b': ('bfp4', 'bfp8'),
           'shared.gate': ('bfp4',),
           'shared.up': ('bfp4',),
           'shared.down': ('bfp4',),
           'ngram': ('bfp8',)}
SINGLE = {'head': ('bfp8',),
          'draft.attention': ('bfp4',),
          'draft.shared': ('bfp4',),
          'draft.head': ('bfp4',),              # the draft's own copy of the head, and its Markov head
          'draft.main': ('bfp8',),              # projection of the residual streams that the draft taps
          'draft.seed': ('bfp8',),              # key/value projection that fills the draft's windows with verified rows
          'draft.experts': ('bfp2',)}
FORMATS = {**LAYERED, **SINGLE, 'experts': ('bfp2', 'bfp4', '*.npz')}       # a file with one of the two for every expert
PACKINGS = {'host': ('t1792-i',), 'card': ('t1792-i', 'tb1920')}
# Where the chunked prefill reads fewer.
PREFILL = {'attention.output_b': ('bfp4',)}     # chunk_attention.py and chunk_layer_few.py


@dataclass(frozen=True)
class Precision:
    name: str
    value: dict                         # part -> format, or a tuple with one per layer
    source: dict                        # part -> weights, likewise
    packing: dict                       # host, card -> packing; files: the packed experts on disk
    placement: str                      # the policy
    calibration: Path | None            # the file
    recordings: dict                    # experts, dense, draft -> directory, for tools/weights
    quality: dict | None                # kl, top1
    experts: tuple = field(compare=False)           # bits [layer, expert] of gate and up, of down

    def bits(self, part, layer=None):
        return BITS[_of(self.value[part], layer)]

    def origin(self, part, layer=None):
        return _of(self.source[part], layer)

    def against_prefill(self):
        """Why the chunked prefill cannot read this profile."""
        return _refused(self.value, PREFILL, 'with the chunked prefill it must be')


@dataclass(frozen=True)
class Formats:
    """The formats of a model on nn/. tools/convert makes a set of weights for them, which the engine then uses."""
    name: str                           # also of the set: <Machine.weights>/<model>/<name>/
    value: dict                         # pattern -> format: the first one that fits the name of a matrix counts, * is any text
    quality: dict | None                # as above
    gb: dict | None = None              # what a set takes in memory, in 1e9 bytes: `cards`, that all cards have between them, and `experts`, that can live in
                                        # the RAM of the hosts instead (nn/tiers.py). nets.require() adds it up. tests/test_precision.py has it from the sets
    definition: int = 1                 # counted up when the level comes to stand for other weights: sets of before are refused (nn/weights.py)
    STORED = 'bfp2', 'bfp2_t', 'bfp4', 'bfp8', 'bf16', 'fp32', 'mxfp4'

    def of(self, tensor):
        """The format of a matrix in the set, or of something else that the model stores, such as 'kv'."""
        for pattern, name in self.value.items():
            if fnmatchcase(tensor, pattern):
                return name
        raise ValueError(f'precision {self.name} does not say how to store {tensor}')


def _of(choice, layer):
    return choice if isinstance(choice, str) else choice[layer]


def _refused(value, table, must):
    """Every part in a format that `table` does not have for it: the part, the format and its layers, and what can be."""
    reasons = []
    for part, formats in table.items():
        choice, layers = value[part], {}
        for layer, name in enumerate([choice] if isinstance(choice, str) else choice):
            layers.setdefault(name, []).append(layer)
        for name, at in layers.items():
            if not any(fnmatch(name, f) for f in formats):
                where = '' if isinstance(choice, str) else f' in layer{"s"*(len(at) > 1)} {", ".join(map(str, at))}'
                reasons.append(f'{part} is {name}{where}: {must} {" or ".join(formats)}')
    return reasons


def _layers(choice, depth):
    """One name per layer, or None if the choice does not name exactly one."""
    listed = [l for layers in choice.values() if layers != '*' for l in layers]
    rest = [l for l in range(depth) if l not in listed]
    pairs = sorted((l, name) for name, layers in choice.items() for l in (rest if layers == '*' else layers))
    return tuple(name for _, name in pairs) if [l for l, _ in pairs] == list(range(depth)) else None


def load(path, model):
    """Read a profile and check all that can be checked without the weights."""
    path = Path(path)

    def need(ok, text):
        if not ok:
            raise ValueError(f'precision {path.stem}: {text}')

    need(path.is_file(), f'{path} does not exist')
    profile = json.loads(path.read_text())
    need(profile['quality'] is None or profile['quality'].keys() == {'kl', 'top1'}, 'quality has kl and top1, or is null')
    if 'source' not in profile:
        wrong = {k: v for k, v in profile['value'].items() if v not in Formats.STORED}
        need(not wrong, f'{wrong} are not among the formats {", ".join(Formats.STORED)}')
        level = Formats(path.stem, **profile)
        need(type(level.definition) is int and level.definition >= 1, 'definition is a whole number from 1 on')
        return level
    for section in ('value', 'source'):
        parts = profile[section]
        wrong = sorted(parts.keys() ^ FORMATS.keys())
        need(not wrong, f'{section} has missing or unknown parts: {", ".join(wrong)}')
        for part, choice in parts.items():
            if not isinstance(choice, str):
                parts[part] = _layers(choice, model.depth) if part in LAYERED else None
                need(parts[part], f'{section} of {part} must name one entry'
                                  f'{f" for every layer 0..{model.depth-1}" if part in LAYERED else ""}, not {choice}')
    value = profile['value']
    wrong = _refused(value, FORMATS, 'it must be')
    need(not wrong, '; '.join(wrong))
    for place, names in PACKINGS.items():
        name = profile['packing'][place]
        need(name in names, f'unknown packing {name} for the {place}, there are programs for {", ".join(names)}')

    name, shape = value['experts'], (model.depth, model.moe.experts)
    if name in BITS:
        tables = (np.full(shape, BITS[name]),)*2
    else:
        with np.load(path.parents[2]/name) as z:
            tables = z['gu'], z['dn']
        need(all(t.shape == shape for t in tables),
             f'{name} has tables of shape {[t.shape for t in tables]}, the model has {shape[0]} layers with {shape[1]} experts')
        need(all(np.isin(t, (2, 4)).all() for t in tables), f'{name}: there are programs for experts of 2 or 4 bits')

    place = profile.pop('placement')
    calibration = path.parents[2]/place['calibration'] if place['calibration'] else None
    need(calibration is None or calibration.is_file(), f'{calibration} does not exist')
    return Precision(path.stem, experts=tables, placement=place['policy'], calibration=calibration, **profile)
