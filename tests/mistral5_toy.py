"""The small models that tests/reference/mistral5_toy.py has made with PyTorch, for tests on cards, and steps that feed their texts."""
import os
from pathlib import Path
import unittest

import numpy as np

from rapidtt.nn.rows import Run
from rapidtt.nn.weights import Weights
from rapidtt.spec import MACHINE, model

# Where they were made, or on a host with cards beside the weights of the released models
FOLDER = Path(os.environ.get('RAPIDTT_MISTRAL5_TOY') or next((p for p in [Path(__file__).resolve().parents[1]/'build/mistral5-toy'] if p.exists()),
                                                             MACHINE.weights/'mistral-5-toy'))
# As an engine makes them: the rows of the program, and for every run its slot, the text, the first row, so many rows of the text, and rows
# with other tokens behind them, which the next step of the slot takes back.
STEPS = [(32, [(0, 0, 0, 22, 3)]),
         (8, [(0, 0, 22, 2, 1), (2, 1, 0, 4, 1)]),
         (1, [(2, 1, 4, 1, 0)]),
         (32, [(2, 1, 5, 9, 4), (1, 2, 0, 1, 0), (0, 0, 24, 17, 0)]),
         (8, [(0, 0, 41, 1, 7)]),
         (32, [(0, 0, 42, 32, 0)]),                                         # beyond the 64 positions of the sparse attention
         (8, [(1, 0, 0, 3, 0), (2, 1, 14, 1, 1), (0, 0, 74, 1, 2)]),        # another text in slot 1
         (1, [(0, 0, 75, 1, 0)]),
         (16, [(1, 0, 3, 9, 1), (0, 0, 76, 2, 2)]),
         (8, [(1, 0, 12, 5, 0), (0, 0, 78, 1, 0)])]


def steps(ends, ids=None, positions=1 << 30):
    """Of texts one behind the other, which end at `ends`: (rows of the program, its runs, for each of their rows its number, -1 for one that is
    taken back). ids: the tokens. positions: no text goes further."""
    begin = [0, *ends]
    for most, runs in STEPS:
        made, rows = [], []
        for slot, text, first, right, wrong in runs:
            right = min(right, positions-first)
            if right <= 0:
                continue
            at = [*range(begin[text]+first, begin[text]+first+right), *[-1]*wrong]
            made.append(Run(slot, first, [7 if ids is None or i < 0 else int(ids[i]) for i in at]))
            rows += at
        if made:
            yield most, made, np.array(rows)


class Toy:
    def __init__(self, name):
        folder = FOLDER/name
        if not (folder/'answers.npz').exists():
            raise unittest.SkipTest(f'{folder} is not there: python -m tests.reference.mistral5_toy')
        self.name, self.model, self.weights = name, model.load(folder/'release/params.json'), Weights(folder/'set')
        with np.load(folder/'answers.npz') as f:
            self.answers = dict(f)

    def steps(self, positions=1 << 30):
        return steps(self.answers['ends'].tolist(), self.answers['ids'], positions)


def among(top, words):
    """The likeliest one of the first so many words, from lists [..., k] of the likeliest ones of all words, the best first."""
    return np.take_along_axis(top, (top < words).argmax(-1)[..., None], -1)[..., 0]


def off(got, want):
    """How far two sets of rows are apart: relative to `want`, all together, and in the worst row."""
    d, size = np.square(got-want).sum(-1), np.square(want).sum(-1)
    return float(np.sqrt(d.sum()/size.sum())), float(np.sqrt((d/size).max()))
