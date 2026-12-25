"""A text that is written with drafted trees leaves the state and the scores that plain steps leave, to the last bit.

Every tree here has a leaf with the token of the text, in a later row than its own, and wrong tokens in the chain beside it. So each step moves a leaf to its place in the text, as many as
an answer of a thousand tokens has in 100. The texts are longer than the 512 records that a row looks up: every row ranks them, and its own is one of them. One text is in the short index
(2,048 records), the other one behind it.

    bin/rapidtt python -m tests.on_cards tests.test_v41_tree_state                                   # on the cards of config/active.json"""
import json
import unittest

import numpy as np

from rapidtt.spec import ACTIVE
from rapidtt.v41 import draft_tree
from tests import texts
from tests.v41_engine import EngineCase, needs_weights

ROWS, MORE = 8, 120


def tree(text, at, rng):
    """A tree for the step that begins with token `at` of the text, and the row and depth of its right leaf."""
    k, width = int(rng.integers(1, draft_tree.STEPS)), draft_tree.WIDTH
    places = [(r, d) for r in range(k+1, width) for d in range(1, k+2) if d < r and not (r-d) % draft_tree.PAIR]
    row, depth = places[int(rng.integers(len(places)))]
    chain = [text[at+d] if d < depth else (text[at+d]+1+int(rng.integers(1000))) % 100000 for d in range(1, k+1)]
    leaves, dead = {row: (depth, text[at+depth])}, []
    for r in range(k+1, width):
        if r != row:
            same = k-(r-k) % draft_tree.PAIR                    # as draft_tree.build() has them: a row that nobody needs repeats one of the chain
            if same > 0:
                leaves[r] = same, chain[same-1]
            else:
                dead.append(r)
    tokens = chain+[leaves[r][1] if r in leaves else 0 for r in range(k+1, width)]
    comb = draft_tree.Comb(k, tuple(chain), tuple((r, *leaves[r]) for r in sorted(leaves)), tuple(dead), tuple(tokens))
    comb.check()
    return comb, row, depth


@needs_weights('2x2', '1x1', '1x2', '2x1')
class TreeState(EngineCase):
    OPTIONS = '--kv-pool=1m --kv-slots=8 --batch=8'

    def plain(self, seq, ids, end, scores=None):
        """Steps of eight rows up to position end."""
        while len(seq.tokens) < end:
            some = ids[len(seq.tokens):min(len(seq.tokens)+ROWS, end)]
            if scores is None:
                self.model.run([seq], [some], True)
            elif (x := self.logits([seq], [some])) is not None:
                scores.extend(x)

    def trees(self, seq, slot, ids, end, scores):
        """Steps with trees up to about position end: how many leaves have moved."""
        rng, moved = np.random.default_rng(3), 0
        while (at := len(seq.tokens)) < end:
            comb, row, depth = tree(ids, at, rng)
            x = self.logits([seq], [[ids[at], *comb.tokens]], tree=comb)
            if x is not None:
                scores.extend(x[[*range(depth), row]])
            del seq.tokens[at+depth:]
            seq.tokens.append(ids[at+depth])
            self.model.relocate(at+row, at+depth, slot=slot)
            moved += 1
        return moved

    def compare(self, kind, begin):
        ids = texts.ids(kind, ACTIVE['model'])[:begin+MORE+32].tolist()
        ours, slot = self.begin(len(ids))
        self.plain(ours, ids, begin)
        got, want = [], []
        moved = self.trees(ours, slot, ids, begin+MORE, got)
        end = len(ours.tokens)
        theirs, other = self.begin(len(ids))
        self.plain(theirs, ids, begin)
        self.plain(theirs, ids, end, want)
        for seq in ours, theirs:                                # nothing is left behind the text of what the last tree had there
            self.model.run([seq], [ids[end:end+ROWS]], True)
        planes = self.differences(slot, [other], end+ROWS)
        self.end(ours, theirs)
        bad = [begin+i for i, (a, b) in enumerate(zip(got, want, strict=True)) if (a != b).any()]
        self.say('TREES', json.dumps(dict(text=kind, begin=begin, moved=moved, tokens=end-begin, other_scores=bad[:12], how_many=len(bad), planes=dict(list(planes.items())[:6]), of_planes=len(planes))))
        return bad, planes

    def test_right_leaves_leave_what_plain_steps_leave(self):
        for kind, begin in ('english', 1104), ('code', 2304):
            bad, planes = self.compare(kind, begin)
            with self.subTest(text=kind, begin=begin):
                self.assertFalse(bad or planes)


if __name__ == '__main__':
    unittest.main()
