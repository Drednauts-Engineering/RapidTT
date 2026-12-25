"""Mistral 5 with a copy of its head in fewer bits, head.few (nn/again.py): the words that the head itself likes best, and the time of steps with the copy and
without.

    tools/sim 2 -m unittest tests.test_mistral5_head.Small
    python3 -B -m tools.measure --passes time --cards 2 --minutes 5 --test tests.test_mistral5_head.Nano           # or 1, or all
    python3 -B -m tools.measure --passes time --cards all --minutes 8 --test tests.test_mistral5_head.Flash"""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.nn.engine import Program
from rapidtt.nn.weights import Weights, pack
from tests import test_mistral5_speed as speed
from tools import measure

KINDS = ('1 row', 1, 1), ('8 sequences', 8, 1), ('8 sequences with 4 rows each', 8, 4)


class Both:
    def same_words(self, texts, widths=(1, 8, 32, 1, 5, 1, 32, 32, 8, 1)):
        """What a step chooses with the copy, against the best one of all logits, which come from the head alone: two sequences with the same text."""
        e, (a, b, *_), same = self.engine, self.sequences, []
        for text in texts:
            a.tokens.clear(), b.tokens.clear()
            for n in widths:
                if len(rows := text[len(a.tokens):][:n]) == n:
                    same += (np.argmax(e.run([a], [rows], True, full=True), 1) == e.run([b], [rows], True)).tolist()
        print(f'{self.name}, {self.mesh.n} cards: with the copy of the head {sum(same)} of {len(same)} rows choose the word that the head likes best', flush=True)
        self.assertGreater(np.mean(same), .998)

    def ranks(self, texts):
        """Why these are the same words. Of the words of a card again() looks at the `many` that the copy likes best, if it does not like them more than `reach` less than the first one of them. So for
        the word that the head likes best: how many of its card the copy likes better, and by how much the first one of these."""
        e, head, s, better, less = self.engine, self.engine.net.head, self.sequences[0], [], []
        for text in texts:
            s.tokens.clear()
            self.fill(s, text, n := min(len(text), e.chunk_rows[0]))
            for i, line in enumerate(self.lines(n)):
                all_ = self.logits(line)[:, :n-32*i]
                with patch.object(e.net, 'head', head.copy):
                    few = self.logits(line)[:, :n-32*i]
                rows = np.arange(all_.shape[1])
                card, word = np.divmod(np.concatenate(all_, -1).argmax(1), all_.shape[2])
                few = few[card, rows]
                its = few[rows, word]
                better.append((few > its[:, None]).sum(1)), less.append(few.max(1)-its)
        better, less = np.concatenate(better), np.concatenate(less)
        print(f'{self.name}, {self.mesh.n} cards: of {len(better)} rows the copy likes the word that the head likes best most among those of its card in {(better == 0).sum()}. In the others it is up to '
              f'number {better.max()+1} there, and up to {less.max():.2f} less than the first one (99.9 %: {np.quantile(less, .999):.2f}). again() looks at {head.many}, up to {head.reach} less. Not among these: '
              f'{((better >= head.many) | (less > head.reach)).sum()}. Rows by how many are better: {np.bincount(np.minimum(better, 16)).tolist()}', flush=True)
        self.assertTrue(((better < head.many) & (less <= head.reach)).all())


class Small(Both, speed.Speed):
    def test_nano(self):
        toy, folder = speed.Toy('nano'), Path(self.enterContext(tempfile.TemporaryDirectory()))
        index, head = json.loads((toy.weights.folder/'index.json').read_text()), toy.weights.values('head')
        for file in toy.weights.folder.glob('*.bin'):
            (folder/file.name).symlink_to(file.resolve())
        pack(head, 'bfp4').tofile(folder/'head-few.bin')
        index['tensors']['head.few'] = dict(shape=list(head.shape), format='bfp4', file='head-few', offset=0)
        (folder/'index.json').write_text(json.dumps(index))
        self.make('nano', toy.model, Weights(folder), 64 << 20, 1 << 16, 128, chunks=(64*speed.count(),))
        self.assertIsNotNone(self.engine.net.head.copy)
        texts = [toy.answers['ids'][at:][:128].tolist() for at in (0, 60)]
        self.same_words(texts)
        self.ranks(texts)


class Nano(Both, speed.Nano):
    locals().update({name: None for name in dir(speed.Nano) if name.startswith('test_')})

    def test_both(self):
        self.start()
        e, texts = self.engine, self.corpus(speed.FRESH)[1]
        if not e.net.head.copy:
            self.skipTest('the set has no head.few')
        self.same_words(texts)

        def times(kind):
            for name, some, rows in KINDS:
                measure.step(self.mesh, f'{self.name}, {name}, {kind}', self.along(texts[:some], rows=rows))
        times('with the copy')
        fresh = {(n, 'ids'): Program(self.mesh, e.programs[n, 'ids'].run) for n in e.widths}        # what was recorded before is not used any more
        with patch.object(e.net.head, 'copy', None):
            for work in Program.compile, Program.record:
                for (n, _), p in fresh.items():
                    e._send_words(n, n)
                    work(p)
        e.programs.update(fresh)
        times('the head alone')


class Flash(Both, speed.Flash):
    """On four cards, where the experts live in the RAM of the hosts"""
    locals().update({name: None for name in dir(speed.Flash) if name.startswith('test_')})

    def test_words(self):
        self.start(**self.FLOW)
        if not self.engine.net.head.copy:
            self.skipTest('the set has no head.few')
        texts = self.corpus(speed.FRESH)[1]
        self.same_words(texts)
        self.ranks(texts)
        self.flow_of(('1 row', 1, 1, 64), ('8 sequences', 8, 1, 64))


if __name__ == '__main__':
    unittest.main()
