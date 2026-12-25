"""How often every inner value of the experts of Mistral 5 is not 0, by the release: python -m tests.reference.mistral5_often RELEASE OUT TEXTS.json [--tokens 200]

relu makes most of them zero, for every row other ones. TEXTS.json has lists of tokens under `seqs`; of each the first `tokens` are read. OUT gets a file for every block with experts,
counts-BB.npz: on [experts, inner], in how many of the rows that chose the expert the inner value was not 0 and its column of w2 is not all zeros; rows [experts]: these rows. And
counts-draft.npz for the draft block, of all its proposals together. What tools/convert/often.py makes of it goes beside the weights. For Flash 9,000 rows take 20 minutes and 4 GB. A
run that was stopped goes on behind its last block."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from . import mistral5_fast as fast
from .mistral5 import Sequence


class Counting(fast.Fast):
    seen = None

    def experts(self, prefix, latent, ids, share):
        sums, k = torch.zeros_like(latent), ids.shape[1]
        order, count = ids.flatten().argsort(stable=True), torch.bincount(ids.flatten(), minlength=self.c.experts).tolist()
        self.seen = self.seen or dict(on=np.zeros((self.c.experts, self.c.inner), np.uint16), rows=np.zeros(self.c.experts, np.uint32))        # the proposals add up
        self.seen['rows'] += np.array(count, np.uint32)

        def one(job):
            e, places = job
            rows, (w1, w2) = places//k, self.w.expert(prefix, e)
            h = self.relu2(self.keep(self.given(prefix+'experts.up', latent[rows]) @ w1.T))
            self.seen['on'][e] = np.minimum(self.seen['on'][e]+((h > 0) & (w2 != 0).any(0)).sum(0).numpy(), 65535)
            return rows, self.keep(self.given(prefix+'experts.down', h) @ w2.T)*share.flatten()[places, None]
        for rows, y in fast.POOL.map(one, [(e, places) for e, places in enumerate(order.split(count)) if len(places)]):
            sums.index_add_(0, rows, y)
        return self.keep(sums)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('release', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('texts', type=Path)
    p.add_argument('--tokens', type=int, default=200)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    ids, start = [torch.tensor(t[:a.tokens]).long() for t in json.loads(a.texts.read_text())['seqs']], time.time()

    def note(name, value):
        if name.startswith('streams.'):
            block, model.seen, seen = int(name.split('.')[1]), None, model.seen
            if seen:
                np.savez_compressed(a.out/f'counts-{block:02d}.npz', **seen)
            print(f'{time.time()-start:5.0f} s  block {block}', flush=True)
    model = Counting(fast.FastRelease(a.release), rounded=False, note=note)
    print(sum(map(len, ids)), 'rows of', len(ids), 'texts', flush=True)
    sequences = [Sequence(model.c) for _ in ids]
    model.drafts(sequences, ids, model(sequences, ids, a.out/'unfinished.npz'), model.c.depth)
    np.savez_compressed(a.out/'counts-draft.npz', **model.seen)
    print(f'{time.time()-start:5.0f} s  the draft block', flush=True)
    (a.out/'unfinished.npz').unlink()


if __name__ == '__main__':
    main()
