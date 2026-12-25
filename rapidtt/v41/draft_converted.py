"""The converted weights of the draft model: pages that were rounded with calibration data (LDLQ), ready to pin.

The precision profile names their manifest, config/draft_converted.json: a directory below Machine.weights, and the size and
SHA-256 of every file in it. store.json is the index of the others:
  layers   Gate, Up and Down of each routed expert of a layer
  dense    the matrices of attention (Q_a with KV behind it, Q_b times the norm of the queries, O_a, O_b), the shared expert,
           the draft's own copy of the head, and the Markov head
Only the projections that the target's graphs read, draft.main and draft.seed, are packed from the official weights.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from ..spec import MACHINE, MODEL, PRECISION
from ..spec.precision import OFFICIAL

CONFIG = Path(__file__).resolve().parents[2] / 'config'


def load(precision):
    """The manifest that a profile names: {store: Place, files: {name: [bytes, SHA-256]}}."""
    named = {precision.origin('draft.'+part) for part in ('attention', 'shared', 'head', 'experts')}
    if len(named) != 1 or OFFICIAL in named or {precision.origin('draft.'+part) for part in ('main', 'seed')} != {OFFICIAL}:
        raise ValueError(f'precision {precision.name}: attention, shared, head and experts of the draft model come from one '
                         'converted set, main and seed from the official weights')
    name, = named
    manifest = json.loads((CONFIG/name).read_text())
    if set(manifest) != {'store', 'files'} or 'store.json' not in manifest['files']:
        raise ValueError(f'precision {precision.name}: a manifest of the draft has a store and its files, store.json among them')
    return dict(manifest, store=MACHINE.place(manifest['store'], f'"store" of config/{name}'))


SETTINGS = load(PRECISION)


class Store:
    """Every file is authenticated before a page is read."""
    def __init__(self, settings=None):
        settings = SETTINGS if settings is None else settings
        self.place, self.files = settings['store'], settings['files']
        for name, (size, digest) in sorted(self.files.items()):
            path = self.place.file(name, size)
            h = hashlib.sha256()
            with path.open('rb') as f:
                for block in iter(lambda: f.read(1 << 24), b''):
                    h.update(block)
            if h.hexdigest() != digest:
                raise ValueError(f'SHA-256 mismatch for {path}')
        self.index = json.loads(self.place.file('store.json').read_text())
        if (self.index.get('version') != 1 or set(self.index['layers']) != set(map(str, range(len(MODEL.draft.layers))))
                or self.index.get('xrot')):
            raise ValueError(f'{self.place} does not hold the experts of the draft, or they expect a rotated input')

    def formats(self, layer):
        """{expert: (bits of Gate and Up, bits of Down)}"""
        return {int(e): (r['gu'], r['dn']) for e, r in self.index['layers'][str(layer)].items()}

    def _read(self, r, what):
        if r['file'] not in self.files:
            raise ValueError(f'the pages of {what} are in a file that the manifest does not name')
        out = []
        for offset, words, pitch in r['words']:
            a = np.fromfile(self.place.file(r['file']), np.uint32, words, offset=4*offset)
            if a.size != words or words % pitch:
                raise ValueError(f'short read of the pages of {what}')
            out.append(a.reshape(-1, pitch))
        return out

    def pages(self, layer, eid):
        """[Gate, Up, Down] of one expert."""
        return self._read(self.index['layers'][str(layer)][str(eid)], f'expert {layer}/{eid}')

    def dense_pages(self, name, bits):
        """A matrix by its name in the release, or 'head'."""
        r = self.index['dense'].get(name)
        if r is None or r['bits'] != bits:
            raise ValueError(f'no {name} in {bits} bits in {self.place}')
        return np.concatenate(self._read(r, name))
