"""Immutable 1214 layer files. Resolved at preload; no per-step role dispatch.

The precision profile chooses the format and the source of every matrix (spec/precision.py): a manifest in config/ with
converted pages, or "official", BFP8 pages that are packed at preload.
qa includes KV. Gate and Up share one descriptor; Down is independent.
"""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import bfp
from ..spec import LAYOUT, MACHINE, MODEL, PRECISION
from ..spec.precision import OFFICIAL

CONFIG = Path(__file__).resolve().parents[2]/'config'
ROLES = {'attn_q_a.weight':'qa','attn_q_b.weight':'qb','attn_output_a.weight':'oa',
         'attn_output_b.weight':'ob','ffn_gate_shexp.weight':'gate','ffn_up_shexp.weight':'up',
         'ffn_down_shexp.weight':'down','engram_kv.weight':'engram','output.weight':'head'}
PARTS = {'qa':'attention.q_a','qb':'attention.q_b','oa':'attention.output_a','ob':'attention.output_b',
         'gate':'shared.gate','up':'shared.up','down':'shared.down','engram':'ngram','head':'head'}


class Store:
    def __init__(self, rank, store):
        self.rank = rank
        # Per source its directory and {layer: {role.bits: SHA-256}}. The official loader makes BFP8 of single layers.
        self.sets = {OFFICIAL: (None, {str(l): [f'{r}.8' for r in PARTS if r not in ('engram','head')]
                                       for l in range(MODEL.depth)})}
        for layer, spec in enumerate(MODEL.layers):
            for role, part in PARTS.items():
                if role == 'engram' and not spec.ngram or role == 'head' and layer != MODEL.depth-1:
                    continue
                name, bits = PRECISION.origin(part, layer), PRECISION.bits(part, layer)
                if name not in self.sets:
                    self.sets[name] = self._open(name, store.revision)
                if f'{role}.{bits}' not in self.sets[name][1][str(layer)]:
                    raise ValueError(f'precision {PRECISION.name}: {name} has no bfp{bits} pages of {part} for layer {layer}')

    @staticmethod
    def _open(name, revision):
        cfg = json.loads((CONFIG/name).read_text())
        if cfg['official'] != revision or set(cfg['layers']) != set(map(str,range(MODEL.depth))):
            raise ValueError(f'{name}: dense pages not built for the official model')
        return MACHINE.place(cfg['directory'], f'"directory" of config/{name}'), cfg['layers']

    @staticmethod
    def _resolve(name):
        layer = MODEL.depth-1 if name=='output.weight' else int(name.split('.')[1])
        return layer, ROLES[name if name=='output.weight' else name.split('.',2)[2]]

    def bits(self, name):
        """Bits of a matrix, from the precision profile alone: both ranks have to know them before a page crosses."""
        layer, role = self._resolve(name)
        return PRECISION.bits(PARTS[role], layer)

    def get(self, name, n, k):
        layer, role = self._resolve(name)
        if LAYOUT.layer_rank(layer) != self.rank:
            raise ValueError(f'wrong dense owner: {name}')
        bits = self.bits(name)
        place, layers = self.sets[PRECISION.origin(PARTS[role], layer)]
        if place is None:
            # The baseline official loader (including attention_pages gamma for Q_b) + native BFP8 at preload.
            return bits, None
        key = f'{role}.{bits}'
        words = bfp.page_bytes(bits)//4
        count = n//32*(k//256 | 1)
        path = place.file(f'L{layer:02d}.{key}.bin', count*words*4)
        pages = np.fromfile(path,dtype='<u4').reshape(count,words)
        if sha256(pages).hexdigest() != layers[str(layer)][key]:
            raise ValueError(f'bad dense page SHA256: {path}')
        return bits, pages
