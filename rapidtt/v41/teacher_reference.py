"""How far the logits of known texts are from those of a reference (check_teacher.py): a run of this engine with other weights.

Dump (--ref-dump DIR, rank 1 of the reference, e.g. with exact MXFP4 experts): per request
  DIR/<req>.lsm16    float16 [rows, VOCAB] log-softmax (for full KL)
  DIR/<req>.top64    int32   [rows, 64]   reference top-64 ids, logit-descending (argpartition + stable sort)
  DIR/<req>.p64      float32 [rows, 64]   reference log-probs on the top-64, renormalized over them
  DIR/<req>.tgt      float32 [rows]       reference log-prob of ids[i+1] (NaN on the last row)
  DIR/<req>.ids      the request's ids;   DIR/<req>.json  shapes and sha256 of ids
Screen (--ref-screen DIR, a candidate): per row i
  nll = -logp_c(ids[i+1]) (i < rows-1), top1 = [argmax c == top64[0]],
  kl64 = KL(p64 || q64), q64 = candidate log-probs on top64 renormalized,
  klfull = sum exp(lsm) (lsm - logp_c), lsm renormalized from float16 in float64.
The per-row values travel in the request's teacher.jsonl record (base64 float32), as does the
reference's own -tgt on a dump."""
import base64
import hashlib
import json
from pathlib import Path

import numpy as np

VOCAB = 129280
FIELDS = ('nll', 'top1', 'kl64', 'klfull')


def logp(row):
    r = row.astype(np.float64)
    r = r - r.max()
    return r - np.log(np.exp(r).sum())


def top64(row):
    t = np.argpartition(-row, 64)[:64]
    return t[np.argsort(-row[t], kind='stable')]


def encode(a):
    return base64.b64encode(np.ascontiguousarray(a, '<f4').tobytes()).decode()


def decode(s):
    return np.frombuffer(base64.b64decode(s), '<f4')


def _ids_sha(ids):
    return hashlib.sha256(','.join(map(str, ids)).encode()).hexdigest()


class RefDump:
    def __init__(self, root, request, ids):
        self.dir, self.ids, self.request = Path(root), list(ids), request
        self.dir.mkdir(parents=True, exist_ok=True)
        n = len(self.ids)
        self.tmp = {k: self.dir / f'{request}.{k}.pending' for k in ('lsm16', 'top64', 'p64', 'tgt')}
        self.lsm = np.lib.format.open_memmap(self.tmp['lsm16'], 'w+', np.float16, (n, VOCAB))
        self.top = np.lib.format.open_memmap(self.tmp['top64'], 'w+', np.int32, (n, 64))
        self.p64 = np.lib.format.open_memmap(self.tmp['p64'], 'w+', np.float32, (n, 64))
        self.tgt = np.lib.format.open_memmap(self.tmp['tgt'], 'w+', np.float32, (n,))
        self.done = 0

    def add(self, logits, start):
        if start != self.done:
            raise ValueError('reference rows out of order')
        for j, row in enumerate(np.asarray(logits)):
            i = start + j
            tp = logp(row)
            sup = top64(row)
            p = tp[sup]
            self.lsm[i] = tp.astype(np.float16)
            self.top[i] = sup
            self.p64[i] = p - np.log(np.exp(p).sum())
            self.tgt[i] = tp[self.ids[i + 1]] if i + 1 < len(self.ids) else np.nan
        self.done = start + len(logits)

    def close(self):
        if self.done != len(self.ids):
            raise ValueError('incomplete reference dump')
        for a in (self.lsm, self.top, self.p64, self.tgt):
            a.flush()
        del self.lsm, self.top, self.p64
        for k, p in self.tmp.items():
            p.replace(self.dir / f'{self.request}.{k}')
        (self.dir / f'{self.request}.ids').write_text(','.join(map(str, self.ids)) + '\n')
        meta = dict(request=self.request, rows=len(self.ids), vocab=VOCAB, ids_sha256=_ids_sha(self.ids))
        (self.dir / f'{self.request}.json').write_text(json.dumps(meta) + '\n')
        return dict(ref_dir=str(self.dir), ref_nll=encode(-self.tgt), ref_rows=meta['rows'],
                    ref_ids_sha256=meta['ids_sha256'])


class RefScreen:
    def __init__(self, root, request, ids):
        d, self.ids = Path(root), list(ids)
        meta = json.loads((d / f'{request}.json').read_text())
        if meta['rows'] != len(self.ids) or meta['ids_sha256'] != _ids_sha(self.ids):
            raise ValueError(f'reference {d} request {request} has other rows')
        load = lambda k: np.load(d / f'{request}.{k}', mmap_mode='r', allow_pickle=False)   # noqa: E731
        self.lsm, self.top, self.p64 = load('lsm16'), load('top64'), load('p64')
        self.out = {k: np.full(len(self.ids), np.nan, np.float32) for k in FIELDS}
        self.done = 0

    def add(self, logits, start):
        if start != self.done:
            raise ValueError('screen rows out of order')
        for j, row in enumerate(np.asarray(logits)):
            i = start + j
            cp = logp(row)
            if i + 1 < len(self.ids):
                self.out['nll'][i] = -cp[self.ids[i + 1]]
            sup = self.top[i]
            self.out['top1'][i] = float(int(np.argmax(row)) == int(sup[0]))
            p64 = self.p64[i].astype(np.float64)
            q = cp[sup]
            q = q - np.log(np.exp(q).sum())
            self.out['kl64'][i] = max(0., float((np.exp(p64) * (p64 - q)).sum()))
            tp = self.lsm[i].astype(np.float64)
            tp = tp - np.log(np.exp(tp).sum())
            self.out['klfull'][i] = max(0., float((np.exp(tp) * (tp - cp)).sum()))
        self.done = start + len(logits)

    def close(self):
        if self.done != len(self.ids):
            raise ValueError('incomplete screen')
        return {f'screen_{k}': encode(v) for k, v in self.out.items()}
