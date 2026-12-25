r"""Compare one teacher-forced sequence, one full-vocabulary row at a time.

python3 tools/quality.py --target tt.npy tt.ids --baseline base.npy base.ids \
    --external strata.f32 strata.ids

Strata v0.2.13: strata-dsv41 --pack PACK --ids @strata.ids --n 0 --dump-logits strata.f32
Each dump needs its actual input IDs (decimal CSV or 1-D integer NPY), starting
at position 0, including any BOS. Headerless dumps have no embedded IDs. Use
only the same tokenizer and forced prefixes, not independent greedy rollouts.
Logits: C-order [len(ids), 129280] little-endian FP32, .npy or otherwise raw.
For RapidTT --session --logits DIR/ pass DIR and the original request JSONL:
one {"ids":[[...]],"tokens":1} per successive prefix, starting with one ID.
DIR must contain exactly the corresponding NPY files (0-0.npy, 1-0.npy, ...).
Row i follows ids[:i+1]. All rows are compared. Full-vocab NLL uses ids[i+1]
where known; supply --last-id to also score the last row. Logs are natural.
Recall is top-k set overlap / k. KL(ref || target) renormalizes each on the
reference top 64. Similarities and divergences are averaged over positions.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


VOCAB = 129280


def session_ids(path):
    prefix = []
    with path.open(encoding='utf8') as f:
        for i, req in enumerate(map(json.loads, f)):
            if (not isinstance(req, dict) or set(req) != {'ids', 'tokens'} or
                    type(req['tokens']) is not int or req['tokens'] != 1 or
                    not isinstance(req['ids'], list) or len(req['ids']) != 1):
                raise ValueError(f'{path}: expected one sequence and one prediction at request {i}')
            seq = req['ids'][0]
            if (not isinstance(seq, list) or len(seq) != i+1 or seq[:-1] != prefix or
                    any(type(t) is not int for t in seq)):
                raise ValueError(f'{path}: inconsistent forced prefix at request {i}')
            prefix = seq
    return np.asarray(prefix)


def read_ids(logits, path):
    if logits.is_dir():
        ids = session_ids(path)
    elif path.suffix == '.npy':
        ids = np.load(path, mmap_mode='r', allow_pickle=False)
    else:
        values = json.loads('[' + path.read_text(encoding='ascii') + ']')
        if any(type(t) is not int for t in values):
            raise ValueError(f'{path}: expected comma-separated integers')
        ids = np.asarray(values)
    if (not isinstance(ids, np.ndarray) or ids.ndim != 1 or not ids.size or
            ids.dtype.kind not in 'iu' or ids.min() < 0 or ids.max() >= VOCAB):
        raise ValueError(f'{path}: expected a nonempty vector of in-vocabulary input IDs')
    return np.asarray(ids, dtype='<i4')


def rows(path, count):
    if path.is_dir():
        files = [path / f'{i}-0.npy' for i in range(count)]
        if set(path.glob('*.npy')) != set(files):
            raise ValueError(f'{path}: expected exactly {count} single-step session NPY files')
        for file in files:
            yield from rows(file, 1)
        return
    with path.open('rb') as f:
        if path.suffix == '.npy':
            fmt = np.lib.format
            reader = {(1, 0): fmt.read_array_header_1_0, (2, 0): fmt.read_array_header_2_0}.get(fmt.read_magic(f))
            if reader is None:
                raise ValueError(f'{path}: expected NPY v1 or v2')
            shape, fortran, dtype = reader(f)
            if shape != (count, VOCAB) or fortran or dtype != '<f4':
                raise ValueError(f'{path}: expected C-order FP32 [{count}, {VOCAB}], got {shape} {dtype}')
        if path.stat().st_size != f.tell() + count * VOCAB * 4:
            raise ValueError(f'{path}: wrong byte count for {count} FP32 rows of {VOCAB} logits')
        for i in range(count):
            row = np.frombuffer(f.read(VOCAB * 4), '<f4')
            if row.size != VOCAB or not np.isfinite(row).all():
                raise ValueError(f'{path}: incomplete or nonfinite row {i}')
            if row.min() == row.max():
                raise ValueError(f'{path}: undefined PCC for constant row {i}')
            yield row


def top100(row):
    # Partition alone can break ties arbitrarily. Both engines prefer lower IDs.
    cutoff = np.partition(row, -100)[-100]
    above = np.flatnonzero(row > cutoff)
    ordered = above[np.argsort(-row[above], kind='stable')]
    return np.concatenate((ordered, np.flatnonzero(row == cutoff)[:100-len(above)]))


def log_probs(row):
    shifted = row - row.max()
    shifted -= math.log(np.exp(shifted).sum())
    return shifted


def compare_row(stats, target, ref, top, ref_top):
    stats['greedy_matches'] += int(top[0] == ref_top[0])
    for k in (5, 100):
        stats[f'top{k}_recall'] += len(set(top[:k]) & set(ref_top[:k])) / k
    support = ref_top[:64]
    p, q = log_probs(ref[support]), log_probs(target[support])
    stats['kl_ref_top64'] += max(0., float((np.exp(p) * (p-q)).sum()))
    pcc = float(np.corrcoef(target, ref)[0, 1])
    rel = math.sqrt(np.square(target-ref).sum() / np.square(ref).sum())
    stats['mean_pcc'] += pcc
    stats['min_pcc'] = min(stats['min_pcc'], pcc)
    stats['mean_relative_l2'] += rel
    stats['max_relative_l2'] = max(stats['max_relative_l2'], rel)


def measure(target, baseline=None, external=None, last_id=None):
    refs = {k: v for k, v in [('baseline', baseline), ('external', external)] if v is not None}
    if not refs:
        raise ValueError('supply --baseline, --external or both')
    ids = read_ids(*target)
    for name, pair in refs.items():
        other = read_ids(*pair)
        if other.shape != ids.shape:
            raise ValueError(f'{name}: expected {len(ids)} input IDs, got {len(other)}')
        if not np.array_equal(other, ids):
            i = np.flatnonzero(other != ids)[0]
            raise ValueError(f'{name}: input ID mismatch at position {i}: {other[i]} != {ids[i]}')
    if last_id is not None and (type(last_id) is not int or not 0 <= last_id < VOCAB):
        raise ValueError('invalid --last-id')
    n = len(ids)
    scored = n - 1 + (last_id is not None)
    if not scored:
        raise ValueError('one input row requires --last-id to measure NLL')
    streams = {name: rows(pair[0], n) for name, pair in dict(target=target, **refs).items()}
    hashes = {name: hashlib.sha256() for name in streams}
    loss = dict.fromkeys(streams, 0.)
    versus = {name: dict(greedy_matches=0, top5_recall=0., top100_recall=0., kl_ref_top64=0.,
                         mean_pcc=0., min_pcc=1., mean_relative_l2=0., max_relative_l2=0.) for name in refs}
    for i, batch in enumerate(zip(*streams.values(), strict=True)):
        label = ids[i+1] if i+1 < n else last_id
        values, tops = {}, {}
        for name, raw in zip(streams, batch, strict=True):
            hashes[name].update(raw)
            values[name] = raw.astype(np.float64)
            tops[name] = top100(raw)
            if label is not None:
                loss[name] -= float(log_probs(values[name])[label])
        for name in refs:
            compare_row(versus[name], values['target'], values[name], tops['target'], tops[name])
    for stats in versus.values():
        stats['greedy_agreement'] = stats['greedy_matches'] / n
        for key in ('top5_recall', 'top100_recall', 'kl_ref_top64', 'mean_pcc', 'mean_relative_l2'):
            stats[key] /= n
    runs = {name: dict(nll=total/scored, ppl=math.exp(total/scored), logits_sha256=hashes[name].hexdigest())
            for name, total in loss.items()}
    return dict(rows=n, vocab=VOCAB, ids_sha256=hashlib.sha256(ids).hexdigest(), last_id=last_id,
                nll_tokens=scored, runs=runs, target_vs=versus)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for role in ('target', 'baseline', 'external'):
        parser.add_argument('--' + role, type=Path, nargs=2, metavar=('LOGITS', 'IDS'), required=role == 'target')
    parser.add_argument('--last-id', type=int, help='known token immediately after the input sequence')
    try:
        print(json.dumps(measure(**vars(parser.parse_args())), allow_nan=False, indent=2))
    except (OSError, ValueError, OverflowError, EOFError) as e:
        parser.error(str(e))
