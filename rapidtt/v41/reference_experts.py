"""EP over two owners. Group repeated experts, then accumulate in expert-ID order."""
from concurrent.futures import ThreadPoolExecutor
from ctypes import c_int, c_void_p
from functools import lru_cache
import os

import numpy as np
from ..timing import mark, start


@lru_cache(maxsize=1)
def _top6():
    from ..ops import backend
    try:
        select = backend().rapid_top6
    except (OSError, AttributeError):
        return None
    select.argtypes = (c_int, c_void_p, c_void_p)
    select.restype = c_int
    return select


def route(logits, bias):
    scores = np.sqrt(np.logaddexp(np.float32(0), logits))
    ranked = scores + bias
    select = _top6() if ranked.dtype == np.float32 and ranked.ndim == 2 and ranked.shape[1] == 384 else None
    if select is not None:
        ranked = np.ascontiguousarray(ranked)
        ids = np.empty((len(ranked), 6), np.int64)
        if select(len(ranked), ranked.ctypes.data, ids.ctypes.data):
            raise ValueError('invalid expert ranking batch')
    else:
        chosen = np.argsort(-ranked, axis=-1, kind="stable")[..., :6]
        ids = np.sort(chosen, axis=-1)
    raw = np.take_along_axis(scores, ids, axis=-1)
    return ids, 1.5 * raw / (raw.sum(axis=-1, keepdims=True) + 1e-20)


def names(layer, expert):
    suffix = 'shexp' if expert is None else 'exps'
    return tuple(f"blk.{layer}.ffn_{op}_{suffix}.weight" for op in ('gate', 'up', 'down'))


def swiglu(gate, up, coeff=None):
    a = np.minimum(gate, 10)
    b = np.clip(up, -10, 10)
    y = (a / (1 + np.exp(np.clip(-a, -80, 80)))) * b
    if coeff is not None:
        y *= coeff[:, None]
    return y


def shared(device, layer, x):
    """The expert that every row uses."""
    gate, up, down = names(layer, None)
    return device.linear(down, swiglu(device.linear(gate, x), device.linear(up, x)))


class ParallelExperts:
    def __init__(self, device, link=None):
        self.device = device
        self.link = link
        self.pool = ThreadPoolExecutor(max_workers=2)       # beside the caller: the shared expert, and the other owner
        self.workers = ThreadPoolExecutor(max_workers=max(1, os.cpu_count()//2))

    def close(self):
        self.pool.shutdown()
        self.workers.shutdown()

    def run(self, layer, x, ids, coeff, owner):
        """The outputs of the experts that a rank owns, in the order of the routes: row by row, by expert ID."""
        rows, slots = np.nonzero(ids % 2 == owner)
        used, packed = ids[rows, slots], np.empty((len(rows), x.shape[-1]), np.float32)

        def one(eid):
            group = np.flatnonzero(used == eid)
            r, c = rows[group], slots[group]
            packed[group] = self.device.expert(layer, int(eid), x[r], coeff[r, c])
        list(self.workers.map(one, np.unique(used)))
        return packed

    def __call__(self, layer, x, timing=None):
        x = np.ascontiguousarray(x, dtype=np.float32)
        every = self.pool.submit(shared, self.device, layer, x)
        logits = self.device.linear(f"blk.{layer}.ffn_gate_inp.weight", x)
        ids, coeff = route(logits, self.device.weight(f"blk.{layer}.exp_probs_b.bias"))
        outputs = np.zeros((*ids.shape, x.shape[-1]), np.float32)
        rank = self.link.rank if self.link else 0
        t = start(timing)
        if self.link:
            other = self.pool.submit(self.link.request, layer, x, ids, coeff, timing, t)
        else:
            other = self.pool.submit(self.run, layer, x, ids, coeff, 1)
        t = mark(timing, 'submit', t)
        outputs[ids % 2 == rank] = self.run(layer, x, ids, coeff, rank)
        t = mark(timing, 'local', t)
        result = other.result()
        mark(timing, 'wait', t)
        reduced = self.link and self.link.reduce
        if not reduced:
            outputs[ids % 2 != rank] = result
        total = np.zeros_like(x)
        for slot in range(6):
            total += outputs[:, slot]
        if reduced:             # one sum for every row in which the peer has an expert
            total[(ids % 2 != rank).any(axis=1)] += result
        total += every.result()
        return total, ids
