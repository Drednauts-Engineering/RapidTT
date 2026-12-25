"""The sampler in NumPy, step by step as rapidtt/host_sampler.py describes it: a second opinion on native/sampler.cpp."""
import math

import numpy as np

from rapidtt.host_sampler import HostSampler

NUCLEUS_FIRST = 4096        # candidates to look at before a full sort for top_p


def largest(x, k):
    """The places of the k largest values in the order in which np.argpartition(-x, k-1) of NumPy 1.26 leaves them. It decides
    where the candidates of top_k stand in the distribution, and which of several equal values are among them. NumPy
    promises no order, and version 2 has another one. The compiled sampler keeps this one, so that a seed keeps its tokens.

    Quickselect: the median of three values comes to its place, and the search goes on where the last of the k must be."""
    ids, low, high = np.arange(len(x)), 0, len(x)-1

    def larger_first(a, b):
        if x[ids[b]] > x[ids[a]]:
            ids[[a, b]] = ids[[b, a]]
    if k <= 3:
        for i in range(k):
            larger_first(i, i+int(np.argmax(x[ids[i:]])))
        return ids[:k]
    rounds = 2*(len(x).bit_length()-1)
    while low+1 < high:
        rounds -= 1
        if rounds < 0:
            raise AssertionError('NumPy goes on with medians of medians here, and the compiled sampler with std::nth_element')
        mid = (low+high)//2
        larger_first(mid, high)
        larger_first(low, high)
        larger_first(mid, low)                      # low has the median
        ids[[low+1, mid]] = ids[[mid, low+1]]
        # One scan comes from the left and stops at all values up to the median, one from the right at all from the median
        # on. What they stop at changes places, until they meet.
        v = x[ids[low:high+1]]
        left, right = low+2+np.flatnonzero(v[2:] <= v[0]), low+1+np.flatnonzero(v[1:-1] >= v[0])[::-1]
        n = min(len(left), len(right))
        n = np.count_nonzero(left[:n] < right[:n])
        ids[left[:n]], ids[right[:n]] = ids[right[:n]], ids[left[:n]]
        if left[n] == right[n]:                     # both have stopped at the same place, and go on
            left, right = np.delete(left, n), np.delete(right, n)
        a, b = left[n], right[n]
        if n:                                       # what has changed places stops them too
            a, b = min(a, right[n-1]), max(b, left[n-1])
        ids[[low, b]] = ids[[b, low]]
        if b >= k-1:
            high = b-1
        if b <= k-1:
            low = a
    if low+1 == high:
        larger_first(low, high)
    return ids[:k]


def logprob_entry(raw_row: np.ndarray, token: int, top: int):
    """(token, logprob, [(id, logprob), ...]) from raw logits, top sorted by logprob then ID."""
    x = np.asarray(raw_row)
    m = float(np.max(x))
    # Double precision for the normalizer, without a double copy of the entire row.
    mass = math.fsum(float(np.exp(np.subtract(x[i:i+8192], m, dtype=np.float64)).sum())
                     for i in range(0, len(x), 8192))
    lse = m + math.log(mass)
    lp = float(x[token]) - lse
    tops = []
    if top:
        idx = largest(x, top)
        idx = idx[np.lexsort((idx, -x[idx]))]
        tops = [(int(i), float(x[i]) - lse) for i in idx]
    return int(token), lp, tops


class Reference(HostSampler):
    """A HostSampler that draws with NumPy. It takes the same numbers from the generator."""
    def _block(self, rows, drafts):
        return None

    def _sample_row(self, row, draft=None):
        p, x = self.p, self.process(row)
        if p.greedy:
            tok = int(np.argmax(x))
            if not np.isfinite(x[tok]):
                raise FloatingPointError('every token is masked')
        else:
            cand, probs = self.distribution(x)
            hit = np.flatnonzero(cand == draft) if draft is not None else ()
            if draft is not None and self.rng.random() < (probs[hit[0]] if len(hit) else 0.):
                tok = int(draft)
            else:
                tok = self._draw(cand, probs, draft)
        return tok, logprob_entry(row, tok, p.top_logprobs) if p.logprobs else None

    def process(self, row: np.ndarray) -> np.ndarray:
        p = self.p
        x = np.array(row, dtype=np.float32, copy=True)
        if not np.isfinite(x).all():
            raise FloatingPointError('nonfinite logits')
        if p.min_tokens and self.n_out < p.min_tokens:
            x[self._stop_mask] = -np.inf
        if p.logit_bias:
            ids = np.fromiter(p.logit_bias.keys(), np.int64)
            x[ids] += np.fromiter(p.logit_bias.values(), np.float64)
        if p.repetition_penalty != 1:
            seen = self.prompt
            if self.counts:
                seen = np.union1d(seen, np.fromiter(self.counts.keys(), np.int64))
            if seen is not None and len(seen):
                v = x[seen]
                x[seen] = np.where(v > 0, v / p.repetition_penalty, v * p.repetition_penalty)
        if (p.presence_penalty or p.frequency_penalty) and self.counts:
            ids = np.fromiter(self.counts.keys(), np.int64)
            cnt = np.fromiter(self.counts.values(), np.float64)
            x[ids] -= p.frequency_penalty * cnt + p.presence_penalty * (cnt > 0)
        return x

    def distribution(self, x: np.ndarray):
        """Processed logits -> (candidate IDs, probabilities) after temperature/top_k/min_p/top_p."""
        p = self.p
        n = x.shape[0]
        if 0 < p.top_k < n:
            cand = largest(x, p.top_k)
        else:
            cand = np.flatnonzero(np.isfinite(x))
        if not len(cand):
            raise FloatingPointError('every token is masked')
        v = x[cand]
        m = np.max(v)
        if not np.isfinite(m):
            raise FloatingPointError('every token is masked')
        inv = np.float32(min(1. / p.temperature, float(np.finfo(np.float32).max)))
        with np.errstate(over='ignore'):
            weights = np.exp((v - m) * inv)
        if p.min_p > 0:
            keep = weights >= p.min_p
            cand, v, weights = cand[keep], v[keep], weights[keep]
        total = weights.sum(dtype=np.float64)
        if p.top_p < 1:
            # Rank the logits, not the rounded weights, and accumulate before the normalization, so that the FP32
            # division cannot shift the cutoff.
            k = min(len(cand), NUCLEUS_FIRST)
            first = largest(v, k) if k < len(cand) else np.arange(len(cand))
            order = first[np.lexsort((cand[first], -v[first]))]
            cum = np.cumsum(weights[order], dtype=np.float64)
            if cum[-1] < total * p.top_p and k < len(cand):
                order = np.lexsort((cand, -v))
                cum = np.cumsum(weights[order], dtype=np.float64)
            if total == len(weights):
                # All equal: the boundary is that of adding up equal shares.
                cum.fill(1. / total)
                np.cumsum(cum, out=cum)
                total = 1.
            cut = int(np.searchsorted(cum, total * (p.top_p - 1e-12))) + 1
            order = order[:cut]
            cand, weights = cand[order], weights[order]
            total = weights.sum(dtype=np.float64)
        return cand, weights / total

    def _draw(self, cand, probs, exclude):
        if exclude is not None:
            hit = np.flatnonzero(cand == exclude)
            if len(hit):
                probs = probs.copy()
                probs[hit] = 0.0
                total = probs.sum()
                if total <= 0:
                    raise FloatingPointError('empty residual distribution')
                probs = probs / total
        c = np.cumsum(probs, dtype=np.float64)
        u = self.rng.random() * c[-1]
        i = int(np.searchsorted(c, u, side='right'))
        return int(cand[min(i, len(cand) - 1)])
