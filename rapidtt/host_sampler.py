"""Host-side sampling for the RapidTT server, on the rank that has the logits. native/sampler.cpp draws the tokens.

Speculative decoding with DSpark proposes draft tokens deterministically, i.e. the draft distribution ``q`` is a
point mass on the proposed token ``d``. Standard speculative sampling (Leviathan et al. 2023; Chen et al. 2023)
with such a ``q`` reduces to:

* accept ``d`` with probability ``min(1, p(d)/q(d)) = p(d)``;
* on rejection, sample from ``normalize(max(0, p - q))``, which is ``p`` with ``d`` removed and renormalised.

so ``P(out = d) = p(d)`` and ``P(out = x != d) = (1 - p(d)) * p(x) / (1 - p(d)) = p(x)``: every committed token
is an exact sample of the processed target distribution ``p`` regardless of the drafter. When every draft is
accepted a bonus token is sampled from the last verified row. With temperature 0 (or top_k 1) ``p`` is a point
mass at the processed argmax and this degenerates to the greedy verifier (accept iff ``d`` is the argmax).

Logits processing order (as in vLLM v1): min_tokens stop masking, logit_bias, repetition / presence /
frequency penalties, temperature, top_k, min_p, top_p. Logprobs are computed from the raw model logits
(vLLM's default ``raw_logprobs``).
"""
from __future__ import annotations

import ctypes
import math
import os
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from .ops import backend
from .spec import MODEL

VOCAB, EOS, CONTEXT = MODEL.vocab, MODEL.eos, MODEL.context


class _Options(ctypes.Structure):
    _fields_ = [(name, ctypes.c_double) for name in ('temp', 'top_p', 'min_p', 'rep', 'presence', 'freq')] + [
        ('top_k', ctypes.c_int), ('n_top', ctypes.c_int), ('vocab', ctypes.c_int)]


class _Result(ctypes.Structure):
    _fields_ = [('pd', ctypes.c_double), ('lp', ctypes.c_double), ('scores', ctypes.c_double * 20),
                ('ids', ctypes.c_int * 20)]


_Random = ctypes.CFUNCTYPE(ctypes.c_double)
_EDIT = np.dtype([('id', 'i4'), ('count', 'i4'), ('bias', 'f4')])
LANES = 6                           # rows at once, one for each core of the hosts: rapid_sample_lanes
_ERRORS = {-1: 'nonfinite logits', -2: 'every token is masked', -3: 'empty residual distribution'}


@lru_cache(maxsize=1)
def library():
    """The functions of librapidtt.so that draw one row, and several rows at once."""
    lib = backend()
    most, lanes = (ctypes.c_int.in_dll(lib, name).value for name in ('rapid_sample_most', 'rapid_sample_lanes'))
    if lanes != LANES:
        raise ValueError(f'native/sampler.cpp draws {lanes} rows at once, and host_sampler.py asks for {LANES}')
    if VOCAB > most or VOCAB % 64:
        raise ValueError(f'{MODEL.name} has {VOCAB} tokens, and native/sampler.cpp draws from up to {most}, a multiple of 64')
    row, rows = lib.rapid_sample_row, lib.rapid_sample_rows
    row.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(_Options), ctypes.c_int, ctypes.c_int,
                    ctypes.c_double, _Random, ctypes.POINTER(_Result))
    rows.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(_Options), ctypes.c_void_p, ctypes.c_void_p)
    return row, rows


@lru_cache(maxsize=1)
def told_library():
    """That which draws a row from what the cards tell of it (nn/draw.py)."""
    told = backend().rapid_sample_told
    told.argtypes = ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(_Options), ctypes.c_double
    return lambda rows, form, options, u: told(rows, ctypes.addressof(form), options, u)


GREEDY = _Options(0, 1, 0, 1, 0, 0, 0, -1, VOCAB)


@dataclass
class SamplingParams:
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    logit_bias: dict = field(default_factory=dict)
    seed: int | None = None
    logprobs: bool = False
    top_logprobs: int = 0
    ignore_eos: bool = False
    min_tokens: int = 0
    stop_token_ids: tuple = ()

    @property
    def greedy(self) -> bool:
        return self.temperature == 0 or self.top_k == 1

    @property
    def processed(self) -> bool:
        """True when the committed tokens can differ from the device argmax."""
        return bool(self.repetition_penalty != 1 or self.presence_penalty or self.frequency_penalty or
                    self.logit_bias or self.min_tokens or not self.greedy)

    @property
    def device_greedy(self) -> bool:
        """The fast ids-only path is exact: greedy, unprocessed, no logprobs, EOS terminates."""
        return self.greedy and not self.processed and not self.logprobs and not self.ignore_eos

    def to_wire(self) -> dict:
        d = {k: getattr(self, k) for k in ('temperature', 'top_p', 'top_k', 'min_p', 'repetition_penalty',
                                          'presence_penalty', 'frequency_penalty', 'seed', 'logprobs',
                                          'top_logprobs', 'ignore_eos', 'min_tokens')}
        d['logit_bias'] = sorted([int(k), float(v)] for k, v in self.logit_bias.items())
        d['stop_token_ids'] = sorted(int(t) for t in self.stop_token_ids)
        return d

    @classmethod
    def from_wire(cls, d: dict) -> 'SamplingParams':
        p = cls(**{k: d[k] for k in ('temperature', 'top_p', 'top_k', 'min_p', 'repetition_penalty',
                                     'presence_penalty', 'frequency_penalty', 'seed', 'logprobs',
                                     'top_logprobs', 'ignore_eos', 'min_tokens') if k in d})
        p.logit_bias = {int(k): float(v) for k, v in d.get('logit_bias', [])}
        p.stop_token_ids = tuple(int(t) for t in d.get('stop_token_ids', []))
        p.validate()
        return p

    def validate(self):
        def num(name, lo, hi, *, integer=False):
            v = getattr(self, name)
            if integer:
                if type(v) is not int or not lo <= v <= hi:
                    raise ValueError(f'{name} must be an integer in [{lo}, {hi}]')
            elif not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or not lo <= v <= hi:
                raise ValueError(f'{name} must be a number in [{lo}, {hi}]')
        num('temperature', 0, 100)
        num('top_p', 0, 1)
        if self.top_p <= 0:
            raise ValueError('top_p must be in (0, 1]')
        if self.top_k == -1:
            self.top_k = 0
        num('top_k', 0, VOCAB, integer=True)
        num('min_p', 0, 1)
        num('repetition_penalty', 1e-6, 100)
        num('presence_penalty', -2, 2)
        num('frequency_penalty', -2, 2)
        num('top_logprobs', 0, 20, integer=True)
        num('min_tokens', 0, CONTEXT, integer=True)
        if self.seed is not None and (type(self.seed) is not int or not -(1 << 63) <= self.seed < (1 << 64)):
            raise ValueError('seed must be a 64-bit integer')
        for k, v in self.logit_bias.items():
            if not 0 <= int(k) < VOCAB or not -100 <= float(v) <= 100:
                raise ValueError('logit_bias keys must be token IDs and values in [-100, 100]')
        for t in self.stop_token_ids:
            if type(t) is not int or not 0 <= t < VOCAB:
                raise ValueError('stop_token_ids must be token IDs')
        return self


def _rng(seed):
    if seed is None:
        seed = int.from_bytes(os.urandom(8), 'little')
    return np.random.Generator(np.random.PCG64(seed & ((1 << 64) - 1)))


class HostSampler:
    """Per-request sampler state: RNG, output token counts for penalties, prompt token set."""

    def __init__(self, params: SamplingParams, prompt_ids=()):
        self._row, self._rows = library()
        self.p = params
        self.rng = _rng(params.seed)
        self.prompt = None
        if params.repetition_penalty != 1:
            ids = np.unique(np.asarray(prompt_ids, np.int64))
            self.prompt = ids[ids < VOCAB]          # without the positions of images
        self.counts: dict[int, int] = {}
        self.n_out = 0
        self._stop_mask = np.asarray(sorted({EOS, *params.stop_token_ids}), np.int64)

        self._opts = _Options(params.temperature, params.top_p, params.min_p, params.repetition_penalty,
                              params.presence_penalty, params.frequency_penalty, params.top_k,
                              params.top_logprobs if params.logprobs else -1, VOCAB)
        self._result = _Result()
        self._random = _Random(self.rng.random)
        self._penalties = bool(params.repetition_penalty != 1 or params.presence_penalty or params.frequency_penalty)
        self._bias = {int(k): float(v) for k, v in params.logit_bias.items()}
        self._seen = set(map(int, self.prompt)) if self.prompt is not None else set()
        self._edits = None

    def _sparse(self):
        if self._edits is None:
            ids = self._seen.union(self._bias)
            if self._penalties:
                ids.update(self.counts)
            stops = set(self._stop_mask) if self.n_out < self.p.min_tokens else set()
            ids.update(stops)
            if ids and (min(ids) < 0 or max(ids) >= VOCAB):
                raise ValueError('invalid sparse token ID')
            self._edits = np.array([
                (i, -2 if i in stops else self.counts.get(i, 0 if i in self._seen else -1),
                 self._bias.get(i, 0.)) for i in sorted(ids)], dtype=_EDIT)
        return self._edits

    def _sample_row(self, row, draft=None, u=None):
        """A token, and with logprobs (token, logprob, [(ID, logprob), ...]) of the raw logits, the best first. u: the random number, if it
        is there already."""
        p = self.p
        row = np.ascontiguousarray(row, dtype=np.float32)
        if row.shape != (VOCAB,):
            raise ValueError('invalid logits row')
        edits, result = self._sparse(), self._result
        u_rand = u if u is not None else 0. if p.greedy else self.rng.random()
        tok = self._row(row.ctypes.data, edits.ctypes.data, len(edits), self._opts, -1 if draft is None else int(draft), -1,
                        u_rand, self._random, result)
        if tok < 0:
            if tok in _ERRORS:
                raise FloatingPointError(_ERRORS[tok])
            raise ValueError('invalid sampler arguments')
        lp = None
        if p.logprobs:
            lp = tok, result.lp, [(result.ids[i], result.scores[i]) for i in range(p.top_logprobs)]
        return tok, lp

    def _commit(self, token):
        if not 0 <= token < VOCAB:
            raise ValueError('invalid committed token ID')
        self.n_out += 1
        self.counts[token] = count = self.counts.get(token, 0) + 1
        if self.n_out == self.p.min_tokens:
            self._edits = None
        elif self._penalties and self._edits is not None:
            # Change one entry, even with a long prompt. The first draw and
            # mask expiry are the only full sparse-table builds.
            edits = self._edits
            i = int(edits['id'].searchsorted(token))
            if i < len(edits) and edits['id'][i] == token:
                if edits['count'][i] != -2:
                    edits['count'][i] = count
            else:
                expanded = np.empty(len(edits) + 1, _EDIT)
                expanded[:i].view('u1')[:] = edits[:i].view('u1')
                expanded[i] = token, count, 0.
                expanded[i+1:].view('u1')[:] = edits[i:].view('u1')
                self._edits = expanded

    def _block(self, rows, drafts):
        """The direct draws of a whole block, some rows in parallel, and then the next ones if all drafts there were right: the
        tokens to keep, or None if this must go row by row."""
        p = self.p
        if p.logprobs or p.greedy or self._penalties or self._bias or self.n_out < p.min_tokens:
            return None
        rows, state = np.ascontiguousarray(rows, dtype=np.float32), self.rng.bit_generator.state
        draws, kept = self.rng.random(len(rows)), []
        for at in range(0, len(rows), LANES):
            ids = np.full(min(LANES, len(rows)-at), -1, np.int32)
            self._rows(rows[at:].ctypes.data, len(ids), self._opts, draws[at:].ctypes.data, ids.ctypes.data)
            ids = ids.tolist()
            end = next((i for i, (tok, d) in enumerate(zip(ids, drafts[at:])) if tok != d or (tok == EOS and not p.ignore_eos)), None)
            kept += ids if end is None else ids[:end+1]
            if end is not None:
                break
        self.rng.bit_generator.state = state
        if min(kept) < 0:
            return None                         # draw again row by row, which raises what is wrong
        self.rng.random(len(kept))
        for tok in kept:
            self._commit(tok)
        return kept

    # ---- one verified block ------------------------------------------------------------------------------
    @property
    def plain(self):
        """Whether the next token depends on nothing but the logits, the temperature and where the distribution is cut."""
        p = self.p
        return not (p.logprobs or self._penalties or self._bias or self.n_out < p.min_tokens)

    def follow(self, drafts, told, row):
        """The tokens behind [last, *drafts] and their logprobs, as speculate() with direct draws, without all logits. told(i, options, u) says
        which token the random number u draws from row i, or None if that takes all of its logits: row(i)."""
        p, outs, lps = self.p, [], [] if self.p.logprobs else None
        # The cards know the words in the order of their logits. With top_p = 1 the whole row would be in another order.
        self._opts.top_p = min(self._opts.top_p, 1-1e-9)
        for d in (*drafts, None):
            i, u = len(outs), 0. if p.greedy else self.rng.random()
            tok, lp = told(i, self._opts, u) if self.plain else None, None
            if tok is None:
                tok, lp = self._sample_row(row(i), u=u)
            outs.append(tok)
            self._commit(tok)
            if lps is not None:
                lps.append(lp)
            if tok != d or tok == EOS and not p.ignore_eos:
                break
        return outs, lps

    def speculate(self, rows: np.ndarray, drafts, *, direct_draw=False) -> tuple[list[int], list | None]:
        """rows[i] are the raw logits after input i of [last, *drafts]. Returns committed tokens (one per kept
        row) and, if requested, a logprob entry per committed token.

        With direct_draw, draw from the target exactly as for a non-drafted
        row. A deterministic proposal d is accepted iff that draw equals d,
        with probability p(d). This keeps the seeded RNG stream invariant
        when a paged request moves between batched and solo execution.
        """
        p = self.p
        drafts = list(drafts)
        if rows.ndim != 2 or rows.shape[0] < len(drafts) + 1 or rows.shape[1] != VOCAB:
            raise ValueError('need one logits row per verified input')
        if direct_draw and len(drafts) >= 5 and (kept := self._block(rows[:len(drafts)+1], drafts)):
            return kept, None
        outs, lps = [], ([] if p.logprobs else None)
        for i in range(len(drafts) + 1):
            d = drafts[i] if i < len(drafts) else None
            tok, lp = self._sample_row(rows[i], None if direct_draw else d)
            outs.append(tok)
            self._commit(tok)
            if lps is not None:
                lps.append(lp)
            if tok != d or (tok == EOS and not p.ignore_eos):
                break
        return outs, lps
