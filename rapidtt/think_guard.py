"""Thinking guards of the HTTP frontend: a thinking-token budget per reasoning effort and a repetition-loop detector. Both are server
options, off by default.

* **Budget.** ``--thinking-budget low=N,high=N,max=N,default=N`` (or one number for every effort) caps the reasoning
  of a thinking-mode reply at N tokens; a request may set its own cap with ``thinking_budget``. The official efforts map
  onto three buckets (encoding.py's numbers): effort <= 50 (``minimal``/``low``) -> ``low``, <= 75
  (``medium``/``high``/``xhigh``) -> ``high``, > 75 (``max``) -> ``max``; no effort -> ``default`` (else ``high``).
* **Loop detector.** ``--loop-guard think|all`` watches the last ``window`` reply tokens of the reasoning (``think``)
  or of the reasoning and the answer (``all``) and fires when more than ``threshold`` of their ``ngram``-grams already
  occurred earlier in the same window (more than half of the 16-grams of 512 tokens: ordinary replies of the model stayed below 4 %,
  and exact loops reach nearly all). It looks only at full windows, every ``every`` tokens.

Mechanism (only when a guard fires): the reply is kept up to and including the triggering token, the engine request
is stopped at its next block, and the choice continues as a new engine request whose prompt is the old prompt + the
kept reply + ``</think>`` (the model's own end-of-reasoning token): on the single-sequence engine that is a prefix-cache
append (the rewind is the few tokens decoded after the trigger). The answer is then generated normally. A loop in the
answer (``all``) ends the choice with finish_reason ``length``. The guards only observe committed tokens; a request on
which no guard fires gets exactly the tokens it gets without guards (tested).
"""
from __future__ import annotations

from dataclasses import dataclass

BUCKETS = ('low', 'high', 'max', 'default')


def bucket(effort):
    """encoding.py effort number (1..100) or None -> budget bucket."""
    if effort is None:
        return 'default'
    if effort <= 50:
        return 'low'
    if effort <= 75:
        return 'high'
    return 'max'


def parse_budgets(spec):
    """'4096' -> every bucket; 'low=2048,high=8192,max=32768,default=8192' -> per bucket. Missing bucket: no cap
    (``default`` falls back to ``high``). Returns {} for None / '' / 'off'."""
    if spec is None:
        return {}
    spec = str(spec).strip()
    if spec in ('', 'off', 'none', '0'):
        return {}
    out = {}
    for part in spec.split(','):
        part = part.strip()
        if not part:
            continue
        if '=' in part:
            key, _, val = part.partition('=')
            key = key.strip().lower()
            aliases = {'minimal': 'low', 'medium': 'high', 'xhigh': 'high'}
            key = aliases.get(key, key)
            if key not in BUCKETS:
                raise ValueError(f'thinking budget bucket must be one of {BUCKETS} (or minimal/medium/xhigh): {key!r}')
        else:
            key, val = '*', part
        try:
            n = int(val)
        except ValueError:
            raise ValueError(f'thinking budget must be a positive integer: {val!r}') from None
        if n < 1:
            raise ValueError(f'thinking budget must be a positive integer: {val!r}')
        if key == '*':
            out.update({b: n for b in BUCKETS})
        else:
            out[key] = n
    return out


def repeat_fraction(tokens, n):
    """Fraction of the n-grams of ``tokens`` that already occurred earlier in ``tokens`` (0 when too short)."""
    total = len(tokens) - n + 1
    if total <= 0:
        return 0.0
    seen = set()
    rep = 0
    for i in range(total):
        g = tuple(tokens[i:i + n])
        if g in seen:
            rep += 1
        else:
            seen.add(g)
    return rep / total


class LoopDetector:
    """Rolling exact-repetition detector over the last ``window`` tokens (checked every ``every`` tokens)."""

    def __init__(self, window=512, ngram=16, threshold=0.5, every=16):
        if not (ngram >= 2 and window > ngram and 0 < threshold <= 1 and every >= 1):
            raise ValueError('loop guard needs ngram >= 2, window > ngram, 0 < threshold <= 1, every >= 1')
        self.window, self.ngram, self.threshold, self.every = window, ngram, threshold, every
        self.buf: list[int] = []
        self.seen = 0
        self.last = 0.0

    def push(self, token) -> bool:
        self.buf.append(int(token))
        if len(self.buf) > self.window:
            del self.buf[:len(self.buf) - self.window]
        self.seen += 1
        if len(self.buf) < self.window or self.seen % self.every:
            return False
        self.last = repeat_fraction(self.buf, self.ngram)
        return self.last > self.threshold


@dataclass
class GuardConfig:
    """Server-wide guard settings (server_args: --thinking-budget, --loop-guard, --loop-*)."""
    budgets: dict
    loop: str = 'off'            # off | think | all
    window: int = 512
    ngram: int = 16
    threshold: float = 0.5
    every: int = 16

    @classmethod
    def from_args(cls, args):
        cfg = cls(budgets=parse_budgets(args.thinking_budget), loop=args.loop_guard, window=args.loop_window,
                  ngram=args.loop_ngram, threshold=args.loop_threshold, every=args.loop_every)
        if cfg.loop != 'off':
            LoopDetector(cfg.window, cfg.ngram, cfg.threshold, cfg.every)        # validate now, not per request
        return cfg

    @property
    def active(self):
        return bool(self.budgets) or self.loop != 'off'

    def budget_for(self, effort):
        b = bucket(effort)
        if b in self.budgets:
            return self.budgets[b]
        if b == 'default':
            return self.budgets.get('high')
        return None

    def for_request(self, *, thinking, effort=None, budget=None):
        """A per-choice ThinkGuard, or None when nothing can fire (then the choice runs exactly as without guards)."""
        cap = None
        if thinking:
            cap = budget if budget is not None else self.budget_for(effort)
        loop = self.loop if (self.loop == 'all' or (self.loop == 'think' and thinking)) else 'off'
        if cap is None and loop == 'off':
            return None
        return ThinkGuard(cap, loop, self)


class ThinkGuard:
    """Per-choice guard state. ``reasoning(token, n)`` / ``content(token)`` return a reason string when it fires."""

    def __init__(self, budget, loop, cfg):
        self.budget = budget
        self.loop = loop
        self.detector = (LoopDetector(cfg.window, cfg.ngram, cfg.threshold, cfg.every) if loop != 'off' else None)
        self.fired = None          # {'reason', 'at', 'phase', 'repeat'}

    def reasoning(self, token, n_reasoning):
        if self.detector is not None and self.detector.push(token):
            return 'loop'
        if self.budget is not None and n_reasoning >= self.budget:
            return 'budget'
        return None

    def content(self, token):
        if self.loop == 'all' and self.detector is not None:
            if not getattr(self, '_content', False):
                # The answer starts a fresh window: reasoning repetitions must not count against it.
                self._content = True
                self.detector.buf.clear()
                self.detector.seen = 0
            if self.detector.push(token):
                return 'loop'
        return None
