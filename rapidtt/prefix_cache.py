"""Exact KV prefix reuse on the single-sequence 1M Executor.

``spec/state.py`` declares what the device keeps. Planes in pages hold every record; entries past the visible count
are ignored. Rings hold the newest rows. DSpark's rings are seeded by every verifier row, including rows a block
later rejects.

The verifier already relies on this layout: after a block it truncates ``Sequence.tokens`` to the accepted
length and the next step overwrites the rejected positions. Rewinding further is exact as long as no ring row
that a later read needs has been overwritten. With ``hw`` = one past the highest position written since the
last full reset, a rewind to ``P`` (the next write position) keeps every needed row iff

* window / draft rings: the window before ``P`` survives the writes ``[P, hw)``  -> ``hw - P <= rows - window``
* key ring:             keys of the panel containing key ``P//ratio`` survive    -> ``hw - P <= ratio*(rows - panel)``
* carry ring:           the carry that ``P-1`` left for its record survives      -> ``hw - P <= ratio*rows - 1``

(``Plane.rewind``). ``REWIND_LIMIT`` is the smallest, that of the windows. Anything further falls back to a full reset
(``P = 0``), which is always exact.
Stale rows beyond ``P`` are never visible: every read is bounded by the query position, exactly as after a
rejected speculative block. A full reset needs no clearing for the same reason.
"""
from __future__ import annotations

import numpy as np

from .spec import STATE

REWIND_LIMIT = STATE.rewind


def common_prefix(a, b) -> int:
    """Length of the longest common prefix of two token sequences."""
    n = min(len(a), len(b))
    if not n:
        return 0
    x = np.asarray(a[:n], dtype=np.int64)
    y = np.asarray(b[:n], dtype=np.int64)
    diff = np.flatnonzero(x != y)
    return int(diff[0]) if len(diff) else n


class Resident:
    """Token IDs whose KV is valid on both ranks, plus the ring high-water mark ``hw``."""

    def __init__(self, limit: int = REWIND_LIMIT):
        if not 0 <= limit <= REWIND_LIMIT:
            raise ValueError(f'rewind limit must be in [0, {REWIND_LIMIT}]')
        self.limit = limit
        self.tokens: list[int] = []
        self.hw = 0

    def plan(self, prompt, enabled: bool = True) -> tuple[int, str]:
        """Reusable prefix length for a new prompt. Its last token is never reused: it is the first decode
        input. Returns (P, reason); reason is one of
        ``extend`` (the whole resident sequence is a prefix of the prompt), ``hit`` (the prompt minus its last
        token is resident), ``rewind`` (ring-safe rewind into the resident sequence), ``miss`` (no usable common
        prefix), ``unsafe`` (common prefix too far behind the ring high-water mark), ``disabled``, ``empty``."""
        target = len(prompt) - 1
        if not enabled:
            return 0, 'disabled'
        if not self.tokens:
            return 0, 'empty'
        p = common_prefix(self.tokens, prompt[:target])
        if not p:
            return 0, 'miss'
        if self.hw - p > self.limit:
            return 0, 'unsafe'
        if p == target:
            return p, 'hit'
        return p, ('extend' if p == len(self.tokens) else 'rewind')

    def wrote(self, start: int, rows: int) -> None:
        self.hw = max(self.hw, start + rows)

    def reset(self) -> None:
        self.tokens = []
        self.hw = 0

    def commit(self, tokens) -> None:
        self.tokens = list(tokens)
        if self.hw < len(self.tokens):
            raise AssertionError('resident tokens beyond the written high-water mark')
