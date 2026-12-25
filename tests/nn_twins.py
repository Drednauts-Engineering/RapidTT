"""An engine that has every step two times: with the weights that the memory brings before their turn (nn/ahead.py), and with the same matrices when the
cores read them.

    with twins() as read:
        engine = ...                                    # its programs are compiled and recorded, and so are those of `read`
    with patch.dict(engine.programs, read(engine)):     # now its steps are the ones that read
"""
from contextlib import contextmanager
from unittest.mock import patch

from rapidtt.nn import draw, moe
from rapidtt.nn.engine import Program


@contextmanager
def reading(cards):
    """The cores read all weights. The ring stays in the L1."""
    ring, cards.ahead = cards.ahead, None
    try:
        for m in ring.matrices:
            m.ring = None
        with patch.object(moe, 'ROOM', moe.ROOM-ring.size):
            yield
    finally:
        cards.ahead = ring
        for m in ring.matrices:
            m.ring = ring


@contextmanager
def twins():
    """All of them are compiled before anything is recorded: what is new later may stand where a recording writes."""
    found, compile, record = {}, Program.compile, Program.record

    def compile_both(p):
        begun = p.cards.ahead.begun if p.cards.ahead else 0
        compile(p)
        if p.cards.ahead and p.cards.ahead.begun > begun:
            found[p] = Program(p.cards, p.run)
            with reading(p.cards):
                compile(found[p])

    def record_both(p):
        record(p)
        if p in found:
            with reading(p.cards):
                record(found[p])
    def programs(engine):
        for p, told in [(p, told) for p, told in engine.tolds.items() if p in found]:       # what the cards tell of the rows comes down elsewhere
            arrays, f = found[p].answer.arrays[-1], told.form
            engine.tolds[found[p]] = draw.Told(arrays, f.cards//len(arrays), (told.tall, f.each, f.cores), f.words, f if f.limit else None)
        return {key: found[p] for key, p in engine.programs.items() if p in found}
    with patch.object(Program, 'compile', compile_both), patch.object(Program, 'record', record_both):
        yield programs
