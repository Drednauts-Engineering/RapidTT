"""A rank of the server on the engine of nn/engine.py, with cards of NumPy arrays (nn_fake.py) and a graph without weights
(nn_toy.py): python -m tests.nn_server takes the options of rapidtt.serve_worker. config/active.json says how many hosts and cards."""
from contextlib import contextmanager
import os

from rapidtt import nets, run, serve_worker
from rapidtt.link import Alone, Link
from rapidtt.nn.engine import StepEngine
from rapidtt.nn.link import MeshLink
from rapidtt.spec import LAYOUT
from tests import nn_toy
from tests.nn_fake import Fake, Wires
import numpy as np


class Pipe(Wires):
    """Wires between two processes, over the stream that the launcher has laid."""
    def __init__(self, link):
        self.link = link

    def swap(self, rank, parts):
        data = b''.join(p.tobytes() for p in parts)
        other, got, at = self.link.both(99, len(data)//4, data)[1-rank], [], 0
        for p in parts:
            got.append(np.frombuffer(other, p.dtype, p.size, at).reshape(p.shape))
            at += p.nbytes
        return got


@contextmanager
def engine(args, *, teardown, slots, pool_tokens, minimum=0):
    """For run.engine()."""
    link = Link.stdio(args.rank) if LAYOUT.ranks > 1 else Alone.stdio()
    cards = Fake(LAYOUT.ranks, LAYOUT.cards, args.rank, Pipe(link) if LAYOUT.ranks > 1 else None)
    if LAYOUT.ranks > 1:
        link = MeshLink(cards, link.source, link.dest)
    model = StepEngine(cards, link, getattr(nn_toy, os.environ['NN_TOY']), None, slots=slots, pool_tokens=pool_tokens, draft=args.dspark, minimum=minimum)
    try:
        yield model
    finally:
        model.close()
        teardown.mesh_closed = True


if __name__ == '__main__':
    run.ON_NN, run.engine, nets.require = True, engine, lambda: None
    raise SystemExit(serve_worker.main())
