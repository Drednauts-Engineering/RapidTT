"""The best word of every row in two steps: some words that a copy of the matrix in fewer bits likes best, and of these the best one by the matrix
itself. For head.py. kernels/nn_again.hpp says how the second step works.

    lists = ...                                             # [1, 1, rows, 2*many]: what a product with the copy gives (best.py)
    y = again(cards, x, lists, many, head, reach)           # as best.py gives it for one word: [1, 1, rows, 1], or [1, 1, rows, 2] for Best.of_all()
"""
import numpy as np

from .best import Best
from .dense import FIDELITY
from .launch import Launch
from .weights import TILE_BYTES


def again(cards, x, lists, many, head, reach, rows=None):
    """x: the line that the copy has got. head: the Head, whose outputs are the words of this card: if it has only some, the lists number these from 0 on, and what comes back
    has the numbers of all. reach: a word whose logit by the copy is that much less than that of the first one is not looked at again."""
    (run,), p, tall, shard = head.runs, Launch(cards), x.shape[-2], x.memory_config().shard_spec
    (high, columns), (format,), (inputs,) = head.piece, run.formats, run.rows
    every, half, units = len(p.all), -(-inputs//2), tall*many
    workers = min(units, every-1)                           # the last core is the root of the input
    mine, halves, page = -(-units//workers), (half, inputs-half), -(-many//8)*64
    for side, count in enumerate(halves):
        p.buffer(side, p.all, 'bf16', max(count, 1), tile=(tall, 32))
        p.buffer(2+side, p.all, format, 2*max(count, 1))
    p.buffer(4, p.all, 'uint32', 1, page=2*mine*page+-(-mine//4)*64)
    p.buffer(5, p.all, 'uint32', 1, page=64)
    p.buffer(6, p.all, 'uint32', 1, page=-(-tall//every)*(16*many+64)+64)
    p.buffer(16, p.all, 'fp32', 2, tile=(tall, 32))
    for _ in range(3):
        p.semaphore()
    best = Best(cards, 1, head.words, head.vocabulary)
    y = best._tensor(tall, 1 if cards.n == 1 else 2)
    line = dict(each0=shard.shape[1]//32, each1=0, whole0=0, whole1=0, root=every-1, last=every-1)
    shape = dict(inputs=1, rows0=inputs, rows1=0, portion=half, each=head.each, columns=columns, block=high, act=0, cards=cards.n, k=1, tile=64*tall,
                 rows=tall, many=many, workers=workers, apart=(every-1)//workers, all=every, prefix=head.first, gap=head.gap)
    common = [t.buffer_address() for t in (cards.number, x, lists, run.matrices[0], y)]
    common.append(rows.table.buffer_address() if rows else 0)
    for noc in (0, 1):
        p.move('nn_again_io', p.all, noc, common=common, size=TILE_BYTES[format], span=run.cores, words=head.words, reach=np.float32(reach).view('<u4'), **line, **shape)
    p.compute('nn_again_compute', p.all, fidelity=FIDELITY, full=True, **shape)
    p.run(x, lists, run.matrices[0], *([rows.table] if rows else ()), y)
    return y
