"""The logits behind a prompt from the chunk that has read it to the end, without a step that computes its last row again.

A chunk leaves out what nobody reads of its last layer: all behind the window of attention. Of its last row somebody does read that. So it goes through
the last layer and the head as the only row of a step (execution.Step with `first`), with the programs of the steps. What a step has at that place the
chunk has, too, and puts it there (chunk.place): the streams, the input of attention, and the records that a layer before it has selected.

Nothing changes for the caller: BatchDriver runs a step with the last token of a prompt, as ever. Executor.run takes this one instead if the chunk has
that row and none has run since. Otherwise it computes the row in all layers."""
from types import SimpleNamespace

import numpy as np

from ..spec import LAYOUT, MODEL
from .chunk_agree import status
from .executor import Step

LAST = MODEL.depth-1


class LastRow(Step):
    def __init__(self, engine, chunk):
        super().__init__(engine, 1, engine.micro, True, LAST)
        self.chunk, self.there = chunk, None

    def prime(self, ids, slot):
        """Behind the first chunk of all: TT-NN compiles the programs, and records those of the step. The row comes from another card if that one has it."""
        engine, rows, part = self.chunk._e, len(ids), len(ids)//LAYOUT.parts
        for at in range(part-1, rows, part):    # one of every card
            self.offer(None, at, ids[at], at)
            self.stage(engine, [ids[at-3:at+1]], [at], [slot])
        status(engine.link, 52, True)           # what waits for the other host does not wait for its compiler
        logits = self.execute(engine, True)
        self.forget()
        if logits is not None and not np.isfinite(logits).all():
            raise ValueError('the last row of the first chunk has logits that are not finite')

    def offer(self, sequence, position, token, row):
        """The chunk that has just run has this position of a sequence as one of its rows. Nobody else may have the row: a slot can change hands."""
        self.there = SimpleNamespace(sequence=sequence, position=position, token=token, row=row)

    def forget(self):
        self.there = None

    def takes(self, sequences, positions, histories, predict):
        """Whether these rows of a step are this one."""
        a = self.there
        return bool(a and predict and len(positions) == 1 and sequences[0] is a.sequence and positions[0] == a.position and histories[0][-1] == a.token)

    def stage(self, engine, histories, positions, slots):
        self.hold.clear()
        self.inputs = positions, slots
        group, = self.groups
        group.stage(engine, histories, positions, slots, self.hold)
        self.chunk.place(group, self.there.row)


def pick(graph, src, page, dst):
    """The program that makes all of dst a row of src, which begins with this page and goes on in the pages behind it."""
    size, pages, whole = src.buffer_page_size(), dst.buffer_page_size(), dst.shape[0]*dst.buffer_page_size()
    block, grid = min(size, pages, 4096), graph.device.compute_with_storage_grid_size()
    if whole % block or size % block or pages % block or whole > block*grid.x*grid.y:           # a core moves one block
        raise ValueError(f'no row of {tuple(src.shape)} for {tuple(dst.shape)}')
    graph.op('v41_pick_row', [src, dst], [size, pages, page, block], work=whole//block, scratch=block)
