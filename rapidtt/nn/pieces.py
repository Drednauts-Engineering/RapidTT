"""32 rows of a chunk as a line, for what has only a program for steps: so the tests read the logits of a long text."""
from .launch import Launch


def move(cards, line, chunk, piece):
    """The rows 32 piece .. 32 piece+31 of `chunk` into a line."""
    p = Launch(cards)
    p.move('nn_pieces', p.all, common=[line.buffer_address(), chunk.buffer_address(), piece],
           tiles=chunk.shape[-1]//32, each=line.memory_config().shard_spec.shape[1]//32)
    p.run(chunk, line)
