"""The last row of a chunk, for Net.tail(): what comes behind a prompt depends on this row alone.

    x = last(cards, y, chunk, tile)         # y: [1, 1, rows, width] in tiles in GDDR, in FP32, BF16 or BFP8: all rows of the chunk, or on every card its own.
                                            # chunk: the rows.Rows of the chunk. x: a line for steps with so many rows in a tile, in BF16: the row, then zeros

If something is to be computed with it before that, in the way of a chunk:

    end(cards, chunk, [(y, small), ...])    # y: [1, n, rows, width]. small: [1, n, 32, width], as y is, gets the 32 rows with the last one. A card that does
                                            # not have it leaves small as it is
    x = last(cards, z, chunk, tile, rows)   # z: what became of them. rows: those of y
"""
from .launch import Launch
from .rows import line


def end(cards, chunk, pairs):
    p, rows, count = Launch(cards), pairs[0][0].shape[2], sum(small.buffer_num_pages() for _, small in pairs)
    what = [n for y, small in pairs for n in (y.buffer_address(), small.buffer_address(), y.buffer_page_size(), y.shape[3]//32, small.buffer_num_pages())]
    p.buffer(0, p.all, 'uint32', -(-count//len(p.all)), page=max(y.buffer_page_size() for y, _ in pairs))
    p.move('nn_last_rows', p.all, common=[cards.number.buffer_address(), chunk.table.buffer_address(), *what], rows=rows, workers=len(p.all),
           divided=rows < chunk.most)
    p.run(cards.number, chunk.table, *(y for y, _ in pairs), *(small for _, small in pairs))


def last(cards, y, chunk, tile, rows=None):
    tt, p, (_, _, tall, width) = cards.tt, Launch(cards), y.shape
    rows, memory, page = rows or tall, line(cards, width, tile), y.buffer_page_size()
    x = tt.allocate_tensor_on_device(tt.TensorSpec(tt.Shape((1, 1, tile, width)), tt.bfloat16, tt.TILE_LAYOUT, memory, tt.Tile((tile, 32))), cards.mesh)
    cores, each = range(memory.shard_spec.grid.num_cores()), memory.shard_spec.shape[1]//32
    p.shard(16, x)
    p.buffer(0, cores, 'uint32', 1, page=192*each)
    p.move('nn_last', cores, common=[t.buffer_address() for t in (cards.number, chunk.table, y)], rows=rows, tall=tall//32, columns=width//32, each=each,
           height=tile, page=page, exponents=y.dtype == tt.bfloat8_b, divided=rows < chunk.most)
    p.run(cards.number, chunk.table, y, x)
    return cards.sum(x) if rows < chunk.most else x
