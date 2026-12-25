"""One SFPU task owns four heads across the whole live sparse row."""
from ..spec import LAYOUT
from .index import program


def softmax(g, sinks, p, config, part=None):
    # A four-row face strip holds 16 columns. Two strips per chunk plus
    # the broadcast sink fit in one (local) or three (sparse) FP32 tiles.
    pages = 1 + int(config['RAPIDTT_TILED_CHUNKS'])//8
    row = (g.tt.float32, 4096, pages)
    header = (g.tt.uint32, 64, 1)
    split = 'RAPIDTT_TP' in config
    args = (g.slots, LAYOUT.heads(part).start) if split else (g.slots,)
    program(g, 'v41_attention_softmax', [g.ctrl, sinks, p], work=g.batch*(8 if 'DRAFT_CARD' in config else 4 if split else 16),
            buffers={0: row, 8: header, 9: header, 16: row},
            config=config, args=args, unpack=(0,))
