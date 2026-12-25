"""What the chunked prefill says in the log, how it calls the four cards there, and the free device memory while the chunk is primed."""
import json,sys

from ..spec import LAYOUT

TICKS_MS=1350000                # of the time stamps, at 1,350 MHz
CARDS=[['ABCD'[LAYOUT.shard(r,c)] for c in range(LAYOUT.cards)] for r in range(LAYOUT.ranks)]


def card(r,c):return CARDS[r][c]


def emit(e,kind,**kw):
    if e.chunk_quiet and kind in ('layer_done', 'primed', 'engram', 'experts_stamps'):
        return
    # Avoid interleaved partial JSON lines on a shared rank stderr pipe.
    line='CHUNK '+json.dumps(dict(rank=e.link.rank,kind=kind,**kw),allow_nan=False,separators=(',',':'))+'\n'
    if len(line)>3930:raise ValueError('oversize profile record')
    sys.stderr.write(line);sys.stderr.flush()


def pools(e):
    """The free bytes of each card, its trace region and then its DRAM, with the margins that the plan cache sets aside."""
    a=e.plans._pools()
    free=[int(room)+((256 if i%2 else 32)<<20) for i,(_,room) in enumerate(a or ())]
    if not free or min(free)<32<<20:raise RuntimeError(('unexpected pool margin',a))
    return free
