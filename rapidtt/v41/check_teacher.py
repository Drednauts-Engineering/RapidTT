"""Dump teacher-forced logits, a rank on each host with their standard streams connected. Not a decode benchmark.

Give all ranks the same local JSONL, one {"ids":[[0,5,223]],"tokens":1}
per line (tokens optional). Row i follows exactly ids[:i+1], including EOS.
The last rank writes OUT/0.npy and OUT/0.ids, etc. Run --chunk 1 in a separate
output directory for an ordinary step-by-step baseline for tools/quality.py.
The engine is the one that serves (run.engine()), only without a draft.
"""
import argparse
from contextlib import contextmanager, ExitStack
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np

from .. import run
from ..link import HELLO
from ..run import VOCAB
from ..spec import LAYOUT


def read_inputs(path, context):
    requests = []
    with path.open(encoding='utf8') as f:
        for line, raw in enumerate(f, 1):
            item = json.loads(raw)
            if (not isinstance(item, dict) or set(item) - {'ids', 'tokens'} or
                    type(item.get('tokens', 1)) is not int or item.get('tokens', 1) != 1):
                raise ValueError(f'{path}:{line}: expected ids and optional tokens=1')
            ids = item.get('ids')
            if isinstance(ids, list) and len(ids) == 1 and isinstance(ids[0], list):
                ids = ids[0]
            if (not isinstance(ids, list) or not 1 <= len(ids) <= context or
                    any(type(t) is not int or not 0 <= t < VOCAB for t in ids)):
                raise ValueError(f'{path}:{line}: expected one sequence of 1..{context} valid input IDs')
            requests.append(ids)
    if not requests:
        raise ValueError(f'{path}: no teacher requests')
    return requests


@contextmanager
def _checked(link):
    # A local file/validation failure must not leave the peer entering the
    # next blocking graph receive or the final success barrier alone.
    ready = bytearray(32)
    try:
        yield
        ready[0] = 1
    finally:
        link.send(HELLO, 45, 1, ready)
        peer = link.recv(HELLO, 45, 1, len(ready)) if LAYOUT.ranks > 1 else ready
    if peer != ready:
        raise RuntimeError('peer failed teacher output checks')


def dump(model, request, ids, chunk, out, ref=None):
    """ref: None, ('dump', DIR) or ('screen', DIR) -- see teacher_reference.py (the last rank only)."""
    from ..engine import Sequence
    link = model.link
    head = link.rank == run.HEAD        # it has the logits
    refobj = None
    width = min(chunk, model.micro)  # A single causal group cannot span waves.
    seq = [Sequence()]
    count = len(ids)
    logits_path, ids_path = out / f'{request}.npy', out / f'{request}.ids'
    with ExitStack() as stack:
        with _checked(link):
            model.reserve(seq)
            stack.callback(model.retire, seq)
            if head:
                out.mkdir(parents=True, exist_ok=True)
                tmp = Path(stack.enter_context(TemporaryDirectory(dir=out)))
                data = stack.enter_context((tmp / logits_path.name).open('wb'))
                np.lib.format.write_array_header_1_0(data, dict(
                    descr='<f4', shape=(count, VOCAB), fortran_order=False))
                expected = data.tell() + count * VOCAB * 4
                if ref is not None:
                    from .teacher_reference import RefDump, RefScreen
                    refobj = (RefDump if ref[0] == 'dump' else RefScreen)(ref[1], request, ids)
        seconds = 0.
        for start in range(0, count, width):
            block = ids[start:start+width]
            before = time.monotonic()
            logits = model.run(seq, [block], True, full=True)
            seconds += time.monotonic() - before
            with _checked(link):
                predictions = model.last_ids
                if len(predictions) != len(block) or any(not 0 <= t < VOCAB for t in predictions):
                    raise FloatingPointError(f'invalid teacher predictions at row {start}')
                if not start:
                    first = predictions[0]
                if head:
                    if (not isinstance(logits, np.ndarray) or logits.shape != (len(block), VOCAB)
                            or logits.dtype != '<f4' or not np.isfinite(logits).all()):
                        raise FloatingPointError(f'invalid teacher logits at row {start}')
                    logits.tofile(data)
                    if refobj is not None:
                        refobj.add(logits, start)
                elif logits is not None:
                    raise RuntimeError('unexpected teacher logits')
        with _checked(link):
            if seq[0].tokens != ids:
                raise RuntimeError('wrong teacher input history')
            if head:
                data.close()
                if Path(data.name).stat().st_size != expected:
                    raise OSError('incomplete teacher logits')
                sidecar = tmp / ids_path.name
                sidecar.write_text(','.join(map(str, ids)) + '\n', encoding='ascii')
                sidecar.replace(ids_path)
                Path(data.name).replace(logits_path)
                refres = refobj.close() if refobj is not None else {}
    if head:
        # whoever starts the ranks keeps the JSON beginning with "step" apart.
        return dict(step=request, mode='teacher_forced', request=request, count=count,
                    chunk=chunk, group_width=width, seconds=seconds,
                    logits=str(logits_path), ids=str(ids_path), first_id=ids[0], last_id=ids[-1],
                    first_prediction=first, last_prediction=predictions[-1], **refres)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--rank', type=int, choices=range(LAYOUT.ranks), default=0, required=LAYOUT.ranks > 1)
    p.add_argument('--chunk', type=int, help='causal rows per step (default: as many as the engine takes at once)')
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--out', type=Path, default=Path('teacher'))
    refs = p.add_mutually_exclusive_group()
    refs.add_argument('--ref-dump', type=Path, help='last rank: write the reference arrays here (teacher_reference.py)')
    refs.add_argument('--ref-screen', type=Path, help='last rank: score against the reference arrays here')
    args = p.parse_args()
    options = run.options(['--rank', str(args.rank), '--graph', '--verify-logits'])
    from .executor import MICRO
    chunk = MICRO if args.chunk is None else args.chunk
    if not 1 <= chunk <= MICRO:
        p.error(f'--chunk is 1 to {MICRO}')
    requests = read_inputs(args.inputs, run.CONTEXT)
    with run.engine(options) as model:
        # Include the total so asymmetric EOF is detected before either rank runs.
        for ids in requests:
            model.link.hello([ids], len(requests), False, chunk)
        for request, ids in enumerate(requests):
            ref = (('dump', args.ref_dump) if args.ref_dump else ('screen', args.ref_screen) if args.ref_screen
                   else None)
            stats = dump(model, request, ids, chunk, args.out, ref)
            if stats is not None:
                print(json.dumps(stats, allow_nan=False), file=sys.stderr, flush=True)


if __name__ == '__main__':
    main()
