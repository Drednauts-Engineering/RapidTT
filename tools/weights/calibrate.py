"""Calibrate and convert one target layer at a time. The expert inputs and their routes live in RAM only.
A checkpoint holds the residuals and pre-mix for the next layer, the latest compressed rows, and towards the end
three means for DSpark. No checkpoint uses the just-rounded model to compute the inputs of later layers.
"""
from contextlib import closing
import os
import time

import numpy as np

from rapidtt.spec import LAYOUT, MODEL
from rapidtt.spec.machine import Place
from rapidtt.v41 import reference_experts, expert_store
from tests.kv_formats import bf16

from . import dense, draft, experts, forward, ldlq, make, proposals
from .card import Card


def open_rows(path, *shape, dtype='f'):
    return np.lib.format.open_memmap(path, mode='w+', dtype=dtype, shape=shape)


def advance(card, source, layer, shared, values, level, target):
    """Run the routed experts and make the pages and packets for both shards. The engine can open packets alone for 2/2."""
    if level.calibration is not None:
        with np.load(level.calibration) as z:
            counts = z['counts'][layer]
    else:
        counts = np.zeros(MODEL.moe.experts)
    ranking = experts.ranking(shared.routes, counts)

    def official(e, name):
        return tuple(source.tensor(f'layers.{layer}.ffn.experts.{e}.{name}.{part}') for part in ('weight', 'scale'))

    def feed(group, gates, ups, downs):
        for e, gate, up, down in zip(group, gates, ups, downs):
            rows, slots = np.nonzero(shared.routes == e)
            if len(rows):
                values[rows] += forward.expert(card, shared.x[rows], shared.weights[rows, slots], gate, up, down)

    def resident(made):
        for e, place, pages, packets, _ in made:
            yield e, place, [] if packets else pages, packets, None

    for shard in range(LAYOUT.expert_shards):
        ids = range(shard, MODEL.moe.experts, LAYOUT.expert_shards)
        bits = {e: tuple(int(t[layer, e]) for t in level.experts) for e in ids}
        made = experts.batches(shared, ranking, ids, bits, official, feed)
        experts.write(layer, shard, resident(made), target/'pages'/expert_store.folder(shard), target/'packets'/expert_store.folder(shard))


def matrices(store, target, layer, level, grams):
    hashes = {}
    with ldlq.threads(dense.THREADS):
        for role, part in make.PARTS.items():
            if role == 'engram' and layer not in MODEL.ngram_layers or role == 'head' and layer != MODEL.depth-1:
                continue
            bits = level.bits(part, layer)
            name = f'{role}.{bits}'
            out = make.New(target/'dense'/f'L{layer:02d}.{name}.bin')
            out.write(dense.convert(store, grams, layer, role, bits))
            hashes[name] = out.close()
    return hashes


def retained(folder, first):
    """Files of layers before first that the next one still needs, including after interruption."""
    keep = {folder/f'tap-{l}.npy' for l in MODEL.draft.taps if l < first}
    if 0 < first < MODEL.depth:
        keep.add(folder/f'rows-{first}.npy')
        lookup = MODEL.layers[first].mixer.lookup
        if lookup and lookup.source < first:
            keep.add(folder/f'kv-{lookup.source}.npy')
    return keep


def clean(folder, first):
    keep = retained(folder, first)
    for pattern in ('rows-*.npy', 'kv-*.npy', 'tap-*.npy'):
        for path in folder.glob(pattern):
            if path not in keep:
                path.unlink()


def one(card, store, source, tokens, sizes, layer, level, target, folder):
    n = len(tokens)
    old = np.load(folder/f'rows-{layer}.npy', 'r') if layer else None
    state = open_rows(folder/f'rows-{layer+1}.npy', n, MODEL.hc.streams, MODEL.hidden+1)
    means = open_rows(folder/f'tap-{layer}.npy', n, MODEL.hidden, dtype='<u2') if layer in MODEL.draft.taps else None
    lookup = MODEL.layers[layer].mixer.lookup
    records = None
    if lookup:
        path = folder/f'kv-{lookup.source}.npy'
        records = open_rows(path, n, MODEL.attention.kv_dim, dtype='<f2') if layer == lookup.source else np.load(path, 'r')
    x, values, scale = np.empty((n, MODEL.hidden), 'f'), np.empty((n, MODEL.hidden), 'f'), np.empty(state.shape[:2], 'f')
    batches = list(forward.chunks(sizes))
    with closing(forward.Target(card, store, layer)) as block:
        for r, cuts in batches:
            if old is not None:
                h, pre = old[r, :, :-1], old[r, :, -1]
            else:
                h = np.repeat(forward.widen(store._whole('token_embd.weight')[tokens[r]])[:, None], MODEL.hc.streams, axis=1)
                pre = np.zeros(h.shape[:2], 'f')
                pre[:, 0] = 1
            if means is not None:
                means[r] = forward.narrow(h.mean(axis=1))
            block.count = max(0, forward.GRAM_ROWS-r.start)
            state[r, :, :-1], state[r, :, -1], scale[r], act, values[r] = block.rows(
                h, pre, tokens[r], cuts, None if records is None else records[r])
            x[r] = bf16(act)
        router = block.read('ffn_gate_inp.weight')
        routes, _ = reference_experts.route(x @ router.T, block.read('exp_probs_b.bias'))
    result = matrices(store, target, layer, level, block.grams)
    del block
    shared = experts.Layer(layer, x, routes, router, card)
    advance(card, source, layer, shared, values, level, target)
    for r, _ in batches:
        state[r, :, :-1] += scale[r, :, None]*values[r, None]
        if not np.isfinite(state[r]).all():
            raise ValueError(f'nonfinite residual in layer {layer}')
    for a in state, records, means:
        if a is not None:
            a.flush()
    return result


def record(store, source, tokens, sizes, level, target, folder, state, save):
    """Stop at any time. Only after all files of a layer are ready does its output replace its input."""
    if state.get('recorded'):
        return
    clean(folder, len(state['dense']))             # also if interrupted after the checkpoint, before unlinking
    with closing(Card()) as card, ldlq.threads(experts.THREADS):
        for layer in range(len(state['dense']), MODEL.depth):
            start = time.monotonic()
            state['dense'][str(layer)] = one(card, store, source, tokens, sizes, layer, level, target, folder)
            save()
            clean(folder, layer+1)
            print(f'target: made layer {layer} in {time.monotonic()-start:.1f} s', flush=True)
        proposals.record(card, store, tokens, sizes, folder)
        state['recorded'] = True
        save()


def finish(config, target, folder, state, save):
    """Use the draft converter only after closing the card. At most four processes of three BLAS threads each."""
    workers = max(1, min(4, int(os.environ.get('OMP_NUM_THREADS', os.cpu_count()))//draft.EXPERT_THREADS))
    for name, size, parts in draft.files(config, Place(folder, 'calibration of DSpark')):
        if name in state['draft']:
            continue
        out = make.New(target/'draft'/name)
        with make.results([make.File(name, size, parts)], workers if workers > 1 and len(parts) > 1 else 0) as made:
            for p in made:
                out.write(p)
        state['draft'][name] = [size, out.close(size)]
        save()
        print(f'draft: made {name}', flush=True)
