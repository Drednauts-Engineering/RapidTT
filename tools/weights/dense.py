"""The matrices of the model beside the experts: BFP4 fitted to the Gram matrices of their inputs, BFP8 rounded."""
import numpy as np

from rapidtt.spec import MODEL
from rapidtt.v41.dense_pages import ROLES

from . import ldlq
from .pages import exact, rounded

DAMP, ROWS, THREADS = .04, 2048, 2              # rows of a matrix that are rounded together; threads of BLAS (ldlq.threads)
SUFFIX = {role: suffix for suffix, role in ROLES.items()}
GRAM = dict(qa='qa', qb='qb', oa='oa', ob='ob', gate='gu', up='gu', down='down')
GROUPS = MODEL.attention.out_groups             # of output_a, each with inputs of its own


def tensors(layer, role):
    """Names of the matrices whose pages follow each other in the file of a role."""
    if role == 'head':
        return [SUFFIX[role]]
    return [f'blk.{layer}.{s}' for s in (SUFFIX[role], *(['attn_kv.weight'] if role == 'qa' else []))]


def square(gram, k):
    """The Gram matrix [k, k] from its recorded upper blocks: for every 256 columns the rows down to their end."""
    if gram.shape == (k, k):                 # when fitted right after calibration, without a recording
        return gram
    h, at = np.empty((k, k), np.float32), 0
    for stop in range(256, k+1, 256):
        part = gram[at:at+stop]
        h[:stop, stop-256:stop] = part
        h[stop-256:stop, :stop-256] = part[:stop-256].T
        at += stop
    if at != len(gram):
        raise ValueError(f'the recorded Gram matrix is not for {k} inputs')
    return h


def pages(store, recorded, layer, role, bits):
    """The pages of a role of a layer. store: official.Store. recorded: Place of the Gram matrices of the inputs."""
    if bits == 8:
        return convert(store, None, layer, role, bits)
    if role not in GRAM:
        raise ValueError(f'the inputs of {", ".join(tensors(layer, role))} were not recorded, so there is only BFP8 of it')
    with ldlq.threads(THREADS), np.load(recorded.file(f'L{layer:02d}.npz')) as grams:
        return convert(store, grams, layer, role, bits)


def convert(store, grams, layer, role, bits):
    out = []
    # The inputs of Q_b were recorded before the learned scale of the norm, which its pages contain.
    scale = store._whole(f'blk.{layer}.attn_q_a_norm.weight') if role == 'qb' else None
    for name in tensors(layer, role):
        n, k = store.specs[name]['shape']
        if bits == 8:
            out.append(rounded(name, np.frombuffer(store.read(name, transient=True), '<u2').reshape(n, k), 8, scale))
            continue
        groups = GROUPS if role == 'oa' else 1
        for g in range(groups):
            key = GRAM[role]+(str(g) if groups > 1 else '')
            u = ldlq.card_factor(f'{name} ({key})', square(grams[key], k), DAMP, ldlq.by_lapack)
            first, last = g*n//groups, (g+1)*n//groups
            for row in range(first, last, ROWS):
                w = (store._rows(name, row, min(row+ROWS, last)).astype('<u4') << 16).view(np.float32)
                out.append(exact(name, ldlq.quantize(w if scale is None else w*scale, u, 4), 4))
    return np.concatenate(out)
