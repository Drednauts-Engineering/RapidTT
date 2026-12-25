"""Calibration on a CPU. Text readers supply (kind, text), the model supplies encode, embed and a step through one block.
Only the hashes and sizes of the inputs belong to a set. Keep the intermediate states on the machine that does the conversion.
"""
import hashlib

import numpy as np


def inputs(texts, encode, length=1024, rows=8192):
    """Token lists for independent sequences, and a record of their sources. At most `length` rows per sequence and `rows` in total."""
    chunks, sources = [], []
    for kind, text in texts:
        if not text.strip():
            continue
        ids = encode(text)[:rows]
        if not len(ids):
            continue
        sources.append(dict(kind=kind, sha256=hashlib.sha256(text.encode()).hexdigest(), rows=len(ids)))
        chunks.extend(ids[i:i+length] for i in range(0, len(ids), length))
        rows -= len(ids)
        if not rows:
            break
    if not chunks:
        raise ValueError('no calibration text')
    tokens = np.concatenate(chunks).astype('<i8')
    return chunks, dict(documents=sources, rows=len(tokens), sha256=hashlib.sha256(tokens.tobytes()).hexdigest(), length=length)


def blocks(chunks, depth, embed, advance, state, save):
    """A forward pass, one block at a time; advance(i, x, cuts) observes its inputs and returns the new residual tensor.
    save(state, blocks=..., streams=...) replaces one checkpoint atomically. Return the final residual. The caller owns the checkpoint.
    """
    import torch
    ends = np.cumsum(list(map(len, chunks))).tolist()
    cuts = [slice(end-len(chunk), end) for end, chunk in zip(ends, chunks)]
    if state.exists():
        with np.load(state) as z:
            first, x = int(z['blocks']), torch.from_numpy(z['streams'])
    else:
        first, x = 0, embed(torch.cat(chunks))
    for i in range(first, depth):
        x = advance(i, x, cuts)
        save(state, blocks=i+1, streams=x.numpy())
    return x


def moment(shared, x, weight, prior=512, damping=.30):
    """Torch FP32: the mean over all rows as a prior, plus routed rows weighted as they contribute to the squared error.
    shared: the mean second moment. x [rows, inputs], weight [rows, 1]. An expert never selected receives just the prior.
    """
    y = x * weight
    h = (y.T @ y)*(len(y)/max(float(weight.square().sum()), 1e-12)) + prior*shared
    h.diagonal().add_(damping*h.diagonal().mean().clamp_min(1e-9))
    return h
