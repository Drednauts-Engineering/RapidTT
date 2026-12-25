"""The n-gram hash: which rows of the table the last tokens of a text look up.

The hash of 2..order tokens is the XOR of their compressed IDs, each times an odd factor. Every number of tokens and every
head takes it modulo a prime of its own, and the rows of the table are divided among them. The official code of DeepSeek V4.1
derives all of this from the tokenizer and the config (inference/engram.py of the release, and again tests/test_spec_ngram.py),
that of Qwen4 from the config alone: derive().
"""
from dataclasses import dataclass

import numpy as np

from .model import ConvNGram, primes


@dataclass(frozen=True)
class Hash:
    """Python integers, because products and offsets of single rows are computed in every step."""
    tokens: list | range                    # token -> compressed ID, the same without case, accents and outer spaces
    pad: int                                # token before the start of a text
    factors: dict                           # layer -> of the last token, the one before it, ...
    primes: dict                            # layer -> number of rows for each (number of tokens, head)
    offsets: dict                           # layer -> the first of these rows


def derive(model, seed=1234):
    """The hash of a model with ConvNGram layers. seed: the one of the official code, for the config does not have it."""
    n, word, sizes = model.ngram, (1 << 64)-1, primes(model.ngram.first, model.ngram.rows*len(model.ngram_layers))

    def mix(x):                             # splitmix64
        x = (x ^ x >> 30)*0xBF58476D1CE4E5B9 & word
        x = (x ^ x >> 27)*0x94D049BB133111EB & word
        return x ^ x >> 31
    most, factors, rows, offsets = max(1, ((1 << 63)-1)//model.vocab//2), {}, {}, {}
    for i, layer in enumerate(model.ngram_layers):
        factors[layer] = [2*(mix(seed + 10007*i + 0x9E3779B97F4A7C15*(k+2) & word) % most)+1 for k in range(n.order)]
        rows[layer] = sizes[i*n.rows:(i+1)*n.rows]
        offsets[layer] = [sum(rows[layer][:k]) for k in range(n.rows)]
    return Hash(range(model.vocab), n.pad, factors, rows, offsets)


def load(path, model):
    if model.ngram is None:
        return None
    if isinstance(model.ngram, ConvNGram):
        return derive(model)
    with np.load(path) as data:
        tokens, factors, primes = (data[k] for k in ('tokens', 'factors', 'primes'))
    layers = len(model.ngram_layers)
    if (tokens.shape != (model.vocab,) or tokens.max() != model.ngram.tokens-1 or
            factors.shape != (layers, model.ngram.order) or primes.shape != (layers, model.ngram.rows) or
            primes.sum(axis=1).tolist() != [model.layers[l].ngram.table for l in model.ngram_layers]):
        raise ValueError(f'{path} does not belong to {model.name}')
    offsets = (np.cumsum(primes)-primes.ravel()).reshape(primes.shape)
    by_layer = [dict(zip(model.ngram_layers, a.tolist())) for a in (factors, primes, offsets)]
    return Hash(tokens.tolist(), model.ngram.pad, *by_layer)
