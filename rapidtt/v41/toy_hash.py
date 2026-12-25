"""The toy models (toy.py, toy_slots.py) keep 64-bit hashes of all that a row reads, in place of activations."""
import numpy as np

M1 = np.uint64(0xbf58476d1ce4e5b9)
M2 = np.uint64(0x94d049bb133111eb)
GOLD = np.uint64(0x9E3779B97F4A7C15)
_COEF = (np.arange(1, 321, dtype=np.uint64) * GOLD) | np.uint64(1)


def mix(x):
    x = np.asarray(x, dtype=np.uint64)
    with np.errstate(over='ignore'):
        z = x + GOLD
        z = (z ^ (z >> np.uint64(30))) * M1
        z = (z ^ (z >> np.uint64(27))) * M2
        return z ^ (z >> np.uint64(31))


def fold(values, salt=0):
    v = np.asarray(values, dtype=np.uint64).ravel()
    with np.errstate(over='ignore'):
        coef = _COEF[:len(v)] if len(v) <= len(_COEF) else (np.arange(1, len(v) + 1, dtype=np.uint64) * GOLD) | np.uint64(1)
        acc = np.sum(mix(v + np.uint64(salt)) * coef, dtype=np.uint64)
        return int(mix(np.asarray([acc], np.uint64) + np.uint64(len(v)))[0])


def u(x):
    return np.uint64(int(x) & 0xFFFFFFFFFFFFFFFF)


def easy_next(token):
    """The continuation the toy target usually prefers (and the toy drafter guesses)."""
    return (int(token) * 7 + 3) % 30000 + 100
