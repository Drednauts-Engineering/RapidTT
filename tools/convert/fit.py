"""Rounding to BFP with error feedback: LDLQ, which is GPTQ for neighbours that share an exponent.

A matrix W [inputs, outputs] is stored as Q, and E = W-Q changes its outputs by E'x. In the mean of the squares that is tr(E'HE), where
H = E[x x'] is the second moment of its inputs, and with H = R'R, R upper triangular, it is the sum over the inputs i of

    R[i, i]^2 * |E[i] + sum over k > i of R[i, k]/R[i, i]*E[k]|^2

So the inputs are rounded from the last to the first, and each together with what the errors of those behind it add to it. The 16 values
that share an exponent belong to one input and all count the same, so their exponent is the one that weights.pack() finds. In
tools/weights/ldlq.py they are inputs of one output, which takes more.

The work goes to threads that each use BLAS for themselves, OMP_NUM_THREADS of them: threads within BLAS wait for each other after every
product, which takes most of the time where other programs run as well. Its code for AVX2 is three times as fast as the one that NumPy 1.26
takes for a CPU that is newer than itself: OPENBLAS_CORETYPE=Haswell. The commands here set it. With other code the last bits of the
products are others, and with them one value in a hundred. What is left of the error stays the same (.02 %).
"""
from ctypes import c_int, c_int64, c_void_p
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from rapidtt.nn.weights import BITS, TILE, TILE_BYTES
from rapidtt.ops import backend
from tools.weights.ldlq import threads

from .release import fp32
from .tiles import workers

BLOCK, OUTPUTS = 256, 512           # inputs whose errors go to the others in one product, outputs that a thread takes at a time
DAMP = .1                           # added to the diagonal of H, in units of its mean


def cholesky(a):
    """The upper triangle of a becomes R with R'R = a. The rest stays."""
    n, done = len(a), {}
    cuts = [slice(i, min(i+OUTPUTS, n)) for i in range(0, n, OUTPUTS)]
    inverse = [None]*len(cuts)

    def tile(i, j):
        for k in range(i):
            done[k, i].result(), done[k, j].result()
        above, down, across = slice(0, cuts[i].start), cuts[i], cuts[j]
        a[down, across] -= a[above, down].T @ a[above, across]
        if i == j:
            r = np.linalg.cholesky(a[down, across].astype('d')).T
            a[down, across], inverse[i] = r, np.linalg.inv(r).T.astype('f')
        else:
            done[i, i].result()
            a[down, across] = inverse[i] @ a[down, across]
    for i in range(len(cuts)):                          # in this order nobody waits for one that has not begun
        for j in range(i, len(cuts)):
            done[i, j] = workers().submit(tile, i, j)
    for job in done.values():
        job.result()


class Fit:
    """Rounds matrices that share their inputs."""
    def __init__(self, h, damp=None):
        """h [inputs, inputs]: their second moment, of any scale. An input that was always zero is rounded to the nearest. damp: instead of DAMP."""
        d = np.diagonal(h)
        self.inputs = np.argsort(d, kind='stable')      # the largest are rounded first: the most others can make up for their errors
        self.back, h = np.empty(h.shape, 'f'), np.asarray(h, 'f')
        r = self.back

        def gather(i):              # np.take() lets other threads run
            np.take(np.take(h, self.inputs[i:i+OUTPUTS], 0), self.inputs, 1, r[i:i+OUTPUTS], 'clip')
        list(workers().map(gather, range(0, len(r), OUTPUTS)))
        r[np.diag_indices_from(r)] += (damp or DAMP)*d.mean(dtype='d') or 1
        with threads(1):
            cholesky(r)
        r /= np.diagonal(r)[:, None].copy()

    def __call__(self, w, format, bits=None):
        """The tiles of w [inputs, outputs], as pack() makes them. w: in FP32, or as Release.raw() has it. bits: 5 for BFP8 with five significant bits."""
        n, across, f = len(w), -(-w.shape[1]//TILE), backend().rapid_nn_fit
        f.argtypes = c_void_p, c_void_p, c_void_p, c_void_p, c_int64, c_int64, c_int, c_void_p, c_int64
        out = np.zeros((-(-n//TILE), across, TILE_BYTES[format]), np.uint8)

        def fit(first):
            part = fp32(w[:, first:first+OUTPUTS])
            tiles = -(-part.shape[1]//TILE)
            e = np.zeros((n, tiles*TILE), 'f')          # the weights, and then their errors
            e[:, :part.shape[1]] = part[self.inputs]
            for end in range(n, 0, -BLOCK):
                rows = slice(max(end-BLOCK, 0), end)
                more, back = self.back[rows, end:] @ e[end:], np.ascontiguousarray(self.back[rows, rows])
                if f(*(a.ctypes.data for a in (e[rows], more, back, self.inputs[rows])), len(more), tiles, bits or BITS[format],
                     out[:, first//TILE:].ctypes.data, across):
                    raise ValueError(f'cannot round {w.shape} to {format}')
        with threads(1):
            list(workers().map(fit, range(0, w.shape[1], OUTPUTS)))
        return out.reshape(-1, out.shape[-1])


class Moments:
    """A directory with second moments, as moments.py makes it. Its index.json has `about`, which says of what texts they are, and `files`:
    the name of a matrix in a set -> the name of the file, an array in FP32 for np.load(). Matrices with the same inputs share it. A matrix
    that has several below each other, as experts are stored, has a list with a file for each. That can be the same one again and again."""
    def __init__(self, folder):
        self.folder, index = Path(folder), json.loads((Path(folder)/'index.json').read_text())
        self.about, self.files = index['about'], index['files']
        self.fit = lru_cache(1)(lambda file: Fit(np.load(self.folder/file, 'r')))

    def __contains__(self, name):
        return name in self.files

    def moment(self, name):
        """The second moment itself, or None"""
        return np.load(self.folder/self.files[name], 'r') if isinstance(self.files.get(name), str) else None

    def __getitem__(self, name):
        """What rounds this matrix: a Fit, or as many as it has below each other."""
        files = self.files[name]
        if isinstance(files, str):
            return self.fit(files)

        def each(w, format):
            n = len(w)//len(files)
            return np.concatenate([self.fit(file)(w[i*n:(i+1)*n], format) for i, file in enumerate(files)])
        return each
