"""The resizing of pictures as Torchvision and OpenCV do it, to the last bit, without the two: an encoder gets the pixels that its release
makes. Pillow has the same filters with other roundings.

Both go along the width first, then along the height."""
import numpy as np


# ---- Torchvision: numbers from 0 to 255 ----------------------------------------------------------------------------------

def _cubic(x):
    x, a = np.abs(x), -.5
    return np.where(x < 1, ((a+2)*x-(a+3))*x*x+1, np.where(x < 2, (((x-5)*x+8)*x-4)*a, 0.))


def _lanczos(x):
    return np.where(np.abs(x) < 3, np.sinc(x)*np.sinc(x/3), 0.)


FILTERS = dict(bicubic=(_cubic, 2), lanczos=(_lanczos, 3))      # and how far they reach


def _filtered(x, n, kind):
    """The first dimension resized to n. The weights are integers of 16 bits, with as many fractional bits as the largest one leaves."""
    (curve, reach), scale = FILTERS[kind], len(x)/n
    wide = max(1., scale)
    center = scale*(np.arange(n)+.5)
    first = np.maximum((center-reach*wide+.5).astype(np.int64), 0)
    last = np.minimum((center+reach*wide+.5).astype(np.int64), len(x))
    at = first[:, None]+np.arange((last-first).max())
    weights = np.where(at < last[:, None], curve((at-center[:, None]+.5)/wide), 0.)
    weights /= weights.sum(1, keepdims=True)
    bits = next((b for b in range(22) if int(.5+weights.max()*(1 << b+1)) >= 1 << 15), 22)
    weights = np.trunc(weights*(1 << bits)+np.where(weights < 0, -.5, .5)).astype(np.int32)
    out = np.empty((n, *x.shape[1:]), np.uint8)
    for i in range(n):
        total = np.full(x.shape[1:], 1 << bits-1, np.int32)
        for k in np.flatnonzero(weights[i]):
            total += weights[i, k]*x[first[i]+k].astype(np.int32)
        out[i] = np.clip(total >> bits, 0, 255)
    return out


def torchvision(x, height, width, kind):
    """resize(antialias=True) of a tensor [height, width, 3] in uint8, on a CPU with AVX2. kind: bicubic or lanczos."""
    if width != x.shape[1]:
        x = _filtered(x.swapaxes(0, 1), width, kind).swapaxes(0, 1)
    return x if height == len(x) else _filtered(x, height, kind)


# ---- OpenCV: FP32 --------------------------------------------------------------------------------------------------------

def _shares(n, m):
    """What each of m targets gets of n sources: [(source, share)]. A target is as wide as n/m sources."""
    scale = 1/(m/n)
    table = []
    for i in range(m):
        start = i*scale
        end, cell = start+scale, min(scale, n-start)
        last = min(int(np.floor(end)), n-1)
        first = min(int(np.ceil(start)), last)
        row = [(first-1, (first-start)/cell)] if first-start > 1e-3 else []
        row += [(s, 1/cell) for s in range(first, last)]
        if end-last > 1e-3:
            row.append((last, min(end-last, 1., cell)/cell))
        table.append([(s, np.float32(share)) for s, share in row])
    return table


def _averaged(x, m):
    out = np.empty((m, *x.shape[1:]), 'f')
    for i, ((first, share), *others) in enumerate(_shares(len(x), m)):
        total = x[first]*share
        for s, share in others:
            total += x[s]*share
        out[i] = total
    return out


def _between(x, m):
    """Every target is a source, or lies between two where their border crosses it."""
    n, back = len(x), m/len(x)
    at = np.arange(m)
    source = np.floor(at*(1/back)).astype(int)
    part = ((at+1)-(source+1)*back).astype('f')
    part = np.where(part <= 0, np.float32(0), part-np.floor(part))
    part[source >= n-1] = 0
    part = part.reshape(-1, *[1]*(x.ndim-1))
    source = np.minimum(source, n-1)
    return x[source]*(1-part)+x[np.minimum(source+1, n-1)]*part


def opencv(x, height, width):
    """cv2.resize(x, (width, height), interpolation=cv2.INTER_AREA) of [height, width, 3], with numbers from 0 to 255 in FP32."""
    n, m = x.shape[:2]
    x = x.astype('f')
    if (n, m) == (height, width):
        return x
    if n < height or m < width:
        return _between(_between(x.swapaxes(0, 1), width).swapaxes(0, 1), height)
    if n % height == 0 and m % width == 0:              # whole numbers: their sum is exact, and the average is rounded once
        a, b = n//height, m//width
        return x.reshape(height, a, width, b, 3).sum((1, 3))*np.float32(1/(a*b))
    return _averaged(_averaged(x.swapaxes(0, 1), width).swapaxes(0, 1), height)
