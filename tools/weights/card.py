"""The long matrix products of experts.py on one card.

Every product accumulates in FP32 at the highest fidelity. BF16 operands enter the matrix unit as they are, FP32 ones lose
their lowest bits there. The shapes are part of the result: TT-NN divides a product by them, and so orders its sums.
"""
from ctypes import c_int, c_int64, c_void_p
from functools import cache

import numpy as np

from rapidtt.ops import backend


@cache
def _tiles():
    fn = backend().rapid_tiles
    fn.argtypes = (c_void_p, c_int64, c_int64, c_int64, c_int, c_void_p)
    return fn


def tiles(a, bf16):
    """[..., rows, columns] in the order of tiles, FP32 or rounded to BF16."""
    a = np.ascontiguousarray(a, np.float32)
    out = np.empty(a.size, np.uint16 if bf16 else np.float32)
    if _tiles()(a.ctypes.data, a.size//(a.shape[-2]*a.shape[-1]), *a.shape[-2:], bf16, out.ctypes.data):
        raise ValueError(f'{a.shape} has no whole tiles')
    return out


class Card:
    def __init__(self):
        import ttnn
        self.tt = ttnn
        self.device = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1))
        self.exact = ttnn.init_device_compute_kernel_config(self.device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                            math_approx_mode=False, fp32_dest_acc_en=True)

    def close(self):
        self.tt.close_mesh_device(self.device)

    def put(self, a, bf16=False):
        spec = self.tt.TensorSpec(self.tt.Shape(list(a.shape)), self.tt.bfloat16 if bf16 else self.tt.float32,
                                  self.tt.TILE_LAYOUT)
        return self.tt.host_tensor_from_bytes(tiles(a, bf16).view(np.uint8), spec).to(self.device)

    def get(self, t):
        rows = self.tt.to_layout(t, self.tt.ROW_MAJOR_LAYOUT)
        out = np.ascontiguousarray(rows.cpu().to_numpy(), np.float32)
        free(rows)
        return out

    def product(self, a, b):
        return self.tt.matmul(a, b, compute_kernel_config=self.exact, dtype=self.tt.float32)

    def linear(self, x, w):
        """Rows times a matrix that stays on the card (inputs, outputs). Few different shapes, even for routed rows."""
        n = len(x)
        size = max(32, 1 << (n-1).bit_length())
        if size != n:
            x = np.pad(x, ((0, size-n), (0, 0)))
        a = self.put(x, bf16=True)
        y = self.product(a, w)
        out = self.get(y)
        free(a, y)
        return out[:n]

    def gram(self, x, rows=8192):
        """x^T x in FP64: the sum of FP32 products of so many rows. x: BF16 values, a multiple of 32 rows."""
        out = np.zeros((x.shape[1],)*2)
        for part in np.split(x, range(rows, len(x), rows)):
            a, b = self.put(part.T, bf16=True), self.put(part, bf16=True)
            h = self.product(a, b)
            out += self.get(h)
            free(a, b, h)
        return out

    def hidden_grams(self, gate, up, x, weights):
        """The sum of w h h^T over the rows of each expert, h being its hidden layer. gate, up: [experts, inner, hidden],
        x: [experts, rows, hidden], weights: [experts, rows]."""
        tt = self.tt
        rows = self.put(x, bf16=True)
        columns = tt.transpose(rows, -2, -1)
        free(rows)
        g, u = self.put(gate, bf16=True), self.put(up, bf16=True)
        a, b = self.product(g, columns), self.product(u, columns)
        free(g, u, columns)
        low, clipped = tt.clamp(a, min=-64., max=10.), tt.clamp(b, min=-10., max=10.)
        active = tt.silu(low)
        h = tt.multiply(active, clipped)
        free(a, b, low, clipped, active)
        # The same operand on both sides, so that rounding leaves a Gram matrix.
        root = tt.Tensor(np.ascontiguousarray(np.sqrt(weights)[:, None]), tt.float32, self.device, tt.TILE_LAYOUT)
        half = tt.multiply(h, root)
        other = tt.transpose(half, -2, -1)
        out = self.product(half, other)
        grams = self.get(out)
        free(h, root, half, other, out)
        return grams


def free(*tensors):
    for t in tensors:
        t.deallocate()


class FeedBack:
    """What the errors of all columns so far take from the next ones: errors @ u[so far, next]. The errors stay on the card.
    u: [k, k], or one for every matrix."""
    def __init__(self, card, u):
        self.card, self.u, self.errors = card, u, None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.errors is not None:
            free(self.errors)

    def __call__(self, errors, stop, end):
        """errors: [matrices, rows, columns] of those up to stop that are not on the card yet."""
        card, new = self.card, self.card.put(errors if len(errors) > 1 else errors[0])
        if self.errors is None:
            self.errors = new
        else:
            before, self.errors = self.errors, card.tt.concat([self.errors, new], dim=-1)
            free(before, new)
        u = card.put(self.u[..., :stop, stop:end])
        p = card.product(self.errors, u)
        out = card.get(p).reshape(len(errors), -1, end-stop)
        free(u, p)
        return out
