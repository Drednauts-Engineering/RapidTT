"""What the reference (reference_model.py) computes with: every matrix in FP32. The dense weights are the official ones, the routed
experts come from the pages that the precision profile names, which are those that the cards read."""
import numpy as np

from . import bfp, expert_store
from ..ops import rows, weight
from ..spec import LAYOUT, MODEL, PRECISION
from .reference_experts import swiglu

HADAMARD = expert_store.hadamard()


def turn(x):
    """Each row in the basis of the converted experts: 32 neighbours times H32."""
    return (x.reshape(-1, 32) @ HADAMARD).reshape(x.shape)


class CPU:
    def __init__(self, store):
        self.store = store
        self.experts = [expert_store.Store(PRECISION, rank) for rank in range(LAYOUT.ranks)]

    def weight(self, name, index=None):
        return weight(self.store, name, index)

    def linear(self, name, x):
        t = self.store.tensors[name]
        return rows(t.kind, self.store.read(name), t.shape, x)

    def grouped(self, name, x):
        t = self.store.tensors[name]
        groups = x.shape[-2]
        if t.shape[0] % groups or t.shape[1] != x.shape[-1]:
            raise ValueError(f"invalid grouped projection {name}, {x.shape}")
        stride = t.size // groups
        data = memoryview(self.store.read(name))
        return np.concatenate([rows(t.kind, data[i*stride:(i+1)*stride],
                                    (t.shape[0]//groups, t.shape[1]), x[..., i, :])
                               for i in range(groups)], axis=-1)

    def expert(self, layer, eid, x, coeff):
        """The outputs for the rows x, each times its router weight. Gate and Up are stored turned, and Down where it is
        BFP2 (expert_store.py), so what goes into them is turned as well. The signs that Up and Down share cancel out."""
        store = self.experts[LAYOUT.expert_rank(eid)]
        gate, up, down = store.matrices(layer, eid)
        x, shape = turn(x), (MODEL.moe.inner, MODEL.hidden)
        y = swiglu(x @ bfp.unpack(gate, *shape).T, x @ bfp.unpack(up, *shape).T, coeff)
        if store.formats(layer, eid)[1] == 2:
            y = turn(y)
        return y @ bfp.unpack(down, *shape[::-1]).T
