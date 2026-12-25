"""A Net of random matrices made of operations of TT-NN: that the engine of nn/engine.py and real cards understand each other."""
import numpy as np

from rapidtt.nn.engine import Net
from rapidtt.nn.rows import line
from rapidtt.spec.state import State

HIDDEN, DEPTH = 256, 3
rng = np.random.default_rng(7)


def bf16(*shape):
    return rng.integers(-127, 128, shape).astype('f')/64        # exact in BF16


class Small(Net):
    """logits = (token's row + slot's row + what the last chunk left) x matrix."""
    widths, chunks, block, vocab, context = (1, 8, 32), (64, 256), DEPTH, 4096, 1 << 15
    tokens, slots = bf16(4096, HIDDEN), bf16(32, HIDDEN)
    matrix, drafts = bf16(HIDDEN, 4096), [bf16(HIDDEN, 4096) for _ in range(DEPTH)]

    @classmethod
    def planes(cls):
        return State({})

    @classmethod
    def expect(cls, token, slot, left):
        return (cls.tokens[token]+cls.slots[slot]+left) @ cls.matrix

    @classmethod
    def expect_draft(cls, token):
        return [int((cls.tokens[token] @ m).argmax()) for m in cls.drafts]

    @classmethod
    def expect_left(cls, tokens, rows):
        """The sum of the rows of a chunk, over 256. The rows behind its end have token 0."""
        return cls.tokens[[*tokens, *[0]*(rows-len(tokens))]].sum(0)/256

    def __init__(self, cards, weights, state):
        self.cards, self.tt = cards, (tt := cards.tt)
        rows = dict(layout=tt.ROW_MAJOR_LAYOUT)
        self.of_token, self.of_slot = (cards.put(a, tt.bfloat16, **rows) for a in (self.tokens, self.slots))
        self.head = cards.put(self.matrix[None, None], tt.bfloat16, split=3)
        self.next = [cards.put(m[None, None], tt.bfloat16, split=3) for m in self.drafts]
        self.left = cards.put(np.zeros((1, 1, 1, HIDDEN), 'f'), tt.float32)
        self.carry = {n: cards.put(np.zeros((1, 1, n, HIDDEN), 'f'), tt.float32) for n in self.chunks}
        self.exact = tt.init_device_compute_kernel_config(cards.mesh.arch(), math_fidelity=tt.MathFidelity.HiFi4,
                                                          math_approx_mode=False, fp32_dest_acc_en=True)

    def scores(self, x):
        y = self.logits(x)
        return self.tt.to_memory_config(y, line(self.cards, y.shape[-1]))

    def look(self, index, table):
        tt = self.tt
        return tt.typecast(tt.unsqueeze_to_4D(tt.embedding(index, table, layout=tt.TILE_LAYOUT)), tt.float32)

    def times(self, x, matrix):
        return self.tt.linear(x, matrix, dtype=self.tt.float32, compute_kernel_config=self.exact)

    def step(self, rows):
        tt = self.tt
        x = tt.add(self.look(rows.tensor('token'), self.of_token), self.look(rows.tensor('slot'), self.of_slot))
        return tt.add(x, self.left)

    def logits(self, x):
        return self.times(x, self.head)

    def prefill(self, rows):
        tt = self.tt
        tt.copy(self.look(rows.token, self.of_token), self.carry[rows.most])
        yield
        tt.copy(tt.sum(self.carry[rows.most], dim=2, keepdim=True, scalar=1/256, compute_kernel_config=self.exact), self.left)

    def draft(self, rows, depth):
        from rapidtt.nn.head import pick
        x = self.look(rows.tensor('token'), self.of_token)
        return self.tt.concat([pick(self.cards, self.times(x, m)) for m in self.next[:depth]], dim=3)
