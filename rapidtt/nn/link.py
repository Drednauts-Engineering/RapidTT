"""Frames between the two ranks of a mesh, through their cards.

The hosts reach each other only over the machine that has started them, which takes milliseconds and longer when it is busy. The
wires between the cards are there anyway. A step needs no frame (engine.StepEngine). What is left is what one rank alone knows, new
requests above all, and what they compare when a request comes or the engine ends."""
import numpy as np

from ..link import HEADER, HELLO, IDS, MISMATCH, Link
from .engine import Program

PAGE = 4096
SIZES = 1, 16, 128                  # pages of a transfer. A larger frame takes several of the last


class MeshLink(Link):
    """A transfer is one program on all cards, so it always goes both ways. Who only sends gets what is left in the buffer of the
    other rank, and does not look at it. Both ranks have to call the same methods in the same order, one of them recv() where the
    other one calls send()."""
    words = (SIZES[-1]*PAGE - HEADER.size)//4

    def __init__(self, cards, source, dest):
        """source, dest: the streams of this rank, for pass_on() and for TT-Metal."""
        super().__init__(cards.rank, source, dest)
        self.cards, tt = cards, cards.tt
        self.mine = {n: cards.put(np.zeros((n, PAGE//4), '<u4'), tt.uint32, layout=tt.ROW_MAJOR_LAYOUT) for n in SIZES}
        self.swaps = {n: Program(cards, lambda x=x: (tt.all_gather(x, dim=0, cluster_axis=0),)) for n, x in self.mine.items()}
        self.programs = tuple(self.swaps.values())      # the engine records them with its own

    def swap(self, data, size, read=True):
        """The `size` bytes of the other rank. Both say the same size. data: of this rank, or None."""
        n = next(n for n in SIZES if size <= n*PAGE or n == SIZES[-1])
        parts = []
        for at in range(0, size, n*PAGE):
            if data is not None:
                part = data[at:at+n*PAGE]
                self.cards.fill(self.mine[n], np.frombuffer(part.ljust(n*PAGE, b'\0'), '<u4'))
            self.swaps[n].replay()
            if read:
                parts.append(self.swaps[n].read()[0][0].reshape(2, -1)[1-self.rank].tobytes())
        return b''.join(parts)[:size]

    def frame(self, kind, layer, count, payload):
        return HEADER.pack(b'RTE1', kind, layer, self.step, count, len(payload))+payload

    def send(self, kind, layer, count, *buffers):
        data = self.frame(kind, layer, count, b''.join(buffers))
        self.swap(data, len(data), read=False)
        self.sent += len(data)

    def recv(self, kind, layer, count, size):
        return self._payload(kind, layer, count, size, self.swap(None, HEADER.size+size))

    def _payload(self, kind, layer, count, size, data):
        header = HEADER.unpack_from(data)
        if header != (b'RTE1', kind, layer, self.step, count, size):
            raise ValueError(f'out-of-sequence frame {header}, expecting {kind, layer, self.step, count, size}')
        self.received += len(data)
        return data[HEADER.size:]

    def _swap_frames(self, kind, layer, count, payload):
        data = self.frame(kind, layer, count, payload)
        self.sent += len(data)
        return self._payload(kind, layer, count, len(payload), self.swap(data, len(data)))

    def agree(self, layer, digest, what):
        if self._swap_frames(HELLO, layer, 1, digest) != digest:
            raise RuntimeError(what)

    def both(self, layer, count, words):
        other = self._swap_frames(IDS, layer, count, words)
        return (other, words) if self.rank else (words, other)

    def hello(self, prompts, *settings):
        self.agree(0, self.asked(prompts, *settings), MISMATCH)

    def close(self):
        self.mine, self.swaps, self.programs = {}, {}, ()
