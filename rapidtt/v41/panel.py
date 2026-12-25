"""A contiguous row backing for the full batch and its chronological panels."""
from types import SimpleNamespace


class Panel:
    """Whole eight-bank cycles. Only device-side accessors use the offset.

    The actual retained buffer (never this Python view) goes to TT-NN.
    The CPU slow path is for endpoint inspection and debug counters only.
    """
    def __init__(self, parent, i, n):
        self.backing=parent
        self.dtype=parent.dtype
        self.buffer_page_size=parent.buffer_page_size
        self.shape=(parent.shape[0]//n,parent.shape[1])
        if not 0<=i<n or self.shape[0]%8 or self.shape[0]*n!=parent.shape[0]:
            raise ValueError('partial bank cycle')
        self.first=i*self.shape[0]

    def buffer_address(self):
        return self.backing.buffer_address()+self.first//8*self.buffer_page_size()

    def cpu(self):
        return SimpleNamespace(to_numpy=lambda: self.backing.cpu().to_numpy()[self.first:self.first+self.shape[0]])
