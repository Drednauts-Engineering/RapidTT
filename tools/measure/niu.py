"""Sample the four command buffers of each NoC on all Tensix cores (including the dispatcher and borrowed cores).

    RAPIDTT_MEASURE=probe ./python -B -m tools.measure.niu --samples 100

Run beside the work, in the directory of the job. Nothing is written on the card. The buffers keep old commands, and their fields need not
change together. The table says what addresses were seen, not how often they were used or whether the two NoCs used them at the same time.
"""
import argparse
from collections import Counter, defaultdict
from array import array
import importlib.util
from pathlib import Path
import sys

from rapidtt import ports

from .around import REGISTERS, Window
from .probe import L1, SELECT
from .stuck import CORES, DISPATCHER, Chip, visible
from .table import table

PLACES = CORES+DISPATCHER
NUMBER = {at: i for i, at in enumerate(PLACES)}
BANK = {at: i for i, bank in enumerate(ports.BANKS) for at in bank}
# tt_metal/hw/inc/internal/tt-1xx/blackhole/noc/noc_parameters.h. Each NoC has its own registers. Both are accessible through NoC 1.
BASE, STRIDE, BUFFER = 0xffb20000, 0x10000, 0x800
NODE = BASE+STRIDE+0x44
ATOMIC, WRITE, MARKED, MULTICAST = 1, 2, 16, 32


class Probe(Chip):
    """When NoC 0 stops, a single read on it can take 220 ms and further reads can stop the rest of the card. Use NoC 1 only.
    Confirm an all-ones reply with the node ID, which cannot be all ones, then give up on that card."""
    def __init__(self, number, home):
        super().__init__(number, home)
        self.regs = Window(self, REGISTERS, noc=1, cores=PLACES)
        self.memory = Window(self, 0, noc=1, cores=PLACES)
        self.now = None

    def select(self, at):
        if self.now != at:
            self.regs.to(NUMBER[at])
            self.now = at

    def checked(self, at, value):
        if value == 0xffffffff and self.regs.words[(NODE-REGISTERS)//4] == 0xffffffff:
            raise OSError(f'{self.file}: NoC 1 did not answer twice at {at}, stopped reading this card')
        return value

    def register(self, at, address):
        self.select(at)
        return self.checked(at, self.regs.words[(address-REGISTERS)//4])

    def read(self, at, address, size):
        if not 0 <= address < address+size <= L1:
            raise ValueError(f'{address:#x} + {size} is not in L1')
        self.select(at)
        self.memory.to(NUMBER[at])
        # A memcpy would keep issuing requests even if a card stopped answering halfway through a long piece of code.
        words = range(address//4, (address+size+3)//4)
        data = array('I', (self.checked(at, self.memory.words[i]) for i in words))
        return data.tobytes()[address%4:address%4+size]

    def write(self, at, address, word):
        # Only stuck.py selects a signal of the debug bus. The live sampler never does.
        assert address == SELECT
        self.select(at)
        self.regs.words[(address-REGISTERS)//4] = word


def command(chip, at, base):
    """NOC_TARG_ADDR, NOC_RET_ADDR (three words each), packet tag, NOC_CTRL, NOC_AT_LEN_BE, NOC_CMD_CTRL."""
    return tuple(chip.register(at, base+4*i) for i in (*range(9), 16))


def endpoint(words):
    """The operand on a remote tile. A write takes its destination from RET, an atomic or a read from TARG."""
    ctrl = words[7]
    if not ctrl or ctrl & MULTICAST or not words[8]:
        return None
    kind = 'atomic' if ctrl & ATOMIC else 'read' if not ctrl & WRITE else 'ack' if ctrl & MARKED else 'posted'
    place = words[2 if kind in ('read', 'atomic') else 5]
    xy = place & 63, place >> 6 & 63
    if xy in BANK:
        return xy, kind
    return None


def report(chip, samples=1):
    """One row per bank endpoint and NoC seen. Busy means that NOC_CMD_CTRL still had the send bit set, not that the reply has yet to come."""
    seen, pending = defaultdict(Counter), []
    for _ in range(samples):
        for at in PLACES:
            for noc in (0, 1):
                for buf in range(4):
                    words = command(chip, at, BASE+STRIDE*noc+BUFFER*buf)
                    busy = words[-1] & 1
                    if item := endpoint(words):
                        xy, kind = item
                        counts = seen[xy, noc]
                        counts[kind] += 1
                        counts['busy'] += busy
                    if busy and samples == 1:
                        pending.append([NUMBER[at], noc, buf, *(f'{x:x}' for x in words[:9])])
    rows = [[BANK[xy], *xy, noc, *(counts[k] for k in ('read', 'ack', 'posted', 'atomic', 'busy'))] for (xy, noc), counts in sorted(seen.items())]
    text = [f'### {chip.file} via NoC {int(isinstance(chip, Probe))}: {len(PLACES)} cores, scans: {samples}. Commands addressed to memory tiles, including DRISC L1 and old commands, '
            'not transfer counts. The two NoCs are sampled at different times.',
            table(['bank', 'x', 'y', 'NoC', 'read', 'write ack', 'posted', 'atomic', 'busy'], rows)]
    if pending:
        text += ['Commands with SEND_REQ still set (registers in hex):',
                 table(['core', 'NoC', 'buf', 'target', 'mid', 'xy', 'return', 'mid', 'xy', 'tag', 'ctrl', 'len/be'], pending)]
    return '\n\n'.join(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples', type=int, default=1)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error('at least one sample')
    home = Path(importlib.util.find_spec('ttnn').origin).parent
    for number in visible():
        try:
            print(report(Probe(number, home), args.samples), flush=True)
        except OSError as exc:
            print(exc, file=sys.stderr, flush=True)


if __name__ == '__main__':
    main()
