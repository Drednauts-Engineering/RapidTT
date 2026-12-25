"""The ports of a card's memory: the controller of each of its eight banks has three, and serves them in turn, by weights from 0 to 7.

Behind a reset all are 0, and every port has the same turns. TT-NN's tensor prefetcher gives them others (5, 1 and 0). While it runs, and when its process
has died until somebody resets the card, whoever reads the memory in the usual way takes 8 % longer, without a word from anybody. So the ports are made
alike whenever cards are opened. That takes a few reads through the driver, 4 ms for a card, beside TT-Metal and its queues.
"""
import ctypes as c
from pathlib import Path

import numpy as np

from .weight_dma import _check, _driver, device_file

# A register of the cores in the memory (TT-Metal: gddr_mc_regs.h, noc_parameters.h) has the address on the NoC that tt-exalens shows for it.
REGISTERS = 1 << 40
WEIGHTS, MASK = REGISTERS+0xfc105830, 7                     # three words, one for each port
NODE, NAME = REGISTERS+0xffb20044, REGISTERS+0xffb20148     # where the tile is that has these registers, and what the NoC calls it: x, y << 6
# Three tiles belong to a bank. What the NoC calls them (tt-umd: blackhole_coordinate_manager.cpp), and where they are (TT-Metal: blackhole_140_arch.yaml).
ROWS = (0, 1, 11), (2, 10, 3), (9, 4, 8), (5, 7, 6)
BANKS = [{(17+side, 12+3*i+door): (9*side, y) for door, y in enumerate(rows)} for side in range(2) for i, rows in enumerate(ROWS)]


class Ports:
    """with Ports(tt, chip) as ports: chip is the number of a card, as TT-Metal counts them."""
    def __init__(self, tt, chip):
        self.lib, self.dev, self.file = _driver(tt), c.c_void_p(), device_file(tt, chip)

    def __enter__(self):
        _check(self.lib.tt_device_open(self.file.encode(), c.byref(self.dev), 0), f'open {self.file}')
        try:
            # Of the three tiles only one lets this NoC see its registers. In the others the same address is somewhere in the memory of their processor:
            # never write to a tile that does not know its name.
            self.tiles = [next((tile for tile, place in bank.items() if (self.says(*tile, NAME), self.says(*tile, NODE)) == (tile, place)), None) for bank in BANKS]
            if None in self.tiles:
                raise RuntimeError(f'{self.file}: no tile of bank {self.tiles.index(None)} of its memory answers')
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *_):
        self.lib.tt_device_close(self.dev)

    def _read(self, x, y, address):
        value = c.c_uint32()
        _check(self.lib.tt_noc_read32(self.dev, x, y, address, c.byref(value)), f'read from {self.file}')
        return value.value

    def says(self, x, y, address):
        """x, y from one of the two registers of a tile that tell which one it is."""
        word = self._read(x, y, address)
        return word & 63, word >> 6 & 63

    def weights(self):
        """[banks, ports]"""
        return np.array([[self._read(x, y, WEIGHTS+4*port) & MASK for port in range(3)] for x, y in self.tiles])

    def give(self, weights):
        for (x, y), some in zip(self.tiles, np.broadcast_to(weights, (len(BANKS), 3)).tolist()):
            for port, weight in enumerate(some):
                at = WEIGHTS+4*port
                _check(self.lib.tt_noc_write32(self.dev, x, y, at, self._read(x, y, at) & ~MASK | weight), f'write to {self.file}')


def alike(tt, chips, driver='/sys/class/tenstorrent', only_look=False):
    """All ports of these chips get the same turns. Gives the weights that they had, {chip: [banks, ports]}, of those chips whose ports were not alike.
    only_look: and changes nothing."""
    left = {}
    if not Path(driver).exists():                           # a simulator, or cards that only pretend
        return left
    for chip in chips:
        try:
            with Ports(tt, chip) as ports:
                if (weights := ports.weights()).any():
                    left[chip] = weights
                    if only_look:
                        continue
                    ports.give(0)
                    print(f'{ports.file}: the ports of its memory had the weights {weights.tolist()} from somebody before. Now they are alike', flush=True)
        except (OSError, RuntimeError, ValueError) as exc:              # the card can be used without this, only slower if somebody has left weights
            print(f'nobody knows if the ports of the memory of card {chip} are alike: {exc}', flush=True)
    return left
