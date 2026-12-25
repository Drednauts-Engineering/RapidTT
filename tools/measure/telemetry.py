"""What the firmware of a card says that the driver does not show in /sys: above all the power of the whole card, and what holds its clock down.

/sys has the power of the cores alone: volts by amperes of their supply. While that is 48 W the card takes 170. And it is the card that is held down: when
the mean of its last 1,000 samples is above 300 W, the firmware lowers the clock of the cores. If that is at its least and the card still takes more, or if
it takes twice as much for 10 samples, the firmware sets a flag in the L1 of every core (at 16, odd), and matmul_block of TT-Metal does a third of its work
until the clock is back at its most. The limits that /sys shows for the cores, 200 A and 150 W, are not in force on the p150a with the firmware 19.17.1: they are
not among the ones that ENABLED_MAX_ARB (here `limits`) names.

Sources: tt-umd 0.9.12, types/telemetry.hpp and arc/arc_telemetry_reader.hpp; tt-zephyr-platforms, lib/tenstorrent/bh_arc/throttler.c and aiclk_ppm.h.

A look at a card is eight reads of a register through the driver, 28 us each, beside TT-Metal and whatever runs. This file needs no other, so that a host
can run it as it is, for the dashboard: python telemetry.py LIBTT_UMD prints `sys NUMBER.name=value` for each card."""
import ctypes as c
import os
from pathlib import Path
import sys

ARC, TABLE, VALUES = (8, 0), 0x80030434, 0x80030430         # the core with the firmware, and where it says where its table is
TAGS = dict(cores=7, ampere=8, mhz=14, card=54, card_max=53, mhz_max=63, held=66, limits=68)
# Who holds the clock down, by the number that the firmware has for it
LIMITS = ('', 'power of the cores', 'current', 'current', 'temperature', 'power of the card', 'voltage', 'temperature of the memory', 'power of the card',
          'power of the card', 'the host')


class Telemetry:
    """with Telemetry(library, number) as t: t.read(). library: libtt-umd. number: N of /dev/tenstorrent/N."""
    def __init__(self, library, number):
        self.lib, self.dev, self.file = c.CDLL(str(library)), c.c_void_p(), f'/dev/tenstorrent/{number}'
        self.lib.tt_device_open.argtypes = [c.c_char_p, c.POINTER(c.c_void_p), c.c_int]
        self.lib.tt_device_close.argtypes = [c.c_void_p]
        self.lib.tt_noc_read32.argtypes = [c.c_void_p, c.c_uint8, c.c_uint8, c.c_uint64, c.POINTER(c.c_uint32)]

    def __enter__(self):
        self._check(self.lib.tt_device_open(self.file.encode(), c.byref(self.dev), 0))
        try:
            table, self.values = self._word(TABLE), self._word(VALUES)
            count = self._word(table+4) if table not in (0, 0xffffffff) else 0
            if not 0 < count < 256:
                raise OSError(f'{self.file}: the firmware has no table')
            entries = [self._word(table+8+4*i) for i in range(count)]
            self.places = {entry & 0xffff: entry >> 16 for entry in entries}
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *_):
        self.lib.tt_device_close(self.dev)

    def _check(self, code):
        if code:
            raise OSError(abs(code), f'{self.file}: {os.strerror(abs(code))}')

    def _word(self, address):
        value = c.c_uint32()
        self._check(self.lib.tt_noc_read32(self.dev, *ARC, address, c.byref(value)))
        return value.value

    def read(self):
        """card and cores: W; ampere: of the cores; mhz; card_max: W; held: what holds the clock down, '' if nothing does."""
        said = {name: self._word(self.values+4*self.places[tag]) for name, tag in TAGS.items()}
        most, limits = said.pop('mhz_max'), said.pop('limits')
        who, clock = said['held'] >> 16, said['held'] & 0xffff
        said['held'] = LIMITS[who] if clock < most and who < len(LIMITS) and limits >> who & 1 else ''
        return said


def main(library, devices='/dev/tenstorrent'):
    for number in sorted(path.name for path in Path(devices).iterdir() if path.name.isdigit()):
        try:
            with Telemetry(library, number) as card:
                for name, value in card.read().items():
                    print(f'sys {number}.fw_{name}={value}')
        except (OSError, KeyError) as exc:                  # a card that is being reset, or an older firmware
            print(f'sys {number}.fw_trouble={exc}')


if __name__ == '__main__':
    main(sys.argv[1])
