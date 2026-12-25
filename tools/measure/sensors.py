"""The clock, the power and the temperature of the cards of a host, as the driver shows them in /sys, and from the firmware (telemetry.py) the power of the whole
card and what holds its clock down. To read them costs the cards nothing."""
import importlib.util
from pathlib import Path

from .telemetry import Telemetry

FILES = dict(mhz=('tenstorrent/*/tt_aiclk', 1), watt=('hwmon/*/power1_input', 1e-6), ampere=('hwmon/*/curr1_input', 1e-3), celsius=('hwmon/*/temp1_input', 1e-3))


class Sensors:
    def __init__(self, addresses, root='/sys/bus/pci/devices'):
        """addresses: of the cards on the PCI bus, see probe.chips()."""
        self.files = [{name: (next((Path(root)/a).glob(where)), scale) for name, (where, scale) in FILES.items()} for a in addresses]
        self.firmware = [self.told(next((Path(root)/a).glob('tenstorrent/*')).name) for a in addresses]

    @staticmethod
    def told(name):
        """name: tenstorrent!N. Nothing if there is no such card, or if its firmware is an old one."""
        try:
            library = Path(importlib.util.find_spec('ttnn').origin).parent/'build/lib/libtt-umd.so.0'
            return Telemetry(library, name.partition('!')[2]).__enter__()
        except (AttributeError, OSError, KeyError):
            return None

    def read(self):
        """[{mhz, watt, ampere, celsius, card, held}] of the cards. watt and ampere: of the cores alone. card: W of the whole card, or None. held: what holds the
        clock down, or ''."""
        out = []
        for files, firmware in zip(self.files, self.firmware):
            more = firmware.read() if firmware else {}
            out.append({name: float(path.read_text())*scale for name, (path, scale) in files.items()} | {k: more.get(k, other) for k, other in (('card', None), ('held', ''))})
        return out
