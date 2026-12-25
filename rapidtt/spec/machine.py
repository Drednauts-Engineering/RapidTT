"""One set of hosts and cards: where its files are, how much memory it has, and in which slots the cards are. Nothing here changes a result.

An engine needs no more than that. What a model takes of a card is the same on every machine (room.py), and what depends on the RAM of the hosts and on the
slots is computed from these numbers. "measured" can have the speeds of a model, by the hosts and cards of each: {model: {"2x2": {"speed": {...}}}}, or name
a file that has them. Only tools/levels.py reads them, to choose a precision.
"""
from dataclasses import dataclass, fields
import json
import os
from pathlib import Path


@dataclass(frozen=True, repr=False)
class Place:
    """A directory of weights on the hosts, and the field of a profile or manifest that names it."""
    path: Path
    field: str

    def __repr__(self):
        return str(self.path)

    def file(self, name, size=None):
        path = self.path/name
        if not path.is_file():
            raise FileNotFoundError(f'{path} is not on this host. {self.field}')
        if size is not None and path.stat().st_size != size:
            raise ValueError(f'{path} has {path.stat().st_size} bytes instead of {size}. {self.field}')
        return path


@dataclass(frozen=True)
class Machine:
    name: str
    hosts: tuple                        # destinations for ssh
    cards: int                          # of one host
    pcie: tuple                         # [card] generation and lanes of its slot, on every host
    used: tuple                         # the numbers of those that this process opens. TT_VISIBLE_DEVICES can choose them
    processes: int                      # of the engine on a host: with the layout 2x2 one host with four cards has two, each with two cards
    gddr_gib: int                       # of a card
    ram_gib: int                        # of a host, free when nothing runs there
    runtime: Path                       # directory with Python, TT-NN and librapidfabric.so on every host
    weights: Path                       # directory of the converted weights on every host
    releases: dict                      # model -> directory of its official release, where the HTTP server runs

    speed: dict | None = None           # of the model on the cards of the layout: precision -> block_ms, for a token and five proposals of one answer; and in
                                        # tokens/s: generate, of that answer, and read, of a long prompt

    @property
    def ram(self):
        """Bytes of the RAM of its host that are for this process."""
        return (self.ram_gib << 30)//self.processes

    def from_ram(self, card):
        """Bytes per second from the RAM of the host to a card of this process, 0 for the first: what the slot allows."""
        generation, lanes = self.pcie[self.used[card]]
        return lanes*1e9*2**generation*128/130/8

    def place(self, name, field):
        """A directory below weights. field: what names it, for the message when a file is missing."""
        return Place(self.weights/name, f'{field} names {name}, below the weights of machine {self.name}.')


def read(path, model=None, cards=None):
    """A profile as a dictionary, and in it the speeds of a model on "HOSTSxCARDS": without `cards` on the whole machine."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f'there is no machine {path.stem}: {path} does not exist')
    m = json.loads(path.read_text())
    return {k: v for k, v in m.items() if k != 'measured'} | measured(path, m).get(model, {}).get(cards or whole(m), {})


def measured(path, m):
    """The speeds in the profile m, or in the file beside it that it names."""
    speeds = m.get('measured', {})
    return json.loads((Path(path).parent/speeds).read_text()) if isinstance(speeds, str) else speeds


def whole(m):
    return f'{len(m["hosts"])}x{m["cards"]}'


def load(path, model, layout):
    """model: the name of its file in config/models/."""
    m = read(path, model, layout.name)
    if unknown := m.keys()-{f.name for f in fields(Machine)}:
        raise ValueError(f'machine {Path(path).stem}: nobody reads {", ".join(sorted(unknown))}')
    paths = {k: Path(m.pop(k)) for k in ('runtime', 'weights')}
    visible = os.environ.get('TT_VISIBLE_DEVICES')
    used = [*map(int, visible.split(','))] if visible else range(m['cards'])
    m = Machine(Path(path).stem, used=tuple(used[:layout.cards]), processes=-(-layout.ranks//len(m['hosts'])), **paths,
                **{k: _tuples(v) for k, v in m.items()})
    if m.processes*layout.cards > m.cards:
        raise ValueError(f'machine {m.name} has {len(m.hosts)} hosts with {m.cards} cards, not {layout.name}')
    return m


def _tuples(v):
    return tuple(map(_tuples, v)) if isinstance(v, list) else v
