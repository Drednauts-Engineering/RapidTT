"""Which level of precision suits a machine: what each one needs, whether it fits, what was measured of it, and which one to take.

`bin/rapidtt levels MODEL` says so for this machine. It is an estimate for the one that a file describes: four lines of a file like those in
config/machines/ are enough:

  {"hosts": ["a"],          a name for every host
   "cards": 2,              of one host
   "gddr_gib": 32,          of one card
   "ram_gib": 122}          of one host: what is free when nothing runs there

No card is used. For a model on rapidtt/nn: whether the levels fit on one card, on those of a host and on all, and which one to take on each.
"""
import io
import json
from pathlib import Path
import shlex
import subprocess
import tarfile
from types import SimpleNamespace

import numpy as np

from rapidtt import launch, nets
from rapidtt.placement import for_experts, load_calibration
from rapidtt.spec import ACTIVE, HERE, LAYOUT, MACHINE, MODEL, PRECISION, PRECISIONS, kernels
from rapidtt.spec.layout import Layout
from rapidtt.spec.machine import measured, read, whole
from rapidtt.spec.precision import load
from rapidtt.spec.room import GDDR_GIB, LAYOUTS, extra_slots, more
from rapidtt.v41 import expert_packets, expert_store
from rapidtt.v41.expert_packets import COMPACT, PACKED, native_top, places

from .weights import allocate, experts, make
from .weights.release import RESERVE

SLOWER = .1             # how much longer than those of the fastest level the blocks of a better one may take
CONVERTED = Path(__file__).parents[1]/f'config/models/{ACTIVE["model"]}-experts.npz'                   # packing of the experts
# Run on a host: the free bytes of the disk, every file in these directories, and an archive of the indices of the experts.
LOOK = r'''set -eu
cd "$1"; shift
df -B1 --output=avail . | tail -n 1
find -L "$@" -type f -printf '%s %p\n' 2>/dev/null || :
echo
find -L "$@" -name 'layer-??.json' -print0 2>/dev/null | tar cf - --null -T -
'''


def beside(precision, rank):
    """The converted weights beside the experts that the cards of a rank get: {file: bytes}."""
    files = {f.name: f.size for f in make.dense_files(rank, range(MODEL.depth), precision)}
    if rank == LAYOUT.draft_rank:
        draft = make.manifest(precision.origin('draft.experts'))
        files.update({f'{draft["store"]}/{name}': size for name, (size, _) in draft['files'].items()})
    return files


def layout(machine):
    """How DeepSeek V4.1 uses all of a machine: (ranks, cards of each). A process has two cards at most, so one host with four cards runs two processes."""
    hosts, cards = len(machine['hosts']), machine['cards']
    return (2, min(2, cards//2)) if hosts == 1 and cards > 2 else (hosts, cards)


def rooms(machine, ranks, each):
    """Bytes for experts: on the cards of every rank, and in the RAM for one."""
    of, ram = LAYOUTS.get(f'{ranks}x{each}'), for_experts((machine['ram_gib'] << 30)*len(machine['hosts'])//ranks)
    if of:
        cards = [sum((mib << 20)+more(machine['gddr_gib']) for mib in row) for row in of.experts_mib]
    else:
        # As on four cards: the other weights once for all cards, and the rest (KV, workspace, traces) on every card.
        weights = sum(sum(beside(PRECISION, r).values()) for r in range(LAYOUT.ranks))
        rest = (GDDR_GIB << 30)-((sum(map(sum, LAYOUTS['2x2'].experts_mib)) << 20)+weights)/4
        cards = [each*((machine['gddr_gib'] << 30)-rest)-weights/ranks]*ranks
    return cards, ram


def replaceable_homes(ranks, each):
    """So many every rank wants."""
    of = LAYOUTS.get(f'{ranks}x{each}')
    return of.cache_slots if of else [sum(LAYOUTS['2x2'].cache_slots)//ranks]*ranks


class Level:
    """What a precision profile needs of every rank, and what is missing there. shape: (ranks, cards per rank). one: what a rank has for itself."""
    def __init__(self, precision, cards, ram, shape, one='host'):
        self.slots = replaceable_homes(*shape)
        extra = extra_slots(f'{shape[0]}x{shape[1]}', precision.name)
        self.name, self.precision, self.hosts, self.one = precision.name, precision, range(len(cards)), one
        self.lacks, self.on_cards, self.in_ram, lines = [], [], [], []
        native, stays = expert_packets.on_a_card(precision)
        with np.load(CONVERTED) as z:
            stays = stays | (z['gu'] != expert_packets.TI) | (z['dn'] != expert_packets.TI)
        use, routes = load_calibration(precision.calibration)
        place, self.use_of_ram = places(use, routes), 0.
        for host, room in enumerate(cards):
            here = slice(host, None, len(cards))
            must, moves = int((native*stays)[:, here].sum()), ~stays[:, here]
            others = np.sort(use[:, here][moves])           # the busiest ones get the homes
            # As expert_homes.py does it, but without second homes.
            left, n = int(room)-must, len(others)
            homes, missing = expert_packets.share(must, n, int(room), ram, self.slots[host], extra)
            for size, where in zip(missing, ('on the cards', 'of RAM')):
                self.lack(size, where, host if len(cards) > 1 else None)
            lines.append(native_top(place[:, here][moves], left-n*COMPACT))
            self.use_of_ram += others[:n-homes].sum()/max(1, use.sum())
            self.on_cards.append(must)
            self.in_ram.append((n-homes)*PACKED)
        self.native_top = min(lines)
        self.total = sum(self.on_cards)+int((~stays).sum())*PACKED

    def lack(self, size, where, one):
        """one: which rank or host, None for the only one."""
        if size > 0:
            self.lacks.append(f'{size/1e9:.1f} GB {where}'+(f' of {self.one} {one}' if one is not None else ''))

    def quality(self):
        """KL and the share of equal first choices. Without a measurement, what the errors of the experts let expect."""
        if q := self.precision.quality:
            return f'{q["kl"]:.2f}', f'{q["top1"]:.1%}'
        if (allocate.INPUTS/f'{ACTIVE["model"]}.npz').is_file():
            return f'~{allocate.Allocation().kl(allocate.choice(*self.precision.experts)):.2f}', 'not measured'
        return ('not measured',)*2

    def files(self, rank):
        """What the host of a rank needs beside the experts: {file: bytes}."""
        return {**{f.name: f.size for f in make.official_files(rank, None)}, **beside(self.precision, rank)}

    def sets(self, rank):
        """And of experts: {directory: for every layer ({expert: what is needed of it}, bytes)}."""
        out = {}
        for shard in map(expert_store.folder, LAYOUT.shards_of(rank)):
            source, packed = (f'{name}/{shard}' for name in (self.precision.source['experts'], self.precision.packing['files']))
            out |= {source: [], packed: []}
            for gate_up, down in zip(*self.precision.experts):
                bits = {e: (int(gate_up[e]), int(down[e])) for e in LAYOUT.experts(rank) if expert_store.folder(e) == shard}
                # The engine makes the pages of the others from the packets, if they are not there.
                out[source].append(({e: experts.keys(b) for e, b in bits.items() if 4 in b},
                                    sum(2*expert_store.matrix_bytes('gate', g)+expert_store.matrix_bytes('down', d) for g, d in bits.values())))
                wanted = {e: experts.wanted(b) for e, b in bits.items()}
                out[packed].append((wanted, PACKED*sum(map(bool, wanted.values()))))
        return out

    def to_make(self, ranks, there={}, indices={}):
        """Bytes that a disk lacks for these ranks. there: {file: bytes}. indices: {file: content} of the sets of experts."""
        needed = {name: size for r in ranks for name, size in self.files(r).items()}
        lacking = sum(size for name, size in needed.items() if there.get(name) != size)
        for folder, layers in (item for r in ranks for item in self.sets(r).items()):
            name = f'{folder}/layer-{{:02d}}'.format
            made = [f'{name(l)}.sha256' in there and f'{name(l)}.json' in indices for l in range(len(layers))]
            # A set is never changed: with other formats in one of its layers, the profile needs one of its own.
            if any(m and experts.others(indices[f'{name(l)}.json'], needs) for l, (m, (needs, _)) in enumerate(zip(made, layers))):
                made = [False]*len(layers)
            lacking += sum(size for m, (_, size) in zip(made, layers) if not m)
        return lacking


def disk(host, weights, folders):
    """What is on the disk of a host: its free bytes, {file: bytes} below weights, and the indices of the experts."""
    look = shlex.join(['sh', '-c', LOOK, 'look', weights, *folders])
    out = subprocess.run([*launch.to(host), look], stdin=subprocess.DEVNULL, capture_output=True, timeout=120, check=True).stdout
    listing, _, archive = out.partition(b'\n\n')
    free, *lines = listing.decode().splitlines()
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        indices = {m.name: json.load(tar.extractfile(m))['experts'] for m in tar}
    return int(free), {name: int(size) for size, name in (line.split(' ', 1) for line in lines)}, indices


def advice(levels, speed, what='blocks'):
    """The level to take: of those that fit and were measured on the machine. Their speeds are compared by the time of a block:
    how many tokens it brings depends on the text, which is another one at every level."""
    fit = [l for l in levels if not l.lacks]
    if not fit:
        return 'recommended: none. No level fits.'
    known = {l.name: speed[l.name]['block_ms'] for l in fit if l.precision.quality and 'block_ms' in speed.get(l.name, {})}
    if not known:
        return f'recommended: none, for no level was measured on this machine. The largest one that fits is {fit[-1].name}.'
    fastest = min(known, key=known.get)
    best = min((l for l in fit if known.get(l.name, np.inf) <= (1+SLOWER)*known[fastest]), key=lambda l: l.precision.quality['kl'])
    unknown = [l.name for l in fit if l.name not in known]
    return (f'recommended: {best.name}. It has the best answers (KL) of the measured levels whose {what} take at most {SLOWER:.0%} longer '
            f'than those of the fastest one, {fastest}.'+f' Not measured: {", ".join(unknown)}.'*bool(unknown))


def table(rows):
    """Lines with the columns under each other: the first and the last one to the left, numbers to the right."""
    widths = [max(map(len, column)) for column in zip(*rows)]
    return ['  '.join(c.ljust(w) if i in (0, len(row)-1) else c.rjust(w) for i, (c, w) in enumerate(zip(row, widths))).rstrip()
            for row in rows]


def sets(host, folder):
    """The levels of a model whose sets of weights are on a host."""
    look = shlex.join(['sh', '-c', 'cd "$1" && ls -d */index.json', 'look', folder])
    out = subprocess.run([*launch.to(host), look], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60, check=True).stdout
    return {line.partition('/')[0] for line in out.splitlines()}


def of_net(model, path=None):
    """What `bin/rapidtt levels` prints for a model on rapidtt/nn."""
    here = json.loads(HERE.read_text())
    machine = json.loads(Path(path).read_text()) if path else here
    if unknown := [key for key in ('hosts', 'cards', 'gddr_gib', 'ram_gib') if key not in machine]:
        raise SystemExit(f'{path} does not say {", ".join(unknown)}: see tools/levels.py')
    levels = sorted((load(p, None) for p in (HERE.parents[1]/'precision'/model).glob('*.json')), key=lambda l: l.gb['cards'])
    layouts = [(h, c) for h in range(1, len(machine['hosts'])+1) for c in range(1, machine['cards']+1) if h*c in (1, 2, 4) and (h == 1 or c == machine['cards'])]
    speeds = measured(HERE, here).get(model, {}) if (machine['gddr_gib'], machine['ram_gib']) == (here['gddr_gib'], here['ram_gib']) else {}
    out = [f'{model} on {Path(path or HERE).stem}. Hosts: {len(machine["hosts"])}, each with {machine["cards"]} x {machine["gddr_gib"]} GiB of GDDR and '
           f'{machine["ram_gib"]} GiB of free RAM.']
    head = [f'{h*c} card{"s"*(h*c > 1)}' for h, c in layouts]
    rows, take = [('level', 'weights', 'KL', 'first choice', *(x for name in head for x in (f'{name}: answer', 'prompt')), 'in RAM'),
                  ('', 'GB', '', 'the same', *(x for _ in head for x in ('tokens/s', 'tokens/s')), 'GB at least')], []
    for l in levels:
        cells, q = [], l.quality
        for h, c in layouts:
            rate, lack = speeds.get(f'{h}x{c}', {}).get('speed', {}).get(l.name, {}), nets.missing(l, h, c, machine['gddr_gib'], machine['ram_gib'])
            cells += [f'no: {lack:.0f} GB', 'too much'] if lack else [f'{rate[kind]:,}' if kind in rate else '?' for kind in ('generate', 'read')]
        ram = [max(0, l.gb['cards']+l.gb.get('experts', 0)-h*c*(machine['gddr_gib']*nets.GB-nets.REST)) if 'experts' in l.gb else 0 for h, c in layouts]
        rows.append((l.name, f'{l.gb["cards"]+l.gb.get("experts", 0):.1f}', *((f'{q["kl"]:.4f}', f'{q["top1"]:.1%}') if q else ('not measured',)*2), *cells,
                     ' / '.join(f'{n:.0f}' for n in ram)))
    for name, (h, c) in zip(head, layouts):
        some = [SimpleNamespace(name=l.name, precision=l, lacks=nets.missing(l, h, c, machine['gddr_gib'], machine['ram_gib'])) for l in levels]
        # The time of a token and not that of a step, as with DeepSeek V4.1: how many drafts a step has, and how many of them are right, is not the same with every level
        take.append(f'On {name} {advice(some, {level: dict(block_ms=1e3/rate["generate"]) for level, rate in speeds.get(f"{h}x{c}", {}).get("speed", {}).items()}, "tokens")}')
    for name, (h, c) in zip(head, layouts):
        limits = []
        for level in levels:
            cap = nets.capacity(model, level, h, c, machine['gddr_gib'], machine['ram_gib'])
            if cap is not None:
                limits.append(f'{level.name} {cap[0]:,}')
        if limits:
            out.append(f'{name}: maximum KV positions (estimate, 8 slots with images): '+', '.join(limits))
    for host in [] if path else machine['hosts']:
        try:
            lacking = [l.name for l in levels if l.name not in sets(host, f'{machine["weights"]}/{model}')]
            out += [f'{host} has no set of {", ".join(lacking)}: docs/spec.md, 3, says how to make one.']*bool(lacking)
        except (OSError, subprocess.SubprocessError) as error:
            out.append(f'The disk of {host} is unknown: {str(getattr(error, "stderr", None) or error).strip()[-200:]}')
    return '\n'.join([*out, '', *table(rows), '', *take])


def show(model, path):
    """What `bin/rapidtt levels` prints for a model on the machine that a file describes. The active model is DeepSeek V4.1: this module is made for it,
    and asks of the others what their profiles say."""
    return report(path) if model == ACTIVE['model'] else of_net(model, path)


def report(path=None):
    """What `bin/rapidtt levels` prints for DeepSeek V4.1. path: of the description of another machine."""
    here = read(HERE, ACTIVE['model'])
    machine = read(path, ACTIVE['model']) if path else read(HERE, ACTIVE['model'], LAYOUT.name) | dict(
        hosts=here['hosts'][:LAYOUT.ranks], cards=LAYOUT.cards*MACHINE.processes)
    if unknown := [key for key in ('hosts', 'cards', 'gddr_gib', 'ram_gib') if key not in machine]:
        raise SystemExit(f'{path} does not say {", ".join(unknown)}: see tools/levels.py')
    hosts, count, speed = machine['hosts'], len(machine['hosts']), machine.get('speed', {})
    known = read(HERE, ACTIVE['model'], whole(machine)).get('speed', {}) if path and machine['gddr_gib'] == here['gddr_gib'] else {}
    ranks, each = layout(machine) if path else (LAYOUT.ranks, LAYOUT.cards)
    cards, ram = rooms(machine, ranks, each)
    known_room = f'{ranks}x{each}' in LAYOUTS and machine['gddr_gib'] == GDDR_GIB
    one = 'process' if ranks > count else 'host'
    levels = sorted((Level(load(p, MODEL), cards, ram, (ranks, each), one) for p in PRECISIONS.glob('*.json')), key=lambda l: l.total)
    out = [f'{ACTIVE["model"]} on {Path(path or HERE).stem}. Hosts: {count}, each with {machine["cards"]} x {machine["gddr_gib"]} GiB '
           f'of GDDR and {machine["ram_gib"]} GiB of free RAM.',
           f'Room for experts: {sum(cards)/1e9:.0f} GB on the cards{"" if known_room else " (estimated)"}, '
           f'{ranks*ram/1e9:.0f} GB of RAM.']
    if ranks > count:
        out.append(f'The host runs {ranks} processes, each with {each} of its cards and a part of its RAM: "layout": "{ranks}x{each}" in config/active.json.')
    try:
        kernels.check(MODEL, Layout(MODEL, ranks, each), PRECISION, prefill=True)
    except ValueError as error:
        out.append(f'This engine cannot run on it yet: {max(1, len(str(error).splitlines())-1)} of its parts are written for '
                   f'{LAYOUT.ranks} hosts with {LAYOUT.cards} cards each.')
    if known and not speed:
        speed = known
        out.append(f'The speeds are those of so many hosts and cards of {HERE.stem}. They need its PCIe and its host RAM.')
    theirs = [[*range(LAYOUT.ranks)]] if count == 1 else [[min(h, LAYOUT.ranks-1)] for h in range(count)]       # the ranks whose files a host needs
    lacking = {l.name: [l.to_make(r) for r in theirs] for l in levels} if path else {l.name: [] for l in levels}
    helper = []
    if not path:
        folders = sorted({f.rpartition('/')[0] for l in levels for r in range(ranks) for f in l.files(r)} |
                         {folder for l in levels for r in range(ranks) for folder in l.sets(r)})
        for rank, host in enumerate(hosts):
            try:
                free, there, indices = disk(host, machine['weights'], folders)
            except (OSError, subprocess.SubprocessError, ValueError) as error:
                said = getattr(error, 'stderr', None) or str(error).encode()
                out.append(f'The disk of host {rank} is unknown: {said.decode(errors="replace").strip()[-200:]}')
                continue
            for l in levels:
                lacking[l.name].append(size := l.to_make(theirs[rank], there, indices))
                l.lack(size and size+RESERVE-free, 'of disk', rank if count > 1 else None)
                if (ranks, each, l.name) == (2, 1, 'standard'):
                    extra = expert_packets.extras(l.in_ram[1-rank]//PACKED)*PACKED
                    folder = f'{l.precision.packing["files"]}/{expert_store.folder(1-rank)}'
                    if extra and l.in_ram[rank]+extra <= ram and all(f'{folder}/layer-{i:02d}.{ext}' in there
                            for i in range(MODEL.depth) for ext in ('bin', 'json', 'sha256')):
                        helper.append((l.slots[rank], -rank, extra))
    if (ranks, each) == (2, 1):
        if helper:
            _, neg, extra = max(helper)
            out.append(f'standard: host {-neg} can help the other with about {extra/1e9:.1f} GB more in RAM, if free at startup and the sets agree.')
        else:
            out.append('standard: the usual placement unless a host has both sets of packets and enough free RAM at startup.')
    rows = [('level', 'experts', 'on cards', 'in RAM', '(use)', 'native', 'to make', 'KL', 'first choice', 'block', 'answer', 'prompt', 'fits'),
            ('', 'GB', 'GB', 'GB', '', 'a layer', 'GB/host', '', 'the same', 'ms', 'tokens/s', 'tokens/s', '')]
    for l in levels:
        rate = speed.get(l.name, {})
        rows.append((l.name, f'{l.total/1e9:.0f}', f'{sum(l.on_cards)/1e9:.0f}', f'{sum(l.in_ram)/1e9:.0f}', f'({l.use_of_ram:.0%})',
                     str(l.native_top), f'{max(lacking[l.name])/1e9:.0f}' if lacking[l.name] else '?', *l.quality(),
                     *(f'{rate[kind]:,}' if kind in rate else 'not measured' for kind in ('block_ms', 'generate', 'read')),
                     'no, it lacks '+', '.join(l.lacks) if l.lacks else 'yes'))
    return '\n'.join([*out, '', *table(rows), '', advice(levels, speed)])
