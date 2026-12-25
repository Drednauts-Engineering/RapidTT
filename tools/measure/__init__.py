"""Measure what the cards do, in a test that runs on them (docs/measure.md).

    from tools import measure                           # before the model is made: it notes which line sends which program
    from tests.on_cards import cards

    class Speed(unittest.TestCase):
        def test_step(self):
            c = cards(trace_bytes=64 << 20)
            ...
            measure.step(c, 'Glimmer, 1 row', lambda: engine.run([s], [[5]], True))
            measure.program(c, 'matrix, 8 rows', lambda: matrix.step(x), **measure.product(8, 6656, 26624, 'bfp4', 'HiFi2'))

As it is, this gives the times. `bin/rapidtt python -m tools.measure --cards 1 --test tests.test_x` runs the same test once for each pass, and then
says for every program what it moves and computes, what it waits for, and in which lines.
"""
import base64
from collections import Counter
from dataclasses import asdict, dataclass, field
import json
import os
import sys
import time
import zlib

import numpy as np

from rapidtt import ports
from rapidtt.nn.cards import Cards, Recording

from . import around, host, look, probe, programs, table
from .around import cores                                   # noqa: F401
from .calls import Calls
from .floors import product, slot
from .flow import Sent, flow                                # noqa: F401
from .pieces import Pieces
from .sensors import Sensors
from .table import Chunk

PASS = os.environ.get('RAPIDTT_MEASURE', 'time')            # passes/env.sh. In the process of probe.py: probe
CALLS = Calls()
NAMES = Counter()                   # of the steps: all passes and the report find them by their names


@dataclass
class Step:
    name: str
    cards: int                      # of the mesh
    times: int
    wall: float                     # us of a step by the clock of the host, while nobody listens
    walls: list                     # it has been measured up to three times, and is the middle one of them: the lowest and the highest
    heard: float                    # the same while the programs are listened to
    programs: list                  # of programs.Program, with the times of all cards
    mhz: list                       # the clock of every card, the mean while the programs are listened to
    alone: list                     # and while nobody listens
    watt: list                      # what the driver shows at the end: of the cores alone
    ampere: list
    celsius: list
    card: list                      # W of the whole card at the end, or None
    held: list                      # what holds its clock down then, or ''
    first: int                      # the number of the first card of this host
    edges: int                      # neighbours of a card
    slots: list                     # bytes in a us from the RAM of the host to each card of this host
    hosts: list                     # of this host, while nobody listened: the rows of host.Watch
    needs: dict = field(default_factory=dict)               # what the caller says that it has to do: arguments of floors.floor()
    warm: float = 0.                # s that the steps had run before anybody measured
    ports: list = field(default_factory=list)               # whether the ports of the memory of each card have equal turns (rapidtt/ports.py)


# The lists have the cards of this host only. report.py puts those of two hosts together when the job is over. Nothing goes over the cards for that:
# whatever is put there once a model has recorded its steps may be overwritten by them, and an all_gather whose flags are lost never ends.
def say(text):
    print(text, file=sys.stderr, flush=True)


def step(cards, name, run, times=32, warm=8, **needs):
    """Where the time of a step goes. run(): does one step, in the way that it is always done, such as engine.run() or a replay of a trace, and
    the same programs every time. It is called warm+2*times times at most, and a few times in the other passes. times: 3 at least. Prints the tables
    and returns the Step, or what another pass has found. On two hosts both ranks call this, and each gets its own cards. needs: see program()."""
    CALLS.listen(False)
    NAMES[name] += 1
    if NAMES[name] > 1:
        name += f' ({NAMES[name]})'
    try:
        if 'RAPIDTT_SIMULATED' in os.environ or PASS == 'left':
            for _ in range(2 if PASS != 'left' else 20):
                run()
            cards.tt.synchronize_device(cards.mesh)
            return say(f'{name}: it runs. The simulator and the pass left know no times')
        if PASS == 'time':
            return _time(cards, name, run, times, warm, needs)
        if cards.n > 1 and getattr(cards, 'ahead', None):
            # These passes replay a step piece by piece and wait for each. With a ring (nn/ahead.py) on several cards that stopped them (Qwen4 on two),
            # and the bytes that were counted beside it were garbage. The floors of such a step come from one card.
            return say(f'{name}: no pass {PASS} on several cards whose memory brings weights')
        CALLS.listen()                                      # to what is sent without having been recorded, too
        # These passes wait between the pieces of a step. A program that takes a parcel would wait for the host, which writes it when all of them have been
        # sent (Mail.late of rapidtt/nn/mail.py): now it writes it before.
        mail = getattr(cards, 'mail', None)
        late = getattr(mail, 'late', False)
        if late:
            mail.late = False
        try:
            return dict(counters=look.counters, lines=look.lines)[PASS](cards, PIECES, name, run)
        finally:
            if late:
                mail.late = True
    finally:
        CALLS.listen()
        cards.meet()                                        # the tables may take the other host longer than a card waits for it: 15 s


def program(cards, name, run, times=400, warm=20, **needs):
    """The same for programs that nobody has recorded yet. run(): calls the operations. needs: what they have to do on a card at least, arguments of
    floors.floor(), such as reads=bytes, macs=products, fidelity='HiFi2', or **product(rows, inputs, outputs, format, fidelity)."""
    run()                                                   # compiles them
    recording = Recording(cards, run)
    try:
        return step(cards, name, recording.run, times, warm, **needs)
    finally:
        cards.tt.synchronize_device(cards.mesh)
        recording.close()


def series(times):
    """How many steps are sent one behind the other before the host waits for their end: few and many in turn, `times` altogether at most."""
    few = max(1, times//12)
    return (few, 3*few)*min(3, times//4) or (1, 2)


def clock(run, wait, runs, sensors=None):
    """us by the clock of the host, before the first of `runs` and at the end of each, and what the driver shows of the cards at each end."""
    wait()
    at, shown = [time.perf_counter()], []
    for n in runs:
        for _ in range(n):
            run()
        wait()
        at.append(time.perf_counter())
        shown.append(sensors.read() if sensors else [])
    return 1e6*(np.array(at)-at[0]), shown


def each(at, runs):
    """us of a step, from each pair of `runs`: what many steps take longer than few. To start and to wait for the end takes time, too, but that does not
    depend on the number of steps."""
    took = np.diff(at)
    return (took[1::2]-took[::2])/(runs[1]-runs[0])


def mean_mhz(shown):
    """Of each card, from what clock() gives."""
    return np.mean([[card['mhz'] for card in cards] for cards in shown], 0)


def turns(cards):
    """Of the cards of this host: whether all ports of the memory have equal turns."""
    chips = [cards.mesh.get_device_id(cards.tt.MeshCoordinate(*divmod(cards.first+i, cards.shape[1]))) for i in range(cards.per_host)]
    others = ports.alike(cards.tt, chips, only_look=True)
    return [chip not in others for chip in chips]


def _time(cards, name, run, times, warm, needs):
    tt, mesh, runs, addresses = cards.tt, cards.mesh, series(times), [address for _, address in probe.chips(cards)]
    sensors = Sensors(addresses)

    first, last = (tt.MeshCoordinate(*divmod(cards.first+i, cards.shape[1])) for i in (0, cards.per_host-1))

    def wait():
        """For the cards of this host: an event of the whole mesh cannot be waited for. synchronize_device() would meet the other host, too, and then the
        two go on at different times."""
        tt.event_synchronize(tt.record_event(mesh, 0, device_range=tt.MeshCoordinateRange(first, last)))
    wait()
    start = time.perf_counter()
    for _ in range(warm):
        run()
    wait()
    warmed = time.perf_counter()-start
    with host.Watch() as seen:
        at, shown = clock(run, wait, runs, sensors)
    walls, alone = each(at, runs), mean_mhz(shown)
    with programs.Listener(cards) as listener:
        watch = around.Watch.begin(cards)
        at, shown = clock(run, wait, runs, sensors)
        there = watch.end()
    try:
        found, rates = programs.of_step(listener, runs, at, mean_mhz(shown), CALLS.of)
    except RuntimeError as exc:
        if cards.hosts == 1:
            raise
        # The other host does not know of it. Who left now would make it wait for ever, in the next step that both have to run.
        return say(f'\n### {name}: no table of the cards of this host: {exc}\n')
    result = Step(name, cards.n, sum(runs), float(np.median(walls)), [float(walls.min()), float(walls.max())], float(np.median(each(at, runs))), found, rates,
                  alone.tolist(), *([card[k] for card in shown[-1]] for k in ('watt', 'ampere', 'celsius', 'card', 'held')), cards.first, sum(n > 1 for n in cards.shape),
                  [slot(address) for address in addresses], [seen.rows], needs, warmed, turns(cards))
    data = asdict(result)
    say('\n'+table.page(data)+'\n')
    where, text = around.report(name, there, wall=result.wall, first=cards.first)
    say(text+'\n')
    around.keep(name, where, watch.seconds, sum(runs))
    if cards.hosts > 1:
        say('The cards of both hosts in one table: python -m tools.measure.report DIR, with their results in DIR/tttools/r0 and r1\n')
    if 'RAPIDTT_MEASURE' in os.environ:
        look.write('time', data)
    else:                                                   # a line in the log of the job, for report.py
        say('MEASURED '+base64.b85encode(zlib.compress(json.dumps(data).encode(), 9)).decode())
    return result


PIECES = None


def _init(self, *args, trace_bytes=0, _made=Cards.__init__, **more):
    """The cards of a test: who sends programs there is known. In the passes that look inside every program is recorded for itself, which takes more room."""
    global PIECES
    alone = PASS in ('counters', 'lines')
    _made(self, *args, trace_bytes=2*trace_bytes+(32 << 20) if alone else trace_bytes, **more)
    CALLS.listen()
    if alone:
        PIECES = PIECES or Pieces(self.tt, CALLS)
        PIECES.of.clear()
    elif PASS == 'time' and not Sent.ours and hasattr(self.tt, 'cluster'):
        Sent.ours = Sent(self.tt, CALLS)


if PASS != 'probe':
    Cards.__init__ = _init
