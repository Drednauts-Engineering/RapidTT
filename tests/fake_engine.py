"""Engines without cards for the tests of what uses an engine."""
from contextlib import contextmanager
import io
from types import SimpleNamespace
from unittest.mock import patch
from weakref import WeakKeyDictionary

from rapidtt import run
from rapidtt.engine import Engine
from rapidtt.link import Alone
from rapidtt.spec import LAYOUT
from rapidtt.v41 import kv_plan
from rapidtt.v41.executor import BLOCK, Executor
from rapidtt.v41.reference_model import Sequence


def layout(engine, slots=None, positions=None):
    """The slots of an engine, and the positions of one. Default: as kv_plan has them now."""
    engine.slot_count, engine.slot_positions = slots or kv_plan.SLOTS, positions or kv_plan.SLOT_CONTEXT


def sequence(tokens):
    s = Sequence()
    s.tokens = list(tokens)
    return s


class Fake(Engine):
    """An engine of plain functions: Fake(run=..., draft_multi=...). The slots are the caller's."""
    def __init__(self, **members):
        layout(self)
        self.micro = self.max_rows = 8
        self.short_limit = self.slot_positions
        self.link, self.slots, self.last_ids = Alone(), {}, []
        vars(self).update(members)

    def reserve(self, sequences, *, preferred=None):
        for s in sequences:
            if s not in self.slots:
                free = (i for i in range(self.slot_count) if i not in self.slots.values())
                self.slots[s] = preferred[s] if preferred else next(free)

    def retire(self, sequences):
        for s in sequences:
            self.slots.pop(s, None)

    def run(self, sequences, chunks, predict, full=False, *, group=0, tree=None, short=None):
        raise AssertionError('this test runs no step')

    def prefill(self, sequences, chunks):
        raise AssertionError('this test runs no step')

    def step_key(self, rows, predict, sequences=1, group=0, short=False):
        return Executor.step_key(self, rows, predict, sequences, group, short)

    scan4 = False

    @property
    def dspark(self):
        return bool(self.draft_block)

    def close(self):
        pass


def bare(link, plans, *, slots=None, positions=None, micro=8, dspark=False):
    """An Executor as its constructor leaves it, but without a device: slots, numbers and state."""
    e = Executor.__new__(Executor)
    layout(e, slots, positions)
    e.link, e.device, e.plans, e.slots, e.micro = link, None, plans, WeakKeyDictionary(), micro
    e.failed, e.prefetched, e.input_rows = False, None, 0
    drafts(e, dspark=dspark)
    return e


def drafts(e, *, dspark=False, cold=False):
    """Give an Executor a draft model; its proposals are the caller's."""
    e.dspark, e.draft_cold, e.draft_block = dspark, cold, BLOCK if dspark else 0


@contextmanager
def no_cards(*argv):
    """rapidtt.run with this command line, but everything that needs cards or weights is a mock. Yields the mocks:
    link, cards, preload, distribute, engine (the class and what it returned) and out, what the run has printed."""
    with (patch('sys.argv', ['rapidtt', *argv]), patch('sys.stderr', io.StringIO()), patch('sys.stdout', io.StringIO()) as out,
          patch('rapidtt.v41.fabric.'+('Fabric.stdio' if LAYOUT.ranks > 1 else 'OneHost')) as link, patch('rapidtt.v41.release_weights.Store'),
          patch('rapidtt.v41.expert_store.attach'),
          patch('rapidtt.v41.card_weights.Resident') as cards, patch('rapidtt.v41.weight_shares.distribute') as distribute,
          patch('rapidtt.v41.expert_loading.preload') as preload, patch('rapidtt.v41.executor.Executor') as engine):
        cards.return_value.load_seconds = 0
        yield SimpleNamespace(link=link, cards=cards, preload=preload, distribute=distribute, engine=engine, out=out)


def budget(*argv):
    """What rapidtt.run wants to stay free on the cards of this rank before the experts get the rest."""
    with no_cards(*argv, '--graph', '--session') as mock, patch.object(run, 'session', return_value=()):
        seen = []
        mock.preload.side_effect = lambda link, device: seen.append(device.reserve_bytes)
        run.main()
    (reserve,) = seen
    return reserve
