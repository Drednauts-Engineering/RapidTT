"""rapidtt/engine.py is all that the scheduler knows of an engine."""
import ast
import inspect
from pathlib import Path
import socket
import unittest

from rapidtt import engine
from rapidtt.engine import Engine
from rapidtt.link import Link
from rapidtt.v41 import toy, toy_slots
from rapidtt.v41.executor import Executor
from tests.fake_engine import Fake

ROOT = Path(engine.__file__).parent
# File -> functions that may see more: verify_greedy() decodes with the CPU model.
SCHEDULER = {'batch_driver.py': (), 'serve_engine.py': (), 'v41/batch_plans.py': (), 'batch_sched.py': (),
             'lookup.py': ('verify_greedy',)}
MEMBERS = {*vars(Engine), *Engine.__annotations__}
# Python 3.14 gives every class with annotations a function of its own, __annotate_func__.
METHODS = {name: f for name, f in vars(Engine).items() if inspect.isfunction(f) and not name.startswith('__')}


def is_engine(node):
    """`model`, `engine` or `self.model`."""
    return (isinstance(node, ast.Name) and node.id in ('model', 'engine') or
            isinstance(node, ast.Attribute) and node.attr == 'model' and isinstance(node.value, ast.Name))


def uses(path, skip):
    """(member, line) for everything that a file reads or sets on an engine, also through getattr() and hasattr()."""
    tree = ast.parse(path.read_text(encoding='utf-8'))
    skipped = {id(n) for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and f.name in skip for n in ast.walk(f)}
    for node in ast.walk(tree):
        if id(node) in skipped:
            continue
        if isinstance(node, ast.Attribute) and is_engine(node.value):
            yield node.attr, node.lineno
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and
              node.func.id in ('getattr', 'hasattr', 'setattr', 'vars') and node.args and is_engine(node.args[0])):
            yield node.args[1].value if len(node.args) > 1 else 'vars()', node.lineno


class Interface(unittest.TestCase):
    def test_the_scheduler_uses_nothing_else(self):
        used = {}
        for name, skip in SCHEDULER.items():
            for member, line in uses(ROOT/name, skip):
                used.setdefault(member, []).append(f'{name}:{line}')
        self.assertEqual({k: v for k, v in used.items() if k not in MEMBERS}, {})
        # What nobody uses should not burden the next engine. run.py calls close().
        public = {m for m in MEMBERS if not m.startswith('_')}
        self.assertEqual(public-used.keys(), {'close'})

    def test_every_member_says_what_it_is(self):
        for name, method in METHODS.items():
            self.assertTrue(method.__doc__, name)
        lines = Path(engine.__file__).read_text(encoding='utf-8').splitlines()
        for name in {*Engine.__annotations__, *(k for k, v in vars(Engine).items() if k[0] != '_' and not callable(v))}:
            line, = (l for l in lines if l.startswith((f'    {name}:', f'    {name} =')))
            self.assertIn('# ', line)

    def test_engines_keep_the_signatures(self):
        for cls in (Executor, toy.ToyExecutor, toy_slots.ToyMultiExecutor, Fake):
            self.assertFalse(inspect.isabstract(cls), cls)
            for name, method in METHODS.items():
                want = inspect.signature(method).parameters.values()
                mine = list(inspect.signature(getattr(cls, name)).parameters.values())
                with self.subTest(cls=cls.__name__, name=name):
                    # Callers name only what has a default.
                    form = lambda p: (p.kind, p.default, p.name if p.default is not p.empty else '')
                    self.assertEqual(list(map(form, want)), list(map(form, mine[:len(want)])))
                    # An engine may take more, as long as nobody has to give it.
                    self.assertTrue(all(p.default is not p.empty for p in mine[len(want):]))

    def test_engines_set_every_number(self):
        a, b = socket.socketpair()
        self.addCleanup(a.close)
        self.addCleanup(b.close)
        stream = b.makefile('rwb', buffering=0)
        self.addCleanup(stream.close)
        link = Link(1, stream, stream)
        for e in (toy.ToyExecutor.create(link), toy_slots.ToyMultiExecutor.create(link), Fake()):
            for name in Engine.__annotations__:
                with self.subTest(engine=type(e).__name__, name=name):
                    self.assertTrue(hasattr(e, name))
            self.assertTrue(e.micro <= e.max_rows and e.short_limit <= e.slot_positions)


if __name__ == '__main__':
    unittest.main()
