"""Which line of Python sent which program.

TT-NN gives every operation that goes to the cards a number, also while it only records, and the cards report a program by this number. While
Calls listens, Python tells it whenever an operation returns, and it looks if the number has moved.
"""
import functools
import linecache
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))+os.sep
OURS = tuple(ROOT+x for x in ('rapidtt/', 'tests/', 'tools/'))
TOOL = 4                            # one of the numbers that sys.monitoring leaves free
# Whoever sends a program does it through these: the line that says what it is for is further out.
PLUMBING = 'rapidtt/nn/launch.py', 'rapidtt/nn/cards.py', 'rapidtt/nn/rows.py', 'tests/on_cards.py', 'tools/measure/'
NOTES, NOTE = 'RAPIDTT_NOTES', 200                          # where the notes for another process are, and the bytes of one
PASSED_ON = 'do',                   # functions of the graphs that call a part which they have been given: the name of the part is where they are called


class Calls:
    def __init__(self):
        self.of = {}                # the lower 16 bits of the number -> (operation of TT-NN, [(file, line, function)...] from the inside out)
        self.last, self.sent, self.on = 0, None, False      # sent(numbers): called behind every operation

    def listen(self, on=True):
        """From now on, if TT-NN is loaded. All its operations go through one function, and only that one is watched: nothing else becomes slower, and
        neither do the replays."""
        m, operations = sys.monitoring, sys.modules.get('ttnn.decorators')
        if operations is None:
            return
        if m.get_tool(TOOL) is None:
            self.count, self.call = sys.modules['ttnn._ttnn'].get_device_operation_id, operations.FastOperation.__call__.__code__
            m.use_tool_id(TOOL, 'tools.measure')
            m.register_callback(TOOL, m.events.PY_RETURN, self._returned)
            # self.of for others: noted(). Without a name it is gone with this process.
            self.notes = open(os.environ[NOTES], 'w+b') if NOTES in os.environ else tempfile.TemporaryFile()
            os.environ[NOTES] = f'/proc/{os.getpid()}/fd/{self.notes.fileno()}'
        self.last, self.on = self.count(), on
        m.set_local_events(TOOL, self.call, m.events.PY_RETURN if on else m.events.NO_EVENTS)

    def _returned(self, code, offset, value):
        now = self.count()
        if now == self.last:
            return
        name, lines, frame = '', [], sys._getframe(1)
        while frame:
            file = frame.f_code.co_filename
            if frame.f_code is code:                        # the outermost one: some operations call others
                name = frame.f_locals['self'].python_fully_qualified_name.removeprefix('ttnn.')
            elif file.startswith(OURS):
                lines.append((file[len(ROOT):], frame.f_lineno, frame.f_code.co_name))
            frame = frame.f_back
        numbers, who = [n & 0xffff for n in range(self.last, now)], (name, tuple(lines))
        for n in numbers:
            self.of[n] = who
            os.pwrite(self.notes.fileno(), note(*who), n*NOTE)
        self.last = now
        if self.sent:
            self.sent(numbers)


@functools.lru_cache(None)
def note(name, lines):
    return f'{name}  {shown(path(lines))}'.encode()[:NOTE].ljust(NOTE, b'\0')


def noted(numbers):
    """{number: the line of Python that has sent it}, in a process that the one with the cards has started: by itself it does nothing any more when the
    cards do not answer."""
    try:
        with open(os.environ.get(NOTES, os.devnull), 'rb') as file:
            texts = {n: (file.seek(n*NOTE), file.read(NOTE))[1].rstrip(b'\0').decode(errors='ignore') for n in numbers}
    except OSError:
        texts = {}
    return {n: text for n, text in texts.items() if text}


def path(lines):
    """The lines of a program that say what it is for, from the outside in: at most three, and none that is further out than the graph of the
    model."""
    found = []
    for file, number, function in lines:
        if file.startswith(PLUMBING) or function in PASSED_ON:
            continue
        if found and file == 'rapidtt/nn/engine.py':
            break
        if found and found[-1] == (file, number):           # a lambda and the call that it is in
            continue
        found.append((file, number))
        if len(found) == 3 or file.startswith('rapidtt/nets/'):
            break
    return tuple(reversed(found))


def shown(path, width=60):
    """glimmer.py:81 > attention.py:40  q = self.q.step(x): the text is that of the graph of the model, or of the test, if there is one."""
    lines = next((ls for ls in ([p for p in path if p[0].startswith(where)] for where in ('rapidtt/nets/', 'tests/', '')) if ls), [])
    texts = [' '.join(linecache.getline(ROOT+file, number).split()) for file, number in lines]
    text = next((t for t in reversed(texts) if '.run(' not in t), texts[-1] if texts else '')
    return ' > '.join(f'{file.rsplit("/", 1)[-1]}:{number}' for file, number in path)+'  '+(text if len(text) <= width else text[:width-3]+'...')
