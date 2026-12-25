"""Files that a tool shows with a number ahead of every line (rapidtt/numbered.py), and how what they say without them comes to the ranks: worker_proto.py, batch_driver.py."""
import io
import json
from types import SimpleNamespace as NS
import unittest

import numpy as np

from rapidtt import batch_driver, numbered, worker_proto
from rapidtt.engine_service import EngineRequest
from rapidtt.formats import deepseek_v41, glimmer, mistral5, qwen4
from rapidtt.host_sampler import SamplingParams
from rapidtt.numbered import Shown, plain
from rapidtt.worker_proto import OTHERS, ProtocolError, encode_request, read_request

CODE = 'def f(x):\n    if x:\n        return 1\n\n    return {1: 2,\n            3: 4}\n'
LINES = CODE.splitlines(True)


def shown(form, first=1):
    return ''.join(form(i, line) for i, line in enumerate(LINES, first))


class Plain(unittest.TestCase):
    def test_marks(self):
        forms = dict(cat=lambda i, x: f'{i:6}\t{x}', arrow=lambda i, x: f'{i:6}\u2192{x}', colon=lambda i, x: f'{i}:{x}', colon_and_space=lambda i, x: f'{i}: {x}',
                     bar=lambda i, x: f'{i}|{x}', bar_and_spaces=lambda i, x: f'{i:>4} | {x}', box=lambda i, x: f'{i:>4} \u2502 {x}',
                     no_space_behind_the_last_word=lambda i, x: f'{i}: {x}'.rstrip(' \n')+'\n', empty_lines_alone=lambda i, x: f'{i}\t{x}' if x.strip() else f'{i}\n',
                     found_by_grep=lambda i, x: f'{i}{":" if i == 100 else "-"}{x}')
        for name, form in forms.items():
            for first in 1, 98:
                with self.subTest(name, first=first):
                    self.assertEqual(plain('The file a.py:\n'+shown(form, first)+'(end)\n'), [CODE])

    def test_stretches(self):
        """Each begins with a number of its own. The last line of a text can be without its end."""
        tab = lambda i, x: f'{i}\t{x}'                      # noqa: E731
        self.assertEqual(plain(shown(tab)+'...\n'+shown(tab, 50)), [CODE, CODE])
        self.assertEqual(plain(shown(tab)+shown(tab)), [CODE, CODE])
        self.assertEqual(plain(shown(tab).rstrip('\n')), [CODE.rstrip('\n')])

    def test_nothing(self):
        for text in '', CODE, '1. one\n2. two\n3. three\n', '1\ta\n2\tb\n', '1\n2\n3\n4\n', '5\ta\n7\tb\n9\tc\n', '1\ta\n2:b\n3|c\n':
            with self.subTest(text):
                self.assertEqual(plain(text), [])


class Conversations(unittest.TestCase):
    def setUp(self):
        self.asked = []
        self.shown = Shown(lambda text: self.asked.append(text) or [ord(c) for c in text])

    def test_who_shows(self):
        """The tools and the user, the newest text as the last one, and each once. What the assistant says is his own."""
        tab, arrow = shown(lambda i, x: f'{i}\t{x}'), shown(lambda i, x: f'{i}\u2192{x.upper()}')
        messages = [dict(role='user', content=[dict(type='text', text=arrow), dict(type='image_url', image_url='x')]), dict(role='assistant', content=tab.replace('f', 'g')),
                    dict(role='tool', content=tab), dict(role='user', content='Again'), dict(role='tool', content='No:\n'+tab), dict(role='user', content=None)]
        for _ in range(2):
            self.assertEqual([''.join(map(chr, t)) for t in self.shown.texts(messages)], [CODE.upper(), CODE])
        self.assertEqual(len(self.asked), 2)                # the second turn finds them

    def test_room(self):
        """The newest ones that fit, whole."""
        def file(name, lines):
            return dict(role='tool', content=''.join(f'{i}\t{name*9}\n' for i in range(1, lines+1)))
        small, half = 100, OTHERS//20+1
        got = self.shown.texts([file('a', small), file('b', half), file('c', small), file('d', half)])
        self.assertEqual([(chr(t[0]), len(t)) for t in got], [('a', 1000), ('c', 1000), ('d', 10*half)])
        for i in range(12):
            self.shown.texts([file(chr(200+i), half)])
        self.assertLessEqual(self.shown.size, Shown.KEPT)
        self.assertEqual(self.shown.size, sum(map(len, self.shown.known.values())))

    def test_arguments(self):
        """Where the arguments of a tool are JSON, a reply that can call one gets all that the tools have shown as it would stand there."""
        shown_ = Shown(lambda text: [ord(c) for c in text], mistral5.Tokenizer.argument)
        messages = [dict(role='tool', content='OK'), dict(role='tool', content=CODE), dict(role='user', content='See:\n'+shown(lambda i, x: f'{i}\t{x.upper()}'))]
        for tools, want in (False, [CODE.upper()]), (True, [CODE, CODE.upper()]):
            got = [''.join(map(chr, t)) for t in shown_.texts(messages, tools)]
            self.assertEqual(got, [json.dumps(t)[1:-1] for t in want] if tools else want)
        call = dict(function=dict(name='write', arguments=json.dumps(dict(path='a "b".py', content=CODE+'\u65e5\\'), indent=1)))
        self.assertIn(mistral5.Tokenizer.argument(CODE+'\u65e5\\'), mistral5._arguments(call))
        for model in deepseek_v41, qwen4, glimmer:
            self.assertIsNone(model.Tokenizer.argument)

    def test_no_words(self):
        for messages in [], [None], [dict(role='tool')], [dict(role='tool', content=[None, 'x', dict(text=5)])]:
            self.assertEqual(self.shown.texts(messages), ())


class Wire(unittest.TestCase):
    OTHER = [[5, 6, 7], [9]*1000]

    def test_request(self):
        header = EngineRequest('a', [1, 2], 5, SamplingParams(temperature=0), others=self.OTHER).header()
        data = encode_request(header, [1, 2])
        self.assertLess(len(data.split(b'\n', 1)[0]), 600)                          # the header has only their lengths
        got, prompt, pixels = read_request(io.BytesIO(data))
        self.assertEqual((got['others'], got['n'], prompt, pixels), (self.OTHER, 2, [1, 2], {}))
        self.assertEqual(encode_request({k: v for k, v in got.items() if k not in ('n', 'sha')}, prompt), data)       # a rank hands it on
        self.assertNotIn('others', EngineRequest('a', [1], 5, SamplingParams(temperature=0)).header())
        self.assertNotEqual(*(worker_proto.agreement(dict(got, others=o), prompt, '', []) for o in (self.OTHER, [[5, 6, 8], [9]*1000])))

    def test_refused(self):
        for others in [[worker_proto.VOCAB]], [[-1]], [[5]*(OTHERS+1)]:
            with self.subTest(len(others[0])), self.assertRaises(ProtocolError):
                read_request(io.BytesIO(encode_request(dict(id='a', others=others), [1])))

    def test_decision(self):
        """From rank 1 to rank 0 with the requests that begin."""
        admits = [(dict(id='a', others=self.OTHER), [1, 2, 3], {}), (dict(id='b'), [4], {})]
        head, payload = batch_driver.pack_decision(7, 0, admits, ['c'], [('d', 8)])
        flags, *counts, words = batch_driver.unpack_header(head, 7)
        self.assertEqual(batch_driver.unpack_payload(payload, *counts), ([(h, p) for h, p, _ in admits], ['c'], [('d', 8)]))
        self.assertEqual(admits[0][0]['others'], self.OTHER)


if __name__ == '__main__':
    unittest.main()
