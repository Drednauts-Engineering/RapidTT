"""Streaming reasoning / content / DSML tool-call parser and stop strings, under adversarial chunking."""
import itertools
import json
import random
import unittest

from rapidtt.formats import dsv41_encoding as enc
from rapidtt.formats.deepseek_v41 import CALLS_CLOSE, CALLS_OPEN, INVOKE_CLOSE, PARAM_CLOSE, ChatParser
from rapidtt.formats.reply import StopMatcher
from tests.srv_harness import tokenizer

D = '｜DSML｜'


def ids():
    n = itertools.count()
    return lambda: f'call_{next(n)}'


def render_calls(calls):
    """The official renderer's DSML for [(name, {k: v})]."""
    msgs = [{'role': 'user', 'content': 'q'},
            {'role': 'assistant', 'content': '', 'tool_calls': [
                {'type': 'function', 'function': {'name': n, 'arguments': json.dumps(a, ensure_ascii=False)}}
                for n, a in calls]}]
    text = str(enc.encode_messages(msgs, thinking_mode='chat'))
    return text[text.index('\n\n<' + D):text.rindex('<｜end▁of▁sentence｜>')]


CASES = [
    # (thinking, completion text without EOS, tools)
    (True, 'I should greet.</think>Hello there!', True),
    (True, 'Plan: call weather.</think>' + render_calls([('get_weather', {'city': 'Tokyo', 'days': 3})]), True),
    (True, 'two calls</think>Checking both.' + render_calls([
        ('get_weather', {'city': 'Tokyo'}), ('search', {'q': 'He said "hi" \\ {braces} [x]\nnew line\tTAB 日本語 🙂',
                                                        'filters': {'a': [1, 2, {'b': None}], 'c': True},
                                                        'limit': 10.5})]), True),
    (False, 'Direct answer with <tags> and </think> literal? no: plain text only.', True),
    (False, render_calls([('noargs', {}), ('run', {'cmd': 'ls -la | grep "x"'})]), True),
    (True, '', True),
    (True, 'reasoning with a fake </thi', True),
    (False, 'content then\n\n<' + D + ' calls> as text when tools are off', False),
    (True, 'ns call</think>' + render_calls([('search::lookup', {'query': 'v'})]), True),
]


def run(parser, chunks):
    deltas = []
    for c in chunks:
        deltas.extend(parser.feed(c))
    deltas.extend(parser.finish())
    return deltas


def split_random(text, rng, hi=7):
    out, i = [], 0
    while i < len(text):
        n = rng.randint(1, hi)
        out.append(text[i:i + n])
        i += n
    return out


def official(text, thinking):
    return enc.parse_message_from_completion_text(text + '<｜end▁of▁sentence｜>',
                                                  thinking_mode='thinking' if thinking else 'chat')


class Torture(unittest.TestCase):
    def check_consistent(self, parser, deltas):
        res = parser.result()
        self.assertEqual(''.join(d.text for d in deltas if d.kind == 'reasoning'), parser.reasoning)
        self.assertEqual(''.join(d.text for d in deltas if d.kind == 'content'), parser.content)
        for call in parser.calls:
            args = ''.join(d.text for d in deltas if d.kind == 'tool_args' and d.index == call.index)
            self.assertEqual(args, call.arguments)
            json.loads(call.arguments)
        return res

    def test_matches_official_parser_under_any_chunking(self):
        tok = tokenizer()
        rng = random.Random(1214)
        for thinking, text, tools in CASES:
            ref = None
            if tools and (not thinking or '</think>' in text):
                try:
                    ref = official(text, thinking)
                except AssertionError:
                    ref = None      # the official parser rejects control-token text in content; we keep it
            token_ids = tok.encode(text)
            splits = {'whole': [text], 'chars': list(text), 'threes': [text[i:i + 3] for i in range(0, len(text), 3)],
                      'tokens': [tok.decode([t], skip_special_tokens=False) for t in token_ids]}
            for k in range(20):
                splits[f'random{k}'] = split_random(text, rng)
            results = {}
            for name, chunks in splits.items():
                if name == 'tokens':
                    d = tok.detokenizer()
                    chunks = [d.push([t]) for t in token_ids] + [d.flush()]
                p = ChatParser(reasoning=thinking, tools=tools, id_factory=ids())
                deltas = run(p, chunks)
                res = self.check_consistent(p, deltas)
                self.assertIsNone(p.malformed, (text, name, p.malformed))
                for dl in deltas:
                    if dl.kind == 'content' and tools:
                        self.assertNotIn(D, dl.text, (text, name))
                    if dl.kind == 'reasoning':
                        self.assertNotIn('</think>', dl.text)
                results[name] = res
                if ref is not None:
                    self.assertEqual(res['content'] or '', ref['content'], (text, name))
                    if thinking:
                        self.assertEqual(res['reasoning_content'], ref['reasoning_content'])
                    self.assertEqual([(c['function']['name'], json.loads(c['function']['arguments']))
                                      for c in res['tool_calls']],
                                     [(c['function']['name'], json.loads(c['function']['arguments']))
                                      for c in ref['tool_calls']], (text, name))
                    self.assertEqual([c['function']['arguments'] for c in res['tool_calls']],
                                     [c['function']['arguments'] for c in ref['tool_calls']])
            first = results['whole']
            for name, res in results.items():
                self.assertEqual(res, first, (text, name))

    def test_holdback_never_leaks_partial_markup(self):
        p = ChatParser(reasoning=True, tools=True, id_factory=ids())
        out = []
        for c in ['think', 'ing<', '/thi', 'nk>', 'Answer', '\n', '\n', '<', D, ' cal', 'ls>\n<', D, ' invoke name="f">\n',
                  '<', D, ' parameter name="x" string="true">va', 'lue </', D, ' param', 'eter>\n</', D,
                  ' invoke>\n</', D, ' calls>']:
            ds = p.feed(c)
            for d in ds:
                if d.kind in ('content', 'reasoning'):
                    self.assertNotIn('<', d.text)
                    self.assertNotIn('\n', d.text)
            out.extend(ds)
        out.extend(p.finish())
        self.assertEqual(p.reasoning, 'thinking')
        self.assertEqual(p.content, 'Answer')
        self.assertEqual(json.loads(p.calls[0].arguments), {'x': 'value '})
        kinds = [d.kind for d in out]
        self.assertLess(kinds.index('tool_start'), kinds.index('tool_args'))
        self.assertTrue(p.calls[0].complete)

    def test_string_arguments_stream_incrementally(self):
        p = ChatParser(reasoning=False, tools=True, id_factory=ids())
        p.feed(CALLS_OPEN + '\n<' + D + ' invoke name="write">\n<' + D + ' parameter name="text" string="true">')
        pieces = [p.feed(c) for c in ['line1\n', 'line"2"', '\\end']]
        self.assertTrue(all(any(d.kind == 'tool_args' for d in ds) for ds in pieces))
        p.feed(PARAM_CLOSE + '\n' + INVOKE_CLOSE + '\n' + CALLS_CLOSE)
        p.finish()
        self.assertEqual(json.loads(p.calls[0].arguments), {'text': 'line1\nline"2"\\end'})

    def test_parallel_calls_get_distinct_indices_and_ids(self):
        text = render_calls([('a', {'x': 1}), ('b', {'y': 'z'}), ('c', {})])
        p = ChatParser(reasoning=False, tools=True)
        ds = run(p, [text])
        starts = [d for d in ds if d.kind == 'tool_start']
        self.assertEqual([d.index for d in starts], [0, 1, 2])
        self.assertEqual(len({d.id for d in starts}), 3)
        self.assertTrue(all(d.id.startswith('call_') and len(d.id) == 29 for d in starts))
        self.assertEqual([json.loads(c.arguments) for c in p.calls], [{'x': 1}, {'y': 'z'}, {}])
        self.assertEqual(p.result()['content'], None)

    def test_malformed_and_truncated_tool_calls_fall_back_gracefully(self):
        cases = {
            'missing calls close': (CALLS_OPEN + '\n<' + D + ' invoke name="f">\n</' + D + ' invoke>\n', 1, None),
            'garbage in block': (CALLS_OPEN + '\nnot a tag', 0, 'not a tag'),
            'bad invoke': (CALLS_OPEN + '\n<' + D + ' invoke nme="f">\n', 0, ' invoke nme="f">'),
            'truncated value': (CALLS_OPEN + '\n<' + D + ' invoke name="f">\n<' + D +
                                ' parameter name="p" string="true">partial va', 1, None),
            'truncated number': (CALLS_OPEN + '\n<' + D + ' invoke name="f">\n<' + D +
                                 ' parameter name="n" string="false">12', 1, None),
            'bad json value': (CALLS_OPEN + '\n<' + D + ' invoke name="f">\n<' + D +
                               ' parameter name="n" string="false">[1, 2</' + D + ' parameter>\n</' + D + ' invoke>\n'
                               + CALLS_CLOSE, 1, None),
            'text after calls': (render_calls([('f', {'a': 1})])[2:] + ' trailing words', 1, 'trailing words'),
        }
        for name, (text, ncalls, content_has) in cases.items():
            for chunks in ([text], list(text)):
                p = ChatParser(reasoning=False, tools=True, id_factory=ids())
                ds = run(p, ['Before.\n\n' + chunks[0]] + chunks[1:])
                self.check_consistent(p, ds)
                self.assertEqual(len(p.calls), ncalls, name)
                for c in p.calls:
                    json.loads(c.arguments)
                self.assertTrue(p.content.startswith('Before.'), name)
                if content_has:
                    self.assertIn(content_has, p.content, name)
                if name not in ('bad json value',):
                    self.assertIsNotNone(p.malformed, name)
        p = ChatParser(reasoning=False, tools=True, id_factory=ids())
        run(p, ['x', CALLS_OPEN[:-1]])
        self.assertEqual(p.content, 'x')

    def test_reasoning_edge_cases(self):
        p = ChatParser(reasoning=True, tools=True)
        run(p, ['<th', 'ink>', 'dup start', '</think>', 'ok'])
        self.assertEqual((p.reasoning, p.content), ('dup start', 'ok'))
        p = ChatParser(reasoning=True, tools=True)
        run(p, ['truncated reasoning ', 'without end'])
        self.assertEqual(p.result(), {'reasoning_content': 'truncated reasoning without end', 'content': '',
                                      'tool_calls': []})
        p = ChatParser(reasoning=False, tools=True)
        run(p, ['plain ', '</think>', ' text'])
        self.assertEqual(p.result()['reasoning_content'], None)
        self.assertEqual(p.content, 'plain </think> text')
        p = ChatParser(reasoning=False, tools=True)
        run(p, ['ends with newline\n\n'])
        self.assertEqual(p.content, 'ends with newline\n\n')


class Stops(unittest.TestCase):
    def test_stop_strings_across_chunks(self):
        rng = random.Random(5)
        text = 'The answer is 42.\nEND of story. More text after STOP here.'
        for stops, include, expect in ((['END'], False, 'The answer is 42.\n'),
                                       (['END'], True, 'The answer is 42.\nEND'),
                                       (['STOP', 'story'], False, 'The answer is 42.\nEND of '),
                                       (['nowhere'], False, text),
                                       (['42.\nE', '42'], False, 'The answer is ')):
            for trial in range(40):
                m = StopMatcher(stops, include)
                chunks = split_random(text, rng, 5) if trial else list(text)
                out = []
                for c in chunks:
                    piece = m.feed(c)
                    for s in stops:
                        if not include:
                            self.assertNotIn(s, ''.join(out) + piece)
                    out.append(piece)
                out.append(m.flush())
                self.assertEqual(''.join(out), expect, (stops, include, trial))
                self.assertEqual(m.hit is not None, expect != text)


if __name__ == '__main__':
    unittest.main()
