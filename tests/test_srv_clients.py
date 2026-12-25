"""The requests of the usual clients (client_shapes.py: OpenAI SDK, Codex, Vercel AI SDK, LangChain, Cline, Aider,
Claude Code, a loop with tools, thinking on and off, images) against a live server on MockBackend. That answers like the model:
with reasoning in thinking mode, tool calls when tools are declared and the user spoke last, text after tool results."""
import unittest

from rapidtt.engine_service import MockBackend
from tests import client_shapes as shapes
from tests.srv_harness import LiveServer
from tests.test_srv_http import dsml, scripted


def answer(prompt, last, results):
    """(text, [(name, arguments of a call)]). ``last``: what the user wrote last. ``results``: whether tools have answered since."""
    if results:
        return 'Done: Tokyo is sunny.', []
    if 'get_weather' in prompt and 'weather' in last.lower():
        return 'Checking.', [('get_weather', {'city': 'Tokyo'}), ('get_weather', {'city': 'Paris'})]
    if '"shell"' in prompt and 'files' in last:
        return '', [('shell', {'command': ['ls', '-la'], 'workdir': '/repo'})]
    if 'Bash' in prompt and 'Run ls' in last:
        return '', [('Bash', {'command': 'ls'})]
    return 'Hello! ' + last[:40], []


def reply(text):
    last = text.rsplit('<｜User｜>', 1)[-1]
    words, calls = answer(text, last, '<tool_result>' in last)
    return ('Let me think.</think>' if text.endswith('<think>') else '') + words + (dsml(calls) if calls else '')


SEEN = {'openai_sdk_tools': {'calls': ['get_weather', 'get_weather'], 'finish': 'tool_calls'}, 'codex_chat': {'calls': 1},
        'multi_turn_tools': {'turns': 2, 'final': 'Done: Tokyo is sunny.'},
        'thinking_on_off': {'on': True, 'off': False, 'effort_none': False, 'effort_low': True, 'effort_high': True, 'effort_max': True},
        'images': {'red': 'Hello! Which colour is this picture? Answer wit', 'green': 'Done: Tokyo is sunny.',
                   'blue': 'Hello! Which colour is this picture? Answer wit'}}


class Clients(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backend = MockBackend(scripted(reply))
        cls.srv = LiveServer(cls.backend, api_key='sk-test')

    @classmethod
    def tearDownClass(cls):
        cls.srv.close()

    def test_every_profile(self):
        logs = []
        res = shapes.run_all(f'http://127.0.0.1:{self.srv.port}', 'sk-test', log=logs.append)
        bad = [r for r in res if not r['ok']]
        self.assertEqual(bad, [], '\n'.join(logs))
        by = {r['profile']: r['info'] for r in res}
        self.assertEqual({name: by[name] for name in SEEN}, SEEN)
        self.assertEqual(by['claude_code'], {'blocks': ['thinking', 'tool_use'], 'stop': 'tool_use'})
        # The tool round trips were prefix-cache appends (the harnesses send back what the server returned).
        self.assertIn('extend', [h[2] for h in self.backend.history])

    def test_accumulator_rejects_broken_streams(self):
        good = [{'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': {'role': 'assistant'}}]},
                {'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}]},
                '[DONE]']
        shapes.accumulate_openai(good)
        bad_tool = [good[0], {'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': {
            'tool_calls': [{'index': 0, 'function': {'arguments': '{}'}}]}}]}, good[1], '[DONE]']
        for broken in (good[:-1], [good[0], good[0], good[1], '[DONE]'], bad_tool):
            with self.assertRaises(shapes.Fail):
                shapes.accumulate_openai(broken)


if __name__ == '__main__':
    unittest.main()
