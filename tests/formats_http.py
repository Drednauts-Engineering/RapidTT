"""The HTTP server with another model than that of config/active.json, on an engine without cards that writes as the model does.
test_srv_formats.py runs this for every model in a process of its own, because a process has one model:

  python3 -m tests.formats_http qwen4-35b-a3b
"""
import copy
import json
from pathlib import Path
import random
import re
import sys
import unittest
from unittest.mock import patch

read_text = Path.read_text


def read(self, *args, **options):
    text = read_text(self, *args, **options)
    return json.dumps({**json.loads(text), 'model': sys.argv[1]}) if self.name == 'active.json' else text


with patch.object(Path, 'read_text', read):
    from rapidtt.spec import MODEL
from rapidtt import chat_format, engine_service
from rapidtt.image_input import released
from tests import client_shapes as shapes, srv_harness
from tests.test_srv_clients import SEEN, answer

WEATHER = [shapes.WEATHER]
ASK = [{'role': 'user', 'content': 'What is the weather in Tokyo and Paris?'}]
THOUGHT = 'Let me think.'


class Glimmer:
    user, closes, result, end, thinks = '<|start|>user<|message|>', '<|eot|>', '<|start|>tool ', '<|eot|>', '<|start|>assistant'

    @staticmethod
    def call(name, arguments):
        return f' to={name}<|message|><atem:function_calls>\n<atem:invoke name="{name}">\n' + ''.join(
            f'<atem:parameter name="{k}">{v if isinstance(v, str) else json.dumps(v)}</atem:parameter>\n' for k, v in arguments.items()) \
            + '</atem:invoke>\n</atem:function_calls>'

    def reply(self, prompt, words, calls):
        if prompt.endswith('to=user<|message|>'):
            return words
        if prompt.endswith('to=self<|message|>'):
            return f'{THOUGHT}<|eom|>' + self.reply('', words, calls)
        parts = [f' to=self<|message|>{THOUGHT}'] if prompt.endswith(self.thinks) else []
        parts += [f' to={"commentary" if calls else "user"}<|message|>{words}'] if words else []
        return ('' if prompt.endswith(self.thinks) else self.thinks) + f'<|eom|>{self.thinks}'.join([*parts, *(self.call(*c) for c in calls)])


class Qwen4:
    user, closes, result, end, thinks = '<|im_start|>user\n', '<|im_end|>', '<|im_start|>tool\n', '<|im_end|>', '<think>'

    @staticmethod
    def call(name, arguments):
        return f'<tool_call>\n<function={name}>\n' + ''.join(
            f'<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v)}\n</parameter>\n' for k, v in arguments.items()) + '</function>\n</tool_call>'

    def reply(self, prompt, words, calls):
        return (f'{THOUGHT}</think>' if prompt.endswith(self.thinks) else '') + words + ''.join(self.call(*c) for c in calls)


class Mistral5:
    user, closes, result, end, thinks = '[INST]', '[/INST]', '[TOOL_RESULTS]', '</s>', '[THINK]'

    @staticmethod
    def call(name, arguments):
        return f'[TOOL_CALLS]{name}[ARGS]{json.dumps(arguments)}'

    def reply(self, prompt, words, calls):
        thought = '' if prompt.endswith('[/THINK]') else f'{THOUGHT}[/THINK]' if prompt.endswith('[THINK]') else f'[THINK]{THOUGHT}[/THINK]'
        return thought + words + ''.join(self.call(*c) for c in calls)


STYLE = {'glimmer': Glimmer, 'qwen4': Qwen4, 'mistral5': Mistral5}[chat_format.MODULES[MODEL.name]]()


SAID = []                       # (prompt, reply) of every request to the engine


def respond(prompt, request):
    reply = compose(prompt)
    SAID.append((list(prompt), reply))
    return reply


def compose(prompt):
    tok = srv_harness.tokenizer()
    text = tok.decode(released(prompt), skip_special_tokens=False)
    last, _, since = text.rsplit(STYLE.user, 1)[-1].partition(STYLE.closes)
    words, calls = answer(text, re.sub(r'\[IMG(_BREAK|_END)?\]', '', last), STYLE.result in since)      # Mistral's come first
    whole = STYLE.reply(text, words, calls)
    for call in calls:                      # which the prompt has begun already
        written = STYLE.call(*call)
        for n in range(len(written)-1, 5, -1):
            if text.endswith(written[:n]):
                return tok.encode(written[n:]+STYLE.end)
    return tok.encode(whole+STYLE.end)


class Server(unittest.TestCase):
    options = {}

    @classmethod
    def setUpClass(cls):
        # The sampler has the vocabulary of one model compiled in, and test_srv_sampler.py is about it.
        cls.enterClassContext(patch.object(engine_service.EngineRequest, 'mode', 'greedy'))
        cls.backend = engine_service.MockBackend(respond)
        cls.srv = srv_harness.LiveServer(cls.backend, api_key='sk-test', **cls.options)
        cls.addClassCleanup(cls.srv.close)
        cls.client = shapes.Client(f'http://127.0.0.1:{cls.srv.port}', 'sk-test')

    def ask(self, **body):
        status, answer = self.client.openai({'messages': ASK, **body})
        self.assertEqual(status, 200, answer)
        return shapes.accumulate_openai(answer) if body.get('stream') else answer

    def post(self, path, body):
        status, _, answer = self.srv.request('POST', path, body, {'Authorization': 'Bearer sk-test'})
        self.assertEqual(status, 200, answer)
        return answer


class Clients(Server):
    def test_every_profile(self):
        logs = []
        results = shapes.run_all(f'http://127.0.0.1:{self.srv.port}', 'sk-test', log=logs.append)
        self.assertEqual([r for r in results if not r['ok']], [], '\n'.join(logs))
        by = {r['profile']: r['info'] for r in results}
        self.assertEqual({name: by[name] for name in SEEN}, SEEN)
        self.assertEqual(by['claude_code'], {'blocks': ['thinking', 'tool_use'], 'stop': 'tool_use'})

    def test_the_next_turn_goes_on_behind_the_reply(self):
        """So the engine has the KV of all of it."""
        first = self.ask(tools=WEATHER)['choices'][0]['message']
        self.assertEqual(first['reasoning_content'], THOUGHT)
        results = [{'role': 'tool', 'tool_call_id': c['id'], 'content': 'sunny'} for c in first['tool_calls']]
        self.ask(messages=[*ASK, first, *results], tools=WEATHER)
        (prompt, reply), (again, _) = SAID[-2:]
        self.assertEqual(again[:len(prompt)+len(reply)], prompt+reply)

    def test_a_call_that_is_asked_for(self):
        for choice in ('required', {'type': 'function', 'function': {'name': 'get_weather'}}):
            for thinking in (True, False):
                body = dict(tools=WEATHER, tool_choice=choice, chat_template_kwargs={'thinking': thinking})
                whole, stream = self.ask(**body)['choices'][0], self.ask(stream=True, **body)
                message = whole['message']
                self.assertEqual(whole['finish_reason'], 'tool_calls')
                self.assertEqual(message['tool_calls'][0]['function'], {'name': 'get_weather', 'arguments': '{"city": "Tokyo"}'})
                self.assertEqual(message.get('reasoning_content'), THOUGHT if thinking else None)
                self.assertEqual([(c['name'], c['arguments']) for c in stream['calls'].values()],
                                 [tuple(c['function'].values()) for c in message['tool_calls']])
                self.assertEqual(stream['reasoning'], THOUGHT if thinking else '')

    def test_limits(self):
        usage = self.ask(tools=WEATHER)['usage']['completion_tokens']
        for limit in range(1, usage):
            choice = self.ask(tools=WEATHER, max_tokens=limit)['choices'][0]
            self.assertEqual(choice['finish_reason'], 'length')
            for call in choice['message'].get('tool_calls') or ():
                self.assertIsInstance(json.loads(call['function']['arguments']), dict)
        message = self.ask(tools=WEATHER, parallel_tool_calls=False)['choices'][0]['message']
        self.assertEqual(len(message['tool_calls']), 1)
        choice = self.ask(messages=[{'role': 'user', 'content': 'one two three'}], stop=['two'])['choices'][0]
        self.assertEqual((choice['message']['content'], choice['finish_reason']), ('Hello! one ', 'stop'))

    def test_other_endpoints(self):
        tok = srv_harness.tokenizer()
        self.assertEqual(self.client.models(), [chat_format.NAME])
        ids = self.post('/tokenize', {'messages': ASK, 'tools': WEATHER})['tokens']
        self.assertEqual(self.post('/detokenize', {'tokens': ids})['prompt'], tok.decode(ids, skip_special_tokens=False))
        text = STYLE.user+'Hi'+STYLE.end
        ids = self.post('/tokenize', {'prompt': text, 'add_special_tokens': False})['tokens']
        self.assertEqual(ids, tok.encode(text))
        self.assertTrue(set(ids) & tok.special_ids)
        raw = self.post('/v1/completions', {'prompt': text, 'max_tokens': 100})['choices'][0]
        self.assertIn('Hello! Hi', raw['text'])
        self.assertEqual(raw['finish_reason'], 'stop')


    def test_junk_is_never_an_error_of_the_server(self):
        rnd = random.Random(1214)
        turn = {'role': 'assistant', 'content': [{'type': 'text', 'text': 'x'}], 'reasoning_content': 'y', 'tool_calls': [
            {'id': 'a', 'type': 'function', 'function': {'name': 'get_weather', 'arguments': '{"city": "Oslo"}'}}]}
        body = {'messages': [{'role': 'system', 'content': 'z'}, *ASK, turn, {'role': 'tool', 'tool_call_id': 'a', 'content': 'sunny'}],
                'tools': WEATHER, 'max_tokens': 4, 'reasoning_effort': 'low', 'chat_template_kwargs': {'thinking': True},
                'response_format': {'type': 'json_schema', 'json_schema': {'name': 'n', 'schema': {'type': 'object'}}}}
        junk = [None, True, -1, 1.5, 1e308, '', 'x'*300, [], [None], [[]], {}, {'a': {'b': None}}, '\0', [{'type': None}], -(1 << 70), '\ud83d']

        def mutated(value, at):
            if at and isinstance(value, (dict, list)) and value:
                key = rnd.choice(list(value) if isinstance(value, dict) else range(len(value)))
                value[key] = mutated(value[key], at-1)
                return value
            return copy.deepcopy(rnd.choice(junk))

        seen = set()
        for _ in range(400):
            status, _, answer = self.srv.request('POST', '/v1/chat/completions', mutated(copy.deepcopy(body), rnd.randint(1, 7)),
                                                 {'Authorization': 'Bearer sk-test'})
            self.assertLess(status, 500, answer)
            seen.add(status)
        self.assertEqual(seen, {200, 400})


class Guards(Server):
    options = dict(thinking_budget='2', restore_reasoning=True)

    def test_budget(self):
        """The reasoning is cut, and the answer or the calls follow."""
        choice = self.ask(messages=[{'role': 'user', 'content': 'one'}])['choices'][0]
        cut = choice['message']['reasoning_content']
        self.assertTrue(cut and THOUGHT.startswith(cut) and cut != THOUGHT, cut)
        self.assertEqual((choice['message']['content'], choice['finish_reason']), ('Hello! one', 'stop'))
        for choice in ('auto', 'required'):
            message = self.ask(tools=WEATHER, tool_choice=choice)['choices'][0]['message']
            self.assertEqual(message['reasoning_content'], cut)
            self.assertEqual({c['function']['name'] for c in message['tool_calls']}, {'get_weather'})

    def test_reasoning_that_a_client_leaves_out(self):
        first = self.ask(tools=WEATHER)['choices'][0]['message']
        turn = {'role': 'assistant', 'content': first['content'], 'tool_calls': first['tool_calls']}
        results = [{'role': 'tool', 'tool_call_id': c['id'], 'content': 'sunny'} for c in first['tool_calls']]
        with patch.object(self.srv.app.tok, 'render_chat', wraps=self.srv.app.tok.render_chat) as render:
            self.ask(messages=[*ASK, turn, *results], tools=WEATHER)
        self.assertEqual(render.call_args.args[0][1]['reasoning_content'], first['reasoning_content'])


if __name__ == '__main__':
    unittest.main(argv=[sys.argv[0], *sys.argv[2:]])
