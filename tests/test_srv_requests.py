"""What a request gets back, over real TCP against the deterministic MockBackend: the shape of streamed tool calls,
usage, stops, a 4xx for malformed input (with a mutation fuzz), and the bound on the positions of one request."""
import json
import random
import socket
import unittest
from unittest.mock import patch

from rapidtt.engine_service import MockBackend
from tests.srv_harness import LiveServer, tokenizer
from tests.test_srv_http import CALC, D, WEATHER, dsml, scripted

TOOL_REPLY = 'Checking both.' + dsml([('get_weather', {'city': 'Tokyo'}), ('calc', {'expr': '2+2'})])


def reply(text):
    last = text.rsplit('<｜User｜>', 1)[-1]
    head = 'Plan the calls.</think>' if text.endswith('<think>') else ''
    if 'TOOLS' in last:
        return head + TOOL_REPLY
    if 'NOARGS' in last:
        return head + dsml([('ping', {})])
    if 'STOP' in last:
        return head + 'alpha beta END gamma delta'
    if 'LONG' in last:
        return head + ' '.join(['word'] * 400)
    if 'HUGE' in last:
        return head + 'word ' * 100000
    return head + 'Hello there.'


class Base(unittest.TestCase):
    server_kw = {}

    @classmethod
    def setUpClass(cls):
        cls.backend = MockBackend(scripted(reply))
        cls.srv = LiveServer(cls.backend, **cls.server_kw)

    @classmethod
    def tearDownClass(cls):
        cls.srv.close()

    def chat(self, **body):
        body.setdefault('messages', [{'role': 'user', 'content': 'hello'}])
        body.setdefault('temperature', 0)
        return self.srv.request('POST', '/v1/chat/completions', body)

    def raw(self, data, timeout=10):
        s = socket.create_connection(('127.0.0.1', self.srv.port), timeout=timeout)
        try:
            s.sendall(data)
            buf = b''
            while True:
                try:
                    part = s.recv(65536)
                except socket.timeout:
                    break
                if not part:
                    break
                buf += part
            return buf
        finally:
            s.close()


class ToolStreaming(Base):
    def stream_calls(self, **body):
        st, _, ev = self.srv.stream('/v1/chat/completions', dict(body, stream=True))
        self.assertEqual(st, 200, ev)
        return ev

    def test_openai_tool_call_delta_shape(self):
        """What the OpenAI SDK / Vercel AI SDK / LangChain accumulators rely on."""
        ev = self.stream_calls(messages=[{'role': 'user', 'content': 'TOOLS'}], tools=[WEATHER, CALC], temperature=0,
                               stream_options={'include_usage': True})
        self.assertEqual(ev[-1], '[DONE]')
        chunks = [e for e in ev[:-1]]
        self.assertEqual(chunks[-1]['choices'], [])                      # usage chunk: last before [DONE]
        self.assertEqual(set(chunks[-1]['usage']), {'prompt_tokens', 'completion_tokens', 'total_tokens',
                                                    'prompt_tokens_details', 'completion_tokens_details'})
        deltas = [c['choices'][0]['delta'] for c in chunks[:-1]]
        self.assertEqual(deltas[0], {'role': 'assistant', 'content': ''})
        self.assertEqual(sum('role' in d for d in deltas), 1)
        seen = {}
        for d in deltas:
            for tc in d.get('tool_calls', []):
                self.assertEqual(len(d['tool_calls']), 1)
                i = tc['index']
                if i not in seen:
                    self.assertEqual(set(tc), {'index', 'id', 'type', 'function'})
                    self.assertEqual(tc['type'], 'function')
                    self.assertTrue(tc['id'].startswith('call_'))
                    self.assertEqual(tc['function']['arguments'], '')
                    seen[i] = {'name': tc['function']['name'], 'args': ''}
                else:
                    self.assertEqual(set(tc), {'index', 'function'})
                    self.assertEqual(set(tc['function']), {'arguments'})
                    seen[i]['args'] += tc['function']['arguments']
        self.assertEqual(sorted(seen), [0, 1])
        self.assertEqual([seen[i]['name'] for i in (0, 1)], ['get_weather', 'calc'])
        self.assertEqual([json.loads(seen[i]['args']) for i in (0, 1)], [{'city': 'Tokyo'}, {'expr': '2+2'}])
        finals = [c['choices'][0]['finish_reason'] for c in chunks[:-1]]
        self.assertEqual(finals[-1], 'tool_calls')
        self.assertTrue(all(f is None for f in finals[:-1]))
        self.assertEqual(''.join(d.get('content') or '' for d in deltas), 'Checking both.')
        self.assertNotIn(D, json.dumps(ev, ensure_ascii=False).replace('\\u', ''))

    def test_no_argument_call_streams_an_empty_object(self):
        ping = {'type': 'function', 'function': {'name': 'ping', 'parameters': {'type': 'object', 'properties': {}}}}
        ev = self.stream_calls(messages=[{'role': 'user', 'content': 'NOARGS'}], tools=[ping])
        args = ''.join(tc['function'].get('arguments', '') for e in ev if isinstance(e, dict) and e.get('choices')
                       for tc in e['choices'][0]['delta'].get('tool_calls', []))
        self.assertEqual(json.loads(args), {})

    def test_parallel_tool_calls_false_and_n_choices(self):
        st, _, b = self.chat(messages=[{'role': 'user', 'content': 'TOOLS'}], tools=[WEATHER, CALC],
                             parallel_tool_calls=False)
        self.assertEqual(len(b['choices'][0]['message']['tool_calls']), 1)
        self.assertEqual(b['choices'][0]['finish_reason'], 'tool_calls')
        ev = self.stream_calls(messages=[{'role': 'user', 'content': 'TOOLS'}], tools=[WEATHER, CALC], n=2,
                               temperature=0.7, seed=3)
        per = {0: set(), 1: set()}
        for e in ev:
            if isinstance(e, dict):
                for ch in e['choices']:
                    for tc in ch['delta'].get('tool_calls', []):
                        per[ch['index']].add(tc['index'])
        self.assertEqual(per, {0: {0, 1}, 1: {0, 1}})


class Usage(Base):
    server_kw = {'force_include_usage': True}

    def test_force_include_usage_and_request_id(self):
        st, hdrs, ev = self.srv.stream('/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'hi'}],
                                                                'stream': True}, headers={'X-Request-Id': 'abc-123'})
        self.assertEqual(ev[-2]['choices'], [])
        self.assertEqual(ev[-2]['usage']['completion_tokens'], len(tokenizer().encode('Plan the calls.</think>Hello '
                                                                                      'there.', special=True)) + 1)
        self.assertEqual(hdrs.get('x-request-id'), 'abc-123')
        st, hdrs, b = self.srv.request('POST', '/v1/chat/completions',
                                       {'messages': [{'role': 'user', 'content': 'hi'}]}, headers={'X-Request-Id': 'r2'})
        self.assertEqual(hdrs.get('x-request-id'), 'r2')
        st, hdrs, b = self.srv.request('POST', '/v1/completions', {'prompt': 'hi', 'stream': True},
                                       headers={'X-Request-Id': 'bad\x7fid'})
        self.assertNotIn('x-request-id', hdrs)


class Stops(Base):
    def test_stop_strings(self):
        for stop, want in ((['END'], 'alpha beta '), ('END', 'alpha beta '), (['beta', 'END'], 'alpha '),
                           (['alpha'], ''), (['nothere'], 'alpha beta END gamma delta')):
            st, _, b = self.chat(messages=[{'role': 'user', 'content': 'STOP'}], stop=stop)
            self.assertEqual(st, 200, b)
            self.assertEqual(b['choices'][0]['message']['content'], want, stop)
            self.assertEqual(b['choices'][0]['finish_reason'], 'stop')
        ev = self.srv.stream('/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'STOP'}], 'stream': True,
                                                      'stop': ['a E'], 'temperature': 0})[2]
        text = ''.join(e['choices'][0]['delta'].get('content') or '' for e in ev
                       if isinstance(e, dict) and e['choices'])
        self.assertEqual(text, 'alpha bet')

    def test_stop_applies_to_reasoning_too_like_vllm(self):
        st, _, b = self.chat(messages=[{'role': 'user', 'content': 'STOP'}], stop=['calls'],
                             chat_template_kwargs={'thinking': True})
        self.assertEqual(b['choices'][0]['message']['reasoning_content'], 'Plan the ')
        self.assertEqual(b['choices'][0]['finish_reason'], 'stop')

    def test_length(self):
        st, _, b = self.chat(messages=[{'role': 'user', 'content': 'LONG'}], max_completion_tokens=9)
        self.assertEqual((b['choices'][0]['finish_reason'], b['usage']['completion_tokens']), ('length', 9))


class BadInput(Base):
    def assert_400(self, path, body, param=None):
        st, _, b = self.srv.request('POST', path, body)
        self.assertEqual(st, 400, (path, body, b))
        err = b['error'] if 'error' in b and isinstance(b['error'], dict) else b
        if path.startswith('/v1/messages'):
            self.assertEqual(b['type'], 'error')
        elif param:
            self.assertEqual(err['param'], param)

    def test_malformed_tools_are_400_everywhere(self):
        for tools in ('x', [5], [{'type': 'function'}], [{'type': 'function', 'function': {}}],
                      [{'type': 'custom', 'custom': {'name': 'x'}}]):
            self.assert_400('/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'q'}], 'tools': tools},
                            'tools')
            self.assert_400('/tokenize', {'messages': [{'role': 'user', 'content': 'q'}], 'tools': tools}, 'tools')
        for tools in ('x', [5], [{'name': 5}], [{'input_schema': {}}], [{'name': 't', 'input_schema': 'x'}]):
            self.assert_400('/v1/messages', {'model': 'm', 'max_tokens': 5, 'tools': tools,
                                             'messages': [{'role': 'user', 'content': 'q'}]})
            self.assert_400('/v1/messages/count_tokens', {'model': 'm', 'tools': tools,
                                                          'messages': [{'role': 'user', 'content': 'q'}]})

    def test_deeply_nested_json_is_400(self):
        st, _, b = self.srv.request('POST', '/v1/chat/completions', b'{"messages": ' + b'[' * 200000 + b']' * 200000
                                    + b'}')
        self.assertEqual(st, 400, b)

    def test_half_of_a_character(self):
        """'\\ud83d' without the other half: a client has cut a text inside an emoji."""
        body = json.dumps({'messages': [{'role': 'user', 'content': 'a\ud83d b \U0001f642'}], 'prompt': 'a\ud83d b \U0001f642'})
        for path in ('/v1/chat/completions', '/v1/completions', '/tokenize'):
            st, _, b = self.srv.request('POST', path, body)
            self.assertEqual(st, 200, b)
        self.assertIn('a\ufffd b \U0001f642', self.srv.request('POST', '/detokenize', {'tokens': b['tokens']})[2]['prompt'])

    def test_mutation_fuzz_never_500(self):
        """Valid OpenAI / Anthropic / completion bodies with one field replaced by junk: 4xx, never 5xx."""
        rnd = random.Random(1214)
        junk = [None, True, -1, 0, 1.5, 1e308, '', 'x' * 300, [], [None], [[]], {}, {'a': {'b': None}}, '\x00',
                [{'type': None}], {'type': 'function'}, -(1 << 70), 'none', [1, 'a', None]]
        bases = {
            '/v1/chat/completions': {'model': 'm', 'messages': [{'role': 'user', 'content': 'hi'}], 'max_tokens': 4,
                                     'temperature': 0, 'tools': [WEATHER], 'tool_choice': 'auto', 'stream': False,
                                     'stop': ['x'], 'n': 1, 'logprobs': False, 'response_format': {'type': 'text'},
                                     'chat_template_kwargs': {'thinking': False}, 'seed': 1, 'top_p': 1.0,
                                     'stream_options': None, 'reasoning_effort': 'low', 'thinking_budget': 10,
                                     'parallel_tool_calls': True, 'max_completion_tokens': 4, 'logit_bias': {}},
            '/v1/completions': {'model': 'm', 'prompt': 'hi', 'max_tokens': 4, 'temperature': 0, 'echo': False,
                                'logprobs': None, 'stop': None, 'n': 1, 'suffix': None},
            '/v1/messages': {'model': 'm', 'max_tokens': 4, 'messages': [{'role': 'user', 'content': 'hi'}],
                             'system': 'be brief', 'tools': [{'name': 't', 'input_schema': {'type': 'object'}}],
                             'tool_choice': {'type': 'auto'}, 'thinking': {'type': 'disabled'},
                             'stop_sequences': ['x'], 'temperature': 0},
            '/tokenize': {'prompt': 'hi'},
            '/detokenize': {'tokens': [1, 2, 3]},
        }
        statuses = {}
        for path, base in bases.items():
            keys = list(base)
            for _ in range(60):
                body = json.loads(json.dumps(base))
                k = rnd.choice(keys)
                body[k] = rnd.choice(junk)
                if rnd.random() < 0.3 and 'messages' in body:
                    body['messages'] = [{'role': rnd.choice(['user', 'assistant', 'tool', 'x', None]),
                                         'content': rnd.choice(junk + ['ok'])}]
                st, _, b = self.srv.request('POST', path, body)
                statuses.setdefault(path, set()).add(st)
                self.assertLess(st, 500, (path, body, b))
                if st >= 400:
                    self.assertTrue('error' in b, b)
        self.assertTrue(all(s <= {200, 400, 404, 413, 422} for s in statuses.values()), statuses)
        st, _, h = self.srv.request('GET', '/health')
        self.assertEqual((st, h['running'], h['waiting']), (200, 0, 0))

    def test_raw_protocol_garbage(self):
        self.assertIn(b' 400 ', self.raw(b'GARBAGE\r\n\r\n').split(b'\r\n')[0] + b' ')
        self.assertIn(b'431', self.raw(b'GET /health HTTP/1.1\r\n' + b'X-A: ' + b'a' * 70000 + b'\r\n\r\n')[:40])
        self.assertIn(b'400', self.raw(b'POST /v1/chat/completions HTTP/1.1\r\nContent-Length: abc\r\n\r\n')[:40])
        self.assertIn(b'505', self.raw(b'GET /health HTTP/2.0\r\n\r\n')[:40])
        # Pipelined requests on one connection are answered in order.
        out = self.raw(b'GET /health HTTP/1.1\r\nHost: x\r\n\r\nGET /v1/models HTTP/1.1\r\nHost: x\r\n'
                       b'Connection: close\r\n\r\n')
        self.assertEqual(out.count(b'HTTP/1.1 200'), 2)
        self.assertLess(out.index(b'"status"'), out.index(b'"object"'))
        # A body shorter than its Content-Length, then EOF: the server just drops the connection.
        self.raw(b'POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 100\r\n\r\n{"a"', timeout=2)
        st, _, h = self.srv.request('GET', '/health')
        self.assertEqual(st, 200)

    def test_ping_and_metrics(self):
        st, _, b = self.srv.request('GET', '/ping')
        self.assertEqual(st, 200)
        st, h, text = self.srv.request('GET', '/metrics')
        for name in ('rapidtt:thinking_guard_total', 'rapidtt:http_open_connections',
                     'rapidtt:request_failure_total', 'rapidtt:time_to_first_token_seconds_bucket'):
            self.assertIn(name, text)


class ContextBound(Base):
    """A request for more positions than one may use is a 400, not an engine error."""
    server_kw = {'max_model_len': 4096}

    def test_max_model_len(self):
        st, _, m = self.srv.request('GET', '/v1/models')
        self.assertEqual(m['data'][0]['max_model_len'], 4096)
        self.assertEqual(self.srv.request('GET', '/health')[2]['context_length'], 4096)
        st, _, b = self.chat(max_tokens=4096)
        self.assertEqual((st, b['error']['code']), (400, 'context_length_exceeded'))
        st, _, b = self.chat(messages=[{'role': 'user', 'content': 'word ' * 5000}])
        self.assertEqual((st, b['error']['code']), (400, 'context_length_exceeded'))
        st, _, b = self.chat(max_tokens=16)
        self.assertEqual(st, 200)
        st, _, b = self.srv.request('POST', '/v1/completions', {'prompt': 'x', 'max_tokens': 5000})
        self.assertEqual(st, 400)

    def test_engine_context_error_maps_to_400(self):
        self.backend.fail_next = 'prompt (200000) + max_tokens (16) exceeds the 131072 context'
        st, _, b = self.chat(max_tokens=16)
        self.assertEqual((st, b['error']['code']), (400, 'context_length_exceeded'))
        self.backend.fail_next = 'something else broke'
        st, _, b = self.chat(max_tokens=16)
        self.assertEqual(st, 500)

    def test_without_the_option_the_engine_says_the_bound(self):
        # Slots of 2,048 positions on an engine with a longer context: the ranks report the positions of one slot.
        backend = MockBackend(scripted(reply))
        backend.info['context'] = 2048
        srv = LiveServer(backend)
        try:
            self.assertEqual(srv.request('GET', '/v1/models')[2]['data'][0]['max_model_len'], 2048)
            body = {'messages': [{'role': 'user', 'content': 'hello'}], 'temperature': 0}
            st, _, b = srv.request('POST', '/v1/chat/completions', dict(body, max_tokens=2048))
            self.assertEqual((st, b['error']['code']), (400, 'context_length_exceeded'))
            self.assertEqual(srv.request('POST', '/v1/chat/completions', dict(body, max_tokens=16))[0], 200)
        finally:
            srv.close()


if __name__ == '__main__':
    unittest.main()
