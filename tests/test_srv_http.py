"""Live loopback HTTP/SSE tests (real TCP on 127.0.0.1) against the deterministic MockBackend."""
import asyncio
import http.client
import json
import socket
import threading
import time
from pathlib import Path
import unittest

from rapidtt.engine_service import MockBackend
from rapidtt.formats import dsv41_encoding as enc
from rapidtt.image_input import released
from rapidtt.server import echo_responder
from tests.srv_harness import LiveServer, tokenizer, wait_until

D = '｜DSML｜'
WEATHER = {'type': 'function', 'function': {'name': 'get_weather', 'description': 'weather',
                                            'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}}}}
CALC = {'type': 'function', 'function': {'name': 'calc', 'parameters': {'type': 'object'}}}
CHAT_KEYS = {'id', 'object', 'created', 'model', 'choices', 'usage', 'system_fingerprint'}


def dsml(calls):
    msgs = [{'role': 'user', 'content': 'q'}, {'role': 'assistant', 'content': '', 'tool_calls': [
        {'type': 'function', 'function': {'name': n, 'arguments': json.dumps(a, ensure_ascii=False)}} for n, a in calls]}]
    text = str(enc.encode_messages(msgs, thinking_mode='chat'))
    return text[text.index('\n\n<' + D):text.rindex('<｜end▁of▁sentence｜>')]


def scripted(reply_fn):
    def respond(prompt, req):
        tok = tokenizer()
        text = tok.decode(released(prompt), skip_special_tokens=False)
        return tok.encode(reply_fn(text), special=True)
    return respond


def agent_reply(text):
    """Reasoning, then parallel tool calls on the first turn and a final answer after tool results."""
    head = 'Thinking about tools.</think>' if text.endswith('<think>') else ''
    if '<tool_result>' in text.rsplit('<｜User｜>', 1)[-1]:
        return head + 'Tokyo is sunny and 2+2=4.'
    return head + 'Let me check.' + dsml([('get_weather', {'city': 'Tokyo'}), ('calc', {'expr': '2+2', 'n': [1, {'a': None}]})])


class Base(unittest.TestCase):
    backend_kw = {}
    server_kw = {}
    responder = None

    @classmethod
    def setUpClass(cls):
        tok = tokenizer()
        cls.backend = MockBackend(cls.responder or echo_responder(tok), **cls.backend_kw)
        cls.srv = LiveServer(cls.backend, **cls.server_kw)

    @classmethod
    def tearDownClass(cls):
        cls.srv.close()

    def chat(self, **body):
        body.setdefault('messages', [{'role': 'user', 'content': 'hello'}])
        return self.srv.request('POST', '/v1/chat/completions', body)


class Chat(Base):
    def test_health_models_version(self):
        st, h, b = self.srv.request('GET', '/health')
        self.assertEqual(st, 200)
        self.assertEqual((b['status'], b['ready'], b['context_length']), ('ok', True, 1048576))
        self.assertIn('uptime_s', b)
        for path in ('/healthz', '/ready', '/v1/health'):
            self.assertEqual(self.srv.request('GET', path)[0], 200)
        st, _, b = self.srv.request('GET', '/v1/models')
        self.assertEqual((st, b['object'], b['data'][0]['object']), (200, 'list', 'model'))
        self.assertEqual(b['data'][0]['max_model_len'], 1048576)
        name = b['data'][0]['id']
        self.assertEqual(self.srv.request('GET', f'/v1/models/{name}')[2]['id'], name)
        st, _, b = self.srv.request('GET', '/v1/models/nope')
        self.assertEqual((st, b['error']['code']), (404, 'model_not_found'))
        st, _, b = self.srv.request('GET', '/version')
        self.assertEqual((st, b['engine']), (200, 'rapidtt'))
        st, _, b = self.srv.request('GET', '/')
        self.assertEqual((st, b['service']), (200, 'rapidtt'))
        self.assertTrue((Path(__file__).resolve().parents[1]/b['docs']).is_file(), b['docs'])

    def test_non_streaming_schema(self):
        st, h, b = self.chat(model='anything', temperature=0, max_tokens=200,
                             messages=[{'role': 'system', 'content': 'S'}, {'role': 'user', 'content': '日本語🙂'}])
        self.assertEqual(st, 200)
        self.assertEqual(h['content-type'], 'application/json')
        self.assertEqual(set(b), CHAT_KEYS)
        self.assertTrue(b['id'].startswith('chatcmpl-'))
        self.assertEqual((b['object'], b['model']), ('chat.completion', 'anything'))
        ch = b['choices'][0]
        self.assertEqual((ch['index'], ch['finish_reason'], ch['logprobs']), (0, 'stop', None))
        msg = ch['message']
        self.assertEqual(msg['role'], 'assistant')
        self.assertTrue(msg['content'].startswith('Echo: '))
        self.assertIn('日本語🙂', msg['content'])
        self.assertNotIn('\ufffd', msg['content'])
        self.assertTrue(msg['reasoning_content'].startswith('The user wrote'))
        self.assertNotIn('tool_calls', msg)
        u = b['usage']
        self.assertEqual(u['total_tokens'], u['prompt_tokens'] + u['completion_tokens'])
        self.assertIn('cached_tokens', u['prompt_tokens_details'])
        self.assertGreater(u['completion_tokens_details']['reasoning_tokens'], 0)

    def test_streaming_wire_format(self):
        raw = self.srv.sse_lines('/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'stream me'}],
                                                          'stream': True, 'temperature': 0,
                                                          'stream_options': {'include_usage': True}})
        head, _, body = raw.partition(b'\r\n\r\n')
        head = head.decode().lower()
        for want in ('200 ok', 'content-type: text/event-stream', 'cache-control: no-cache',
                     'x-accel-buffering: no', 'transfer-encoding: chunked'):
            self.assertIn(want, head)
        events, rest = [], body
        while True:                                   # strict chunked decoding
            size, _, rest = rest.partition(b'\r\n')
            n = int(size, 16)
            if n == 0:
                break
            events.append(rest[:n].decode())
            self.assertEqual(rest[n:n + 2], b'\r\n')
            rest = rest[n + 2:]
        self.assertTrue(all(e.startswith('data: ') and e.endswith('\n\n') for e in events))
        self.assertEqual(events[-1], 'data: [DONE]\n\n')
        chunks = [json.loads(e[6:]) for e in events[:-1]]
        self.assertEqual(chunks[0]['choices'][0]['delta'], {'role': 'assistant', 'content': ''})
        self.assertTrue(all(c['object'] == 'chat.completion.chunk' for c in chunks))
        self.assertEqual(len({c['id'] for c in chunks}), 1)
        finals = [c for c in chunks if c['choices'] and c['choices'][0]['finish_reason']]
        self.assertEqual(finals[-1]['choices'][0]['finish_reason'], 'stop')
        self.assertEqual(chunks[-1]['choices'], [])
        self.assertIn('usage', chunks[-1])
        content = ''.join(c['choices'][0]['delta'].get('content', '') for c in chunks if c['choices'])
        reasoning = ''.join(c['choices'][0]['delta'].get('reasoning_content', '') for c in chunks if c['choices'])
        self.assertTrue(content.startswith('Echo:') and 'stream me' in content)
        self.assertTrue(reasoning.startswith('The user wrote'))

    def test_stream_equals_non_stream(self):
        body = {'messages': [{'role': 'user', 'content': 'compare 比較'}], 'temperature': 0}
        _, _, full = self.chat(**body)
        st, _, chunks = self.srv.stream('/v1/chat/completions', dict(body, stream=True))
        text = ''.join(c['choices'][0]['delta'].get('content', '') for c in chunks[:-1] if c['choices'])
        self.assertEqual(text, full['choices'][0]['message']['content'])

    def test_stop_strings_never_leak(self):
        for stream in (False, True):
            body = {'messages': [{'role': 'user', 'content': 'alpha beta gamma'}], 'temperature': 0,
                    'stop': ['beta', 'zzz'], 'stream': stream}
            if stream:
                _, _, chunks = self.srv.stream('/v1/chat/completions', body)
                text = ''.join(c['choices'][0]['delta'].get('content', '') for c in chunks[:-1] if c['choices'])
                fr = [c['choices'][0]['finish_reason'] for c in chunks[:-1] if c['choices']][-1]
            else:
                _, _, b = self.chat(**body)
                text, fr = b['choices'][0]['message']['content'], b['choices'][0]['finish_reason']
            self.assertEqual(text, 'Echo: alpha ')
            self.assertEqual(fr, 'stop')
        _, _, b = self.chat(messages=[{'role': 'user', 'content': 'alpha beta'}], temperature=0, stop='beta',
                            include_stop_str_in_output=True)
        self.assertEqual(b['choices'][0]['message']['content'], 'Echo: alpha beta')

    def test_length_and_context_errors(self):
        _, _, b = self.chat(temperature=0, max_tokens=3)
        self.assertEqual((b['choices'][0]['finish_reason'], b['usage']['completion_tokens']), ('length', 3))
        _, _, b = self.chat(temperature=0, max_completion_tokens=2)
        self.assertEqual(b['usage']['completion_tokens'], 2)
        st, _, b = self.chat(max_tokens=1 << 20)
        self.assertEqual((st, b['error']['code']), (400, 'context_length_exceeded'))

    def test_validation_errors_use_openai_envelopes(self):
        cases = [({'messages': 'nope'}, 'messages'), ({'temperature': -1}, 'temperature'), ({'top_p': 0}, 'top_p'),
                 ({'n': 0}, 'n'), ({'logprobs': 'yes'}, 'logprobs'), ({'max_tokens': 0}, 'max_tokens'),
                 ({'tool_choice': 'sometimes'}, 'tool_choice'), ({'response_format': {'type': 'xml'}}, 'response_format'),
                 ({'stream_options': {'include_usage': True}}, 'stream_options'),
                 ({'messages': [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': 'x'}}]}]},
                  'messages')]
        for body, param in cases:
            st, _, b = self.chat(**body)
            self.assertEqual(st, 400, body)
            self.assertEqual(b['error']['type'], 'invalid_request_error')
            self.assertIsInstance(b['error']['message'], str)
        st, _, b = self.srv.request('POST', '/v1/chat/completions', b'{not json')
        self.assertEqual((st, b['error']['type']), (400, 'invalid_request_error'))
        st, _, b = self.srv.request('GET', '/v1/nothing')
        self.assertEqual((st, b['error']['code']), (404, 'not_found'))
        st, _, b = self.srv.request('GET', '/v1/chat/completions')
        self.assertEqual(st, 405)

    def test_sampling_logprobs_and_seed(self):
        body = dict(temperature=0.7, top_p=0.9, top_k=40, seed=99, logprobs=True, top_logprobs=3, max_tokens=8,
                    messages=[{'role': 'user', 'content': 'sample'}])
        a, b = self.chat(**body)[2], self.chat(**body)[2]
        self.assertEqual(a['choices'][0]['message'], b['choices'][0]['message'])
        lp = a['choices'][0]['logprobs']['content']
        self.assertEqual(len(lp), 8)
        for e in lp:
            self.assertEqual(set(e), {'token', 'logprob', 'bytes', 'top_logprobs'})
            self.assertEqual(len(e['top_logprobs']), 3)
            self.assertLessEqual(e['logprob'], 0)
        _, _, chunks = self.srv.stream('/v1/chat/completions', dict(body, stream=True))
        got = [e for c in chunks[:-1] if c['choices'] and c['choices'][0]['logprobs']
               for e in c['choices'][0]['logprobs']['content']]
        self.assertEqual([e['token'] for e in got], [e['token'] for e in lp])

    def test_n_choices(self):
        _, _, b = self.chat(n=2, temperature=0, max_tokens=4)
        self.assertEqual([c['index'] for c in b['choices']], [0, 1])
        self.assertEqual(b['usage']['completion_tokens'], 8)

    def test_tokenize_detokenize(self):
        st, _, b = self.srv.request('POST', '/tokenize', {'prompt': 'Hello 世界'})
        self.assertEqual((st, b['count'], b['max_model_len']), (200, len(b['tokens']), 1048576))
        self.assertEqual(b['tokens'][0], 0)
        st, _, d = self.srv.request('POST', '/detokenize', {'tokens': b['tokens']})
        self.assertEqual(d['prompt'], '<｜begin▁of▁sentence｜>Hello 世界')
        st, _, c = self.srv.request('POST', '/v1/tokenize', {'messages': [{'role': 'user', 'content': 'x'}]})
        self.assertEqual(c['tokens'][-1], 128821)
        self.assertEqual(self.srv.request('POST', '/detokenize', {'tokens': [-1]})[0], 400)

    def test_metrics_exposition(self):
        kw = {'temperature': 0, 'chat_template_kwargs': {'thinking': False}}
        turn1 = [{'role': 'user', 'content': 'metrics ' * 30}]
        _, _, a = self.chat(messages=turn1, **kw)
        turn2 = turn1 + [a['choices'][0]['message'], {'role': 'user', 'content': 'again'}]
        _, _, b = self.chat(messages=turn2, **kw)
        self.assertGreater(b['usage']['prompt_tokens_details']['cached_tokens'], a['usage']['prompt_tokens'])
        st, h, text = self.srv.request('GET', '/metrics')
        values = {l.rsplit(' ', 1)[0]: float(l.rsplit(' ', 1)[1]) for l in text.splitlines()
                  if l and not l.startswith('#')}
        self.assertGreaterEqual(values['rapidtt:prefix_cache_hit_tokens_total'],
                                b['usage']['prompt_tokens_details']['cached_tokens'])
        self.assertGreaterEqual(values['rapidtt:prefix_cache_queries_total'],
                                a['usage']['prompt_tokens'] + b['usage']['prompt_tokens'])
        self.assertGreater(values['rapidtt:spec_draft_proposed_tokens_total'], 0)
        self.assertEqual(st, 200)
        self.assertTrue(h['content-type'].startswith('text/plain'))
        names = set()
        for line in text.splitlines():
            if not line or line.startswith('#'):
                continue
            name, _, value = line.rpartition(' ')
            float(value)
            names.add(name.split('{')[0])
        for want in ('rapidtt:time_to_first_token_seconds_bucket', 'rapidtt:time_per_output_token_seconds_count',
                     'rapidtt:num_requests_running', 'rapidtt:num_requests_waiting', 'rapidtt:prompt_tokens_total',
                     'rapidtt:generation_tokens_total', 'rapidtt:prefix_cache_hit_tokens_total',
                     'rapidtt:prefix_cache_queries_total', 'rapidtt:spec_draft_accept_rate',
                     'rapidtt:e2e_request_latency_seconds_sum', 'rapidtt:request_success_total'):
            self.assertIn(want, names)

    def test_keep_alive_expect_continue_and_chunked_bodies(self):
        c = http.client.HTTPConnection('127.0.0.1', self.srv.port, timeout=30)
        for _ in range(3):
            c.request('POST', '/v1/chat/completions', json.dumps({'messages': [{'role': 'user', 'content': 'k'}],
                                                                   'temperature': 0, 'max_tokens': 2}),
                      {'Content-Type': 'application/json'})
            r = c.getresponse()
            self.assertEqual(r.status, 200)
            json.loads(r.read())
        c.close()
        s = socket.create_connection(('127.0.0.1', self.srv.port), timeout=30)
        body = json.dumps({'messages': [{'role': 'user', 'content': 'e'}], 'temperature': 0, 'max_tokens': 1}).encode()
        s.sendall(b'POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nExpect: 100-continue\r\n'
                  b'Content-Length: %d\r\nConnection: close\r\n\r\n' % len(body))
        self.assertTrue(s.recv(64).startswith(b'HTTP/1.1 100 Continue'))
        s.sendall(body)
        data = b''
        while chunk := s.recv(65536):
            data += chunk
        self.assertIn(b'HTTP/1.1 200 OK', data)
        s.close()
        s = socket.create_connection(('127.0.0.1', self.srv.port), timeout=30)
        half = len(body) // 2
        s.sendall(b'POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n'
                  b'Connection: close\r\n\r\n%x\r\n%s\r\n%x\r\n%s\r\n0\r\n\r\n' % (half, body[:half], len(body) - half,
                                                                              body[half:]))
        data = b''
        while chunk := s.recv(65536):
            data += chunk
        self.assertIn(b'HTTP/1.1 200 OK', data)
        s.close()

    def test_tokenize_renders_tools_response_format_and_continuation(self):
        base = {'messages': [{'role': 'user', 'content': 'x'}]}
        n0 = self.srv.request('POST', '/tokenize', base)[2]['count']
        n1 = self.srv.request('POST', '/tokenize', dict(base, tools=[WEATHER]))[2]['count']
        schema = {'type': 'json_schema', 'json_schema': {'name': 'r', 'schema': {
            'type': 'object', 'properties': {'answer': {'type': 'string'}}}}}
        n2 = self.srv.request('POST', '/tokenize', dict(base, response_format=schema))[2]
        self.assertGreater(n1, n0 + 100)
        self.assertGreater(n2['count'], n0)
        text = self.srv.request('POST', '/detokenize', {'tokens': n2['tokens']})[2]['prompt']
        self.assertIn('## Response Format:', text)
        self.assertIn('"answer"', text)
        st, _, b = self.chat(messages=[{'role': 'user', 'content': 'x'}, {'role': 'assistant', 'content': 'Partial'}],
                             continue_final_message=True, temperature=0, max_tokens=2)
        self.assertEqual(st, 200)
        st, _, b = self.chat(messages=[{'role': 'user', 'content': 'x'}, {'role': 'assistant', 'content': 'Done'}])
        self.assertEqual(st, 400)

    def test_ipv6_loopback(self):
        try:
            probe = socket.socket(socket.AF_INET6)
            probe.bind(('::1', 0))
            probe.close()
        except OSError:
            self.skipTest('no IPv6 loopback')
        from rapidtt.server import serve
        holder = {}

        async def start():
            holder['stop'] = asyncio.Event()
            ready = asyncio.Event()
            holder['task'] = asyncio.create_task(serve(self.srv.app, ['::1'], 0, ready_event=ready,
                                                       stop_event=holder['stop']))
            await ready.wait()

        self.srv.call(start)
        try:
            port = [a[1] for a in self.srv.app.bound if a[0] == '::1'][-1]
            c = http.client.HTTPConnection('::1', port, timeout=30)
            c.request('GET', '/health')
            r = c.getresponse()
            self.assertEqual((r.status, json.loads(r.read())['status']), (200, 'ok'))
            c.close()
        finally:
            self.srv.loop.call_soon_threadsafe(holder['stop'].set)

    def test_cors_preflight(self):
        st, h, _ = self.srv.request('OPTIONS', '/v1/chat/completions', headers={
            'Origin': 'http://example', 'Access-Control-Request-Method': 'POST'})
        self.assertEqual(st, 204)
        self.assertEqual(h['access-control-allow-origin'], '*')
        self.assertIn('POST', h['access-control-allow-methods'])

    def test_legacy_completions(self):
        st, _, b = self.srv.request('POST', '/v1/completions', {'prompt': 'Hello', 'max_tokens': 4, 'temperature': 0})
        self.assertEqual((st, b['object'], b['choices'][0]['finish_reason']), (200, 'text_completion', 'length'))
        self.assertEqual(b['usage']['prompt_tokens'], 2)                       # BOS + Hello
        st, _, b = self.srv.request('POST', '/v1/completions', {'prompt': [0, 19923], 'max_tokens': 3,
                                                                 'temperature': 0, 'echo': True})
        self.assertTrue(b['choices'][0]['text'].startswith('<｜begin▁of▁sentence｜>Hello'))
        st, _, b = self.srv.request('POST', '/v1/completions', {'prompt': ['a', 'b'], 'n': 2, 'max_tokens': 2,
                                                                 'temperature': 0})
        self.assertEqual([c['index'] for c in b['choices']], [0, 1, 2, 3])
        st, _, b = self.srv.request('POST', '/v1/completions', {'prompt': 'x', 'max_tokens': 3, 'logprobs': 2,
                                                                 'temperature': 0})
        lp = b['choices'][0]['logprobs']
        self.assertEqual(len(lp['tokens']), 3)
        self.assertEqual(len(lp['top_logprobs'][0]), 2)
        st, _, chunks = self.srv.stream('/v1/completions', {'prompt': 'Hello', 'max_tokens': 5, 'temperature': 0,
                                                            'stream': True})
        self.assertEqual(chunks[-1], '[DONE]')
        self.assertEqual(chunks[-2]['choices'][0]['finish_reason'], 'length')
        self.assertEqual(self.srv.request('POST', '/v1/completions', {'prompt': 'x', 'suffix': 'y'})[0], 400)
        self.assertEqual(self.srv.request('POST', '/v1/completions', {'prompt': [129280]})[0], 400)


class Agent(Base):
    responder = staticmethod(scripted(agent_reply))

    def test_parallel_tool_calls_streaming_and_round_trip_with_prefix_cache(self):
        tools = [WEATHER, CALC]
        msgs = [{'role': 'system', 'content': 'You are an agent.'}, {'role': 'user', 'content': 'weather + math?'}]
        st, _, chunks = self.srv.stream('/v1/chat/completions', {'messages': msgs, 'tools': tools, 'temperature': 0,
                                                                 'stream': True,
                                                                 'stream_options': {'include_usage': True}})
        deltas = [c['choices'][0]['delta'] for c in chunks[:-1] if c['choices']]
        calls = {}
        for d in deltas:
            for tc in d.get('tool_calls', []):
                entry = calls.setdefault(tc['index'], {'id': None, 'name': None, 'arguments': ''})
                if 'id' in tc:
                    entry['id'], entry['name'] = tc['id'], tc['function']['name']
                    self.assertEqual(tc['type'], 'function')
                entry['arguments'] += tc['function'].get('arguments', '')
        self.assertEqual([calls[i]['name'] for i in sorted(calls)], ['get_weather', 'calc'])
        self.assertEqual(json.loads(calls[0]['arguments']), {'city': 'Tokyo'})
        self.assertEqual(json.loads(calls[1]['arguments']), {'expr': '2+2', 'n': [1, {'a': None}]})
        content = ''.join(d.get('content') or '' for d in deltas)
        self.assertEqual(content, 'Let me check.')
        self.assertNotIn(D, content)
        fr = [c['choices'][0]['finish_reason'] for c in chunks[:-1] if c['choices']][-1]
        self.assertEqual(fr, 'tool_calls')
        reasoning = ''.join(d.get('reasoning_content') or '' for d in deltas)
        # Turn 2: the harness echoes the assistant turn (with reasoning) and the tool results.
        assistant = {'role': 'assistant', 'content': content, 'reasoning_content': reasoning,
                     'tool_calls': [{'id': calls[i]['id'], 'type': 'function',
                                     'function': {'name': calls[i]['name'], 'arguments': calls[i]['arguments']}}
                                    for i in sorted(calls)]}
        msgs2 = msgs + [assistant,
                        {'role': 'tool', 'tool_call_id': calls[1]['id'], 'content': '4'},
                        {'role': 'tool', 'tool_call_id': calls[0]['id'], 'content': 'sunny'}]
        st, _, b = self.srv.request('POST', '/v1/chat/completions', {'messages': msgs2, 'tools': tools,
                                                                     'temperature': 0})
        self.assertEqual(st, 200)
        self.assertEqual(b['choices'][0]['message']['content'], 'Tokyo is sunny and 2+2=4.')
        self.assertEqual(b['choices'][0]['finish_reason'], 'stop')
        cached = b['usage']['prompt_tokens_details']['cached_tokens']
        self.assertGreater(cached, b['usage']['prompt_tokens'] - 40, b['usage'])
        self.assertEqual(self.backend.history[-1][2], 'extend')

    def test_non_streaming_tool_calls(self):
        st, _, b = self.srv.request('POST', '/v1/chat/completions', {
            'messages': [{'role': 'user', 'content': 'q'}], 'tools': [WEATHER, CALC], 'temperature': 0})
        msg = b['choices'][0]['message']
        self.assertEqual(b['choices'][0]['finish_reason'], 'tool_calls')
        self.assertEqual([c['function']['name'] for c in msg['tool_calls']], ['get_weather', 'calc'])
        self.assertTrue(all(c['id'].startswith('call_') for c in msg['tool_calls']))
        st, _, b = self.srv.request('POST', '/v1/chat/completions', {
            'messages': [{'role': 'user', 'content': 'q'}], 'tools': [WEATHER, CALC], 'temperature': 0,
            'parallel_tool_calls': False})
        self.assertEqual(len(b['choices'][0]['message']['tool_calls']), 1)

    def test_tool_choice_none_keeps_tools_out_of_the_prompt(self):
        st, _, b = self.srv.request('POST', '/v1/chat/completions', {
            'messages': [{'role': 'user', 'content': 'q'}], 'tools': [WEATHER], 'tool_choice': 'none',
            'temperature': 0, 'max_tokens': 5})
        self.assertEqual(st, 200)
        st, _, t = self.srv.request('POST', '/tokenize', {'messages': [{'role': 'user', 'content': 'q'}]})
        self.assertEqual(b['usage']['prompt_tokens'], t['count'])

    def test_forced_tool_choice_opens_the_calls_block(self):
        tok = tokenizer()
        seen = []

        def capture(prompt, req):
            seen.append(tok.decode(prompt, skip_special_tokens=False))
            if seen[-1].endswith('invoke name="'):
                return tok.encode('get_weather">\n<' + D + ' parameter name="city" string="true">Kyoto</' + D +
                                  ' parameter>\n</' + D + ' invoke>\n</' + D + ' calls>', special=True)
            if seen[-1].endswith('invoke name="get_weather">\n'):
                return tok.encode('<' + D + ' parameter name="city" string="true">Nara</' + D + ' parameter>\n</' + D +
                                  ' invoke>\n</' + D + ' calls>', special=True)
            return tok.encode('Reason first.</think>', special=True)
        old = self.backend.responder
        self.backend.responder = capture
        try:
            for choice, city, thinking in (('required', 'Kyoto', False), ('required', 'Kyoto', True),
                                           ({'type': 'function', 'function': {'name': 'get_weather'}}, 'Nara', False)):
                st, _, b = self.srv.request('POST', '/v1/chat/completions', {
                    'messages': [{'role': 'user', 'content': 'q'}], 'tools': [WEATHER], 'tool_choice': choice,
                    'temperature': 0, 'chat_template_kwargs': {'thinking': thinking}})
                self.assertEqual(st, 200, b)
                msg = b['choices'][0]['message']
                self.assertEqual(b['choices'][0]['finish_reason'], 'tool_calls')
                self.assertEqual(json.loads(msg['tool_calls'][0]['function']['arguments']), {'city': city})
                if thinking:
                    self.assertEqual(msg['reasoning_content'], 'Reason first.')
                    self.assertTrue(seen[-1].endswith('Reason first.</think>\n\n<' + D + ' calls>\n<' + D +
                                                      ' invoke name="'))
        finally:
            self.backend.responder = old


class AgentDropsReasoning(Base):
    """A harness that rebuilds assistant turns from content + tool_calls only (no reasoning_content)."""
    responder = staticmethod(scripted(agent_reply))
    server_kw = {'restore_reasoning': True}

    def turn2(self):
        tools = [WEATHER, CALC]
        msgs = [{'role': 'user', 'content': 'weather + math?'}]
        _, _, b = self.srv.request('POST', '/v1/chat/completions', {'messages': msgs, 'tools': tools,
                                                                    'temperature': 0})
        m = b['choices'][0]['message']
        stripped = {'role': 'assistant', 'content': m['content'], 'tool_calls': m['tool_calls']}
        msgs2 = msgs + [stripped] + [{'role': 'tool', 'tool_call_id': c['id'], 'content': 'ok'} for c in m['tool_calls']]
        _, _, b2 = self.srv.request('POST', '/v1/chat/completions', {'messages': msgs2, 'tools': tools,
                                                                     'temperature': 0})
        return b2

    def test_restored_reasoning_keeps_the_turn_an_append(self):
        b2 = self.turn2()
        self.assertEqual(self.backend.history[-1][2], 'extend')
        self.assertGreater(b2['usage']['prompt_tokens_details']['cached_tokens'], b2['usage']['prompt_tokens'] - 40)
        self.assertGreater(self.srv.app.reasoning_memo.restored, 0)

    def test_without_restore_the_dropped_reasoning_breaks_the_prefix(self):
        memo, self.srv.app.reasoning_memo = self.srv.app.reasoning_memo, None
        try:
            b2 = self.turn2()
            self.assertIn(self.backend.history[-1][2], ('unsafe', 'rewind'))
        finally:
            self.srv.app.reasoning_memo = memo


class Anthropic(Base):
    responder = staticmethod(scripted(agent_reply))

    def test_messages_non_streaming_and_round_trip(self):
        body = {'model': 'claude-sonnet', 'max_tokens': 300, 'system': [{'type': 'text', 'text': 'Agent.'}],
                'tools': [{'name': 'get_weather', 'description': 'w', 'input_schema': WEATHER['function']['parameters']},
                          {'name': 'calc', 'input_schema': {'type': 'object'}}],
                'messages': [{'role': 'user', 'content': 'weather + math?'}], 'temperature': 0}
        st, _, b = self.srv.request('POST', '/v1/messages', body)
        self.assertEqual(st, 200, b)
        self.assertEqual((b['type'], b['role'], b['stop_reason']), ('message', 'assistant', 'tool_use'))
        kinds = [c['type'] for c in b['content']]
        self.assertEqual(kinds, ['thinking', 'text', 'tool_use', 'tool_use'])
        self.assertTrue(b['content'][0]['signature'])
        self.assertEqual(b['content'][2]['input'], {'city': 'Tokyo'})
        self.assertTrue(b['content'][2]['id'].startswith('call_'))
        self.assertEqual(set(b['usage']), {'input_tokens', 'output_tokens', 'cache_read_input_tokens',
                                           'cache_creation_input_tokens'})
        follow = dict(body, messages=body['messages'] + [
            {'role': 'assistant', 'content': b['content']},
            {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': b['content'][2]['id'], 'content': 'sunny'},
                                         {'type': 'tool_result', 'tool_use_id': b['content'][3]['id'],
                                          'content': [{'type': 'text', 'text': '4'}]}]}])
        st, _, b2 = self.srv.request('POST', '/v1/messages', follow)
        self.assertEqual((st, b2['stop_reason']), (200, 'end_turn'))
        self.assertEqual(b2['content'][-1], {'type': 'text', 'text': 'Tokyo is sunny and 2+2=4.'})
        self.assertGreater(b2['usage']['cache_read_input_tokens'], 0)
        st, _, n = self.srv.request('POST', '/v1/messages/count_tokens', body)
        self.assertGreater(n['input_tokens'], 50)

    def test_messages_streaming_event_sequence(self):
        body = {'model': 'm', 'max_tokens': 300, 'stream': True, 'temperature': 0,
                'tools': [{'name': 'get_weather', 'input_schema': {'type': 'object'}},
                          {'name': 'calc', 'input_schema': {'type': 'object'}}],
                'messages': [{'role': 'user', 'content': 'go'}]}
        st, h, evs = self.srv.stream('/v1/messages', body, raw_events=True)
        self.assertEqual(st, 200)
        names = [e for e, _ in evs]
        self.assertEqual(names[0], 'message_start')
        self.assertEqual(names[-2:], ['message_delta', 'message_stop'])
        starts = [d['content_block']['type'] for e, d in evs if e == 'content_block_start']
        self.assertEqual(starts, ['thinking', 'text', 'tool_use', 'tool_use'])
        self.assertEqual(names.count('content_block_start'), names.count('content_block_stop'))
        js = {}
        for e, d in evs:
            if e == 'content_block_delta' and d['delta']['type'] == 'input_json_delta':
                js[d['index']] = js.get(d['index'], '') + d['delta']['partial_json']
        self.assertEqual([json.loads(v) for _, v in sorted(js.items())],
                         [{'city': 'Tokyo'}, {'expr': '2+2', 'n': [1, {'a': None}]}])
        self.assertTrue(any(d['delta']['type'] == 'signature_delta' for e, d in evs if e == 'content_block_delta'))
        self.assertEqual([d for e, d in evs if e == 'message_delta'][0]['delta']['stop_reason'], 'tool_use')

    def test_anthropic_errors(self):
        st, _, b = self.srv.request('POST', '/v1/messages', {'messages': [{'role': 'user', 'content': 'x'}]})
        self.assertEqual((st, b['type'], b['error']['type']), (400, 'error', 'invalid_request_error'))


class Auth(Base):
    server_kw = {'api_key': 'sk-test'}

    def test_bearer_and_x_api_key(self):
        st, _, b = self.chat(max_tokens=1)
        self.assertEqual((st, b['error']['code']), (401, 'invalid_api_key'))
        st, _, b = self.srv.request('POST', '/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'x'}],
                                                                     'max_tokens': 1},
                                    headers={'Authorization': 'Bearer wrong'})
        self.assertEqual(st, 401)
        for hdr in ({'Authorization': 'Bearer sk-test'}, {'x-api-key': 'sk-test'}):
            st, _, b = self.srv.request('POST', '/v1/chat/completions', {
                'messages': [{'role': 'user', 'content': 'x'}], 'max_tokens': 1}, headers=hdr)
            self.assertEqual(st, 200, hdr)
        self.assertEqual(self.srv.request('GET', '/health')[0], 200)          # probes stay open
        self.assertEqual(self.srv.request('GET', '/metrics')[0], 200)
        self.assertEqual(self.srv.request('GET', '/v1/models')[0], 401)


class Queue(Base):
    backend_kw = {'block_delay': 0.02}
    server_kw = {'max_queue_size': 1}

    def test_fifo_queue_429_and_disconnect_cancels(self):
        results = {}

        def run(i):
            results[i] = self.srv.request('POST', '/v1/chat/completions', {
                'messages': [{'role': 'user', 'content': f'q{i}'}], 'temperature': 0, 'max_tokens': 40,
                'ignore_eos': True})

        threads = [threading.Thread(target=run, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
            time.sleep(0.03)
        for t in threads:
            t.join(60)
        codes = sorted(r[0] for r in results.values())
        self.assertIn(429, codes)
        self.assertIn(200, codes)
        rejected = [r for r in results.values() if r[0] == 429][0]
        self.assertEqual(rejected[2]['error']['type'], 'rate_limit_error')
        self.assertIn('retry-after', rejected[1])
        # A streaming client that disconnects mid-generation frees the engine for the next request.
        s = socket.create_connection(('127.0.0.1', self.srv.port), timeout=30)
        body = json.dumps({'messages': [{'role': 'user', 'content': 'long ' * 50}], 'stream': True,
                           'temperature': 0, 'max_tokens': 5000, 'ignore_eos': True}).encode()
        s.sendall(b'POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n%s' % (len(body), body))
        self.assertTrue(s.recv(4096).startswith(b'HTTP/1.1 200'))
        n_before = len(self.backend.history)
        s.close()
        self.assertTrue(wait_until(lambda: len(self.backend.history) > n_before, 30))
        rid, cached, reason, plen, finish = self.backend.history[-1]
        self.assertEqual(finish, 'cancelled')
        st, _, b = self.chat(temperature=0, max_tokens=2)
        self.assertEqual(st, 200)
        st, _, m = self.srv.request('GET', '/metrics')
        self.assertIn('rapidtt:request_failure_total{reason="queue_full"}', m)


class Lifecycle(unittest.TestCase):
    def test_ready_transition_and_not_ready_503(self):
        srv = LiveServer(MockBackend(echo_responder(tokenizer()), startup_delay=0.5), start_engine=False)
        try:
            st, h, b = srv.request('GET', '/health')
            self.assertEqual((st, b['status'], b['ready']), (503, 'loading', False))
            st, h, b = srv.request('POST', '/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'x'}]})
            self.assertEqual((st, b['error']['code']), (503, 'not_ready'))
            self.assertIn('retry-after', h)
            threading.Thread(target=srv.start_engine_now, daemon=True).start()
            self.assertTrue(wait_until(lambda: srv.request('GET', '/ready')[0] == 200, 30))
            self.assertEqual(srv.request('POST', '/v1/chat/completions', {
                'messages': [{'role': 'user', 'content': 'x'}], 'max_tokens': 1})[0], 200)
        finally:
            srv.close()

    def test_heartbeat_comments_during_long_prefill(self):
        srv = LiveServer(MockBackend(echo_responder(tokenizer()), prefill_tps=40), heartbeat=0.05)
        try:
            c = http.client.HTTPConnection('127.0.0.1', srv.port, timeout=30)
            c.request('POST', '/v1/chat/completions', json.dumps({'messages': [{'role': 'user', 'content': 'x'}],
                                                                   'stream': True, 'max_tokens': 2, 'temperature': 0}),
                      {'Content-Type': 'application/json'})
            r = c.getresponse()
            data = r.read().decode()
            self.assertIn(': keep-alive', data)
            self.assertTrue(data.rstrip().endswith('data: [DONE]'))
            c.close()
        finally:
            srv.close()

    def test_engine_error_maps_to_500_and_request_timeout(self):
        be = MockBackend(echo_responder(tokenizer()), block_delay=0.05)
        srv = LiveServer(be, request_timeout=0.3)
        try:
            be.fail_next = 'simulated failure'
            st, _, b = srv.request('POST', '/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'x'}]})
            self.assertEqual((st, b['error']['type']), (500, 'server_error'))
            st, _, b = srv.request('POST', '/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'x'}],
                                                                    'max_tokens': 5000, 'ignore_eos': True})
            self.assertEqual((st, b['choices'][0]['finish_reason']), (200, 'length'))
            self.assertLess(b['usage']['completion_tokens'], 5000)
        finally:
            srv.close()


class ThirdPartyClient(Base):
    def test_huggingface_inference_client(self):
        try:
            from huggingface_hub import InferenceClient
        except ImportError:
            self.skipTest('huggingface_hub not installed')
        client = InferenceClient(base_url=f'http://127.0.0.1:{self.srv.port}/v1', api_key='unused')
        out = client.chat_completion(messages=[{'role': 'user', 'content': 'via hf client'}], max_tokens=40,
                                     temperature=0)
        self.assertIn('via hf client', out.choices[0].message.content)
        self.assertEqual(out.choices[0].finish_reason, 'stop')
        text = ''
        for chunk in client.chat_completion(messages=[{'role': 'user', 'content': 'stream hf'}], max_tokens=40,
                                            temperature=0, stream=True):
            if chunk.choices and chunk.choices[0].delta.content:
                text += chunk.choices[0].delta.content
        self.assertIn('stream hf', text)


if __name__ == '__main__':
    unittest.main()
