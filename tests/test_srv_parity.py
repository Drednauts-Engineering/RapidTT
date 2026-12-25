"""Harness parity (vLLM / Strata behaviour) for the request shapes Claude Code and OpenAI clients actually send."""
import json
import unittest

from rapidtt.engine_service import MockBackend
from rapidtt.server import echo_responder
from tests.srv_harness import LiveServer, tokenizer
from tests.test_srv_http import CALC, WEATHER, agent_reply, dsml, scripted

D = '｜DSML｜'
ANTHROPIC_TOOLS = [{'name': 'get_weather', 'description': 'w', 'input_schema': WEATHER['function']['parameters']},
                   {'name': 'calc', 'input_schema': {'type': 'object'}}]
ERROR_KEYS = {'message', 'type', 'param', 'code'}


class Capture:
    """MockBackend responder recording each decoded prompt and engine request; replies via ``reply(text, req)``."""

    def __init__(self, reply):
        self.tok, self.reply, self.prompts, self.requests = tokenizer(), reply, [], []

    def __call__(self, prompt, req):
        text = self.tok.decode(prompt, skip_special_tokens=False)
        self.prompts.append(text)
        self.requests.append(req)
        return self.tok.encode(self.reply(text, req), special=True)


def forced_reply(text, req):
    """Answers a forced tool-call opener with a well-formed call; ends reasoning first in thinking mode."""
    if text.endswith('invoke name="'):
        return 'calc">\n<' + D + ' parameter name="expr" string="true">1+1</' + D + ' parameter>\n</' + D + \
               ' invoke>\n</' + D + ' calls>'
    if text.endswith('invoke name="calc">\n'):
        return '<' + D + ' parameter name="expr" string="true">2*3</' + D + ' parameter>\n</' + D + ' invoke>\n</' + \
               D + ' calls>'
    if text.endswith('<think>'):
        return 'Reason first.</think>Plain answer.'
    return 'Plain answer.'


class Base(unittest.TestCase):
    reply = None

    def setUp(self):
        self.cap = Capture(self.reply or (lambda text, req: 'ok'))
        self.backend = MockBackend(self.cap)
        self.srv = LiveServer(self.backend)

    def tearDown(self):
        self.srv.close()

    def post(self, path, body, **kw):
        return self.srv.request('POST', path, body, **kw)


class AnthropicRequests(Base):
    reply = staticmethod(lambda text, req: agent_reply(text))

    def test_system_blocks_with_cache_control(self):
        body = {'model': 'claude-sonnet-4', 'max_tokens': 200,
                'system': [{'type': 'text', 'text': 'You are Claude Code.', 'cache_control': {'type': 'ephemeral'}},
                           {'type': 'text', 'text': 'Second block.'}],
                'messages': [{'role': 'user', 'content': [
                    {'type': 'text', 'text': 'hello', 'cache_control': {'type': 'ephemeral'}}]}]}
        st, _, b = self.post('/v1/messages', body)
        self.assertEqual(st, 200, b)
        self.assertIn('<｜System｜>', self.cap.prompts[-1])
        self.assertIn('You are Claude Code.\n\nSecond block.', self.cap.prompts[-1])
        self.assertNotIn('cache_control', self.cap.prompts[-1])
        self.assertEqual(b['model'], 'claude-sonnet-4')

    def test_thinking_tool_use_and_tool_results_round_trip(self):
        body = {'model': 'm', 'max_tokens': 300, 'tools': ANTHROPIC_TOOLS,
                'messages': [{'role': 'user', 'content': 'weather + math?'}]}
        st, _, b = self.post('/v1/messages', body)
        self.assertEqual((st, b['stop_reason']), (200, 'tool_use'))
        uses = [c for c in b['content'] if c['type'] == 'tool_use']
        history = b['content'] + [{'type': 'redacted_thinking', 'data': 'opaque'}]
        follow = dict(body, messages=body['messages'] + [
            {'role': 'assistant', 'content': history},
            {'role': 'user', 'content': [
                {'type': 'tool_result', 'tool_use_id': uses[0]['id'], 'content': 'sunny'},
                {'type': 'tool_result', 'tool_use_id': uses[1]['id'], 'is_error': True,
                 'content': [{'type': 'text', 'text': 'line1'}, {'type': 'text', 'text': 'line2'}]},
                {'type': 'text', 'text': 'thanks'}]}])
        st, _, b2 = self.post('/v1/messages', follow)
        self.assertEqual((st, b2['stop_reason']), (200, 'end_turn'), b2)
        prompt = self.cap.prompts[-1]
        self.assertIn('Thinking about tools.</think>Let me check.\n\n<' + D + ' calls>', prompt)   # kept (tools)
        self.assertIn('<' + D + ' parameter name="city" string="true">Tokyo</' + D + ' parameter>', prompt)
        self.assertIn('<tool_result>sunny</tool_result>', prompt)
        self.assertIn('<tool_result>[tool error] line1\n\nline2</tool_result>', prompt)
        self.assertTrue(prompt.endswith('thanks<｜Assistant｜><think>'))
        self.assertNotIn('opaque', prompt)
        self.assertGreater(b2['usage']['cache_read_input_tokens'], 0)
        self.assertEqual(b2['content'][-1]['text'], 'Tokyo is sunny and 2+2=4.')

    def test_streaming_event_order_and_exact_usage(self):
        # Temperature 0: the exact reply of the mock. At the default of the API (1.0, no seed) it samples another token with a probability
        # of 3e-4 per token, and then the second turn does not hit the cache, in about 1 of 30 runs.
        body = {'model': 'm', 'max_tokens': 300, 'tools': ANTHROPIC_TOOLS, 'temperature': 0,
                'messages': [{'role': 'user', 'content': 'weather + math?'}]}
        _, _, first = self.post('/v1/messages', body)
        follow = dict(body, stream=True, messages=body['messages'] + [
            {'role': 'assistant', 'content': first['content']},
            {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': c['id'], 'content': 'ok'}
                                         for c in first['content'] if c['type'] == 'tool_use']}])
        st, _, evs = self.srv.stream('/v1/messages', follow, raw_events=True)
        self.assertEqual(st, 200)
        names = [e for e, _ in evs if e != 'ping']
        self.assertEqual(names[0], 'message_start')
        self.assertEqual(names[-2:], ['message_delta', 'message_stop'])
        open_index = None
        for e, d in evs:                     # blocks never interleave and indices count up from 0
            if e == 'content_block_start':
                self.assertIsNone(open_index)
                self.assertEqual(d['index'], 0 if 'last' not in locals() else last + 1)
                open_index = last = d['index']
            elif e == 'content_block_delta':
                self.assertEqual(d['index'], open_index)
            elif e == 'content_block_stop':
                self.assertEqual(d['index'], open_index)
                open_index = None
        start = evs[0][1]['message']['usage']
        final = [d for e, d in evs if e == 'message_delta'][0]['usage']
        self.assertGreater(start['cache_read_input_tokens'], 0)
        for k in ('input_tokens', 'cache_read_input_tokens', 'cache_creation_input_tokens'):
            self.assertEqual(start[k], final[k], k)
        self.assertEqual(start['output_tokens'], 0)
        st, _, count = self.post('/v1/messages/count_tokens', dict(follow, stream=False))
        self.assertEqual(start['input_tokens'] + start['cache_read_input_tokens'], count['input_tokens'])
        self.assertGreater(final['output_tokens'], 0)


class AnthropicChoices(Base):
    reply = staticmethod(forced_reply)

    def test_tool_choice_auto_any_tool_none(self):
        base = {'model': 'm', 'max_tokens': 200, 'tools': ANTHROPIC_TOOLS,
                'messages': [{'role': 'user', 'content': 'compute'}]}
        for choice, thinking, stop, expect in (({'type': 'auto'}, None, 'end_turn', None),
                                               ({'type': 'any'}, None, 'tool_use', {'expr': '1+1'}),
                                               ({'type': 'any'}, 'disabled', 'tool_use', {'expr': '1+1'}),
                                               ({'type': 'tool', 'name': 'calc'}, 'disabled', 'tool_use',
                                                {'expr': '2*3'}),
                                               ({'type': 'none'}, None, 'end_turn', None)):
            body = dict(base, tool_choice=choice)
            if thinking:
                body['thinking'] = {'type': thinking}
            n = len(self.cap.prompts)
            st, _, b = self.post('/v1/messages', body)
            self.assertEqual((st, b['stop_reason']), (200, stop), (choice, thinking, b))
            prompts = self.cap.prompts[n:]
            if choice['type'] == 'none':
                self.assertNotIn('## Tools', prompts[0])
            else:
                self.assertIn('## Tools', prompts[0])
            if expect is not None:
                uses = [c for c in b['content'] if c['type'] == 'tool_use']
                self.assertEqual(len(uses), 1)
                self.assertEqual(uses[0]['input'], expect)
                self.assertTrue(prompts[-1].endswith('invoke name="' if choice['type'] == 'any' else
                                                     'invoke name="calc">\n'))
                if thinking is None:                  # forced opener follows the model's own reasoning
                    self.assertIn('Reason first.</think>\n\n<' + D + ' calls>', prompts[-1])


class AnthropicStops(Base):
    reply = staticmethod(lambda text, req: 'Echo: say alpha beta gamma')

    def test_stop_sequences(self):
        body = {'model': 'm', 'max_tokens': 100, 'thinking': {'type': 'disabled'}, 'stop_sequences': ['beta', 'zz'],
                'messages': [{'role': 'user', 'content': 'x'}]}
        st, _, b = self.post('/v1/messages', body)
        self.assertEqual((st, b['stop_reason'], b['stop_sequence']), (200, 'stop_sequence', 'beta'))
        self.assertEqual(b['content'], [{'type': 'text', 'text': 'Echo: say alpha '}])
        st, _, evs = self.srv.stream('/v1/messages', dict(body, stream=True), raw_events=True)
        text = ''.join(d['delta'].get('text', '') for e, d in evs if e == 'content_block_delta')
        delta = [d for e, d in evs if e == 'message_delta'][0]['delta']
        self.assertEqual(text, 'Echo: say alpha ')
        self.assertEqual((delta['stop_reason'], delta['stop_sequence']), ('stop_sequence', 'beta'))


class OpenAIRequests(Base):
    reply = staticmethod(lambda text, req: agent_reply(text))

    def test_assistant_content_null_with_tool_calls(self):
        msgs = [{'role': 'user', 'content': 'weather?'},
                {'role': 'assistant', 'content': None, 'tool_calls': [
                    {'id': 'call_1', 'type': 'function', 'function': {'name': 'get_weather',
                                                                      'arguments': '{"city": "Tokyo"}'}}]},
                {'role': 'tool', 'tool_call_id': 'call_1', 'content': 'sunny'}]
        st, _, b = self.post('/v1/chat/completions', {'messages': msgs, 'tools': [WEATHER], 'temperature': 0})
        self.assertEqual(st, 200, b)
        prompt = self.cap.prompts[-1]
        # tools disable drop_thinking: the official encoder keeps the (empty) reasoning of the tool-call turn
        self.assertIn('<｜Assistant｜><think></think>\n\n<' + D + ' calls>', prompt)
        self.assertIn('<tool_result>sunny</tool_result>', prompt)

    def test_sampling_knobs_route_to_the_exact_sampler(self):
        st, _, b = self.post('/v1/chat/completions', {
            'messages': [{'role': 'user', 'content': 'x'}], 'presence_penalty': 0.5, 'frequency_penalty': 0.3,
            'seed': 7, 'temperature': 0, 'max_completion_tokens': 4, 'logit_bias': {'50256': -100, '1': 5}})
        self.assertEqual(st, 200, b)
        req = self.cap.requests[-1]
        self.assertEqual(req.mode, 'sample')
        p = req.params
        self.assertEqual((p.presence_penalty, p.frequency_penalty, p.seed), (0.5, 0.3, 7))
        self.assertEqual(dict(p.logit_bias), {50256: -100.0, 1: 5.0})
        self.assertEqual(b['usage']['completion_tokens'], 4)
        st, _, b = self.post('/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'x'}],
                                                      'temperature': 0, 'max_tokens': 3})
        self.assertEqual(self.cap.requests[-1].mode, 'greedy')          # plain temperature 0: device greedy

    def test_error_envelopes(self):
        cases = [('POST', '/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'x'}], 'top_p': 0}, 400),
                 ('POST', '/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'x'}],
                                                   'max_tokens': 1 << 21}, 400),
                 ('POST', '/v1/chat/completions', b'{oops', 400),
                 ('GET', '/v1/nope', None, 404),
                 ('GET', '/v1/models/unknown-model', None, 404),
                 ('PUT', '/v1/chat/completions', {}, 405)]
        for method, path, body, status in cases:
            st, h, b = self.srv.request(method, path, body)
            self.assertEqual(st, status, (path, b))
            self.assertEqual(set(b), {'error'})
            self.assertEqual(set(b['error']), ERROR_KEYS, b)
            self.assertIsInstance(b['error']['message'], str)
            self.assertIsInstance(b['error']['type'], str)
            self.assertEqual(h['content-type'], 'application/json')

    def test_models_metadata(self):
        st, _, b = self.srv.request('GET', '/v1/models')
        m = b['data'][0]
        self.assertEqual((m['object'], m['owned_by'], m['max_model_len']), ('model', 'rapidtt', 1048576))
        self.assertIsInstance(m['created'], int)
        st, _, one = self.srv.request('GET', f'/v1/models/{m["id"]}')
        self.assertEqual(one['id'], m['id'])

    def test_stream_include_usage_and_tool_choice_modes(self):
        st, _, chunks = self.srv.stream('/v1/chat/completions', {
            'messages': [{'role': 'user', 'content': 'q'}], 'tools': [WEATHER, CALC], 'stream': True,
            'stream_options': {'include_usage': True}, 'temperature': 0})
        self.assertEqual(chunks[-1], '[DONE]')
        self.assertEqual(chunks[-2]['choices'], [])
        self.assertEqual(set(chunks[-2]['usage']), {'prompt_tokens', 'completion_tokens', 'total_tokens',
                                                     'prompt_tokens_details', 'completion_tokens_details'})
        for choice in ('none', 'auto'):
            n = len(self.cap.prompts)
            st, _, b = self.post('/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'q'}],
                                                          'tools': [WEATHER], 'tool_choice': choice, 'max_tokens': 5})
            self.assertEqual(st, 200)
            self.assertEqual('## Tools' in self.cap.prompts[n], choice == 'auto')


if __name__ == '__main__':
    unittest.main()
