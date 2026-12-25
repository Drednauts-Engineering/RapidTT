"""Thinking guards (rapidtt/think_guard.py): the budget per effort and the detector of repetition loops.

Live loopback HTTP against MockBackend (real prefix-cache decisions, real HostSampler for sampled requests). The key
property: a request on which no guard fires gets exactly the tokens it gets without guards (greedy and seeded
sampling); a request on which one fires keeps its reply up to the trigger, gets the model's own </think> and an answer
from a prefix-cache append.
"""
import json
import unittest

from rapidtt.engine_service import MockBackend
from rapidtt.think_guard import GuardConfig, LoopDetector, bucket, parse_budgets, repeat_fraction
from tests.srv_harness import LiveServer, tokenizer

LOOP = 'I will check the sum again. 2 + 2 = 4 so the answer holds. '
ESSAY = ('Let me think about the capital of France. Paris has been the capital for centuries, and the question is '
         'simple, but I should consider whether the user means the historical capital or the present one. ')


def reasoning_for(last):
    if 'LOOPY' in last:
        return LOOP * 60
    if 'JAPANESE' in last:
        return '日本語で考えます。東京は日本の首都です。🍣🍣🍣 ' * 40
    if 'SHORT' in last:
        return 'Easy.'
    return ESSAY * 6


def responder(text):
    """Thinking replies: reasoning, </think>, an answer. A prompt that already ends with </think> (the guard's
    continuation) gets only the answer; an answer that loops when asked to."""
    last = text.rsplit('<｜User｜>', 1)[-1]
    answer = ('The answer is 4. ' * 80) if 'ANSWERLOOP' in last else 'The capital of France is Paris.'
    if text.endswith('</think>'):
        return answer
    if text.endswith('<think>'):
        return reasoning_for(last) + '</think>' + answer
    return answer


def scripted():
    tok = tokenizer()

    def respond(prompt, req):
        return tok.encode(responder(tok.decode(prompt, skip_special_tokens=False)), special=True)
    return respond


class Units(unittest.TestCase):
    def test_budget_specs_and_buckets(self):
        self.assertEqual(parse_budgets(None), {})
        self.assertEqual(parse_budgets('off'), {})
        self.assertEqual(parse_budgets('4096'), {'low': 4096, 'high': 4096, 'max': 4096, 'default': 4096})
        self.assertEqual(parse_budgets('low=100, medium=200,max=300'), {'low': 100, 'high': 200, 'max': 300})
        for bad in ('low=0', 'huge=5', 'x', 'low=-3'):
            with self.assertRaises(ValueError):
                parse_budgets(bad)
        self.assertEqual([bucket(e) for e in (None, 1, 50, 51, 75, 76, 100)],
                         ['default', 'low', 'low', 'high', 'high', 'max', 'max'])
        cfg = GuardConfig(budgets=parse_budgets('low=10,high=20'))
        self.assertEqual((cfg.budget_for(50), cfg.budget_for(75), cfg.budget_for(100), cfg.budget_for(None)),
                         (10, 20, None, 20))
        self.assertIsNone(GuardConfig(budgets={}).for_request(thinking=True, effort=75))
        self.assertIsNone(cfg.for_request(thinking=False, effort=50))          # chat mode: no reasoning to cap
        self.assertEqual(cfg.for_request(thinking=True, effort=50, budget=7).budget, 7)

    def test_loop_detector(self):
        self.assertEqual(repeat_fraction([1, 2, 3], 4), 0.0)
        self.assertAlmostEqual(repeat_fraction([1, 2] * 10, 2), 17 / 19)       # 19 bigrams, 2 distinct
        d = LoopDetector(window=64, ngram=8, threshold=0.5, every=4)
        fired = [d.push(t) for t in ([1, 2, 3, 4, 5, 6, 7] * 20)]
        self.assertTrue(any(fired))
        self.assertGreaterEqual(fired.index(True), 63)          # never before a full window
        d = LoopDetector(window=64, ngram=8, threshold=0.5, every=4)
        self.assertFalse(any(d.push(t) for t in range(1000)))     # no exact repeats: never
        with self.assertRaises(ValueError):
            LoopDetector(window=8, ngram=8)


class Base(unittest.TestCase):
    server_kw = {}

    @classmethod
    def setUpClass(cls):
        cls.backend = MockBackend(scripted())
        cls.srv = LiveServer(cls.backend, **cls.server_kw)

    @classmethod
    def tearDownClass(cls):
        cls.srv.close()

    def chat(self, content, **body):
        body.setdefault('messages', [{'role': 'user', 'content': content}])
        body.setdefault('temperature', 0)
        body.setdefault('return_token_ids', True)
        st, _, b = self.srv.request('POST', '/v1/chat/completions', body)
        self.assertEqual(st, 200, b)
        return b

    def stream(self, content, **body):
        body.setdefault('messages', [{'role': 'user', 'content': content}])
        body.setdefault('temperature', 0)
        body.update(stream=True, stream_options={'include_usage': True})
        st, _, ev = self.srv.stream('/v1/chat/completions', body)
        self.assertEqual(st, 200, ev)
        return ev


class Budget(Base):
    server_kw = {'thinking_budget': 'low=24,high=40,max=64', 'loop_guard': 'think', 'loop_window': 128,
                 'loop_ngram': 12, 'loop_every': 8}

    def test_budget_closes_reasoning_and_the_answer_follows_as_a_cache_append(self):
        tok = tokenizer()
        b = self.chat('ESSAY please', reasoning_effort='low')
        ch = b['choices'][0]
        msg = ch['message']
        self.assertEqual(ch['thinking_guard']['reason'], 'budget')
        self.assertEqual(ch['finish_reason'], 'stop')
        self.assertEqual(msg['content'], 'The capital of France is Paris.')
        self.assertEqual(b['usage']['completion_tokens_details']['reasoning_tokens'], 24)
        ids = ch['token_ids']
        self.assertEqual(ids[24], 128822)                                     # the forced </think>
        self.assertEqual(tok.decode(ids[:24], skip_special_tokens=False), msg['reasoning_content'])
        self.assertTrue(ESSAY.startswith(msg['reasoning_content']))
        self.assertEqual(b['usage']['completion_tokens'], len(ids))
        hist = self.backend.history[-2:]
        self.assertEqual(hist[0][4], 'cancelled')                             # the thinking request was stopped
        self.assertEqual(hist[1][2], 'hit')             # the answer: the whole new prompt but </think> is resident
        self.assertEqual(hist[1][1], len(ch['prompt_token_ids']) + 24)

    def test_effort_buckets_and_request_override(self):
        for effort, want in (('minimal', 24), ('high', 40), ('max', 64), (None, 40)):
            body = {} if effort is None else {'reasoning_effort': effort}
            b = self.chat('ESSAY', **body)
            self.assertEqual(b['usage']['completion_tokens_details']['reasoning_tokens'], want, effort)
        b = self.chat('ESSAY', reasoning_effort='max', thinking_budget=9)
        self.assertEqual(b['usage']['completion_tokens_details']['reasoning_tokens'], 9)
        st, _, e = self.srv.request('POST', '/v1/chat/completions', {
            'messages': [{'role': 'user', 'content': 'x'}], 'thinking_budget': 0})
        self.assertEqual(st, 400, e)

    def test_short_reasoning_is_untouched(self):
        b = self.chat('SHORT')
        self.assertNotIn('thinking_guard', b['choices'][0])
        self.assertEqual(b['choices'][0]['message']['reasoning_content'], 'Easy.')

    def test_streaming_matches_non_streaming(self):
        full = self.chat('ESSAY stream', reasoning_effort='low')['choices'][0]['message']
        ev = self.stream('ESSAY stream', reasoning_effort='low')
        deltas = [e['choices'][0]['delta'] for e in ev if isinstance(e, dict) and e.get('choices')]
        self.assertEqual(''.join(d.get('reasoning_content') or '' for d in deltas), full['reasoning_content'])
        self.assertEqual(''.join(d.get('content') or '' for d in deltas), full['content'])
        final = [e for e in ev if isinstance(e, dict) and e.get('choices') and e['choices'][0]['finish_reason']][-1]
        self.assertEqual(final['choices'][0]['thinking_guard']['reason'], 'budget')
        self.assertEqual(ev[-2]['usage']['completion_tokens_details']['reasoning_tokens'], 24)
        self.assertEqual(ev[-1], '[DONE]')

    def test_loop_guard_closes_a_looping_reasoning(self):
        b = self.chat('LOOPY', reasoning_effort='max', thinking_budget=100000)
        ch = b['choices'][0]
        self.assertEqual(ch['thinking_guard']['reason'], 'loop')
        self.assertGreater(ch['thinking_guard']['repeat'], 0.5)
        self.assertLess(b['usage']['completion_tokens_details']['reasoning_tokens'], 160)
        self.assertEqual(ch['message']['content'], 'The capital of France is Paris.')

    def test_cut_waits_for_a_complete_character(self):
        for budget in range(20, 34):
            b = self.chat('JAPANESE', thinking_budget=budget)
            r = b['choices'][0]['message']['reasoning_content']
            self.assertNotIn('\ufffd', r)
            self.assertIn(b['usage']['completion_tokens_details']['reasoning_tokens'], range(budget, budget + 4))

    def test_max_tokens_inside_the_budget(self):
        b = self.chat('ESSAY', reasoning_effort='low', max_tokens=24)
        self.assertEqual(b['choices'][0]['finish_reason'], 'length')
        self.assertEqual(b['usage']['completion_tokens'], 24)
        b = self.chat('ESSAY', reasoning_effort='low', max_tokens=25)
        self.assertEqual(b['choices'][0]['finish_reason'], 'length')
        self.assertEqual(b['choices'][0]['token_ids'][-1], 128822)
        self.assertEqual(b['choices'][0]['message']['content'], '')

    def test_tool_choice_required_after_a_budget_cut(self):
        tools = [{'type': 'function', 'function': {'name': 'get_weather', 'parameters': {
            'type': 'object', 'properties': {'city': {'type': 'string'}}}}}]
        tok = tokenizer()
        old = self.backend.responder

        def respond(prompt, req):
            text = tok.decode(prompt, skip_special_tokens=False)
            if text.endswith('invoke name="'):
                return tok.encode('get_weather">\n<｜DSML｜ parameter name="city" string="true">Oslo</｜DSML｜ '
                                  'parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>', special=True)
            return tok.encode(ESSAY * 4 + '</think>', special=True)
        self.backend.responder = respond
        try:
            b = self.chat('weather?', tools=tools, tool_choice='required', reasoning_effort='low')
        finally:
            self.backend.responder = old
        ch = b['choices'][0]
        self.assertEqual(ch['thinking_guard']['reason'], 'budget')
        self.assertEqual(ch['finish_reason'], 'tool_calls')
        self.assertEqual(json.loads(ch['message']['tool_calls'][0]['function']['arguments']), {'city': 'Oslo'})

    def test_anthropic_effort_from_budget_tokens(self):
        st, _, b = self.srv.request('POST', '/v1/messages', {
            'model': 'x', 'max_tokens': 400, 'temperature': 0, 'thinking': {'type': 'enabled', 'budget_tokens': 2048},
            'messages': [{'role': 'user', 'content': 'ESSAY'}]})
        self.assertEqual(st, 200, b)
        self.assertEqual([c['type'] for c in b['content']], ['thinking', 'text'])
        self.assertEqual(b['content'][1]['text'], 'The capital of France is Paris.')
        self.assertTrue(ESSAY.startswith(b['content'][0]['thinking']))
        self.assertLess(len(tokenizer().encode(b['content'][0]['thinking'], add_bos=False)), 30)   # low bucket: 24


class LoopAll(Base):
    server_kw = {'loop_guard': 'all', 'loop_window': 96, 'loop_ngram': 8, 'loop_every': 8}

    def test_looping_answer_ends_with_length(self):
        b = self.chat('ANSWERLOOP', chat_template_kwargs={'thinking': False})
        ch = b['choices'][0]
        self.assertEqual(ch['finish_reason'], 'length')
        self.assertEqual(ch['thinking_guard']['phase'], 'content')
        self.assertLess(b['usage']['completion_tokens'], 200)
        b = self.chat('plain', chat_template_kwargs={'thinking': False})
        self.assertNotIn('thinking_guard', b['choices'][0])


class Invariance(unittest.TestCase):
    """Guards that do not fire change nothing: same tokens, text, logprobs and usage as a server without guards."""

    def run_all(self, **server_kw):
        backend = MockBackend(scripted())
        srv = LiveServer(backend, **server_kw)
        out = []
        try:
            for content, extra in (('SHORT', {}), ('ESSAY', {'chat_template_kwargs': {'thinking': False}}),
                                   ('ESSAY', {'reasoning_effort': 'max'}), ('LOOPY', {'reasoning_effort': 'max'})):
                for sampling in ({'temperature': 0}, {'temperature': 0.8, 'top_p': 0.9, 'seed': 7, 'logprobs': True,
                                                      'top_logprobs': 2}):
                    body = {'messages': [{'role': 'user', 'content': content}], 'return_token_ids': True,
                            **sampling, **extra}
                    st, _, b = srv.request('POST', '/v1/chat/completions', body)
                    self.assertEqual(st, 200, b)
                    out.append((b['choices'], {k: v for k, v in b['usage'].items()}))
                    st, _, ev = srv.stream('/v1/chat/completions', dict(body, stream=True))
                    out.append([e['choices'] for e in ev if isinstance(e, dict)])
        finally:
            srv.close()
        return out

    def test_guards_that_do_not_fire_change_nothing(self):
        base = self.run_all()
        # Budgets above every reply, a loop guard whose window is longer than every reply.
        guarded = self.run_all(thinking_budget='100000', loop_guard='all', loop_window=4096)
        self.assertEqual(json.dumps(base, sort_keys=True), json.dumps(guarded, sort_keys=True))


if __name__ == '__main__':
    unittest.main()
