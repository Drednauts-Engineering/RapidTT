"""Images in the conversations of both APIs: the prompt, what a client gets back, and what the ranks are told to hold."""
import asyncio
from functools import reduce
from itertools import groupby
import json
import operator
import random
import threading
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt import batch_backend, engine_service, image_input, images
from rapidtt.batch_backend import BatchEngineService, BatchPairBackend
from rapidtt.engine_service import EngineRequest, ImageStore, MockBackend
from rapidtt.host_sampler import SamplingParams
from rapidtt.image_input import ImageError, Ledger, released, scale
from rapidtt.images import VISION, Grid
from rapidtt.pair_transport import PairBackend
from rapidtt.server_metrics import Metrics
from rapidtt.formats import dsv41_encoding as enc
from rapidtt.formats.request import EncodingError, ImagePart
from rapidtt.worker_proto import ControlSource, request_record
from tests.srv_harness import LiveServer, tokenizer, wait_until
from tests.test_srv_http import WEATHER
from tests.test_srv_image_input import data_url, file, picture

# Three images with different numbers of tokens, and a small one with the fewest.
CAT, DOG, MAP = (file(picture(*size, seed=i)) for i, size in enumerate(((640, 480), (1200, 900), (300, 800))))
SMALL = [file(picture(9, 9, seed=i)) for i in range(8)]


def openai(content):
    return {'type': 'image_url', 'image_url': {'url': data_url(content), 'detail': 'high'}}


def anthropic(content):
    kind, _, text = data_url(content)[5:].partition(';base64,')
    return {'type': 'image', 'source': {'type': 'base64', 'media_type': kind, 'data': text}, 'cache_control': {'type': 'ephemeral'}}


def text(words):
    return {'type': 'text', 'text': words}


def spans(ids):
    """The images in a prompt, as the ranges of their IDs."""
    found = []
    for _, run in groupby(enumerate(ids), lambda x: x[1]-x[0] if x[1] >= images.FIRST else None):
        run = [i for _, i in run]
        if run[0] >= images.FIRST:
            found.append(range(run[0], run[-1]+1))
    return found


class Conversations(unittest.TestCase):
    CALLS = [{'id': i, 'type': 'function', 'function': {'name': 'look', 'arguments': '{}'}} for i in 'ab']

    def render(self, messages, **options):
        return tokenizer().render_chat(messages, **options)

    def test_the_prompt_of_the_release(self):
        url = 'https://example.com/{}.png'.format
        image = lambda name: {'type': 'image_url', 'image_url': {'url': url(name)}}
        messages = [{'role': 'user', 'content': [text('one'), image(1), text('two'), image(2)]},
                    {'role': 'assistant', 'content': None, 'tool_calls': self.CALLS},
                    {'role': 'tool', 'tool_call_id': 'b', 'content': [image('b'), text('seen')]},
                    {'role': 'tool', 'tool_call_id': 'a', 'content': [image('a')]},
                    {'role': 'user', 'content': [{'type': 'image_url', 'image_url': url(3)}]}]
        prompt = self.render(messages)
        official, media = enc.encode_messages(messages, thinking_mode='thinking', return_multi_modal_data=True)
        self.assertEqual(prompt.text, str(official))
        self.assertEqual(prompt.ids, enc.tokenize_prompt(official, NS(backend_tokenizer=tokenizer().tok)))
        self.assertEqual([i.url for i in prompt.images], [i['url'] for i in media['images']])
        self.assertEqual([i.url for i in prompt.images], [url(i) for i in (1, 2, 'a', 'b', 3)])     # results as they were called
        self.assertEqual([i.where for i in prompt.images], [f'messages[{m}].content[{c}]' for m, c in
                                                            ((0, 1), (0, 3), (3, 0), (2, 0), (4, 0))])
        self.assertEqual(prompt.ids.count(VISION.token), 5)

    def test_every_prompt_ends_with_text(self):
        """The engine computes images in chunks, and the last position of a prompt in a step of its own."""
        image = {'type': 'image_url', 'image_url': 'data:'}
        user, answer = {'role': 'user', 'content': [image]}, {'role': 'assistant', 'content': None, 'tool_calls': self.CALLS[:1]}
        for messages, options in (
                ([user], {}), ([user], dict(template_kwargs={'thinking': False})), ([dict(user, task='query')], {}),
                ([user, answer, {'role': 'tool', 'tool_call_id': 'a', 'content': [image]}], {}),
                ([user, {'role': 'latest_reminder', 'content': ''}], {}), ([user, {'role': 'system', 'content': ''}], {}),
                ([user, {'role': 'assistant', 'content': ''}], dict(continue_final_message=True)),
                ([user, {'role': 'assistant', 'content': ''}], dict(continue_final_message=True, template_kwargs={'thinking': False}))):
            with self.subTest(messages=messages, options=options):
                prompt = self.render(messages, **options)
                self.assertIn(VISION.token, prompt.ids)
                self.assertNotEqual(prompt.ids[-1], VISION.token)

    def test_what_no_message_can_have(self):
        token = '<｜deepseek_image｜>'
        for message in ({'role': 'user', 'content': f'a {token}'}, {'role': 'user', 'content': [text(token), openai(CAT)]},
                        {'role': 'tool', 'content': token}, {'role': 'system', 'content': token},
                        {'role': 'assistant', 'content': 'x', 'reasoning_content': token}):
            with self.subTest(message), self.assertRaisesRegex(EncodingError, 'image (special token|placeholder)'):
                self.render([message, {'role': 'user', 'content': 'x'}])
        for role in ('system', 'developer', 'assistant', 'latest_reminder'):
            with self.subTest(role), self.assertRaisesRegex(EncodingError, r'messages\[0\]: images can only be in user messages'):
                self.render([{'role': role, 'content': [openai(CAT)]}, {'role': 'user', 'content': 'x'}])
        for part in ({'type': 'image_url'}, {'type': 'image_url', 'image_url': {}}, {'type': 'image_url', 'image_url': 5}):
            with self.subTest(part), self.assertRaisesRegex(EncodingError, r'messages\[0\]\.content\[1\]: image_url needs a url'):
                self.render([{'role': 'user', 'content': [text('x'), part]}])
        for kind in ('image', 'input_image', 'input_audio', 'file', 'video_url'):
            with self.subTest(kind), self.assertRaisesRegex(EncodingError, f'{kind} content is not supported'):
                self.render([{'role': 'user', 'content': [{'type': kind}]}])


class Base(unittest.TestCase):
    server_kw = {}

    def setUp(self):
        self.requests = []
        self.backend = MockBackend(self.reply)
        self.srv = LiveServer(self.backend, **self.server_kw)
        self.addCleanup(self.srv.close)

    def reply(self, prompt, req):
        self.requests.append(req)
        head = 'I look at it.</think>' if prompt[-1] == tokenizer().encode('<think>')[0] else ''
        return tokenizer().encode(head+'It is a cat.', special=True)

    def post(self, path, **body):
        body = {'temperature': 0, 'max_tokens': 50} | body
        status, _, answer = self.srv.request('POST', path, body)
        self.assertEqual(status, 200, answer)
        return answer

    def refused(self, path, **body):
        status, _, answer = self.srv.request('POST', path, {'max_tokens': 50} | body)
        self.assertEqual(status, 400, answer)
        self.assertEqual(answer['error']['type'], 'invalid_request_error')
        return answer['error']['message']

    def assert_images(self, req, *files):
        """These images are in the prompt, in this order, and the request brings each of them."""
        have = {i.base: i for i in req.images}
        found = spans(req.prompt)
        self.assertEqual(len(found), len(files))
        for ids, content in zip(found, files):
            grid, pixels = scale(content)
            image = have.pop(ids[0], None) or next(i for i in req.images if i.base == ids[0])
            self.assertEqual((image.grid, len(ids)), (grid, grid.tokens))
            np.testing.assert_array_equal(image.pixels, pixels)
        self.assertEqual(have, {})


class OpenAI(Base):
    QUESTION = {'role': 'user', 'content': [text('Which animals?'), openai(CAT), text('and'), openai(DOG)]}

    def test_a_conversation(self):
        first = self.post('/v1/chat/completions', messages=[self.QUESTION], return_token_ids=True)
        req = self.requests[-1]
        self.assert_images(req, CAT, DOG)
        self.assertEqual(first['choices'][0]['message']['content'], 'It is a cat.')
        self.assertEqual(first['usage']['prompt_tokens'], len(req.prompt))
        self.assertGreater(len(req.prompt), sum(scale(f)[0].tokens for f in (CAT, DOG)))
        # The IDs that a client sees are those of the release.
        shown = first['choices'][0]['prompt_token_ids']
        self.assertEqual(shown, released(req.prompt))
        counted = self.post('/tokenize', messages=[self.QUESTION], return_token_strs=True)
        self.assertEqual((counted['tokens'], counted['count']), (shown, len(shown)))
        self.assertEqual(counted['token_strs'].count('<｜deepseek_image｜>'), sum(scale(f)[0].tokens for f in (CAT, DOG)))
        self.assertEqual(self.srv.request('POST', '/detokenize', {'tokens': shown})[0], 200)
        # The next turn finds all of it in the KV: the images have the same IDs again.
        turn = [self.QUESTION, first['choices'][0]['message'], {'role': 'user', 'content': [openai(MAP), text('And this one?')]}]
        kept = {'chat_template_kwargs': {'drop_thinking': False}}
        self.post('/v1/chat/completions', messages=turn[:1], **kept)
        second = self.post('/v1/chat/completions', messages=turn, **kept)
        self.assert_images(self.requests[-1], CAT, DOG, MAP)
        self.assertGreater(second['usage']['prompt_tokens_details']['cached_tokens'], len(req.prompt))

    def test_a_stream(self):
        full = self.post('/v1/chat/completions', messages=[self.QUESTION])
        status, _, chunks = self.srv.stream('/v1/chat/completions', dict(
            messages=[self.QUESTION], temperature=0, stream=True, stream_options={'include_usage': True}))
        self.assertEqual(status, 200)
        self.assertEqual(''.join(c['choices'][0]['delta'].get('content', '') for c in chunks[:-2]), 'It is a cat.')
        self.assertEqual(chunks[-2]['usage']['prompt_tokens'], full['usage']['prompt_tokens'])
        self.assertEqual(self.requests[0].prompt, self.requests[1].prompt)

    def test_an_image_of_a_tool(self):
        call = {'id': 'c', 'type': 'function', 'function': {'name': 'get_weather', 'arguments': '{}'}}
        self.post('/v1/chat/completions', tools=[WEATHER], messages=[
            {'role': 'user', 'content': 'Look.'}, {'role': 'assistant', 'content': None, 'tool_calls': [call]},
            {'role': 'tool', 'tool_call_id': 'c', 'content': [text('screen'), openai(CAT)]}])
        self.assert_images(self.requests[-1], CAT)
        self.assertIn('<tool_result>screen\n\n<｜deepseek_image｜><｜deepseek_image｜>',
                      tokenizer().decode(released(self.requests[-1].prompt), skip_special_tokens=False))

    def test_sampling_and_several_choices(self):
        """The repetition penalty counts the tokens of the prompt; an image has none."""
        answer = self.post('/v1/chat/completions', messages=[self.QUESTION], n=2, temperature=0.5, seed=1, repetition_penalty=1.1)
        self.assertEqual([c['message']['content'] for c in answer['choices']], ['It is a cat.']*2)
        self.assertEqual(answer['usage']['prompt_tokens'], len(self.requests[0].prompt))

    def test_the_same_image_twice_in_a_prompt(self):
        self.post('/v1/chat/completions', messages=[{'role': 'user', 'content': [openai(CAT), openai(DOG), openai(CAT)]}])
        a, b, c = spans(self.requests[-1].prompt)
        self.assertEqual(a, c)
        self.assertNotEqual(a, b)

    def test_text_is_what_it_was(self):
        body = dict(messages=[{'role': 'user', 'content': [text('a'), text('b')]}])
        plain = self.post('/v1/chat/completions', **body)
        self.post('/v1/chat/completions', messages=[self.QUESTION])
        self.assertEqual(self.post('/v1/chat/completions', **body)['usage'] | {'prompt_tokens_details': None},
                         plain['usage'] | {'prompt_tokens_details': None})
        req = self.requests[-1]
        self.assertEqual((req.prompt, req.images), (tokenizer().render_chat(body['messages']).ids, ()))


class Anthropic(Base):
    def test_a_conversation(self):
        body = dict(system='Be brief.', tools=[{'name': 'look', 'input_schema': {'type': 'object'}}], messages=[
            {'role': 'user', 'content': [anthropic(CAT), text('And what does the camera see?')]},
            {'role': 'assistant', 'content': [{'type': 'tool_use', 'id': i, 'name': 'look', 'input': {}} for i in 'ab']},
            {'role': 'user', 'content': [
                {'type': 'tool_result', 'tool_use_id': 'b', 'content': [anthropic(MAP)], 'is_error': True},
                {'type': 'tool_result', 'tool_use_id': 'a', 'content': [text('screen'), anthropic(DOG)]},
                text('Well?'), anthropic(CAT)]}])
        answer = self.post('/v1/messages', **body)
        req = self.requests[-1]
        self.assert_images(req, CAT, DOG, MAP, CAT)
        words = tokenizer().decode([i for i in req.prompt if i < images.FIRST], skip_special_tokens=False)
        self.assertIn('<｜User｜>\n\nAnd what does the camera see?', words)
        self.assertIn('<tool_result>screen\n\n</tool_result>\n\n<tool_result>[tool error]\n\n</tool_result>\n\nWell?\n\n<｜Assist', words)
        self.assertEqual(answer['content'][-1], {'type': 'text', 'text': 'It is a cat.'})
        self.assertEqual(answer['usage']['input_tokens'], len(req.prompt))
        self.assertEqual(self.post('/v1/messages/count_tokens', **body)['input_tokens'], len(req.prompt))
        status, _, events = self.srv.stream('/v1/messages', dict(body, max_tokens=50, temperature=0, stream=True), raw_events=True)
        self.assertEqual(status, 200)
        usage = events[0][1]['message']['usage']
        self.assertEqual(usage['input_tokens']+usage['cache_read_input_tokens'], len(req.prompt))
        self.assertEqual(''.join(e['delta'].get('text', '') for kind, e in events if kind == 'content_block_delta'), 'It is a cat.')

    def test_both_apis_make_the_same_prompt(self):
        self.post('/v1/messages', messages=[{'role': 'user', 'content': [text('a'), anthropic(CAT), text('b')]}])
        self.post('/v1/chat/completions', messages=[{'role': 'user', 'content': [text('a'), openai(CAT), text('b')]}])
        self.assertEqual(self.requests[0].prompt, self.requests[1].prompt)

    def test_a_url(self):
        async def fetch(ledger, url):
            self.assertEqual(url, 'https://example.com/cat.png')
            return CAT
        with patch.object(Ledger, '_fetch', fetch):
            self.post('/v1/messages', messages=[{'role': 'user', 'content': [
                {'type': 'image', 'source': {'type': 'url', 'url': 'https://example.com/cat.png'}}]}])
            self.assert_images(self.requests[-1], CAT)
            self.post('/v1/chat/completions', messages=[{'role': 'user', 'content': [
                {'type': 'image_url', 'image_url': 'https://example.com/cat.png'}]}])
            self.assert_images(self.requests[-1], CAT)

    def test_errors(self):
        broken = anthropic(CAT[:1000])
        for content, problem in (
                ([text('x'), broken], r'messages\[1\]\.content\[1\]: the image is broken'),
                ([{'type': 'tool_result', 'tool_use_id': 'a', 'content': [text('x'), broken]}],
                 r'messages\[1\]\.content\[0\]\.content\[1\]: the image is broken'),
                ([{'type': 'image', 'source': {'type': 'file', 'file_id': 'f'}}], r'messages\[1\]\.content\[0\]: an image needs a source'),
                ([{'type': 'image'}], r'messages\[1\]\.content\[0\]: an image needs a source'),
                ([{'type': 'image', 'source': {'type': 'url', 'url': '/etc/passwd'}}],
                 r'messages\[1\]\.content\[0\]: the image needs a data:, http: or https: URL'),
                ([{'type': 'document', 'source': {}}], r'messages\[1\]\.content\[0\]: document blocks are not supported')):
            with self.subTest(problem):
                self.assertRegex(self.refused('/v1/messages', messages=[{'role': 'user', 'content': 'x'},
                                                                        {'role': 'user', 'content': content}]), '^'+problem)
        self.assertRegex(self.refused('/v1/messages', system=[anthropic(CAT)], messages=[{'role': 'user', 'content': 'x'}]),
                         '^system: images can only be')
        self.assertEqual(self.requests, [])


class Limits(Base):
    server_kw = {'max_model_len': 1100}
    ASK = [{'role': 'user', 'content': [text('x'), openai(CAT)]}]

    def test_an_image_counts_as_its_positions(self):
        self.assertGreater(2*scale(DOG)[0].tokens, 1100)
        for path, code in (('/v1/chat/completions', 'context_length_exceeded'), ('/v1/messages', None)):
            image = (openai if code else anthropic)(DOG)
            message = self.refused(path, messages=[{'role': 'user', 'content': [image, text('x'), image]}])
            self.assertIn("maximum context length is 1100 tokens", message)
        self.post('/v1/chat/completions', messages=self.ASK)

    def test_too_many(self):
        self.assertIn('at most 100 images', self.refused('/v1/chat/completions', messages=[
            {'role': 'user', 'content': [openai(SMALL[0])]*101}]))

    def test_which_one_is_wrong(self):
        bad = {'type': 'image_url', 'image_url': {'url': data_url(b'not an image')}}
        messages = [{'role': 'user', 'content': [openai(CAT)]}, {'role': 'user', 'content': [openai(DOG), text('x'), bad]}]
        for path in ('/v1/chat/completions', '/tokenize'):
            self.assertEqual(self.refused(path, messages=messages),
                             'messages[1].content[2]: the image is not a JPEG, PNG, GIF or WebP file')
        self.assertEqual(self.requests, [])

    def test_the_models(self):
        for expect in (['text', 'image'], ['text']):
            name = self.srv.request('GET', '/v1/models')[2]['data'][0]
            self.assertEqual(name['architecture'], {'input_modalities': expect, 'output_modalities': ['text']})
            self.assertEqual(self.srv.request('GET', f'/v1/models/{name["id"]}')[2]['architecture'], name['architecture'])
            self.backend.info['image_tokens'] = 0

    def test_an_engine_that_takes_no_images(self):
        for info in ({'image_tokens': 0}, {}):
            self.backend.info = info
            self.assertRegex(self.refused('/v1/chat/completions', messages=self.ASK),
                             r'^messages\[0\]\.content\[1\]: this server takes no images: they are read in chunks, and it runs without$')
            self.refused('/tokenize', messages=self.ASK)
            for path in ('/v1/messages', '/v1/messages/count_tokens'):
                self.refused(path, messages=[{'role': 'user', 'content': [anthropic(CAT)]}])
            self.post('/v1/chat/completions', messages=[{'role': 'user', 'content': 'x'}])
        self.backend.info = {'image_tokens': 0, 'no_images': 'it is too dark'}          # an engine that knows better
        self.assertEqual(self.refused('/v1/chat/completions', messages=self.ASK), 'messages[0].content[1]: this server takes no images: it is too dark')

    def test_before_the_engine_is_ready(self):
        """Nobody knows yet whether it takes images."""
        self.backend.ready, self.backend.info = False, {}
        status, _, answer = self.srv.request('POST', '/v1/chat/completions', {'messages': self.ASK})
        self.assertEqual((status, answer['error']['code']), (503, 'not_ready'))


class Junk(Base):
    def test_something_else_in_any_place(self):
        """A 400 at most, as in test_srv_requests.BadInput.test_mutation_fuzz_never_500 for requests without images."""
        token = '<｜deepseek_image｜>'
        junk = [None, True, -1, 1e308, '', [], [None], {}, {'a': {'b': None}}, {'type': 'image_url'}, {'type': 'image'},
                {'type': 'url', 'url': 5}, {'url': 'data:;base64,'}, 'data:,', 'data:image/png;base64,AAAA', 'http://', 'https://[',
                'http://127.0.0.1:1/', 'file:///etc/passwd', token, text(token), openai(SMALL[0]), anthropic(SMALL[1])]
        use = {'type': 'tool_use', 'id': 'c', 'name': 'f', 'input': {}}
        call = {'id': 'c', 'type': 'function', 'function': {'name': 'f', 'arguments': '{}'}}
        requests = {
            '/v1/chat/completions': [{'role': 'user', 'content': [text('a'), openai(SMALL[0])]},
                                     {'role': 'assistant', 'content': None, 'tool_calls': [call]},
                                     {'role': 'tool', 'tool_call_id': 'c', 'content': [openai(SMALL[2])]}],
            '/v1/messages': [{'role': 'user', 'content': [text('a'), anthropic(SMALL[0])]}, {'role': 'assistant', 'content': [use]},
                             {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 'c', 'content': [anthropic(SMALL[1])]}]}]}

        def places(value, way=()):
            for key, inner in value.items() if isinstance(value, dict) else enumerate(value) if isinstance(value, list) else ():
                yield *way, key
                yield from places(inner, (*way, key))
        draw, seen = random.Random(1214), set()
        for path, messages in requests.items():
            for _ in range(150):
                changed = json.loads(json.dumps(messages))
                for _ in range(draw.choice((1, 1, 2, 3))):
                    *way, last = draw.choice(list(places(changed)))
                    reduce(operator.getitem, way, changed)[last] = json.loads(json.dumps(draw.choice(junk)))
                status, _, answer = self.srv.request('POST', path, {'messages': changed, 'max_tokens': 4})
                self.assertIn(status, (200, 400), (path, changed, answer))
                seen.add((path, status))
        self.assertEqual(len(seen), 4)
        self.assertEqual(self.srv.request('GET', '/health')[2]['running'], 0)


class OtherRequests(Base):
    def test_they_do_not_wait_for_an_image(self):
        """Neither for the scaling of one nor for a server that does not answer."""
        started, go_on = threading.Event(), threading.Event()

        def slow(content):
            started.set()
            go_on.wait(30)
            return scale(content)

        async def fetch(ledger, url):
            started.set()
            while not go_on.is_set():
                await asyncio.sleep(0.01)
            return CAT
        for wait, url in ((patch.object(image_input, 'scale', slow), data_url(CAT)),
                          (patch.object(Ledger, '_fetch', fetch), 'https://example.com/a.png')):
            started.clear(), go_on.clear()
            self.srv.app.ledger.recent.clear()
            with self.subTest(url[:20]), wait:
                ask = threading.Thread(target=self.post, args=('/v1/chat/completions',), kwargs=dict(
                    messages=[{'role': 'user', 'content': [{'type': 'image_url', 'image_url': url}]}]))
                ask.start()
                try:
                    self.assertTrue(started.wait(10))
                    self.post('/v1/chat/completions', messages=[{'role': 'user', 'content': 'x'}])
                    self.assertEqual(self.srv.request('GET', '/health')[0], 200)
                    self.assertTrue(ask.is_alive())
                finally:
                    go_on.set()
                    ask.join()


# ---- what the ranks hold -----------------------------------------------------------------------------------------------

class Ranks:
    """The transport to two ranks that do what worker_proto.py says, and note everything that does not fit together."""
    startup_timeout, dead, teardown = 1, None, {}
    started_events = [None, {'info': {'image_tokens': VISION.tokens}}]

    def __init__(self, limit, finish_after=None):
        self.limit, self.finish_after = limit, finish_after
        self.channel, self.lock = ControlSource(None), threading.Lock()
        self.held, self.running, self.headers, self.problems = {}, {}, [], []

    start = open_control = lambda self: None
    log = lambda self, line: None
    wait_barrier = lambda self, timeout: True
    close = lambda self, timeout: [0, 0]
    stop = lambda self, rid: self.finish(rid, 'cancelled')
    send = lambda self, data: self.control_write(request_record(data))          # for PairBackend

    def control_write(self, data):
        with self.lock:
            self.channel.pending += data
            self.channel._parse()
            self.take(*self.channel.requests.popleft())

    def take(self, header, prompt, pixels):
        self.headers.append(header)
        for base in header.get('drop', ()):
            if self.held.pop(base, None) is None:
                self.problems.append(f'drop of {base}, which is not there')
        for base, rows, columns, size in header.get('images', ()):
            if (base in self.held) == bool(size):
                self.problems.append(f'image {base} is there: {base in self.held}, and it came with {size} bytes')
            if size:
                self.held[base] = Grid(rows, columns), pixels[base]
        self.running[header['id']] = needed = {ids[0]: len(ids) for ids in spans(prompt)}
        for base, tokens in {k: v for r in self.running.values() for k, v in r.items()}.items():
            if base not in self.held or self.held[base][0].tokens != tokens:
                self.problems.append(f'image {base} is missing')
        if set(needed) != {base for base, *_ in header.get('images', ())}:
            self.problems.append('the header names other images than the prompt')
        if sum(grid.tokens for grid, _ in self.held.values()) > self.limit:
            self.problems.append('too many images')
        if self.finish_after:
            threading.Timer(self.finish_after(), self.finish, (header['id'],)).start()

    def finish(self, rid, why='eos'):
        with self.lock:
            if self.running.pop(rid, None) is None:
                return
        for event in ({'ev': 'start', 'cached': 0}, {'ev': 'tok', 'ids': [5]}, {'ev': 'done', 'finish': why, 'n': 1}):
            self.on_event(1, dict(event, id=rid))


class Store(unittest.TestCase):
    TOKENS = Grid(39, 39).tokens                        # of every image in SMALL

    def limit(self, count):
        """Room for so many small images."""
        for module in (engine_service, batch_backend, image_input):
            self.enterContext(patch.object(module, 'IMAGE_STORE_TOKENS', count*self.TOKENS))
        return count*self.TOKENS

    def test_a_server_with_little_room(self):
        """Eight clients with eight images, room for five, three requests at a time, some of which end early."""
        ranks, choice = Ranks(self.limit(5), lambda: random.uniform(0, 0.02)), random.Random(1)
        srv = LiveServer(BatchPairBackend(ranks, max_batch=3), max_batch=3)
        jobs = [[choice.sample(range(8), choice.randrange(4)) for _ in range(12)] for _ in range(8)]
        answers = []

        def client(job):
            for i, chosen in enumerate(job):
                content = [text('x'), *(openai(SMALL[j]) for j in chosen)]
                body = {'messages': [{'role': 'user', 'content': content}], 'max_tokens': 5}
                if i % 5 == 4:                          # ends with its first token, and the ranks are told to stop
                    body['stop'] = tokenizer().token_text(5)
                answers.append(srv.request('POST', '/v1/chat/completions', body)[0])
        threads = [threading.Thread(target=client, args=(job,)) for job in jobs]
        try:
            for t in threads:
                t.start()
            for t in threads:
                t.join(60)
        finally:
            srv.close()
        self.assertEqual((ranks.problems, answers), ([], [200]*96))
        sent, dropped, again = [], [], 0
        for header in ranks.headers:
            self.assertNotIn([], (header.get('images'), header.get('drop')))
            dropped += header.get('drop', [])
            sent += [base for base, *_, size in header.get('images', ()) if size]
            again += sum(not size for *_, size in header.get('images', ()))
        self.assertEqual(len(sent), len(ranks.held)+len(dropped))
        self.assertGreater(len(dropped), 5)
        self.assertGreater(again, 5)
        for base, (grid, pixels) in ranks.held.items():
            self.assertEqual(srv.app.ledger.bases[image_input._content(grid, pixels)], base)

    # Now one step after the other.
    def images(self, *which):
        return tuple(NS(base=images.FIRST+1024*i, grid=Grid(39, 39), pixels=scale(SMALL[i])[1]) for i in which)

    def request(self, name, *which, **params):
        chosen = self.images(*which)
        prompt = [0, *(i for image in chosen for i in range(image.base, image.base+image.grid.tokens)), 5]
        return EngineRequest(name, prompt, 5, SamplingParams(temperature=0, **params), images=chosen)

    def run_service(self, ranks, steps, backend=BatchPairBackend, service=BatchEngineService):
        async def until(condition):
            for _ in range(500):
                if condition():
                    return
                await asyncio.sleep(0.01)
            self.fail('nothing happens')

        async def go():
            engine = service(backend(ranks), Metrics())
            await engine.start()
            try:
                await steps(engine, until)
            finally:
                for name in list(ranks.running):
                    ranks.finish(name)
                await engine.shutdown(grace=5)
        asyncio.run(go())
        self.assertEqual(ranks.problems, [])

    def fields(self, header):
        return [(base-images.FIRST)//1024 for base in header.get('drop', ())], \
               [((base-images.FIRST)//1024, size > 0) for base, *_, size in header.get('images', ())]

    def test_the_oldest_goes_first_and_none_in_use(self):
        ranks = Ranks(self.limit(3))

        async def steps(engine, until):
            for name, *which in ('a', 0), ('b', 1), ('c', 2), ('d', 1), ('e', 3), ('f',), ('g', 4, 0), ('h', 2):
                engine.submit(self.request(name, *which))
                await until(lambda: name in ranks.running)
                if name != 'a':                                 # which runs all the time, with image 0
                    ranks.finish(name)
                    await until(lambda: len(engine.active) == 1)
        self.run_service(ranks, steps)
        self.assertEqual([self.fields(h) for h in ranks.headers], [
            ([], [(0, True)]), ([], [(1, True)]), ([], [(2, True)]), ([], [(1, False)]),
            ([2], [(3, True)]),                                 # not 0, which a needs, and not 1, which was used after 2
            ([], []),
            ([1], [(4, True), (0, False)]),
            ([3], [(2, True)])])
        self.assertFalse({'images', 'drop'} & ranks.headers[5].keys())

    def test_a_request_waits_for_room(self):
        ranks = Ranks(self.limit(2))

        async def steps(engine, until):
            engine.submit(self.request('a', 0, 1))
            waits, text_only = engine.submit(self.request('b', 2)), engine.submit(self.request('c'))
            await until(lambda: 'a' in ranks.running)
            await asyncio.sleep(0.05)
            self.assertEqual((list(ranks.running), engine.waiting), (['a'], [waits, text_only]))    # in the order of arrival
            engine.cancel(waits)
            await until(lambda: 'c' in ranks.running)           # at once, not when a ends
            engine.submit(self.request('d', 1, 2))
            await asyncio.sleep(0.05)
            self.assertNotIn('d', ranks.running)
            ranks.finish('a')
            await until(lambda: 'd' in ranks.running)
        self.run_service(ranks, steps)
        self.assertEqual(self.fields(ranks.headers[-1]), ([0], [(1, False), (2, True)]))

    def test_a_request_that_no_message_can_hold(self):
        """Its images are not there afterwards, and the engine goes on."""
        for backend, service in ((BatchPairBackend, BatchEngineService), (PairBackend, engine_service.EngineService)):
            ranks = Ranks(self.limit(2))

            async def steps(engine, until):
                handle = engine.submit(self.request('a', 0, logit_bias=dict.fromkeys(range(9000), 1.5)))
                event = [e async for e in handle.events()][-1]
                self.assertEqual((event.kind, event.data['fatal']), ('error', False))
                self.assertIn('request header too large', event.data['message'])
                self.assertEqual((engine.backend.images.held, engine.backend.healthy), ({}, True))
                for name, *which in ('b', 0), ('c', 0), ('d', 1, 2):
                    engine.submit(self.request(name, *which))
                    await until(lambda: name in ranks.running)
                    ranks.finish(name)
            with self.subTest(backend.__name__):
                self.run_service(ranks, steps, backend, service)
                self.assertEqual([self.fields(h) for h in ranks.headers], [
                    ([], [(0, True)]), ([], [(0, False)]), ([0], [(1, True), (2, True)])])


if __name__ == '__main__':
    unittest.main()
