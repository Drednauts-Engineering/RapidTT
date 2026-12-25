"""Images from an HTTP client to the tokens: the server, its two rank processes with the toy engine, and nothing in between
replaced. The tokens must be those that the rows of the prompt give one after the other (test_image_flow.reference)."""
from concurrent.futures import ThreadPoolExecutor
import unittest

from rapidtt.batch_backend import BatchPairBackend
from rapidtt.v41.prefill import PANEL
from tests.srv_harness import LiveServer, toy_ranks
from tests.test_image_flow import reference
from tests.test_srv_image_input import file, picture
from tests.test_srv_images import anthropic, openai, text

CAT, DOG, MAP = (file(picture(*size, seed=i)) for i, size in enumerate(((640, 480), (1200, 900), (300, 800))))


class ConversationTest(unittest.TestCase):
    def setUp(self):
        ranks = toy_ranks('--toy-no-eos', '--batch', '3', '--kv-pool', '128k', '--chunked-prefill', delay=0.001)
        self.srv = LiveServer(BatchPairBackend(ranks, max_batch=3), max_batch=3)
        self.addCleanup(self.srv.close)
        self.requests, self.events = {}, []
        submit, on_event = self.srv.app.service.submit, ranks.on_event

        def record(request, *args, **kw):
            self.requests[request.id] = request
            return submit(request, *args, **kw)

        def watch(rank, event):
            self.events.append(event)
            on_event(rank, event)
        self.srv.app.service.submit, ranks.on_event = record, watch

    def ask(self, path, **body):
        status, _, answer = self.srv.request('POST', path, {'temperature': 0, 'max_tokens': 12, **body})
        self.assertEqual(status, 200, answer)
        return answer

    def check(self, count):
        """Every request so far got what its rows give."""
        self.assertEqual(len(self.requests), count)
        for name, request in self.requests.items():
            got = [t for e in self.events if e['ev'] == 'tok' and e['id'] == name for t in e['ids']]
            self.assertEqual(got, reference(request.prompt, 12, *request.images))

    def test_turns(self):
        messages = [{'role': 'user', 'content': [text('What is this?'), openai(CAT)]}]
        first = self.ask('/v1/chat/completions', messages=messages)
        messages += [{'role': 'assistant', 'content': first['choices'][0]['message']['content'] or 'x'},
                     {'role': 'user', 'content': [openai(DOG), text('And this?'), openai(CAT)]}]
        self.ask('/v1/chat/completions', messages=messages)
        self.ask('/v1/chat/completions', messages=messages)
        self.ask('/v1/messages', messages=[{'role': 'user', 'content': [anthropic(MAP), text('Where is that?'), anthropic(DOG)]}])
        self.check(4)
        _, _, again, _ = (e for e in self.events if e['ev'] == 'done')
        self.assertGreater(again['cached'], again['prompt']-PANEL)      # the same prompt as before

    def test_many_at_once(self):
        def one(i):
            images = [openai((CAT, DOG, MAP)[(i+j) % 3]) for j in range(i % 3+1)]
            self.ask('/v1/chat/completions', messages=[{'role': 'user', 'content': [text(f'{i}: '+'word '*(i*37 % 200)), *images]}])
        with ThreadPoolExecutor(6) as pool:
            list(pool.map(one, range(18)))
        self.check(18)


if __name__ == '__main__':
    unittest.main()
