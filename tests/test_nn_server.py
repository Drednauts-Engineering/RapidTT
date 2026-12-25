"""HTTP to the engine of nn/engine.py, on one rank and on two: the frontend of production, serve_worker with its scheduler, link,
sampler and FIFO, and at the end cards of NumPy arrays (nn_server.py). Every answer must be what its text alone gives."""
import json
import os
import tempfile
import threading
import unittest

from rapidtt.batch_backend import BatchPairBackend
from rapidtt.pair_transport import PairTransport
from tests import other_model
from tests.srv_harness import PYTHON, LiveServer, tokenizer, wait_until
from tests.test_nn_engine import expected

EOS = 1


def server(layout, net, *options, batch=4):
    """layout: as in config/active.json. net: the graph, a class in nn_toy.py."""
    tmp = tempfile.mkdtemp(prefix='rapidtt-nn-')
    tree, fifo = other_model.tree(f'{tmp}/tree'), f'{tmp}/control.fifo'
    path = tree/'config/active.json'
    path.write_text(json.dumps(dict(json.loads(path.read_text()), layout=layout)))
    rank = ['env', '-C', str(tree), PYTHON, '-B', '-m', 'tests.nn_server', '--kv-pool=256k', f'--batch={batch}', *options, '--rank']
    commands = [rank+[str(r)] for r in range(int(layout[0]))]
    commands[-1] += ['--control', fifo]
    env = dict(os.environ, NN_TOY=net, PYTHONPATH=os.pathsep.join([str(other_model.ROOT), os.environ.get('PYTHONPATH', '')]))
    transport = PairTransport(commands, control_path=fifo, log_path=f'{tmp}/engine.log', env=env, startup_timeout=120)
    return LiveServer(BatchPairBackend(transport, max_batch=batch), max_batch=batch), transport


def answer(prompt, n):
    """The text of n tokens, computed from the prompt alone."""
    tokens = list(prompt)
    while len(tokens) < len(prompt)+n and (len(tokens) == len(prompt) or tokens[-1] != EOS):
        tokens.append(expected(tokens, len(tokens)-1))
    return tokenizer().decode([t for t in tokens[len(prompt):] if t != EOS])


class OneRank(unittest.TestCase):
    layout, net = '1x1', 'Toy'

    @classmethod
    def setUpClass(cls):
        cls.srv, cls.transport = server(cls.layout, cls.net, '--dspark')

    @classmethod
    def tearDownClass(cls):
        cls.srv.close()
        log = open(cls.transport.log_path, encoding='utf-8').read()
        assert cls.transport.closed == [0]*int(cls.layout[0]) and cls.transport.teardown['graceful'], log[-5000:]

    def complete(self, prompt, n, **options):
        body = dict(dict(prompt=prompt, max_tokens=n, temperature=0), **options)
        status, _, body = self.srv.request('POST', '/v1/completions', body, timeout=120)
        self.assertEqual(status, 200, body)
        return dict(body['choices'][0], cached=body['usage']['prompt_tokens_details']['cached_tokens'])

    def test_health(self):
        status, _, body = self.srv.request('GET', '/health')
        self.assertEqual((status, body['engine']['batch'], body['engine']['kv_pool_tokens']), (200, 4, 1 << 18))
        self.assertEqual(body['engine']['executor'], 'rapidtt.nn.engine.StepEngine')

    def test_requests_together(self):
        """Short and long prompts, greedy and sampled ones."""
        prompts = [[1000*i+j % 700+100 for j in range(n)] for i, n in enumerate((3, 900, 40, 5000, 130, 1))]
        got = {}

        def go(i, **options):
            got[i, bool(options)] = self.complete(prompts[i], 25+i, **options)
        sampled = dict(temperature=.9, seed=7, logprobs=2, frequency_penalty=.3)
        threads = [threading.Thread(target=go, args=(i,), kwargs=options) for i in range(6) for options in ({}, sampled)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(180)
        for i, prompt in enumerate(prompts):
            with self.subTest(i):
                self.assertEqual(got[i, False]['text'], answer(prompt, 25+i))
                self.assertEqual(got[i, True]['text'], self.complete(prompt, 25+i, **sampled)['text'])
        log = open(self.transport.log_path, encoding='utf-8').read()
        self.assertRegex(log, r'"accepted":[1-9]')

    def test_the_next_turn(self):
        """It is read from shortly before the end of the last prompt on, whatever the answer was."""
        prompt = [7*j % 900+150 for j in range(2000)]
        self.complete(prompt, 20)
        prompt = prompt[:-6]+list(range(600, 800))
        got = self.complete(prompt, 20)
        self.assertEqual(got['text'], answer(prompt, 20))
        self.assertGreaterEqual(got['cached'], 1984)

    def test_a_stop_string_ends_on_all_ranks(self):
        prompt = list(range(300, 400))
        text = answer(prompt, 30)
        got = self.complete(prompt, 2000, stop=[text[10:16]])
        self.assertEqual((got['text'], got['finish_reason']), (text[:text.index(text[10:16])], 'stop'))
        self.assertEqual(self.complete(prompt, 30)['text'], text)

    def test_a_request_that_nobody_waits_for(self):
        import socket
        body = json.dumps(dict(prompt=list(range(200, 500)), max_tokens=100000, temperature=0, ignore_eos=True, stream=True)).encode()
        with socket.create_connection(('127.0.0.1', self.srv.port), timeout=30) as s:
            s.sendall(b'POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n%s' % (len(body), body))
            while b'data: ' not in s.recv(65536):
                pass
        read = lambda: open(self.transport.log_path, encoding='utf-8').read()       # noqa: E731
        self.assertTrue(wait_until(lambda: '"finish":"cancelled"' in read(), 30), read()[-3000:])
        self.assertEqual(self.complete([5, 6, 7], 8)['text'], answer([5, 6, 7], 8))


class OneHost(OneRank):
    layout, net = '1x2', 'Linear'


class TwoRanks(OneRank):
    layout, net = '2x1', 'Linear'


if __name__ == '__main__':
    unittest.main()
