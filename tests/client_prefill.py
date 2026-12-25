"""How long a live server takes to read: from the question to the first token of the answer. It works with every model. Against a live server:

    python3 -m tests.client_prefill --base http://127.0.0.1:8001 --key "$RAPIDTT_API_KEY" [--lengths=500,2000,8000]

1. One person alone asks about texts of 16,000 tokens, one of each kind that tests/texts.py has: English, Japanese, code, the records of tools, and
   words without sense. In a model with experts it depends on the kind how even their work is. All that follows is with the kind that took the longest
   (or --kind).
2. The same person asks about texts of 500, 2,000, 8,000, 16,000, 32,000 and 128,000 tokens, and after each answer something else about the same text.
3. The same while `--talkers` people get long answers. How fast do these go on, and how long does the longest of them stand still?
4. Eight people at once, each with another text of 500 tokens.
5. Somebody asks about 500 tokens while the server reads the longest text of up to 32,000 tokens of somebody else.

Every text is put together of pieces in another order, behind another first line (--seed). So the server finds nothing in its cache but what a chat
always begins with, and in a second question the first one. `read` is the tokens of the prompt that were not in the cache, for each second until the
first token. A length is left out if it would take longer than `--longest` seconds.

One line of JSON for every step. The last one is the summary: {tokens: [seconds to the first token, tokens read a second]}."""
import argparse
from contextlib import contextmanager
import http.client
import json
import os
from pathlib import Path
import random
import sys
import threading
import time
import urllib.parse

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p/'tests/texts.py').exists())))
from tests import texts

QUESTIONS = ['Explain how a refrigerator works, step by step.', 'Write a Python class for a binary search tree, with comments.',
             'Tell the history of the city of Rome.', '日本の四季について、くわしく説明してください。', 'Prove that there are infinitely many prime numbers.',
             'What should somebody know who wants to keep bees?', 'Compare three ways to sort a list.', 'Write a story about a lighthouse.']
FIRST = 'What is the last part of this text about? Answer in one sentence.'
SECOND = 'And what is the first part of it about? Answer in one sentence.'


class Library:
    """The texts of tests/texts.py, in pieces of some thousand characters."""
    def __init__(self, seed):
        self.rng, self.pieces = random.Random(seed), {}
        for kind in texts.KINDS:
            whole = texts.text(kind)
            self.pieces[kind] = [whole[i:i+3000] for i in range(0, len(whole), 3000)]

    def text(self, kind, characters):
        """So many characters or more in a new order. The first line is another one every time. kind: or several, as 'code tools'. One has 140,000 tokens."""
        pieces = [piece for one in kind.split() for piece in self.pieces[one]]
        pieces, parts, size = self.rng.sample(pieces, len(pieces)), [f'Notes {self.rng.getrandbits(64):016x}'], 0
        while size < characters and pieces:
            parts.append(pieces.pop())
            size += len(parts[-1])
        return '\n\n'.join(parts)


class Reply(threading.Thread):
    """An answer as it comes: at[i] is when texts[i] came. answer: all of it but the reasoning. more: other fields of the request."""
    def __init__(self, server, messages, tokens, **more):
        super().__init__(daemon=True)
        self.server, self.messages, self.tokens, self.more = server, messages, tokens, more
        self.at, self.texts, self.usage, self.error, self.gone = [], [], {}, None, False
        self.answer, self.finish, self.blocks = '', None, []
        self.sent = time.monotonic()
        self.start()

    def run(self):
        try:
            c = self.server.connect()
            c.request('POST', '/v1/chat/completions', json.dumps(dict(
                self.server.options, model=self.server.model, messages=self.messages, max_tokens=self.tokens, temperature=0, reasoning_effort='low', stream=True,
                stream_options=dict(include_usage=True), ignore_eos=True) | self.more), self.server.head)
            reply = c.getresponse()
            if reply.status != 200:
                raise RuntimeError(f'{reply.status}: {reply.read()[:500]}')
            for line in reply:
                if self.gone:
                    break
                if line.startswith(b'data: {'):
                    event = json.loads(line[6:])
                    if 'error' in event:            # the answer ends here
                        raise RuntimeError(event['error'])
                    self.usage = event.get('usage') or self.usage
                    for choice in event.get('choices', ()):
                        delta, self.finish = choice.get('delta', {}), choice.get('finish_reason')
                        if ids := choice.get('token_ids'):
                            self.blocks.append((time.monotonic(), ids))
                        self.answer += delta.get('content') or ''
                        if text := (delta.get('reasoning_content') or '')+(delta.get('content') or ''):
                            self.at.append(time.monotonic())
                            self.texts.append(text)
            c.close()                               # before the end: the server has to stop the request
        except Exception as exc:                    # noqa: BLE001 - the main thread says it
            self.error = exc

    def done(self):
        """Wait for the end. Returns what there is to say about the prompt."""
        self.join()
        if self.error or not self.at:
            raise self.error or RuntimeError('an answer without text')
        tokens, first = self.usage['prompt_tokens'], self.at[0]-self.sent
        cached = (self.usage.get('prompt_tokens_details') or {}).get('cached_tokens') or 0
        return dict(tokens=tokens, cached=cached, first=round(first, 3), read=round((tokens-cached)/first))

    def between(self, start, end):
        """(tokens from start to end, the longest time without anything). With return_token_ids even silent tokens after EOS are progress."""
        if self.blocks:
            blocks = [(t, ids) for t, ids in self.blocks if start < t <= end]
            at = [start, *(t for t, _ in blocks), end]
            n = sum(len(ids) for _, ids in blocks)
        else:
            at = [start, *(t for t in self.at if start < t < end), end]
            n = len(self.server.tokens(''.join(x for t, x in zip(self.at, self.texts) if start < t <= end)))
        return n, max(b-a for a, b in zip(at, at[1:]))


class Server:
    def __init__(self, base, key):
        self.url, self.head = urllib.parse.urlsplit(base), {'Authorization': 'Bearer '+key, 'Content-Type': 'application/json'}
        self.options = {}
        self.model = self.ask('GET', '/v1/models')['data'][0]['id']

    def connect(self):
        return http.client.HTTPConnection(self.url.hostname, self.url.port or 80, timeout=900)

    def ask(self, method, path, body=None):
        c = self.connect()
        c.request(method, path, json.dumps(body) if body else None, self.head)
        reply = c.getresponse()
        text = reply.read()
        c.close()
        if reply.status != 200:
            raise RuntimeError(f'{path}: {reply.status}: {text[:500]}')
        return json.loads(text)

    def tokens(self, text):
        return self.ask('POST', '/tokenize', dict(model=self.model, prompt=text, add_special_tokens=False))['tokens'] if text else []

    def question(self, library, kind, tokens, ask=FIRST, hidden=()):
        """A text of about so many tokens, and the question about it. hidden: [(where, sentence)], what somebody has written into the text, from 0 at
        its begin to 1 at its end."""
        ids = self.tokens(library.text(kind, 6*tokens))[:max(1, tokens-24)]
        text = self.ask('POST', '/detokenize', dict(model=self.model, tokens=ids))['prompt']
        for where, sentence in sorted(hidden, reverse=True):
            at = text.rfind('\n', 0, int(where*len(text)))+1
            text = f'{text[:at]}\n{sentence}\n\n{text[at:]}'
        return [dict(role='user', content=text+'\n\n'+ask)]


def say(**what):
    print(json.dumps(what, ensure_ascii=False), flush=True)


def speed(server, talkers, start, end):
    """Tokens a second of all talkers together, and the longest time in ms that one of them stood still."""
    came = [t.between(start, end) for t in talkers]
    return round(sum(n for n, _ in came)/(end-start), 1), round(1e3*max(pause for _, pause in came))


def lengths_of(args, results):
    """The lengths, as long as the last one says that the next one takes no longer than it may."""
    for n in args.lengths:
        if results and n/results[-1]['read'] > args.longest:
            say(left_out=n, seconds=round(n/results[-1]['read']))
            return
        yield n


def alone(server, library, args):
    first, second = [], []
    for n in lengths_of(args, first):
        messages = server.question(library, args.kind, n)
        reply = Reply(server, messages, args.answer)
        first.append(reply.done())
        say(alone=n, **first[-1])
        messages += [dict(role='assistant', content=''.join(reply.texts).strip() or 'I do not know.'), dict(role='user', content=SECOND)]
        second.append(Reply(server, messages, args.answer).done())
        say(second_question=n, **{k: v for k, v in second[-1].items() if k != 'read'})
    return first, second


@contextmanager
def talking(server, people, tokens=100000, **options):
    """So many people get long answers. All of them have begun."""
    talkers = [Reply(server, [dict(role='user', content=QUESTIONS[i % len(QUESTIONS)])], tokens, **options) for i in range(people)]
    try:
        while not all(len(t.blocks or t.at) > 5 for t in talkers):
            if lost := next((t for t in talkers if not t.is_alive()), None):
                raise lost.error or RuntimeError('an answer has ended')
            time.sleep(.005)
        yield talkers
    finally:
        for t in talkers:
            t.gone = True
        for t in talkers:
            t.join(60)


def beside(server, library, args):
    """The same while others get long answers."""
    found = []
    with talking(server, args.talkers) as talkers:
        for n in lengths_of(args, found):
            messages = server.question(library, args.kind, n)
            calm = time.monotonic()
            time.sleep(args.calm)
            reply = Reply(server, messages, args.answer)
            found.append(reply.done())
            if not all(t.is_alive() for t in talkers):
                raise RuntimeError('an answer has ended')
            (before, _), (while_read, pause) = speed(server, talkers, calm, reply.sent), speed(server, talkers, reply.sent, reply.at[0])
            found[-1].update(talkers_before=before, talkers=while_read, longest_pause_ms=pause)
            say(beside=n, **found[-1])
    return found


def main():
    p = argparse.ArgumentParser(description=__doc__.partition('\n\n')[0])
    p.add_argument('--base', default=os.environ.get('RAPIDTT_SERVE_URL', 'http://127.0.0.1:8001'))
    p.add_argument('--key', default=os.environ.get('RAPIDTT_SERVE_KEY', ''))
    p.add_argument('--lengths', type=lambda s: sorted(map(int, s.split(','))), default=[500, 2000, 8000, 16000, 32000, 128000])
    p.add_argument('--kind', choices=texts.KINDS, help='instead of the one that takes the longest')
    p.add_argument('--kinds-length', type=int, default=16000, help='tokens of the texts of all kinds')
    p.add_argument('--talkers', type=int, default=4)
    p.add_argument('--together', type=int, default=8)
    p.add_argument('--answer', type=int, default=16, help='tokens of an answer')
    p.add_argument('--calm', type=float, default=3., help='seconds between two texts, for the speed of the talkers')
    p.add_argument('--longest', type=float, default=100.)
    p.add_argument('--seed', type=int, default=int(time.time()))
    args = p.parse_args()
    server, library, summary = Server(args.base, args.key), Library(args.seed), {}
    say(model=server.model, seed=args.seed, pieces={kind: len(p) for kind, p in library.pieces.items()})
    Reply(server, server.question(library, 'english', 100), 4).done()

    def note(name, results):
        summary[name] = {r['tokens']: [r['first'], r['read']] for r in results}
    if not args.kind:
        kinds = {}
        for kind in library.pieces:
            kinds[kind] = Reply(server, server.question(library, kind, args.kinds_length), args.answer).done()
            say(kind=kind, **kinds[kind])
        args.kind = min(kinds, key=lambda kind: kinds[kind]['read'])
        summary['kinds'] = {kind: [r['tokens'], r['first'], r['read']] for kind, r in kinds.items()}
    summary['kind'] = args.kind
    first, second = alone(server, library, args)
    note('alone', first)
    summary['second_question'] = {r['tokens']: r['first'] for r in second}
    if args.talkers:
        found = beside(server, library, args)
        note('beside', found)
        summary['talkers'] = {r['tokens']: [r['talkers_before'], r['talkers'], r['longest_pause_ms']] for r in found}
    if args.together:
        questions = [server.question(library, args.kind, 500) for _ in range(args.together)]
        replies = [Reply(server, q, args.answer) for q in questions]
        results = [r.done() for r in replies]
        waits = sorted(r['first'] for r in results)
        read = round(sum(r['tokens']-r['cached'] for r in results)/waits[-1])
        say(together=args.together, first=waits, read=read)
        summary['together'] = dict(people=args.together, first=[waits[0], waits[len(waits)//2], waits[-1]], read=read)
    if long := next((r for n, r in reversed([*zip(args.lengths, first)]) if n <= 32000), None):
        questions = [server.question(library, args.kind, n) for n in (long['tokens'], 500)]
        book = Reply(server, questions[0], args.answer)
        time.sleep(long['first']/4)
        short, book = Reply(server, questions[1], args.answer).done(), book.done()
        say(behind=book['tokens'], short_first=short['first'], long_first=book['first'], long_alone=long['first'])
        summary['behind'] = {book['tokens']: [short['first'], book['first']]}
    engine = server.ask('GET', '/health').get('engine', {})
    say(engine={k: v for k, v in engine.items() if k in ('step_to_step_ms', 'programs_made', 'preemptions', 'reading', 'kv_pool_tokens', 'pages_used')})
    say(summary=dict(model=server.model, **summary))


if __name__ == '__main__':
    sys.exit(main())
