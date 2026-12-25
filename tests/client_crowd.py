"""Several people at once on a live server: how long each of them waits for the first token, and whether those whose answers are under way go
on while the long prompt of another one is read. It works with every model. Against a live server:

    python3 -m tests.client_crowd --base http://127.0.0.1:8001 --key "$RAPIDTT_API_KEY" [--tokens=4000]

`--talkers` people get long answers. When all of them have begun, somebody comes with a prompt of about `--tokens` tokens that the server has
not seen, and a second later somebody with a short question. At the end the answers are asked for again, one after the other.

One line of JSON for each step. The exit status is 1 if an answer that was under way stood still for more than `--pause` seconds, or got less than
an eighth of its speed, while the prompt was read. What it says is measured where the client is; the texts come in events of one or more
tokens, so speeds are in characters. `engine` is what the engine itself has measured, if it does: how long people wait from step to step, and
how many programs it had to make for them after the start."""
import argparse
import http.client
import json
import os
import sys
import threading
import time
import urllib.parse

QUESTIONS = ['Explain how a refrigerator works, step by step.', 'Write a Python class for a binary search tree, with comments.',
             'Tell the history of the city of Rome.', '日本の四季について、くわしく説明してください。', 'Prove that there are infinitely many prime numbers.',
             'What should somebody know who wants to keep bees?', 'Compare three ways to sort a list.', 'Write a story about a lighthouse.']


def long_prompt(tokens, seed):
    """About so many tokens. Every line is another one, and with another seed all of them are."""
    lines = [f'{i}. On day {(seed*7919+i*104729) % 9973} the ship number {(seed*31+i*17) % 997} brought {(seed+i*i) % 89} crates of tea and '
             f'{(seed*3+i) % 57} letters to the harbour.' for i in range(1, tokens//32+1)]
    return 'Here is the log of a harbour master.\n'+'\n'.join(lines)+'\nHow many crates came on the last day of the log? Answer in one sentence.'


class Stream(threading.Thread):
    """A request whose answer comes in events. at: when each came, texts: what it brought."""
    def __init__(self, client, text, tokens):
        super().__init__(daemon=True)
        self.client, self.text, self.tokens, self.at, self.texts, self.error, self.gone = client, text, tokens, [], [], None, False
        self.sent = time.monotonic()
        self.start()

    def run(self):
        try:
            c = self.client.connect()
            body = dict(model=self.client.model, messages=[dict(role='user', content=self.text)], max_tokens=self.tokens, temperature=0, stream=True,
                        ignore_eos=True)
            c.request('POST', '/v1/chat/completions', json.dumps(body), self.client.head)
            reply = c.getresponse()
            if reply.status != 200:
                raise RuntimeError(f'{reply.status}: {reply.read()[:500]}')
            for line in reply:
                if self.gone:
                    break
                if line.startswith(b'data: {'):
                    for choice in json.loads(line[6:]).get('choices', ()):
                        delta = choice.get('delta', {})
                        if text := (delta.get('reasoning_content') or '')+(delta.get('content') or ''):
                            self.at.append(time.monotonic())
                            self.texts.append(text)
            c.close()                               # before the end: the server has to stop the request
        except Exception as exc:                    # noqa: BLE001 - the main thread says it
            self.error = exc

    @property
    def first(self):
        return self.at[0]-self.sent if self.at else None

    def leave(self):
        self.gone = True

    def between(self, start, end):
        """(the pauses in seconds, characters in a second) from start to end."""
        at = [start, *(t for t in self.at if start < t < end), end]
        return sorted(b-a for a, b in zip(at, at[1:])), sum(len(x) for t, x in zip(self.at, self.texts) if start < t < end)/(end-start)


class Client:
    def __init__(self, base, key):
        self.url, self.head = urllib.parse.urlsplit(base), {'Authorization': 'Bearer '+key, 'Content-Type': 'application/json'}
        c = self.connect()
        c.request('GET', '/v1/models', headers=self.head)
        self.model = json.loads(c.getresponse().read())['data'][0]['id']
        c.close()

    def connect(self):
        return http.client.HTTPConnection(self.url.hostname, self.url.port or 80, timeout=600)


    def health(self):
        c = self.connect()
        c.request('GET', '/health', headers=self.head)
        return json.loads(c.getresponse().read()).get('engine', {})


def say(**what):
    print(json.dumps(what, ensure_ascii=False), flush=True)


def ms(pauses):
    """The median, 99 of 100, and the longest."""
    return [round(1e3*pauses[min(len(pauses)-1, int(part*len(pauses)))], 1) for part in (.5, .99, 1)]


def wait(there, streams, seconds=300):
    end = time.monotonic()+seconds
    while not there():
        for s in streams:
            if s.error:
                raise s.error
        if time.monotonic() > end:
            raise TimeoutError(f'nothing for {seconds} s')
        time.sleep(.005)


def main():
    p = argparse.ArgumentParser(description=__doc__.partition('\n\n')[0])
    p.add_argument('--base', default=os.environ.get('RAPIDTT_SERVE_URL', 'http://127.0.0.1:8001'))
    p.add_argument('--key', default=os.environ.get('RAPIDTT_SERVE_KEY', ''))
    p.add_argument('--talkers', type=int, default=4)
    p.add_argument('--tokens', type=int, default=4000)
    p.add_argument('--pause', type=float, default=1.)
    args = p.parse_args()
    client, begin = Client(args.base, args.key), time.monotonic()

    def alone(text, tokens):
        s = Stream(client, text, tokens)
        s.join()
        if s.error:
            raise s.error
        return s
    short, long = 'What is the capital of France? Answer in one word.', long_prompt(args.tokens, 1)
    alone(short, 8)
    first = {'short': alone(short+' Think of a map first.', 8).first, 'long': alone(long_prompt(args.tokens, 2), 8).first}
    say(alone={name: round(s, 3) for name, s in first.items()})

    talkers = [Stream(client, QUESTIONS[i % len(QUESTIONS)], 20000) for i in range(args.talkers)]
    wait(lambda: all(len(s.at) > 5 for s in talkers), talkers)
    say(talkers=args.talkers, first=[round(s.first, 3) for s in talkers])
    calm = time.monotonic()
    time.sleep(3)
    came = time.monotonic()
    before = [s.between(calm, came) for s in talkers]
    reader = Stream(client, long, 16)
    time.sleep(1)
    asker = Stream(client, short+' It is a large city.', 16)
    wait(lambda: reader.at, [*talkers, reader, asker])
    read = reader.at[0]
    during = [s.between(came, read) for s in talkers]
    wait(lambda: not asker.is_alive() and not reader.is_alive(), [*talkers, reader, asker])
    for s in talkers:
        s.leave()
    for s in talkers:
        s.join(60)

    say(reading=round(read-came, 2), short_first=round(asker.first, 3))
    for i, ((pauses, speed), (pauses_, speed_)) in enumerate(zip(before, during)):
        say(talker=i, pauses_ms=dict(before=ms(pauses), while_read=ms(pauses_)), characters_per_s=dict(before=round(speed, 1), while_read=round(speed_, 1)))
    engine = client.health()
    say(engine={name: engine[name] for name in ('step_to_step_ms', 'programs_made', 'preemptions', 'kv_offload') if name in engine})
    # The server has forgotten nobody, and nobody has got the words of another one.
    same = {}
    for name, s in (*((f'talker {i}', s) for i, s in enumerate(talkers)), ('long', reader), ('short', asker)):
        again, text = alone(s.text, 16 if s in (reader, asker) else 100), ''.join(s.texts)
        n = min(len(text), len(''.join(again.texts)))
        same[name] = ''.join(again.texts)[:n] == text[:n] and n > 0
    say(same_as_alone=same)
    pause, share = max(p[-1] for p, _ in during), min(b[1]/max(a[1], 1e-9) for a, b in zip(before, during))
    good = pause < args.pause and share > 1/8
    say(summary=dict(good=good, pauses_ms=dict(before=ms(sorted(t for p, _ in before for t in p)), while_read=ms(sorted(t for p, _ in during for t in p))),
                     speed_while_read=round(share, 2), first_ms=dict(alone=round(1e3*first['short']), while_read=round(1e3*asker.first)),
                     long_ms=dict(alone=round(1e3*first['long']), with_others=round(1e3*reader.first)), programs_made=engine.get('programs_made'),
                     same=sum(same.values()), of=len(same), seconds=round(time.monotonic()-begin, 1)))
    return not good


if __name__ == '__main__':
    sys.exit(main())
