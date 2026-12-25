"""How many tokens a second a live server gives to one person, and to two, four and eight at once. It works with every model. Against a live server:

    python3 -m tests.client_speed --base http://127.0.0.1:8001 --key "$RAPIDTT_API_KEY" [--sampled]

There are eight kinds of texts, and every number of people gets all of them: one person one after the other, two people two at a time. When all
answers of such a round have begun, the clock runs for `--seconds`. Then these people leave, and the next ones come. So reading the prompts does not
count, and nobody is alone while it counts. The texts of that time are counted in tokens by the server (/tokenize).

One line of JSON for each round and one for each number of people. The last line is the summary: {people: tokens a second, all together}. drafts: how
many tokens the draft model has proposed for these people in the whole round, and how many of them were right. Greedy, or with --sampled as the model
wants it by default."""
import argparse
import http.client
import json
import os
import re
import sys
import threading
import time
import urllib.parse

TOWN = """The town of Vikholm had one bank for ninety years. It stood between the fish market and the church, and its door was so heavy that children \
were sent to the back. In 1931 the fishermen could not pay for their boats, and the bank could not pay the fishermen. Ingrid Solheim, who kept the \
ledger, wrote every debt on a card and pinned the cards to the wall of the net loft, where anybody could read them. People came at night to look for \
their own names. In the spring they began to trade: a repaired engine for a winter of firewood, two lambs for a share in a boat. When the bank opened \
again in 1933, 412 of the 520 cards had gone, and not one krone had moved. Economists from the capital came to study the wall. They asked who had \
guaranteed the trades. Nobody had. They asked what had happened to those who cheated. There had been three, she said, and all three had asked for their \
card back. The loft is a museum now. Visitors like the photographs best, but the cards are still there, behind glass, in the order in which they were \
taken down."""
TEXTS = {
    'code': 'Write a Python module with a class LRUCache that has a maximum size and a time to live for every entry and is safe to use from several '
            'threads. With type hints, docstrings, and tests with unittest.',
    'mathematics': 'Find all pairs of positive integers (a, b) for which a^2 + b^2 is divisible by a*b + 1, with a <= b <= 100, and prove that the '
                   'quotient is always a perfect square.',
    'Japanese': '冷蔵庫が中を冷やす仕組みを、高校生に分かるように、2,000字くらいの文章で説明してください。見出しや箇条書きは使わないでください。',
    'English': 'Explain to a curious adult why the sky is blue, why sunsets are red and why clouds are white. About 1,000 words of plain prose.',
    'JSON': 'Make up 30 employees of a company that builds bicycles. Answer with a JSON array only. Every element has the fields id, name, email, '
            'department, title, hired (a date), salary (a number), skills (three strings) and address (street, city, zip and country).',
    'translation': 'Translate this text into Japanese, and then into French and Spanish. Answer with the translations only.\n\n'+TOWN,
    'summary': '次の文章を、日本語の箇条書き20個で、くわしくまとめてください。\n\n'+TOWN,
    'conversation': '週末に、京都へ1泊2日で行きます。寺と庭が好きで、人混みは苦手です。雨の日の代わりの案と、移動の時間、費用の目安も入れて、くわしい計画を作ってください。'}


class Answer(threading.Thread):
    """The answer to a question, as it comes: at[i] is when texts[i] came."""
    def __init__(self, server, question):
        super().__init__(daemon=True)
        self.server, self.question, self.at, self.texts, self.error, self.gone = server, question, [], [], None, False
        self.sent = time.monotonic()
        self.start()

    def run(self):
        try:
            c = self.server.connect()
            c.request('POST', '/v1/chat/completions', json.dumps(dict(self.server.options, model=self.server.model, messages=[dict(role='user', content=self.question)],
                                                                      max_tokens=8192, reasoning_effort='low', stream=True)), self.server.head)
            reply = c.getresponse()
            if reply.status != 200:
                raise RuntimeError(f'{reply.status}: {reply.read()[:500]}')
            for line in reply:
                if self.gone:
                    break
                if line.startswith(b'data: {'):
                    event = json.loads(line[6:])
                    if 'error' in event:                # the answer ends here
                        raise RuntimeError(event['error'])
                    for choice in event.get('choices', ()):
                        delta = choice.get('delta', {})
                        if text := (delta.get('reasoning_content') or '')+(delta.get('content') or ''):
                            self.texts.append(text)
                            self.at.append(time.monotonic())
            c.close()                                   # before the end: the server stops the request
        except Exception as exc:                        # noqa: BLE001 - the main thread says it
            self.error = exc


class Server:
    def __init__(self, base, key, sampled):
        self.url, self.head = urllib.parse.urlsplit(base), {'Authorization': 'Bearer '+key, 'Content-Type': 'application/json'}
        self.options = {} if sampled else dict(temperature=0)
        self.model = self.ask('GET', '/v1/models')['data'][0]['id']

    def connect(self):
        return http.client.HTTPConnection(self.url.hostname, self.url.port or 80, timeout=600)

    def ask(self, method, path, body=None):
        c = self.connect()
        c.request(method, path, json.dumps(body) if body else None, self.head)
        reply = c.getresponse()
        text = reply.read()
        c.close()
        if reply.status != 200:
            raise RuntimeError(f'{path}: {reply.status}: {text[:500]}')
        return json.loads(text)

    def drafts(self):
        """[proposed, right] since the server has started. A request is counted when it ends."""
        c = self.connect()
        c.request('GET', '/metrics', headers=self.head)
        said = dict(re.findall(r'^\w+:spec_draft_(proposed|accepted)_tokens_total(?:{[^}]*})? (\S+)', c.getresponse().read().decode(), re.M))
        c.close()
        return [int(float(said.get(name, 0))) for name in ('proposed', 'accepted')]

    def tokens(self, text):
        return self.ask('POST', '/tokenize', dict(model=self.model, prompt=text, add_special_tokens=False))['count'] if text else 0


def turn(server, names, seconds, answers=None, texts=TEXTS, wait=float('inf')):
    """These people at the same time. Returns the tokens of each, and the seconds in which they came: fewer, if an answer has ended before.
    answers: a list that gets the Answer of each. texts: {name: what it asks}. wait: seconds until all of them must have got something."""
    answers, begin = [] if answers is None else answers, time.monotonic()
    answers += [Answer(server, texts[name]) for name in names]
    while not all(len(a.at) > 1 for a in answers):
        if lost := next((a for a in answers if a.error or not a.is_alive() and len(a.at) < 2), None):
            raise RuntimeError(f'no answer: {lost.error}')
        if time.monotonic() > begin+wait:
            raise TimeoutError(f'nothing for {", ".join(name for name, a in zip(names, answers) if len(a.at) < 2)} in {wait:.0f} s')
        time.sleep(.002)
    start = max(a.at[1] for a in answers)
    while all(a.is_alive() for a in answers) and time.monotonic() < start+seconds:
        time.sleep(.002)
    end = min([start+seconds, *(a.at[-1] for a in answers if not a.is_alive())])
    for a in answers:
        a.gone = True
    for a in answers:
        a.join(60)
    return [server.tokens(''.join(text for at, text in zip(a.at, a.texts) if start < at <= end)) for a in answers], end-start


def main():
    p = argparse.ArgumentParser(description=__doc__.partition('\n\n')[0])
    p.add_argument('--base', default=os.environ.get('RAPIDTT_SERVE_URL', 'http://127.0.0.1:8001'))
    p.add_argument('--key', default=os.environ.get('RAPIDTT_SERVE_KEY', ''))
    p.add_argument('--people', type=int, nargs='+', default=[1, 2, 4, 8])
    p.add_argument('--seconds', type=float, default=5.)
    p.add_argument('--sampled', action='store_true')
    args = p.parse_args()
    server, names, speeds = Server(args.base, args.key, args.sampled), list(TEXTS), {}
    turn(server, names[:1], 1)
    before = server.drafts()
    for people in args.people:
        count = spent = 0
        for i in range(0, len(names), people):
            some = names[i:i+people]
            tokens, seconds = turn(server, some, args.seconds)
            count, spent, now = count+sum(tokens), spent+seconds, server.drafts()
            drafts, before = [b-a for a, b in zip(before, now)], now
            print(json.dumps(dict(people=people, texts=dict(zip(some, (round(n/seconds, 1) for n in tokens))), all=round(sum(tokens)/seconds, 1),
                                  seconds=round(seconds, 2), drafts=drafts), ensure_ascii=False), flush=True)
        speeds[people] = round(count/spent, 1)
        print(json.dumps(dict(people=people, all=speeds[people], each=round(speeds[people]/people, 1))), flush=True)
    print(json.dumps(dict(summary=dict(model=server.model, sampled=args.sampled, tokens_a_second=speeds))), flush=True)


if __name__ == '__main__':
    sys.exit(main())
