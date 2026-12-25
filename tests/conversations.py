"""Random conversations and replies for the tests of rapidtt/formats, and what a parser makes of a reply.

The same seed gives the same conversations with any Python. So tests/formats_official.py can compare them with the official code of
the models, and tests/test_srv_formats.py, where that code is missing, with digests of what it made (tests/fixtures/formats.json).
"""
import copy
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import random

import numpy as np

from rapidtt.formats import request

FIXTURE = Path(__file__).resolve().parent/'fixtures'/'formats.json'
DATE = '2026-12-23'
TEXTS = ['Hello', '東京の天気は？', 'a\n\nb', '  spaces  ', 'x\n', '\n', '', '🙂👍🏽 emoji', '<think>not real</think>', '<|im_end|> <|eot|></s>[INST]',
         '<tool_call>\n<function=f>\n</function>\n</tool_call>', 'def f(x):\n    return x + 1\n', '123456789 0.5 1e5 1234567', '“quotes” ’s ‘t’',
         "it's HE'LL we'Ve", 'line1\r\nline2\ttab', 'ｆｕｌｌ ｗｉｄｔｈ', 'long '*40, '<atem:invoke name="x">', '{"a": 1}', '[1, 2', 'null', 'true', '5',
         '</atem:parameter>', '\n</parameter>\n', '[TOOL_CALLS]f[ARGS]{}', '<|image_pad|><image>', 'to=self', ' to=user', 'Reasoning effort: 5',
         'Reasoning strength: 9', 'a<', '|x|', '&amp; <b> "q" \'s\'', 'ñandú Ünïcödé', '\u200b\u00a0\u3000', 'é', '𝔘𝔫𝔦', '한국어 텍스트']
TOOLS = [
    {'name': 'get_weather', 'description': 'Get the weather.', 'parameters': {'type': 'object', 'required': ['city'], 'properties': {
        'city': {'type': 'string'}, 'days': {'type': 'integer'}, 'metric': {'type': 'boolean'}}}},
    {'name': 'shell', 'description': '', 'parameters': {'type': 'object', 'additionalProperties': False, 'properties': {
        'command': {'type': 'array', 'items': {'type': 'string'}}, 'workdir': {'type': 'string'}, 'timeout': {'type': 'number'}}}},
    {'name': 'write_file', 'parameters': {'type': 'object', 'properties': {'path': {'type': 'string'}, 'text': {'type': 'string'},
                                                                          'options': {'type': 'object'}}}},
    {'name': 'noargs'}, {'name': 'mcp__server__ping-1', 'description': '日本語の "説明" <|eot|>', 'parameters': {}, 'strict': True}]


@dataclass(frozen=True)
class Format:
    """What the official code of a model takes."""
    model: str                                              # one that has the format
    efforts: tuple
    markup: tuple = ()                                      # that ends a value or starts a call also where it is quoted
    schema: bool = False                                    # the prompt has a place for the schema of the answer
    preserve: bool = False                                  # there is a switch for the reasoning of earlier turns
    kwargs: dict = field(default_factory=dict)              # to have the same prompt every day
    system_after: tuple = ('user', 'tool')                  # the roles after which another system message can come
    empty: bool = True                                      # a turn of the assistant can have nothing in it, or only white space


FORMATS = {
    'glimmer': Format('muse-glimmer-1.5', ('low', 'medium', 'high', 'xhigh'), ('<atem:', '</atem:'), schema=True, kwargs={'current_date': DATE}),
    'qwen4': Format('qwen4-35b-a3b', ('low', 'high', 'xhigh', 'off'), ('<function=', '</function>', '<parameter=', '</parameter>'), preserve=True),
    'mistral5': Format('mistral-5-nano', ('low', 'high', 'max'), schema=True, system_after=('user',), empty=False)}
SCHEMA = {'type': 'object', 'properties': {'b': {'type': 'string', 'default': None}, 'a': {'type': 'integer'}}}


class Conversations:
    """Random conversations as OpenAI requests have them."""

    def __init__(self, seed, form):
        self.r, self.calls, self.form = random.Random(seed), 0, form

    def text(self):
        r = self.r
        return r.choice(TEXTS) if r.random() < .75 else r.choice(('', ' ', '\n')).join(r.choice(TEXTS) for _ in range(r.randint(2, 5)))

    def value(self, schema, deep=0):
        r, kind = self.r, schema.get('type')
        if kind == 'string':
            return self.text()
        if kind == 'integer':
            return r.choice((0, -3, 7, 10**12))
        if kind == 'number':
            return r.choice((0.5, 3, -2.25, 1e-07))
        if kind == 'boolean':
            return r.random() < .5
        if kind == 'array':
            return [self.value(schema.get('items', {'type': 'string'}), deep+1) for _ in range(r.randint(0, 3))]
        return {self.text()[:9] or 'k': self.value({'type': r.choice(('string', 'integer', 'boolean', *(('object', 'array') if deep < 2 else ())))}, deep+1)
                for _ in range(r.randint(0, 3))}

    def arguments(self, tool):
        schema = tool.get('parameters') or {}
        return {k: self.value(s) for k, s in schema.get('properties', {}).items() if k in schema.get('required', ()) or self.r.random() < .5}

    def content(self, images):
        r = self.r
        if r.random() < .5:
            return self.text()
        return [{'type': 'image_url', 'image_url': {'url': 'data:,'}} if images and r.random() < .3 else {'type': 'text', 'text': self.text()}
                for _ in range(r.randint(1, 4))]

    def assistant(self, tools, calls):
        r, out = self.r, {'role': 'assistant'}
        if r.random() < .7:
            out['reasoning_content'] = self.text()
        text = self.text()
        if calls and r.random() < .5:
            text = None
        if not self.form.empty and not (text or '').strip():
            text = None if calls else 'Yes'
        out['content'] = text
        if calls:
            out['tool_calls'] = []
            for _ in range(r.randint(1, 3)):
                self.calls += 1
                tool = r.choice(tools)
                out['tool_calls'].append({'id': f'call_{self.calls}', 'type': 'function', 'function': {
                    'name': tool['name'], 'arguments': json.dumps(self.arguments(tool), ensure_ascii=False)}})
        return out

    def messages(self, tools, images):
        r, out = self.r, []
        system = lambda: {'role': 'system' if r.random() < .7 else 'developer', 'content': self.content(False)}
        out += [system() for _ in range(r.choice((0, 0, 1, 1, 1, 2)))]
        for turn in range(r.randint(1, 4)):
            out += [{'role': 'user', 'content': self.content(images)} for _ in range(r.choice((1, 1, 1, 2)))]
            if r.random() < .15 and 'user' in self.form.system_after:
                out.append(system())
            for _ in range(r.randint(0, 3) if tools else 0):
                out.append(self.assistant(tools, True))
                results = [{'role': 'tool', 'tool_call_id': c['id'], 'content': self.content(images)} for c in out[-1]['tool_calls']]
                if r.random() < .3:
                    r.shuffle(results)
                out += results
                if r.random() < .1 and 'tool' in self.form.system_after:
                    out.append(system())
            if turn < 3 and r.random() < .7:
                out.append(self.assistant(tools, False))
        while out[-1]['role'] == 'assistant':
            out.pop()
        return out

    def request(self):
        tools = self.r.sample(TOOLS, self.r.randint(1, len(TOOLS))) if self.r.random() < .6 else None
        return self.messages(tools, self.r.random() < .5), tools and [{'type': 'function', 'function': copy.deepcopy(t)} for t in tools]


@dataclass
class Case:
    messages: list
    tools: list | None
    effort: str | None
    schema: dict | None
    kwargs: dict
    extend: bool                                            # the reply goes on with the last message


def cases(form, seed, count):
    made = Conversations(seed, form)
    r = made.r
    for _ in range(count):
        messages, tools = made.request()
        case = Case(messages, tools, r.choice((None, *form.efforts)), SCHEMA if form.schema and r.random() < .1 else None,
                    {'preserve_thinking': r.random() < .5} if form.preserve else {}, r.random() < .15)
        if case.extend:
            messages.append({'role': 'assistant', 'content': made.text().strip() or 'So',
                             **({'reasoning_content': made.text()} if r.random() < .5 else {})})
        yield case


def render(tok, form, messages, tools=None, effort=None, schema=None, kwargs={}, extend=False, **options):
    return tok.render_chat(messages, tools=request.tools_from_request(tools), reasoning_effort=effort, response_format=schema,
                           continue_final_message=extend, template_kwargs={**kwargs, **form.kwargs}, **options)


def digest(ids):
    return hashlib.sha256(np.asarray(ids, '<i4').tobytes()).hexdigest()[:12]


# ---- replies ---------------------------------------------------------------------------------------------------------------

def broken(tok, made, ids):
    """The reply cut off somewhere, and two others with pieces missing, twice, or out of place."""
    r = made.r
    yield ids[:r.randrange(len(ids)+1)]
    for _ in range(2):
        ids = list(ids)
        for _ in range(r.randint(1, 3)):
            at = r.randrange(len(ids)+1)
            ids[at:at+r.choice((0, 1, 1, 3))] = r.choice(([], ids[at:at+4], tok.encode(made.text()), [r.choice(list(tok.marks))]))
        yield ids


class Text(str):
    """Arguments that are no JSON."""


def loaded(arguments):
    try:
        return json.loads(arguments)
    except ValueError:
        return Text(arguments)


def read(tok, prompt, ids, cuts=None):
    """What the parser of a prompt makes of a reply: its deltas, joined where they go on, and its result. ``cuts``: a Random that
    chooses how many tokens, and then how many characters, come at a time. None: all at once."""
    detok, parser, deltas = tok.reply_detokenizer(), prompt.parser(), []
    at = 0
    while at < len(ids):
        n = len(ids) if cuts is None else cuts.choice((1, 1, 1, 2, 3, 8, 40))
        text = detok.push(ids[at:at+n])
        at += n
        while text:
            n = len(text) if cuts is None or cuts.random() < .7 else cuts.randint(1, len(text))
            deltas += parser.feed(text[:n])
            text = text[n:]
    deltas += parser.feed(detok.flush())
    deltas += parser.finish()
    joined = []
    for d in deltas:
        if joined and d.kind != 'tool_start' and [d.kind, d.index] == joined[-1][:2]:
            joined[-1][2] += d.text
        else:
            joined.append([d.kind, d.index, d.text, d.name])
    result = parser.result()
    calls = [(c['function']['name'], loaded(c['function']['arguments'])) for c in result['tool_calls']]
    return joined, (result['reasoning_content'] or '', result['content'] or '', calls), parser.malformed
