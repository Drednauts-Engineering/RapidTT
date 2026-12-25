"""The conversation format of Mistral 5: version 15 of Mistral's own tokenizer files.

Every part of a conversation stands between control tokens. Tools and settings come before the first message of a user:

    <s>[SYSTEM_PROMPT]TEXT[/SYSTEM_PROMPT]
    [AVAILABLE_TOOLS][{"type": "function", ...}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]
    [INST]TEXT[/INST]
    [THINK]REASONING[/THINK]TEXT[TOOL_CALLS]get_weather[ARGS]{"city": "Tokyo"}</s>
    [TOOL_RESULTS]TEXT[/TOOL_RESULTS]

without the line ends. The prompt is what mistral_common makes of the same request, and nothing marks the turn of the assistant:
the model starts with [THINK], or answers at once. There is no setting for no reasoning. A client that wants none gets the lowest
effort, and does not see what the model reasons.
"""
from __future__ import annotations

import base64
import itertools
import json
import re
import unicodedata

from . import tokens
from .reply import MarkedParser, escape, new_call_id
from .request import (ChatPrompt, EncodingError, blocks_of, check_final, effort_level, in_call_order, normalize, template_options,
                      thinking_mode)

NAMES = {'mistral-5-nano': 'NemoChonk-Nano-95B-A7B-Preview', 'mistral-5-flash': 'NemoChonk-Flash-422B-A24B-Preview'}
DEFAULTS = {'temperature': 1.0, 'min_p': 0.005}
TOKENIZER_SHA256 = '27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c'

VOCAB, SPECIAL = 262144, 1000
(BOS, EOS, INST, INST_END, TOOLS, TOOLS_END, RESULT, RESULT_END, CALL, IMAGE, SYSTEM, SYSTEM_END, ARGS, THINK, THINK_END, SETTINGS,
 SETTINGS_END) = CONTROLS = 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 17, 18, 32, 34, 35, 36, 37
SPELLED = ('<s>', '</s>', '[INST]', '[/INST]', '[AVAILABLE_TOOLS]', '[/AVAILABLE_TOOLS]', '[TOOL_RESULTS]', '[/TOOL_RESULTS]',
           '[TOOL_CALLS]', '[IMG]', '[SYSTEM_PROMPT]', '[/SYSTEM_PROMPT]', '[ARGS]', '[THINK]', '[/THINK]', '[MODEL_SETTINGS]',
           '[/MODEL_SETTINGS]')

LEVELS = {'none': 'low', 'minimal': 'low', 'low': 'low', 'medium': 'high', 'high': 'high', 'xhigh': 'high', 'max': 'max'}
_LONG = re.compile(r'(?<![^\W_])[^\W_]{100,}')                         # with all numbers of so many digits
ANY_JSON = {'anyOf': [{'type': 'object'}, {'type': 'array'}]}           # what the release writes for {"type": "json_object"}


def _json(value):
    return json.dumps(value, ensure_ascii=False)


def _merged(messages):
    """Messages of a user that follow each other are one, and those of the assistant. The texts in it that touch are one text, with
    an empty line between two messages."""
    out = []
    for m in messages:
        again = bool(out) and out[-1]['role'] == m['role'] in ('user', 'assistant')
        if not again:
            out.append({**m, 'content': [], 'tool_calls': []})
        content = out[-1]['content']
        if m.get('reasoning_content'):
            content.append({'type': 'reasoning', 'text': m['reasoning_content']})
        gap = '\n\n' if again else ''
        for block in blocks_of(m['content']):
            if block['type'] == 'text' and block['text']:
                if content and content[-1]['type'] == 'text':
                    block = {'type': 'text', 'text': content.pop()['text']+gap+block['text']}
                gap = ''
            if block['type'] != 'text' or block['text']:
                content.append(block)
        out[-1]['tool_calls'] += m.get('tool_calls', ())
    return out


def _arguments(call):
    """JSON as json.dumps() writes it. What is no JSON becomes a string."""
    given = call['function']['arguments']
    try:
        return _json(json.loads(given or '{}') if isinstance(given, str) else given)
    except (ValueError, RecursionError):
        return _json(given)


def _function(fn):
    return {'type': 'function', 'function': {'name': fn['name'], 'description': fn.get('description') or '',
                                             'parameters': fn.get('parameters') or {}}}


class Tokenizer(tokens.MarkedTokenizer):
    versions = {'tokenizer_sha256': TOKENIZER_SHA256}
    file, official, defaults, think_end = 'tekken.json', 'Mistral 5', DEFAULTS, THINK_END
    argument = staticmethod(escape)             # _arguments()

    def __init__(self, directory):
        data = json.loads(tokens.release_file(directory, self.file, TOKENIZER_SHA256, self.official).read_bytes())
        special = {token['token_str']: token['rank'] for token in data['special_tokens']}
        ranks = {base64.b64decode(token['token_bytes']): SPECIAL+token['rank'] for token in data['vocab'][:VOCAB-SPECIAL]}
        pieces = [*(name.encode() for name in sorted(special, key=special.get)), *sorted(ranks, key=ranks.get)]
        super().__init__(tokens.tiktoken_bpe(ranks, data['config']['pattern']), pieces, special, SPELLED, (EOS,), BOS)

    def _split(self, text):
        """The pattern of this tokenizer counts the digits behind every three of a number, so a long number takes for ever. In the
        same places, which count from its end, the text can be cut before."""
        cuts = [0]
        for run in _LONG.finditer(text):
            end = run.start()
            for number, part in itertools.groupby(run.group(), lambda c: unicodedata.category(c)[0] == 'N'):
                start, end = end, end+len(list(part))
                if number:
                    cuts += range(start+(end-start-1) % 99+1, end, 99)
        return [i for one in self.plain.encode_batch_fast([text[a:b] for a, b in zip(cuts, (*cuts[1:], None))],
                                                          add_special_tokens=False) for i in one.ids]

    # ---- the prompt -------------------------------------------------------------------------------------------
    def render_chat(self, messages, *, tools=None, tool_choice=None, template_kwargs=None, reasoning_effort=None,
                    response_format=None, continue_final_message=False, default_thinking_mode='thinking', use_memo=True):
        kw, reasoning_effort, extend = template_options(template_kwargs, reasoning_effort, continue_final_message, ())
        thinking = thinking_mode(kw, reasoning_effort, default_thinking_mode) == 'thinking'
        effort = 'low' if not thinking else effort_level(reasoning_effort, LEVELS) if reasoning_effort is not None else 'high'
        messages = normalize(messages, joint=None)
        check_final(messages, extend)
        tools = tools if tools and tool_choice != 'none' else None
        settings = {'reasoning_effort': effort}
        if response_format:
            settings = {'json_schema': ANY_JSON if response_format == {'type': 'object'} else response_format, **settings}
        head = [*([TOOLS, _json([_function(t['function']) for t in tools]), TOOLS_END] if tools else ()),
                SETTINGS, _json(settings), SETTINGS_END]
        pieces, images, replies = [BOS], [], []
        around = {'system': (SYSTEM, SYSTEM_END), 'developer': (SYSTEM, SYSTEM_END), 'user': (INST, INST_END), 'tool': (RESULT, RESULT_END)}
        messages = in_call_order(_merged(messages))
        for m in messages:
            content = m['content']
            if m['role'] == 'assistant':
                start, last = len(pieces), extend and m is messages[-1]
                if last and m['tool_calls']:
                    raise EncodingError('a message with tool calls is complete and cannot be extended')
                if last and [block['type'] for block in content] == ['text']:
                    content = [{'type': 'text', 'text': content[0]['text'].rstrip(' ')}]
                for block in content:
                    pieces += [THINK, block['text'], THINK_END] if block['type'] == 'reasoning' else [block['text']]
                for call in m['tool_calls']:
                    pieces += [CALL, call['function']['name'], ARGS, _arguments(call)]
                if not last:
                    pieces.append(EOS)
                    replies.append((start, len(pieces)))
                continue
            if m['role'] == 'user':
                pieces += head
                head = []
            if len(content) > 1 and [block['type'] == 'image' for block in content] == [False]*(len(content)-1)+[True]:
                content = [content[-1], *content[:-1]]                  # an image behind a text goes before it
            opened, closed = around[m['role']]
            pieces.append(opened)
            for block in content:
                pieces.append(IMAGE if block['type'] == 'image' else block['text'])
                if block['type'] == 'image':
                    images.append(block['data'])
            pieces.append(closed)

        opening, forced = [], None
        if tools and tool_choice not in (None, 'auto') and not extend:
            name = tool_choice['name'] if isinstance(tool_choice, dict) else tools[0]['function']['name'] if len(tools) == 1 else None
            call = [CALL, name, ARGS] if name else [CALL]
            forced = self.marked(call), self._encode_pieces(call)
            opening = [THINK] if thinking else []                       # else the model could answer without, and the call never comes
        ids, memo_tokens = self.encode_pieces(pieces+opening, replies, use_memo)
        state = 'reasoning' if opening else 'content'
        return ChatPrompt(ids, lambda: ChatParser(reasoning=thinking, tools=tools, state=state), thinking, tools, forced, memo_tokens,
                          tuple(images), opening=tuple(opening))

    # ---- the reply --------------------------------------------------------------------------------------------
    @staticmethod
    def effort_number(value):
        """How much of 100 a request asks for."""
        return None if value is None else {'low': 50, 'high': 75, 'max': 100}[effort_level(value, LEVELS)]

    def end_reasoning(self, parser):
        """What ends the reasoning when a guard cuts it."""
        return [THINK_END]

    def mock_reply(self, prompt):
        """A reply for the engine that has no model: reasoning, and an echo of the last user text."""
        last = self.decode(prompt, skip_special_tokens=False).rsplit('[INST]', 1)[-1].split('[/INST]', 1)[0][-200:]
        return self.encode(f'[THINK]The user wrote {len(last)} characters.[/THINK]Echo: {last}</s>')


# ---- the parser ------------------------------------------------------------------------------------------------------------

_CONTROL = {chr(tokens.FIRST_MARK+n): i for n, i in enumerate(CONTROLS)}
_SPELLED = dict(zip(CONTROLS, SPELLED))
_IN_STRING = re.compile(r'[^"\\]+|\\u[0-9a-fA-F]{4}|\\[^u]|"')
_SCALAR = re.compile(r'[^\s{}\[\],:"]+')
_VALID = re.compile(r'-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?|true|false|null')


class Json:
    """Follows a JSON value as it is written. What feed() returns, with end() behind it, is always valid JSON: so a value of which the
    model wrote only a part is still one. Text that is no JSON goes through as it is."""

    def __init__(self):
        self.text = ''                  # read, but not returned yet
        self.at = 0                     # where to go on in it
        self.open = []                  # the brackets that close what is open
        self.string = self.key = False  # inside a string; and whether that is, or the next one will be, a name in an object
        self.done = False               # the value is complete, and the rest is behind it
        self.broken = False

    def feed(self, text):
        self.text += text
        text, at, safe = self.text, self.at, 0
        while at < len(text) and not self.done and not self.broken:
            c = text[at]
            if self.string:
                found = _IN_STRING.match(text, at)
                if not found:
                    break               # in the middle of an escape
                at = found.end()
                self.string = c != '"'
                if not self.key:
                    safe = at
                    self.done = not self.string and not self.open
            elif c.isspace():
                at += 1
            elif c == '"':
                self.string, at = True, at+1
                if not self.key:
                    safe = at
            elif c in '{[':
                self.open.append(']' if c == '[' else '}')
                self.key, at = c == '{', at+1
                safe = at
            elif c in '}]':
                self.broken = not self.open or self.open.pop() != c
                self.key, self.done, at = False, not self.open, at+1
                safe = at
            elif c in ',:' and self.open:
                self.key, at = c == ',' and self.open[-1] == '}', at+1
            else:
                found = _SCALAR.match(text, at)
                if not found or not _VALID.fullmatch(found[0]) and found.end() < len(text):
                    self.broken = True
                if not found or found.end() == len(text):
                    break               # it may go on
                at = safe = found.end()
                self.done = not self.open
        if self.broken:
            self.done, safe = False, len(text)
            at = safe
        self.text, self.at = text[safe:], at-safe
        return text[:safe]

    def end(self):
        return '' if self.broken else ('"' if self.string and not self.key else '')+''.join(reversed(self.open))


class ChatParser(MarkedParser):
    """States: reasoning and content; and of a call name, args, and tail (its arguments are complete)."""

    def __init__(self, *, reasoning=False, tools=None, state='content', id_factory=new_call_id):
        super().__init__(reasoning=reasoning, tools=tools, state=state, id_factory=id_factory)
        self.gap = ''                   # between two pieces of reasoning
        self.json = None

    def _in_reasoning(self, out, text, mark):
        if self.thinking:
            self._reason(out, self.gap+text)
        self.gap = ''
        return ''

    def _in_name(self, out, text, mark):
        at = text.find('{')             # where the model forgot [ARGS]
        if at >= 0:
            self._begin(out, text[:at])
        return text[max(at, 0):]

    def _begin(self, out, name):
        self._start(out, name.strip())
        self.state, self.json = 'args', Json()

    def _in_args(self, out, text, mark):
        self._args(out, self.json.feed(text))
        if not self.json.done:
            return ''
        self.calls[-1].complete, self.state = True, 'tail'
        return self.json.text

    def _in_tail(self, out, text, mark):
        text = text.lstrip()
        if text:
            self._problem('text behind the arguments of a tool call')
            self.state = 'content'
        return text

    def _abort(self, out):
        """Nothing more comes, and the arguments are not complete, or there are none."""
        call = self.calls[-1]
        if call.arguments or self.json.text.strip():
            self._problem('incomplete arguments of a tool call')
        else:
            call.complete = True
        self._args(out, self.json.end() if call.arguments else '{}')

    def _mark(self, out, mark, left):
        control = _CONTROL.get(mark)                                    # None: the reply ends
        if control in (CALL, ARGS) and not self.tools:
            self._spell(out, _SPELLED[control])
        elif control == ARGS:
            if self.state == 'name':
                self._begin(out, left)
        elif control == THINK:
            if self.state == 'content':
                self.state, self.gap = 'reasoning', '\n' if self.reasoning_parts else ''
        elif control == THINK_END:
            if self.state == 'reasoning':
                self.state, self.blank = 'content', True
        elif control != IMAGE:
            if self.state == 'name':
                self._problem('incomplete tool call')
            elif self.state == 'args':
                self._abort(out)
            elif self.state == 'content' and control != CALL and not self.calls:
                self._content(out, left)
            if self.state != 'reasoning' or control == CALL:
                self.state, self.blank = 'name' if control == CALL else 'content', True
