"""The conversation format of Muse Glimmer 1.5.

A conversation is a sequence of messages, <|start|>ROLE<|message|>TEXT<|eot|>. Those of the assistant say whom they are for, and a
turn has several of them, all but the last ended by <|eom|>:

    <|start|>assistant to=self<|message|>REASONING<|eom|>
    <|start|>assistant to=commentary<|message|>what the user reads while the work goes on<|eom|>
    <|start|>assistant to=get_weather<|message|><atem:function_calls>
    <atem:invoke name="get_weather">
    <atem:parameter name="city">Tokyo</atem:parameter>
    </atem:invoke>
    </atem:function_calls><|eot|>
    <|start|>assistant to=user<|message|>ANSWER<|eot|>

The prompt is what chat_template.jinja of the release renders, written in Python because the runtime has no jinja2. It ends with
<|start|>assistant, and the model chooses the recipient. The template has no switch for reasoning. Without tools, thinking off
opens the message to the user; with tools the model must still be able to choose, so there it gets the lowest effort, and what it
reasons is not shown.
"""
from __future__ import annotations

import datetime
import html
import json
import re

from . import tokens
from .reply import MarkedParser, TextArguments, new_call_id
from .request import (ChatPrompt, EncodingError, arguments, blocks_of, check_final, effort_level, normalize, template_options,
                      thinking_mode)

NAMES = {'muse-glimmer-1.5': 'Muse-Glimmer-1.5-30B'}
DEFAULTS = {'temperature': 1.0, 'top_p': 0.95, 'top_k': 64}
TOKENIZER_SHA256 = 'c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d'

VOCAB, SPECIAL = 202048, 200000
BOS, END, EOM, EOT, START, MESSAGE, PATCH = CONTROLS = 200000, 200001, 200007, 200008, 200022, 200023, 200092
SPELLED = '<|begin_of_text|>', '<|end_of_text|>', '<|eom|>', '<|eot|>', '<|start|>', '<|message|>', '<|patch|>'

STRENGTH = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512}
LEVELS = {'none': 'low', 'minimal': 'low', 'low': 'low', 'medium': 'medium', 'high': 'high', 'xhigh': 'xhigh', 'max': 'xhigh'}
CUTOFF = '2026-02-28'


# ---- what the template writes --------------------------------------------------------------------------------------------

def _esc(value):
    """Text of others, which cannot spell a control token or the place of an image."""
    return str(value).replace('<|', '< |').replace('<image>', '< image>').replace('<video>', '< video>')


def _header(value):
    return _esc(value).replace('\r', ' ').replace('\n', ' ')


def _attribute(value):
    return html.escape(_header(value)).replace('&#x27;', '&#39;')


def _json(value):
    return json.dumps(value, ensure_ascii=False)


CALL_FORMAT = '''In this environment you have access to a set of tools you can use to answer the user's question.

You can invoke a function by writing a "<atem:function_calls>" block like the following:
<atem:function_calls>
<atem:invoke name="$FUNCTION_NAME">
<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
...
</atem:invoke>
</atem:function_calls>

String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.
Here are the functions available in JSONSchema format:
// Tool metadata
{"name": "", "description": ""}
// Function schemas'''

CALL_EXAMPLES = '''

Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:
(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)

to=example_tool_name_1.example_function_name_1

<atem:function_calls>
<atem:invoke name="example_tool_name_1.example_function_name_1">
<atem:parameter name="example_parameter_1">value_1</atem:parameter>
</atem:invoke>
</atem:function_calls>

to=example_tool_name_2.example_function_name_2

<atem:function_calls>
<atem:invoke name="example_tool_name_2.example_function_name_2">
<atem:parameter name="example_parameter_2">This is the value for the second parameter
that can span
"multiple" lines
</atem:parameter>
<atem:parameter name="example_parameter_3">value_3</atem:parameter>
</atem:invoke>
</atem:function_calls>

Tool Use Constraints:
You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.'''


def _function(fn):
    """The line of one tool."""
    description, parameters = fn.get('description') or '', fn.get('parameters') or {}
    head = f'\n{{"name": {_esc(_json(fn["name"]))}, "description": '
    if fn.get('defer_loading'):
        return head + _esc(_json(f'{description} [deferred: use tool_search to load full schema]')) + ', "defer_loading": true}'
    if not parameters:
        parameters = '{"type": "object", "properties": {}, "additionalProperties": false}'
    elif 'additionalProperties' not in parameters:
        parameters = _json(parameters)[:-1] + ', "additionalProperties": false}'
    else:
        parameters = _json(parameters)
    return head + f'{_esc(_json(description))}, "parameters": {_esc(parameters)}}}'


def _recipients(tools):
    names = ['self', 'commentary']
    text = ('Use the appropriate recipient for each message:\n\n'
            '- "self": private reasoning and tool planning.\n'
            '- "commentary": user-visible intermediate updates while the assistant will continue working, including messages '
            'sent to the user before or between tool calls.\n')
    if tools:
        names.append(f'[func_name] (e.g., {_header(tools[0]["function"]["name"])})')
        text += '- "tool" or "[tool name]": the name of the tool to call.\n'
    text += ('- "user": messages that end the assistant turn, such as a completed response or clarification question that waits '
             "for the user's reply; do not use for pre-tool updates or partial responses.\n")
    return text + '\n# Valid recipients: ' + ', '.join(f'"{name}"' for name in (*names, 'user')) + '.'


def _system(instructions, tools, schema, effort, date, cutoff):
    for word, ours in (('Reasoning effort', 'Reasoning strength'), ('Reasoning Effort', 'Reasoning Strength'),
                       ('reasoning effort', 'reasoning strength'), ('REASONING EFFORT', 'REASONING STRENGTH')):
        instructions = instructions.replace(word, ours)
    parts = ['You are an open source large language model trained by Meta Superintelligence Labs', f'Knowledge cutoff: {cutoff}.']
    if date:
        parts.append(f'Current date: {date}.')
    if instructions:
        parts.append(instructions)
    if tools:
        parts.append(CALL_FORMAT + ''.join(_function(t['function']) for t in tools) + CALL_EXAMPLES)
    if schema:
        parts.append("In your final response to the user's latest message the output must adhere to the following json schema: "
                     + _esc(_json(schema)))
    if 'reasoning strength:' not in instructions.lower():
        parts.append(f'Reasoning strength: {STRENGTH[effort]}.')
    parts.append(_recipients(tools))
    return '\n\n'.join(parts)


def _call(call):
    """The message that calls a tool, from its recipient on."""
    name, out = call['function']['name'], []
    for key, value in arguments(call).items():
        if isinstance(value, (dict, list)):
            value = _json(value)
        elif value is None or isinstance(value, bool):
            value = {None: 'null', True: 'true', False: 'false'}[value]
        out.append(f'<atem:parameter name="{_attribute(key)}">{_esc(value)}</atem:parameter>\n')
    return [f' to={_header(name)}', MESSAGE, f'<atem:function_calls>\n<atem:invoke name="{_attribute(name)}">\n' + ''.join(out)
            + '</atem:invoke>\n</atem:function_calls>']


class Tokenizer(tokens.MarkedTokenizer):
    JOIN = True                         # the official code renders one text, and only control tokens divide it
    versions = {'tokenizer_sha256': TOKENIZER_SHA256}
    file, official, defaults, think_end = 'tokenizer.json', 'Muse Glimmer 1.5', DEFAULTS, EOM

    def __init__(self, directory):
        from tokenizers import Tokenizer as Fast
        full = Fast.from_file(str(tokens.release_file(directory, self.file, TOKENIZER_SHA256, self.official)))
        plain = Fast(full.model)
        plain.pre_tokenizer, plain.decoder = full.pre_tokenizer, full.decoder
        pieces = [b'']*VOCAB
        for piece, i in plain.get_vocab().items():
            pieces[i] = bytes(tokens.BYTE_DECODER[c] for c in piece)
        special = {token.content: i for i, token in full.get_added_tokens_decoder().items()}
        for name, i in special.items():
            pieces[i] = name.encode()
        super().__init__(plain, pieces, special, SPELLED, (EOT, END), BOS)

    # ---- the prompt -------------------------------------------------------------------------------------------
    def render_chat(self, messages, *, tools=None, tool_choice=None, template_kwargs=None, reasoning_effort=None,
                    response_format=None, continue_final_message=False, default_thinking_mode='thinking', use_memo=True):
        kw, reasoning_effort, extend = template_options(template_kwargs, reasoning_effort, continue_final_message,
                                                        ('current_date', 'cutoff_date'))
        thinking = thinking_mode(kw, reasoning_effort, default_thinking_mode) == 'thinking'
        effort = effort_level(reasoning_effort, LEVELS) if reasoning_effort is not None else 'xhigh'
        messages = normalize(messages, clean=_esc)
        check_final(messages, extend)
        tools = tools if tools and tool_choice != 'none' else None
        first = messages.pop(0)['content'] if messages[0]['role'] in ('system', 'developer') else ''
        date, cutoff = kw.get('current_date') or datetime.date.today().isoformat(), kw.get('cutoff_date') or CUTOFF
        pieces, images, replies = [BOS, START, 'system', MESSAGE, _system(
            first, tools, response_format, effort if thinking else 'low', date, cutoff), EOT], [], []

        def content(given):
            for block in blocks_of(given):
                if block['type'] == 'image':
                    pieces.append(PATCH)
                    images.append(block['data'])
                else:
                    pieces.append(block['text'])

        names, to = {}, None
        for i, m in enumerate(messages):
            role, last = m['role'], i == len(messages)-1
            if role == 'assistant':
                names.update((c['id'], c['function']['name']) for c in m.get('tool_calls', ()) if 'id' in c)
                to = self._turn(pieces, m, extend and last, not last and messages[i+1]['role'] == 'assistant', replies)
                continue
            if role == 'tool':
                name = m.get('name') or names.get(m['tool_call_id'], m['tool_call_id'])
                if not name:
                    raise EncodingError('a tool message needs the tool_call_id of a call')
                pieces += [START, f'tool {_header(name)}', MESSAGE, f'<tool_output name="{_attribute(name)}">\n']
                content(m['content'])
                pieces += ['\n</tool_output>', EOT]
                continue
            pieces += [START, role, MESSAGE]
            content(m['content'])
            pieces.append(EOT)

        opening, forced = [], None
        if not extend:
            pieces += [START, 'assistant']
            if tools and tool_choice not in (None, 'auto'):
                name = tool_choice['name'] if isinstance(tool_choice, dict) else None
                forced = self._opener(name or (tools[0]['function']['name'] if len(tools) == 1 else None), thinking)
                to = 'self' if thinking else None
            elif not thinking and not tools:
                to = 'user'
            opening = [f' to={to}', MESSAGE] if to else []
        thinking = thinking and to != 'user'
        ids, memo_tokens = self.encode_pieces(pieces+opening, replies, use_memo)
        return ChatPrompt(ids, lambda: ChatParser(reasoning=thinking, tools=tools, to=to), thinking, tools, forced, memo_tokens,
                          tuple(images), opening=tuple(self._encode_pieces(opening)))

    @staticmethod
    def _turn(pieces, m, extend, more, replies):
        """The messages of an assistant turn. Where it is to be extended, the recipient of the message that stays open."""
        reasoning, text, calls = m.get('reasoning_content'), m['content'], m.get('tool_calls')
        sent = [[' to=self', MESSAGE, reasoning]] if reasoning else []
        if calls:
            if extend:
                raise EncodingError('a message with tool calls is complete and cannot be extended')
            sent += [[' to=commentary', MESSAGE, text]] if text else []
            sent += map(_call, calls)
        elif text or not reasoning:
            sent.append([' to=user', MESSAGE, text])
        pieces += [START, 'assistant']
        start = len(pieces)
        for message in sent[:-1]:
            pieces += [*message, EOM, START, 'assistant']
        pieces += sent[-1]
        if extend:
            return 'user' if text or not reasoning else 'self'
        whole = not more if calls else text or not reasoning
        pieces.append(EOT if whole else EOM)
        if whole:
            replies.append((start, len(pieces)))

    def _opener(self, name, thinking):
        """What makes the reply call a tool: this one, or any."""
        header = [START, 'assistant'] if thinking else []
        block = f'<atem:function_calls>\n<atem:invoke name="{_attribute(name)}">\n' if name else \
            '<atem:function_calls>\n<atem:invoke name="'
        pieces = [*header, f' to={_header(name) if name else "tool"}', MESSAGE, block]
        return self.marked(pieces), self._encode_pieces(pieces)

    # ---- the reply --------------------------------------------------------------------------------------------
    @staticmethod
    def effort_number(value):
        """How much of 100 a request asks for."""
        return None if value is None else {'low': 50, 'medium': 75, 'high': 75, 'xhigh': 100}[effort_level(value, LEVELS)]

    def end_reasoning(self, parser):
        """What ends the reasoning when a guard cuts it. The model then chooses the next recipient, which may be itself again;
        the second time, or where it has no tools, it is the user."""
        again, parser.cut = parser.cut or not parser.tools, True
        return self._encode_pieces([EOM, START, 'assistant to=user', MESSAGE] if again else [EOM])

    def mock_reply(self, prompt):
        """A reply for the engine that has no model: reasoning, if the prompt asks for it, and an echo of the last user text."""
        text = self.decode(prompt, skip_special_tokens=False)
        last = text.rsplit('<|start|>user<|message|>', 1)[-1].split('<|eot|>', 1)[0][-200:]
        reply = f'Echo: {last}<|eot|>'
        if text.endswith('<|start|>assistant'):
            reply = f' to=self<|message|>The user wrote {len(last)} characters.<|eom|><|start|>assistant to=user<|message|>{reply}'
        return self.encode(reply)


# ---- the parser ------------------------------------------------------------------------------------------------------------

_BOS, _END, _EOM, _EOT, _START, _MESSAGE, _PATCH = (chr(tokens.FIRST_MARK+n) for n in range(len(CONTROLS)))
_TO = re.compile(r'\bto=([^\s<]+)')
_HEADER = re.compile(r'\s*(?:t|to|to=[^\s<]*\s*)?')                      # what may become a header without <|start|>
_TAIL = re.compile(r'(?<!\S)(?:t|to|to=[^\s<]{0,256}\s*)$')             # the same behind text, where the model forgot the <|eom|>
BLOCK, BLOCK_END = '<atem:function_calls>', '</atem:function_calls>'
INVOKE, INVOKE_END = '<atem:invoke', '</atem:invoke>'
PARAMETER, PARAMETER_END = '<atem:parameter', '</atem:parameter>'
_NAME = r'\b[^<>]*?\bname="([^"<>]+)"[^<>]*>'
_INVOKE, _PARAMETER = re.compile(INVOKE+_NAME), re.compile(PARAMETER+_NAME)


class ChatParser(MarkedParser, TextArguments):
    """``to``: the recipient of the message that the prompt has opened. None: the reply starts with a header.

    States: header, text (a message to the user, or of reasoning), calls (a message to a tool), invoke and value inside it."""

    def __init__(self, *, reasoning=False, tools=None, to=None, id_factory=new_call_id):
        super().__init__(reasoning=reasoning, tools=tools, state='header', id_factory=id_factory)
        self.to = None
        self.framed = False             # whether <|start|> came before the header: then <|message|> ends it for sure
        self.gap = ''                   # between this message and the last one of its kind
        self.last = ''                  # character of this message
        self.cut = False                # a guard has ended the reasoning once (Tokenizer.end_reasoning)
        if to:
            self._open(to)

    @property
    def in_reasoning(self):
        return self.state == 'text' and self.to == 'self'

    def _open(self, to):
        """A message to this recipient starts."""
        self.to = to
        self.state = 'calls' if self.tools and to not in ('self', 'commentary', 'user') else 'text'
        self.gap = ('\n' if self.reasoning_parts else '') if to == 'self' else '\n\n' if self.content_parts else ''
        self.last = ''

    def _say(self, out, text):
        self.last = text[-1:] or self.last
        if text and (self.to != 'self' or self.thinking):
            (self._reason if self.to == 'self' else self._content)(out, self.gap+text)
            self.gap = ''

    def _tool(self, name):
        """The tool that is meant. The model sometimes writes the name of one twice, or something else after a dot."""
        name = html.unescape(name)
        head, dot, tail = name.partition('.')
        if not dot or name in self.schemas or head not in self.schemas or \
                tail != head and any(known.startswith(head+'.') for known in self.schemas):
            return name
        return head

    def _in_header(self, out, text, mark):
        if not self.framed and text.strip() and not (mark in (None, _MESSAGE) and _HEADER.fullmatch(text)):
            self._open('user')          # an answer without a header
        return text

    def _in_text(self, out, text, mark):
        tail = _TAIL.search(self.last+text, len(self.last)) if mark in (None, _MESSAGE) else None
        end = tail.start()-len(self.last) if tail else len(text)
        self._say(out, text[:end])
        return text[end:]

    def _in_calls(self, out, text, mark):
        text = text.lstrip()
        for tag in (BLOCK, BLOCK_END):
            if text.startswith(tag):
                return text[len(tag):]
        if found := _INVOKE.match(text):
            self._start(out, self._tool(found[1]))
            self.state = 'invoke'
            return text[found.end():]
        if self._unfinished(text, BLOCK, BLOCK_END, INVOKE):
            return text
        self._problem('no call in a message to a tool')
        self._open('user')
        return text

    def _in_invoke(self, out, text, mark):
        text = text.lstrip()
        if text.startswith(INVOKE_END):
            self._end_call(out)
            self.state = 'calls'
            return text[len(INVOKE_END):]
        if found := _PARAMETER.match(text):
            self._argument(out, html.unescape(found[1]))
            self.state = 'value'
            return text[found.end():]
        if not self._unfinished(text, INVOKE_END, PARAMETER):
            self._abort(out)
        return text

    def _in_value(self, out, text, mark):
        return self._until(out, text, mark, PARAMETER_END, 'invoke')

    def _abort(self, out):
        super()._abort(out)
        self.state = 'calls'

    def _mark(self, out, mark, left):
        if mark == _MESSAGE and self.state in ('header', 'text'):
            to = _TO.search(left)
            if self.state == 'header' or to:
                self._open(to[1] if to else 'user')
            else:
                self._say(out, left)
        elif mark in (_START, _EOM, _EOT, _END, ''):
            if self.state in ('invoke', 'value'):
                self._abort(out)
            self.state, self.framed = 'header', mark == _START
