"""The conversation format of Qwen4.

A conversation is a sequence of turns, <|im_start|>ROLE\\nTEXT<|im_end|>\\n. One of the assistant starts with its reasoning, and
ends with its calls of tools:

    <|im_start|>assistant
    <think>REASONING</think>TEXT<tool_call>
    <function=get_weather>
    <parameter=city>
    Tokyo
    </parameter>
    </function>
    </tool_call><|im_end|>

<think>, <tool_call> and their ends are control tokens, <function=...> and <parameter=...> are text. The prompt is what
encoding_qwen4.py of the release makes: a list of pieces, each made into tokens by itself. It ends with <think>, and with
</think> behind it where the reasoning is off.
"""
from __future__ import annotations

import base64
import json
import re

from . import tokens
from .reply import MarkedParser, TextArguments, held, new_call_id
from .request import (ChatPrompt, EncodingError, arguments, blocks_of, check_final, effort_level, flag, in_call_order, normalize,
                      template_options, thinking_mode)

NAMES = {'qwen4-35b-a3b': 'Qwen4-35B-A3B'}
DEFAULTS = {'temperature': 1.0, 'top_p': 0.95, 'top_k': 20}
TOKENIZER_SHA256 = {'tiktoken.model': '0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315',
                    'tokenizer_config.json': '905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15'}

VOCAB, SPECIAL = 248320, 248044
END, IM_START, IM_END, VISION_START, VISION_END, IMAGE, CALL, CALL_END, THINK, THINK_END = CONTROLS = (
    248044, 248045, 248046, 248053, 248054, 248056, 248058, 248059, 248068, 248069)
SPELLED = ('<|endoftext|>', '<|im_start|>', '<|im_end|>', '<|vision_start|>', '<|vision_end|>', '<|image_pad|>', '<tool_call>',
           '</tool_call>', '<think>', '</think>')
SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")

LEVELS = {'none': 'off', 'off': 'off', 'minimal': 'low', 'low': 'low', 'medium': 'high', 'high': 'high', 'xhigh': 'xhigh', 'max': 'xhigh'}

TOOLS = '''# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
'''
TOOLS_END = '''</tools>

If you choose to call a function, use exactly this format:
'''
EXAMPLE = '''<function={function-name}>
<parameter={parameter-name}>
{parameter-value}
</parameter>
</function>
'''
SCHEMA = 'Your reply must be JSON that follows this schema, and nothing else:\n'          # the release has no words for it


def _trimmed(content):
    """The texts without the white space around all of them."""
    texts = [block['text'] for block in blocks_of(content)]
    for order, strip in ((range(len(texts)), str.lstrip), (reversed(range(len(texts))), str.rstrip)):
        for i in order:
            texts[i] = strip(texts[i])
            if texts[i]:
                break
    return texts


def _call(call):
    body = [f'<function={call["function"]["name"]}>\n']
    for key, value in arguments(call).items():
        body.append(f'<parameter={key}>\n{value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)}\n</parameter>\n')
    return [CALL, '\n', ''.join(body)+'</function>\n', CALL_END]


class Tokenizer(tokens.MarkedTokenizer):
    versions = {'tokenizer_sha256': TOKENIZER_SHA256['tiktoken.model']}
    file, official, defaults, think_end = 'tiktoken.model', 'Qwen4', DEFAULTS, THINK_END

    def __init__(self, directory):
        path, names = (tokens.release_file(directory, *file, self.official) for file in TOKENIZER_SHA256.items())
        ranks = {base64.b64decode(token): int(rank) for token, rank in map(bytes.split, path.read_bytes().splitlines())}
        special = {i: f'<|reserved_token_{i}|>' for i in range(SPECIAL, VOCAB)}
        special.update((int(i), token['content']) for i, token in json.loads(names.read_text())['added_tokens_decoder'].items())
        pieces = [*sorted(ranks, key=ranks.get), *(special[i].encode() for i in range(SPECIAL, VOCAB))]
        super().__init__(tokens.tiktoken_bpe(ranks, SPLIT), pieces, {name: i for i, name in special.items()}, SPELLED, (IM_END, END))

    # ---- the prompt -------------------------------------------------------------------------------------------
    def render_chat(self, messages, *, tools=None, tool_choice=None, template_kwargs=None, reasoning_effort=None,
                    response_format=None, continue_final_message=False, default_thinking_mode='thinking', use_memo=True):
        kw, reasoning_effort, extend = template_options(template_kwargs, reasoning_effort, continue_final_message, ('preserve_thinking',))
        effort = effort_level(reasoning_effort, LEVELS) if reasoning_effort is not None else 'high'
        if thinking_mode(kw, 'none' if effort == 'off' else None, default_thinking_mode) == 'chat':
            effort = 'off'
        elif effort == 'off':
            raise EncodingError(f'thinking is on, but the reasoning effort is {reasoning_effort}')
        messages = normalize(messages, joint=None)
        check_final(messages, extend)
        tools = tools if tools and tool_choice != 'none' else None
        last_user = max((i for i, m in enumerate(messages) if m['role'] == 'user'), default=-1)
        kept = 0 if flag(kw, 'preserve_thinking', True) else last_user
        pieces, images, replies = [IM_START, 'system\n', f'Reasoning effort is set to {effort}.'], [], []
        if tools:
            pieces += ['\n\n', TOOLS]
            for tool in tools:
                pieces += [json.dumps(tool, ensure_ascii=False), '\n']
            pieces += [TOOLS_END, CALL, '\n', EXAMPLE, CALL_END]
        pieces += [IM_END, '\n']
        if response_format:
            pieces += [IM_START, 'system\n', SCHEMA+json.dumps(response_format, ensure_ascii=False), IM_END, '\n']

        state = 'content' if effort == 'off' else 'reasoning'
        for i, m in enumerate(messages):
            if i < kept:
                m.pop('reasoning_content', None)
        messages = in_call_order(messages)
        for m in messages:
            role = {'developer': 'system'}.get(m['role'], m['role'])
            pieces += [IM_START, role+'\n']
            if role == 'assistant':
                start = len(pieces)
                if extend and m is messages[-1]:
                    state = self._open_turn(pieces, m)
                    break
                pieces += [THINK, m.get('reasoning_content', '').strip(), THINK_END, *_trimmed(m['content'])]
                for call in m.get('tool_calls', ()):
                    pieces += _call(call)
                pieces.append(IM_END)
                replies.append((start, len(pieces)))
                pieces.append('\n')
                continue
            for block in blocks_of(m['content']):
                if block['type'] == 'image':
                    pieces += [VISION_START, IMAGE, VISION_END]
                    images.append(block['data'])
                else:
                    pieces.append(block['text'])
            pieces += [*(['\n'] if role == 'tool' else ()), IM_END, '\n']

        opening, forced = [], None
        if not extend:
            pieces += [IM_START, 'assistant\n']
            opening = [THINK, THINK_END] if effort == 'off' else [THINK]
            if tools and tool_choice not in (None, 'auto'):
                # "=" and the name behind it are one word for the tokenizer, so a name that the model chooses comes with it
                name = tool_choice['name'] if isinstance(tool_choice, dict) else tools[0]['function']['name'] if len(tools) == 1 else None
                call = [CALL, '\n', f'<function={name}>\n' if name else '<function']
                forced = self.marked(call), self._encode_pieces(call)
        ids, memo_tokens = self.encode_pieces(pieces+opening, replies, use_memo)
        thinking = state == 'reasoning'
        return ChatPrompt(ids, lambda: ChatParser(reasoning=thinking, tools=tools), thinking, tools, forced, memo_tokens,
                          tuple(images), opening=tuple(opening))

    @staticmethod
    def _open_turn(pieces, m):
        """A turn that the reply extends: its text, or its reasoning where it has no text yet. The state in which that goes on."""
        if m.get('tool_calls'):
            raise EncodingError('a message with tool calls is complete and cannot be extended')
        text, reasoning = ''.join(block['text'] for block in blocks_of(m['content'])), m.get('reasoning_content', '').lstrip()
        if reasoning and not text:
            pieces += [THINK, reasoning]
            return 'reasoning'
        pieces += [THINK, reasoning.rstrip(), THINK_END, text.lstrip()]
        return 'content'

    # ---- the reply --------------------------------------------------------------------------------------------
    @staticmethod
    def effort_number(value):
        """How much of 100 a request asks for."""
        return None if value is None else {'off': 50, 'low': 50, 'high': 75, 'xhigh': 100}[effort_level(value, LEVELS)]

    def end_reasoning(self, parser):
        """What ends the reasoning when a guard cuts it."""
        return [THINK_END]

    def mock_reply(self, prompt):
        """A reply for the engine that has no model: reasoning, if the prompt asks for it, and an echo of the last user text."""
        text = self.decode(prompt, skip_special_tokens=False)
        last = text.rsplit('<|im_start|>user\n', 1)[-1].split('<|im_end|>', 1)[0][-200:]
        reasoning = f'The user wrote {len(last)} characters.</think>' if text.endswith('<think>') else ''
        return self.encode(f'{reasoning}Echo: {last}<|im_end|>')


# ---- the parser ------------------------------------------------------------------------------------------------------------

_CONTROL = {chr(tokens.FIRST_MARK+n): i for n, i in enumerate(CONTROLS)}
_SPELLED = dict(zip(CONTROLS, SPELLED))
FUNCTION, FUNCTION_END, PARAMETER, PARAMETER_END = '<function=', '</function>', '<parameter=', '</parameter>'
_FUNCTION, _PARAMETER = re.compile(r'<function=([^>\n]*[^>\s])\s*>'), re.compile(r'<parameter=([^>\n]*)>')
_END, _END_LINE = re.compile(PARAMETER_END), re.compile(r'\r?\n'+PARAMETER_END)
_NO_END = re.compile(rf'\r?\n(?={FUNCTION_END}\s*$)')                  # the model forgot the end of the last parameter
_HELD = PARAMETER_END, *(line+tag for line in ('\n', '\r\n') for tag in (PARAMETER_END, FUNCTION_END+'\n\0'))


class ChatParser(MarkedParser, TextArguments):
    """States: reasoning and content; in a call head (no function yet), body, value, and tail (the function is complete)."""

    def __init__(self, *, reasoning=False, tools=None, id_factory=new_call_id):
        super().__init__(reasoning=reasoning, tools=tools, state='reasoning' if reasoning else 'content', id_factory=id_factory)
        self.lined = self.first = False         # whether the value stands in lines of its own, and nothing of it was read yet

    def _in_head(self, out, text, mark):
        text = text.lstrip()
        if found := _FUNCTION.match(text):
            self._start(out, found[1].lstrip())
            self.state = 'body'
            return text[found.end():]
        if not self._unfinished(text, FUNCTION):
            self._problem('no function in a tool call')
            self._spell(out, _SPELLED[CALL])
        return text

    def _in_body(self, out, text, mark):
        text = text.lstrip()
        if text.startswith(FUNCTION_END):
            self._end_call(out)
            self.state = 'tail'
            return text[len(FUNCTION_END):]
        if found := _PARAMETER.match(text):
            rest = text[found.end():]
            if mark is None and rest in ('', '\r'):
                return text
            self._argument(out, found[1])
            self.state = 'value'
            self.lined = self.first = rest.startswith(('\n', '\r\n'))
            return rest[rest.index('\n'):] if self.lined else rest
        if not self._unfinished(text, FUNCTION_END, PARAMETER):
            self._abort(out)
            self.state = 'content'
        return text

    def _in_value(self, out, text, mark):
        found = (_END_LINE if self.lined else _END).search(text) or (_NO_END.search(text) if mark is not None else None)
        end = found.start() if found else len(text) - (max(held(text, tag) for tag in _HELD) if mark is None else 0)
        value = text[:end]
        if self.first and value:
            value, self.first = value[1:], False                        # the line of the name ends
        self._value(out, value, end=bool(found))
        if found:
            self.state = 'body'
        return text[found.end():] if found else text[end:]

    def _in_tail(self, out, text, mark):
        text = text.lstrip()
        if _FUNCTION.match(text):
            self.state = 'head'
        elif text and not self._unfinished(text, FUNCTION):
            self._problem('text behind the function of a tool call')
            self.state = 'content'
        return text

    def _mark(self, out, mark, left):
        control = _CONTROL.get(mark)                                    # None: the reply ends
        if control in (CALL, CALL_END) and not self.tools:
            self._spell(out, _SPELLED[control])
        elif control == THINK_END and self.state == 'reasoning' or control in (CALL, CALL_END, IM_START, IM_END, END, None):
            if self.state == 'head':
                self._problem('incomplete tool call')
            elif self.state in ('body', 'value'):
                self._abort(out)
            elif self.state == 'content' and control not in (CALL, CALL_END) and not self.calls:
                self._content(out, left)
            if self.state != 'reasoning' or control in (CALL, THINK_END):
                self.state, self.blank = 'head' if control == CALL else 'content', True
