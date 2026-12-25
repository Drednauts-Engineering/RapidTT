"""The conversation format of DeepSeek-V4.1-Flash-1214.

* The prompt format is the checkpoint's own ``encoding/encoding.py`` (vendored byte-for-byte as
  ``dsv41_encoding.py``; the checkpoint README states it is authoritative over ``chat_template.jinja``).
  The Jinja template's extra kwargs (``thinking`` / ``enable_thinking`` aliases, OpenAI reasoning-effort
  names, top-level ``tools`` attached to a leading or new empty system message) are applied here exactly as
  the template defines them, because neither jinja2 nor transformers exists in the RapidTT runtime.
* Prompt token IDs are those of its ``tokenize_prompt``: template control tokens keep their IDs while user text and
  tool results that merely *spell* a control token are encoded as ordinary text (no prompt injection).
* An image is one MODEL.vision.token in these IDs. image_input.py loads it and puts the IDs of its positions there.
* A reply is the one ``encoding.py`` renders and parses (``parse_message_from_completion_text``)::

    {reasoning}</think>{content}\\n\\n<｜DSML｜ calls>
    <｜DSML｜ invoke name="NAME">
    <｜DSML｜ parameter name="KEY" string="true|false">VALUE</｜DSML｜ parameter>
    </｜DSML｜ invoke>
    </｜DSML｜ calls><｜end▁of▁sentence｜>

  Its markers are text here, also the ones that are tokens. ``ChatParser`` streams string parameters JSON-escaped, and keeps
  the others verbatim when they are valid JSON (otherwise quoted), as ``decode_dsml_to_arguments`` builds the arguments.

Only the standard library and ``tokenizers`` are used.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from . import dsv41_encoding as enc, tokens
from .reply import ReplyParser, escape, held, new_call_id
from .request import (ROLES, ChatPrompt, EncodingError, check_final, flag, normalize, template_options, thinking_mode)
from .tokens import BYTE_DECODER, sha256

NAMES = {'deepseek-v4.1-flash-1214': 'DeepSeek-V4.1-Flash-1214'}
DEFAULTS = {'temperature': 1.0}
TOKENIZER_SHA256 = 'c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b'
ENCODING_SHA256 = 'bd194ea0bb5f65f0ceb16d9c7264edcc78e7abfee39b3722d943813626c5487f'

VOCAB, BOS, EOS = 129280, 0, 1
SYSTEM_ID, USER_ID, ASSISTANT_ID = 128799, 128803, 128804
THINK_START_ID, THINK_END_ID, DSML_ID = 128821, 128822, 128825
LATEST_REMINDER_ID = 128828

# chat_template.jinja: OpenAI / DeepSeek reasoning-effort names -> numeric budget. "none" also selects chat
# mode unless thinking is set explicitly. encoding.py itself accepts only ints and low/high/max.
EFFORT_MAP = {'none': 75, 'minimal': 50, 'low': 50, 'medium': 75, 'high': 75, 'xhigh': 75, 'max': 100}


class Tokenizer(tokens.Tokenizer):
    """The checkpoint tokenizer plus the official prompt encoder."""
    file, official, defaults, think_end = 'tokenizer.json', 'DeepSeek-V4.1', DEFAULTS, THINK_END_ID

    def __init__(self, model_dir: str | os.PathLike):
        from tokenizers import Tokenizer as _Tok
        self.model_dir = Path(model_dir)
        path = self.model_dir / self.file
        if not path.is_file():
            raise FileNotFoundError(f'missing {path}')
        self.tokenizer_sha256 = sha256(path)
        if self.tokenizer_sha256 != TOKENIZER_SHA256:
            raise ValueError(f'unexpected tokenizer.json {self.tokenizer_sha256} (expected the 1214 tokenizer)')
        official = self.model_dir / 'encoding' / 'encoding.py'
        self.encoding_sha256 = sha256(Path(enc.__file__))
        if self.encoding_sha256 != ENCODING_SHA256:
            raise ValueError('vendored dsv41_encoding.py differs from the pinned official encoding.py')
        if official.is_file() and sha256(official) != self.encoding_sha256:
            raise ValueError(f'{official} differs from the vendored copy; re-vendor and re-pin it')
        self.versions = {'tokenizer_sha256': self.tokenizer_sha256, 'encoding_sha256': self.encoding_sha256}
        self.tok = _Tok.from_file(str(path))
        self.tok.no_padding()
        self.tok.no_truncation()
        super().__init__(enc._literal_tokenizer(self.tok, 0, 0)[0])
        data = json.loads(path.read_text(encoding='utf-8'))
        self.added = {t['id']: t for t in data['added_tokens']}
        self.special_ids = frozenset(i for i, t in self.added.items() if t.get('special'))
        self.control_ids = {t['content']: i for i, t in self.added.items()}
        self.eos_ids = frozenset((EOS,))
        self.vocab_size = VOCAB
        size = self.tok.get_vocab_size(with_added_tokens=True)
        if size != VOCAB:
            raise ValueError(f'tokenizer has {size} ids, not {VOCAB}')
        table = []
        for i in range(VOCAB):
            if i in self.added:
                table.append(self.added[i]['content'].encode('utf-8'))
                continue
            piece = self.tok.id_to_token(i)
            if piece is None:
                table.append(b'')
                continue
            try:
                table.append(bytes(BYTE_DECODER[c] for c in piece))
            except KeyError:
                table.append(piece.encode('utf-8'))
        self.id_bytes = table

    # ---- plain text -------------------------------------------------------------------------------------
    def encode(self, text: str, *, add_bos: bool = False, special: bool = True) -> list[int]:
        """Raw text -> IDs. ``special`` recognises control-token spellings (vLLM /v1/completions semantics)."""
        ids = self.tok.encode_batch_fast([text], add_special_tokens=False)[0].ids if special else self.encode_text(text)
        if add_bos and (not ids or ids[0] != BOS):
            ids = [BOS] + ids
        return ids

    # ---- chat -------------------------------------------------------------------------------------------
    def render_chat(self, messages: list[dict], *, tools: list | None = None, tool_choice: Any = None,
                    template_kwargs: dict | None = None, reasoning_effort: Any = None,
                    response_format: dict | None = None, continue_final_message: bool = False,
                    default_thinking_mode: str = 'thinking', use_memo: bool = True) -> ChatPrompt:
        kw, reasoning_effort, continue_final_message = template_options(
            template_kwargs, reasoning_effort, continue_final_message, ('drop_thinking',))
        mode = thinking_mode(kw, reasoning_effort, default_thinking_mode)
        effort = self.effort_number(reasoning_effort)
        drop = flag(kw, 'drop_thinking', True)
        msgs = _messages(messages)
        rendered_tools = None
        if tools and tool_choice != 'none':
            rendered_tools = tools
        if rendered_tools or response_format:
            # chat_template.jinja: top-level tools attach to a leading system message, or to a new empty one.
            if msgs[0]['role'] == 'system':
                head = dict(msgs[0])
                if rendered_tools and not head.get('tools'):
                    head['tools'] = rendered_tools
                if response_format:
                    head['response_format'] = response_format
                msgs[0] = head
            else:
                head = {'role': 'system', 'content': ''}
                if rendered_tools:
                    head['tools'] = rendered_tools
                if response_format:
                    head['response_format'] = response_format
                msgs.insert(0, head)
        check_final(msgs, continue_final_message)
        if continue_final_message:
            msgs[-1] = dict(msgs[-1], wo_eos=True)
        try:
            prompt, media = enc.encode_messages(msgs, thinking_mode=mode, drop_thinking=drop, reasoning_effort=effort,
                                                return_multi_modal_data=True)
        except (AssertionError, ValueError, KeyError, TypeError, NotImplementedError) as exc:
            raise EncodingError(f'invalid conversation for the DeepSeek-V4.1 encoding: {exc}') from None
        ids, memo_tokens = self._tokenize(prompt, use_memo)
        thinking = str(prompt).endswith(enc.thinking_start_token) and not continue_final_message
        forced = tool_choice if rendered_tools and tool_choice not in (None, 'auto') else None
        return ChatPrompt(text=str(prompt), ids=ids, thinking=thinking, tools=rendered_tools, memo_tokens=memo_tokens,
                          parser=lambda: ChatParser(reasoning=thinking, tools=rendered_tools),
                          forced=forced and self.tool_opener(forced['name'] if isinstance(forced, dict) else None),
                          images=tuple(image['data'] for image in media['images']))

    def _ids(self, prompt):
        """What enc.tokenize_prompt() returns. That one splits every text of a conversation again in each turn, and no other thread
        can run meanwhile."""
        out, at = [], 0
        for start, end in (*prompt.special_spans, (len(prompt), len(prompt))):
            if start > at:
                out += self.encode_text(prompt[at:start])
            if end > start:
                out.append(self.control_ids[prompt[start:end]])
            at = end
        return out

    def _tokenize(self, prompt, use_memo):
        if not use_memo or not self.memo.items:
            return self._ids(prompt), 0
        # Candidate assistant spans: after <｜Assistant｜> + (<think> | </think>) up to and including the next EOS.
        spans = list(prompt.special_spans)
        text = str(prompt)
        cuts = []
        i = 0
        while i + 1 < len(spans):
            a, b = spans[i], spans[i + 1]
            if (text[a[0]:a[1]] == enc.ASSISTANT_SP_TOKEN and b[0] == a[1] and
                    text[b[0]:b[1]] in (enc.thinking_start_token, enc.thinking_end_token)):
                j = i + 2
                while j < len(spans) and text[spans[j][0]:spans[j][1]] != enc.eos_token:
                    j += 1
                if j < len(spans):
                    start, end = b[1], spans[j][1]
                    ids = self.memo.get(text[start:end])
                    if ids is not None and self.decode(ids, skip_special_tokens=False) == text[start:end]:
                        cuts.append((start, end, ids))
                    i = j
            i += 1
        if not cuts:
            return self._ids(prompt), 0
        out, cursor, used = [], 0, 0
        for start, end, ids in cuts:
            head = enc._Prompt(text[cursor:start], tuple((s - cursor, e - cursor) for s, e in spans
                                                         if cursor <= s and e <= start))
            out.extend(self._ids(head))
            out.extend(ids)
            used += len(ids)
            cursor = end
        tail = enc._Prompt(text[cursor:], tuple((s - cursor, e - cursor) for s, e in spans if cursor <= s))
        out.extend(self._ids(tail))
        self.memo.hits += 1
        return out, used

    def remember(self, generated_ids) -> None:
        """Record a finished assistant turn (its IDs end with EOS) for TokenMemo."""
        ids = list(generated_ids)
        if ids and ids[-1] == EOS:
            self.memo.put(self.decode(ids, skip_special_tokens=False), ids)

    def tool_opener(self, name: str | None = None) -> tuple[str, list[int]]:
        """Text and IDs that force a tool call: the start of the calls block and of an invoke, up to the tool's name or,
        with ``name``, past it."""
        text = enc._join_prompts(['\n\n<', enc._special(enc.dsml_token), ' calls>\n<', enc._special(enc.dsml_token),
                                  ' invoke name="'])
        if name is not None:
            text = text + enc._format_prompt('{n}">\n', n=enc._assistant_content(name))
        return str(text), self._ids(text)

    @staticmethod
    def effort_number(value):
        """How much of 100 a request asks for."""
        if value is None:
            return None
        if isinstance(value, str):
            v = value.strip().lower()
            if v in EFFORT_MAP:
                return EFFORT_MAP[v]
            raise EncodingError(f'Invalid reasoning effort: {value}, should be int within [1,100] or one of '
                                f'{sorted(EFFORT_MAP)}')
        if type(value) is int and 1 <= value <= 100:
            return value
        raise EncodingError(f'Invalid reasoning effort: {value}, should be int within [1,100]')

    def end_reasoning(self, parser) -> list[int]:
        """What ends the reasoning when a guard cuts it: the model's own </think>."""
        return [THINK_END_ID]

    def mock_reply(self, prompt) -> list[int]:
        """A reply for the engine that has no model: reasoning, if the prompt asks for it, and an echo of the last user text."""
        text = self.decode(prompt, skip_special_tokens=False)
        last = text.rsplit('<｜User｜>', 1)[-1].split('<｜Assistant｜>', 1)[0]
        last = last.replace('<｜end▁of▁sentence｜>', '')[-200:]
        thinking = text.endswith('<think>')
        reply = ''
        if thinking:
            reply += f'The user wrote {len(last)} characters.</think>'
        reply += f'Echo: {last}'
        return self.encode(reply, special=True)


# ---- request normalisation helpers --------------------------------------------------------------------------

def _messages(messages):
    """What encoding.py reads. ``task`` selects one of the model's internal classification tasks."""
    out = normalize(messages, roles=(*ROLES, 'latest_reminder'), joint='\n\n')
    for m, given in zip(out, messages):
        if m['role'] == 'developer':
            m['role'] = 'system'
        if m['role'] in ('user', 'assistant') and given.get('task') is not None:
            m['task'] = given['task']
    return out


# ---- the reply ------------------------------------------------------------------------------------------------

DSML, THINK_START, THINK_END = enc.dsml_token, enc.thinking_start_token, enc.thinking_end_token
CALLS_OPEN = '<' + DSML + enc.tool_calls_block_name + '>'
CALLS_CLOSE = '</' + DSML + enc.tool_calls_block_name + '>'
INVOKE_OPEN = '<' + DSML + enc.tool_call_tag_name
INVOKE_CLOSE = '</' + DSML + enc.tool_call_tag_name + '>'
PARAM_OPEN = '<' + DSML + enc.tool_parameter_tag_name
PARAM_CLOSE = '</' + DSML + enc.tool_parameter_tag_name + '>'
MARK = '<' + DSML

_NAME_ATTR = re.compile(r'\s*name="(.*?)"\s*$', re.S)
_PARAM_ATTR = re.compile(r'\s*name="(.*?)"\s+string="(true|false)"\s*$', re.S)


def _held_content(buf):
    """Trailing text that may still turn into the '\\n\\n<｜DSML｜' tool-call opener (up to two newlines)."""
    for n in range(min(len(buf), len(MARK) + 1), 0, -1):
        tail = buf[-n:]
        core = tail.lstrip('\n')
        if len(tail) - len(core) <= 2 and len(core) < len(MARK) and MARK.startswith(core):
            return n
    return 0


class ChatParser(ReplyParser):
    def __init__(self, *, reasoning: bool = False, tools=None, id_factory=new_call_id):
        super().__init__(reasoning=reasoning, tools=tools, state='reasoning' if reasoning else 'content',
                         id_factory=id_factory)
        self.started = False          # first reasoning text seen (a leading <think> is dropped once)
        self.param_string = False
        self.param_pending = ''

    def _fallback(self, out, why, *, drop=False):
        """Unparseable DSML: close any open call and return the rest verbatim as content (or drop a truncated tag)."""
        self.malformed = self.malformed or why
        if self.calls and not self.calls[-1].complete:
            call = self.calls[-1]
            if self.state == 'param':
                if self.param_string:
                    self._args(out, '"')
                else:
                    self._args(out, self._json_value(self.param_pending))
                    self.param_pending = ''
            if self.state in ('param', 'invoke'):
                self._args(out, '}' if call.params else '{}')
        if drop:
            self.buf = ''
        self.state = 'raw'

    @staticmethod
    def _json_value(raw):
        try:
            json.loads(raw)
            return raw
        except ValueError:
            return json.dumps(raw, ensure_ascii=False)

    # ---- state machine -------------------------------------------------------------------------------------
    def _drain(self, out, final):
        while True:
            state = self.state
            if state == 'reasoning':
                if not self.started:
                    if self.buf.startswith(THINK_START):
                        self.buf = self.buf[len(THINK_START):]
                    elif not final and THINK_START.startswith(self.buf):
                        return
                    self.started = True
                i = self.buf.find(THINK_END)
                if i >= 0:
                    self._reason(out, self.buf[:i])
                    self.buf = self.buf[i + len(THINK_END):]
                    self.state = 'content'
                    continue
                hold = 0 if final else held(self.buf, THINK_END)
                self._reason(out, self.buf[:len(self.buf) - hold])
                self.buf = self.buf[len(self.buf) - hold:]
                return
            if state == 'content':
                if not self.tools:
                    self._content(out, self.buf)
                    self.buf = ''
                    return
                i = self.buf.find(MARK)
                if i >= 0:
                    text = self.buf[:i]
                    if text.endswith('\n\n'):
                        text = text[:-2]
                    elif text.endswith('\n'):
                        text = text[:-1]
                    self._content(out, text)
                    self.buf = self.buf[i:]
                    self.state = 'calls'
                    continue
                hold = 0 if final else _held_content(self.buf)
                self._content(out, self.buf[:len(self.buf) - hold])
                self.buf = self.buf[len(self.buf) - hold:]
                return
            if state == 'calls':
                if self.buf.startswith(CALLS_OPEN):
                    self.buf = self.buf[len(CALLS_OPEN):]
                    self.state = 'between'
                    continue
                if self.buf.startswith(INVOKE_OPEN):        # tolerated: invoke without the calls wrapper
                    self.state = 'between'
                    continue
                if CALLS_OPEN.startswith(self.buf) or INVOKE_OPEN.startswith(self.buf):
                    if final:
                        self._fallback(out, 'truncated tool calls opener', drop=True)
                        continue
                    return
                self._fallback(out, 'expected <｜DSML｜ calls>')
                continue
            if state == 'between':
                self.buf = self.buf.lstrip()
                if self.buf.startswith(INVOKE_OPEN):
                    end = self.buf.find('>', len(INVOKE_OPEN))
                    if end < 0:
                        if final:
                            self._fallback(out, 'truncated invoke tag', drop=True)
                            continue
                        return
                    m = _NAME_ATTR.match(self.buf[len(INVOKE_OPEN):end])
                    if not m or not m.group(1):
                        self._fallback(out, 'invalid invoke name')
                        continue
                    full = m.group(1)
                    ns, sep, bare = full.partition('::')
                    name, namespace = (bare, ns) if sep else (full, None)
                    self._start(out, name, namespace)
                    self.buf = self.buf[end + 1:]
                    self.state = 'invoke'
                    continue
                if self.buf.startswith(CALLS_CLOSE):
                    self.buf = self.buf[len(CALLS_CLOSE):]
                    self.state = 'after'
                    continue
                if not self.buf:
                    if final and self.calls:
                        self.malformed = self.malformed or 'missing </｜DSML｜ calls>'
                    return
                if INVOKE_OPEN.startswith(self.buf) or CALLS_CLOSE.startswith(self.buf):
                    if final:
                        self._fallback(out, 'truncated tool calls block', drop=True)
                        continue
                    return
                self._fallback(out, 'unexpected text between tool calls')
                continue
            if state == 'invoke':
                self.buf = self.buf.lstrip()
                call = self.calls[-1]
                if self.buf.startswith(PARAM_OPEN):
                    end = self.buf.find('>', len(PARAM_OPEN))
                    if end < 0:
                        if final:
                            self._fallback(out, 'truncated parameter tag', drop=True)
                            continue
                        return
                    m = _PARAM_ATTR.match(self.buf[len(PARAM_OPEN):end])
                    if not m:
                        self._fallback(out, 'invalid parameter tag')
                        continue
                    key, is_str = m.group(1), m.group(2) == 'true'
                    self._args(out, ('{' if not call.params else ', ') + json.dumps(key, ensure_ascii=False) + ': '
                               + ('"' if is_str else ''))
                    call.params += 1
                    self.param_string = is_str
                    self.param_pending = ''
                    self.buf = self.buf[end + 1:]
                    self.state = 'param'
                    continue
                if self.buf.startswith(INVOKE_CLOSE):
                    self._args(out, '}' if call.params else '{}')
                    call.complete = True
                    self.buf = self.buf[len(INVOKE_CLOSE):]
                    self.state = 'between'
                    continue
                if not self.buf or PARAM_OPEN.startswith(self.buf) or INVOKE_CLOSE.startswith(self.buf):
                    if final:
                        self._fallback(out, 'truncated invoke', drop=True)
                        continue
                    return
                self._fallback(out, 'unexpected text inside invoke')
                continue
            if state == 'param':
                i = self.buf.find(PARAM_CLOSE)
                if i >= 0:
                    value, self.buf = self.buf[:i], self.buf[i + len(PARAM_CLOSE):]
                    if self.param_string:
                        self._args(out, escape(value) + '"')
                    else:
                        self._args(out, self._json_value(self.param_pending + value))
                        self.param_pending = ''
                    self.state = 'invoke'
                    continue
                hold = 0 if final else held(self.buf, PARAM_CLOSE)
                chunk, self.buf = self.buf[:len(self.buf) - hold], self.buf[len(self.buf) - hold:]
                if self.param_string:
                    self._args(out, escape(chunk))
                else:
                    self.param_pending += chunk
                if final:
                    self._fallback(out, 'truncated parameter value', drop=True)
                    continue
                return
            if state == 'after':
                stripped = self.buf.lstrip()
                if not stripped:
                    if final:
                        self.buf = ''
                    return
                if stripped.startswith(CALLS_OPEN) or stripped.startswith(INVOKE_OPEN):
                    self.buf = stripped
                    self.state = 'calls'
                    continue
                if not final and (CALLS_OPEN.startswith(stripped) or INVOKE_OPEN.startswith(stripped)):
                    return
                # The official format allows nothing after the calls block; keep it rather than drop it.
                self.malformed = self.malformed or 'text after tool calls'
                self.state = 'raw'
                continue
            if state == 'raw':
                self._content(out, self.buf)
                self.buf = ''
                return
            raise AssertionError(state)
