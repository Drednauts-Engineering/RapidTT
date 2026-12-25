"""What a request brings, for all formats: OpenAI messages, tools and options, checked and brought into one shape."""
from __future__ import annotations

import copy
import hashlib
import json
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable


class EncodingError(ValueError):
    """A request that the official encoding rejects (maps to HTTP 400)."""


@dataclass(frozen=True)
class ImagePart:
    """An image in a message as the client gave it."""
    where: str                  # in the request, for errors
    url: str                    # data:, http: or https:


@dataclass
class ChatPrompt:
    """The prompt of a conversation, and what is known about the reply to it."""
    ids: list[int]
    parser: Callable            # makes a reply.ReplyParser, which starts where this prompt ends
    thinking: bool              # the reply may have reasoning that the client gets
    tools: list | None          # tool definitions actually rendered (None when absent or tool_choice=none)
    forced: tuple | None = None     # (text for the parser, IDs) that make the reply call a tool, after its reasoning if it has any
    memo_tokens: int = 0        # prompt tokens taken verbatim from earlier generations (TokenMemo)
    images: tuple = ()          # the ImageParts in the order of the prompt; image_input.Images once they are loaded
    others: tuple = ()          # the files that the conversation shows with numbers ahead of their lines, without the numbers, as IDs (numbered.py)
    opening: tuple = ()         # the IDs at the end of the prompt with which the turn of the assistant starts
    text: str = ''              # of a format that renders one


class ReasoningMemo:
    """Optional (``--restore-reasoning``): re-insert the reasoning this server generated for an assistant turn
    when a client sends that turn back without ``reasoning_content``.

    The formats keep reasoning across tool calls (DeepSeek-V4.1 disables ``drop_thinking`` whenever tools are declared),
    but many OpenAI-style harnesses rebuild assistant messages from ``content`` and ``tool_calls`` only. Restoring
    the reasoning gives the prompt the official encoding intends and keeps the turn an append for the prefix
    cache. Keyed by the turn's content and tool calls (name + canonical JSON arguments)."""

    LIMIT = 1024

    def __init__(self):
        self.items: OrderedDict[str, str] = OrderedDict()
        self.lock = threading.Lock()
        self.restored = 0

    @staticmethod
    def key(content, tool_calls):
        calls = []
        for tc in tool_calls or []:
            fn = tc.get('function') or {}
            args = fn.get('arguments')
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    pass
            calls.append([fn.get('name'), json.dumps(args, sort_keys=True, ensure_ascii=False)])
        if isinstance(content, list):
            content = '\n\n'.join(p.get('text', '') for p in content if isinstance(p, dict))
        blob = json.dumps([content or '', calls], ensure_ascii=False)
        return hashlib.sha256(blob.encode('utf-8')).hexdigest()

    def put(self, content, tool_calls, reasoning):
        if not reasoning:
            return
        k = self.key(content, tool_calls)
        with self.lock:
            self.items[k] = reasoning
            self.items.move_to_end(k)
            while len(self.items) > self.LIMIT:
                self.items.popitem(last=False)

    def restore(self, messages):
        out = []
        for m in messages:
            if (isinstance(m, dict) and m.get('role') == 'assistant' and not any(
                    isinstance(m.get(k), str) and m.get(k) for k in ('reasoning_content', 'reasoning', 'thinking'))):
                try:
                    k = self.key(m.get('content'), m.get('tool_calls'))
                except (AttributeError, TypeError):
                    k = None            # normalize() says what is wrong with it
                with self.lock:
                    r = self.items.get(k)
                if r is not None:
                    m = dict(m, reasoning_content=r)
                    self.restored += 1
            out.append(m)
        return out


# ---- options ----------------------------------------------------------------------------------------------------------

def template_options(template_kwargs, reasoning_effort, continue_final_message, known):
    """(chat_template_kwargs, reasoning effort, whether to extend the final message) with the fields that stand in both places.
    ``known``: the names in chat_template_kwargs that the format has beside those of all formats."""
    kw = dict(template_kwargs or {})
    unknown = set(kw) - {'thinking', 'enable_thinking', 'thinking_mode', 'reasoning_effort', 'add_generation_prompt',
                         'continue_final_message', *known}
    if unknown:
        raise EncodingError(f'unsupported chat_template_kwargs: {sorted(unknown)}')
    if 'reasoning_effort' in kw and reasoning_effort is None:
        reasoning_effort = kw['reasoning_effort']
    if kw.get('add_generation_prompt') is False or kw.get('continue_final_message'):
        continue_final_message = True
    return kw, reasoning_effort, continue_final_message


def flag(kw, name, default):
    value = kw.get(name, default)
    if type(value) is not bool:
        raise EncodingError(f'{name} must be a boolean')
    return value


def thinking_mode(kw, reasoning_effort, default):
    mode = kw.get('thinking_mode')
    if mode is None:
        for key in ('thinking', 'enable_thinking'):
            if kw.get(key) is not None:
                if type(kw[key]) is not bool:
                    raise EncodingError(f'{key} must be a boolean')
                mode = 'thinking' if kw[key] else 'chat'
                break
    if mode is None:
        mode = 'chat' if reasoning_effort == 'none' else default
    if mode not in ('chat', 'thinking'):
        raise EncodingError(f'Invalid thinking_mode `{mode}`, should be "chat" or "thinking"')
    return mode


def effort_level(value, levels):
    """A level of the model for an effort that a client names. ``levels``: {any name: name of the model}."""
    level = levels.get(value.strip().lower()) if isinstance(value, str) else None
    if level is None:
        raise EncodingError(f'Invalid reasoning effort: {value}, should be one of {sorted(levels)}')
    return level


# ---- messages ---------------------------------------------------------------------------------------------------------

_TEXT_PARTS = ('text', 'input_text', 'output_text')


def _blocks(content, where, clean):
    """OpenAI content parts -> text and image blocks. anthropic_adapter.py has already made ImageParts of its images."""
    blocks = []
    for j, part in enumerate(content):
        if isinstance(part, str):
            blocks.append({'type': 'text', 'text': clean(part)})
            continue
        if isinstance(part, ImagePart):
            blocks.append({'type': 'image', 'data': part})
            continue
        if not isinstance(part, dict):
            raise EncodingError(f'{where}: content parts must be objects')
        kind = part.get('type')
        if kind in _TEXT_PARTS:
            text = part.get('text')
            if not isinstance(text, str):
                raise EncodingError(f'{where}: text part without a string text')
            blocks.append({'type': 'text', 'text': clean(text)})
        elif kind == 'image_url':
            url = part.get('image_url')
            if isinstance(url, dict):
                url = url.get('url')
            place = f'{where}.content[{j}]'
            if not isinstance(url, str) or not url:
                raise EncodingError(f'{place}: image_url needs a url')
            blocks.append({'type': 'image', 'data': ImagePart(place, url)})
        elif kind in ('image', 'input_image', 'input_audio', 'file', 'video_url'):
            raise EncodingError(f'{where}: {kind} content is not supported (text and image_url are)')
        else:
            raise EncodingError(f'{where}: unsupported content part type {kind!r}')
    return blocks


def _text(content, where, joint, clean):
    """Content parts where no image can be."""
    blocks = _blocks(content, where, clean)
    if any(b['type'] == 'image' for b in blocks):
        raise EncodingError(f'{where}: images can only be in user messages and tool results')
    return blocks if joint is None else joint.join(b['text'] for b in blocks)


ROLES = ('system', 'developer', 'user', 'assistant', 'tool')


def normalize(messages, *, roles=ROLES, joint='', clean=str):
    """Messages with nothing but the fields that a format reads. Content is a string or a list of blocks. ``joint``: what stands
    between the parts of a text where no image can be; None: they stay blocks. ``clean``: what the format does to every text."""
    out = [_normalize(m, f'messages[{i}]', roles, joint, clean) for i, m in enumerate(messages)]
    if not out:
        raise EncodingError('messages must be a non-empty array')
    return out


def _normalize(m, where, roles, joint, clean):
    if not isinstance(m, dict):
        raise EncodingError(f'{where} must be an object')
    role = m.get('role')
    if role not in roles:
        raise EncodingError(f'{where}: unsupported role {role!r}')
    content = m.get('content')
    out: dict[str, Any] = {'role': role}
    if role == 'user':
        if isinstance(content, list):
            out['content'] = _blocks(content, where, clean)
        elif content is None or isinstance(content, str):
            out['content'] = clean(content or '')
        else:
            raise EncodingError(f'{where}: content must be a string, or text and image parts')
    elif role == 'tool':
        if isinstance(content, list):
            out['content'] = _blocks(content, where, clean)
        elif content is None or isinstance(content, str):
            out['content'] = clean(content or '')
        else:
            out['content'] = clean(json.dumps(content, ensure_ascii=False))
        tid = m.get('tool_call_id')
        if tid is not None and not isinstance(tid, str):
            raise EncodingError(f'{where}: tool_call_id must be a string')
        out['tool_call_id'] = tid or ''
        if isinstance(m.get('name'), str):
            out['name'] = m['name']
    else:
        if isinstance(content, list):
            out['content'] = _text(content, where, joint, clean)
        elif content is None or isinstance(content, str):
            out['content'] = clean(content or '')
        else:
            raise EncodingError(f'{where}: content must be a string or text parts')
    if role == 'assistant':
        rc = None
        for key in ('reasoning_content', 'reasoning', 'thinking'):
            if isinstance(m.get(key), str):
                rc = m[key]
                break
        if rc is not None:
            out['reasoning_content'] = clean(rc)
        calls = m.get('tool_calls')
        if calls:
            if not isinstance(calls, list):
                raise EncodingError(f'{where}: tool_calls must be an array')
            norm = []
            for j, tc in enumerate(calls):
                fn = tc.get('function') if isinstance(tc, dict) else None
                if not isinstance(fn, dict) or not isinstance(fn.get('name'), str):
                    raise EncodingError(f'{where}.tool_calls[{j}]: expected function.name')
                args = fn.get('arguments', '{}')
                if args is None:
                    args = '{}'
                call = {'type': 'function', 'function': {'name': fn['name'], 'arguments': args}}
                if tc.get('id'):
                    call['id'] = tc['id']
                ns = tc.get('namespace') or fn.get('namespace')
                if ns is not None:
                    call['namespace'] = ns
                norm.append(call)
            out['tool_calls'] = norm
    return out


def in_call_order(messages):
    """Results of tools in the order of the calls, where each says which call it answers."""
    out, run, places = [], [], {}
    for m in (*messages, None):
        if m and m['role'] == 'tool':
            run.append(m)
            continue
        if all(r['tool_call_id'] in places for r in run):
            run.sort(key=lambda r: places[r['tool_call_id']])
        out += run
        run = []
        if m:
            out.append(m)
            if m['role'] == 'assistant':
                places = {}
                for i, call in enumerate(m.get('tool_calls', ())):
                    places.setdefault(call.get('id'), i)
    return out


def blocks_of(content):
    return [{'type': 'text', 'text': content}] if isinstance(content, str) else content


def check_final(messages, continue_final_message):
    """The final message can be extended if it is an assistant turn, and must be another one if it is to be answered."""
    last = messages[-1]['role']
    if continue_final_message and last != 'assistant':
        raise EncodingError('continue_final_message requires a final assistant message')
    if last == 'assistant' and not continue_final_message:
        # Same as vLLM add_generation_prompt with a trailing assistant: the turn is complete. Nothing to
        # generate would follow its EOS, so ask for an explicit continuation instead of guessing.
        raise EncodingError('the final message is an assistant turn; set continue_final_message to extend it')


def arguments(call):
    """The arguments of a call as an object. What a model or a client got wrong stays readable for the model."""
    given = call['function']['arguments']
    if isinstance(given, str):
        try:
            value = json.loads(given) if given.strip() else {}
        except (ValueError, RecursionError):
            value = None
    else:
        value = given
    return value if isinstance(value, dict) else {'arguments': given}


def tools_from_request(tools):
    """Validate OpenAI ``tools``; keep each function dict as given (the formats render it)."""
    if tools is None:
        return None
    if not isinstance(tools, list):
        raise EncodingError('tools must be an array')
    out = []
    for i, t in enumerate(tools):
        if not isinstance(t, dict):
            raise EncodingError(f'tools[{i}] must be an object')
        if t.get('type', 'function') != 'function':
            raise EncodingError(f'tools[{i}]: only function tools are supported')
        fn = t.get('function')
        if not isinstance(fn, dict) or not isinstance(fn.get('name'), str) or not fn['name']:
            raise EncodingError(f'tools[{i}].function.name is required')
        item = {'type': 'function', 'function': copy.deepcopy(fn)}
        if t.get('namespace') is not None:
            item['namespace'] = t['namespace']
        out.append(item)
    return out or None
