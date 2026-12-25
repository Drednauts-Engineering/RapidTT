"""Reading a reply back while it is generated: what the formats have in common.

ReplyParser.feed() takes the text of a reply in pieces of any size (one token, several, or cut anywhere) and returns Deltas in
order: reasoning, content, and calls of tools with their arguments as JSON. Any cuts give the same result. A format adds its
grammar in _drain(). Text that may still turn into markup of the format is held back there, so markup never leaks to a client.
Output that breaks the grammar is not lost: what cannot be read is returned as content, and ``malformed`` says why.

Control tokens that the grammar is made of come as marks (tokens.py): one character each, which no text can have. So text that
only spells a control token is text, and no mark is ever cut in two.
"""
from __future__ import annotations

import json
import re
import secrets
import string
from dataclasses import dataclass

_ALNUM = string.ascii_letters + string.digits


def new_call_id(prefix='call_'):
    return prefix + ''.join(secrets.choice(_ALNUM) for _ in range(24))


def held(buf, marker):
    """Length of the longest proper suffix of ``buf`` that is a prefix of ``marker``."""
    for n in range(min(len(buf), len(marker) - 1), 0, -1):
        if marker.startswith(buf[-n:]):
            return n
    return 0


def escape(text):
    """Text inside a JSON string. It can be escaped in pieces."""
    return json.dumps(text, ensure_ascii=False)[1:-1]


@dataclass
class Delta:
    kind: str                  # 'reasoning' | 'content' | 'tool_start' | 'tool_args'
    text: str = ''
    index: int = -1
    id: str | None = None
    name: str | None = None
    namespace: str | None = None


@dataclass
class ToolCall:
    index: int
    id: str
    name: str
    namespace: str | None = None
    arguments: str = ''
    complete: bool = False
    params: int = 0

    def openai(self):
        out = {'id': self.id, 'type': 'function', 'function': {'name': self.name, 'arguments': self.arguments}}
        if self.namespace is not None:
            out['namespace'] = self.namespace
        return out


class ReplyParser:
    """``reasoning``: whether the client gets reasoning. ``tools``: the definitions that the prompt has; without any, no call is
    read. ``state``: where in the grammar the reply starts."""

    def __init__(self, *, reasoning: bool = False, tools=None, state: str, id_factory=new_call_id):
        self.thinking = reasoning
        self.tools = tools
        self.state = state
        self.id_factory = id_factory
        self.buf = ''
        self.reasoning_parts: list[str] = []
        self.content_parts: list[str] = []
        self.calls: list[ToolCall] = []
        self.malformed: str | None = None
        self.finished = False

    # ---- public --------------------------------------------------------------------------------------------
    def feed(self, text: str) -> list[Delta]:
        if self.finished:
            raise RuntimeError('parser already finished')
        out: list[Delta] = []
        if text:
            self.buf += text
            self._drain(out, final=False)
        return out

    def finish(self) -> list[Delta]:
        if self.finished:
            return []
        out: list[Delta] = []
        self._drain(out, final=True)
        self.finished = True
        return out

    @property
    def reasoning(self) -> str:
        return ''.join(self.reasoning_parts)

    @property
    def content(self) -> str:
        return ''.join(self.content_parts)

    @property
    def in_reasoning(self) -> bool:
        return self.state == 'reasoning'

    def result(self) -> dict:
        calls = [c.openai() for c in self.calls]
        content = self.content
        return {'reasoning_content': self.reasoning if self.thinking else None,
                'content': (content or None) if calls else content,
                'tool_calls': calls}

    # ---- for a grammar -------------------------------------------------------------------------------------
    def _drain(self, out, final):
        """Take from self.buf what can be read, and append Deltas to ``out``. ``final``: nothing comes any more."""
        raise NotImplementedError

    def _reason(self, out, text):
        if text:
            self.reasoning_parts.append(text)
            out.append(Delta('reasoning', text))

    def _content(self, out, text):
        if text:
            self.content_parts.append(text)
            out.append(Delta('content', text))

    def _problem(self, why):
        self.malformed = self.malformed or why

    def _start(self, out, name, namespace=None):
        call = ToolCall(len(self.calls), self.id_factory(), name, namespace)
        self.calls.append(call)
        out.append(Delta('tool_start', index=call.index, id=call.id, name=name, namespace=namespace))
        return call

    def _args(self, out, text):
        if text:
            call = self.calls[-1]
            call.arguments += text
            out.append(Delta('tool_args', text, index=call.index, id=call.id))


class StopMatcher:
    """OpenAI ``stop`` strings over streamed text: never emits a stop string or a prefix that may become one."""

    def __init__(self, stops, include: bool = False):
        self.stops = [s for s in (stops or []) if s]
        self.include = include
        self.buf = ''
        self.hit: str | None = None

    def feed(self, text: str) -> str:
        if self.hit is not None:
            return ''
        if not self.stops:
            return text
        self.buf += text
        best = None
        for s in self.stops:
            i = self.buf.find(s)
            if i >= 0 and (best is None or i < best[0] or (i == best[0] and len(s) > len(best[1]))):
                best = (i, s)
        if best is not None:
            i, s = best
            self.hit = s
            out = self.buf[:i + (len(s) if self.include else 0)]
            self.buf = ''
            return out
        keep = 0
        for s in self.stops:
            keep = max(keep, held(self.buf, s))
        out, self.buf = self.buf[:len(self.buf) - keep], self.buf[len(self.buf) - keep:]
        return out

    def flush(self) -> str:
        out, self.buf = ('' if self.hit is not None else self.buf), ''
        return out


# ---- arguments that the model writes as text -------------------------------------------------------------------------

_KINDS = {dict: 'object', list: 'array', str: 'string', bool: 'boolean', int: 'integer', float: 'number', type(None): 'null'}


def kinds(schema, root, refs=None):
    """The JSON types that a value of this schema can have; None if the schema does not say. Every keyword narrows them.
    ``refs``: the types of the references that were followed already."""
    if not isinstance(schema, dict):
        return None
    refs, found = {} if refs is None else refs, []
    ref = schema.get('$ref')
    if isinstance(ref, str) and ref.startswith('#'):
        if ref not in refs:
            node, refs[ref] = root, None
            for part in ref[1:].split('/')[1:]:
                node = node.get(part.replace('~1', '/').replace('~0', '~')) if isinstance(node, dict) else None
            refs[ref] = kinds(node, root, refs)
        found.append(refs[ref])
    declared = schema.get('type')
    declared = [declared] if isinstance(declared, str) else declared
    if isinstance(declared, list) and declared and all(isinstance(t, str) for t in declared):
        found.append(set(declared))
    if isinstance(schema.get('enum'), list) and schema['enum']:
        found.append({_KINDS[type(v)] for v in schema['enum']})
    if 'const' in schema:
        found.append({_KINDS[type(schema['const'])]})
    for key in ('anyOf', 'oneOf'):
        if isinstance(schema.get(key), list) and schema[key]:
            branches = [kinds(s, root, refs) for s in schema[key]]
            found.append(None if None in branches else set().union(*branches))
    if isinstance(schema.get('allOf'), list):
        found += [kinds(s, root, refs) for s in schema['allOf']]
    found = [k | {'integer'} if 'number' in k else k for k in found if k is not None]
    return set.intersection(*found) or None if found else None


def _no_constant(name):
    raise ValueError(f'{name} is not JSON')


def json_value(raw, allowed):
    """The JSON of an argument that the model wrote as ``raw``. A string and the JSON of a number look the same there, so what the
    schema allows decides: text stays text where it can be a string, unless it is a value of another type that is allowed too."""
    if allowed == {'string'}:
        return json.dumps(raw, ensure_ascii=False)
    try:
        value = json.loads(raw, parse_constant=_no_constant)
    except (ValueError, RecursionError):
        word = raw.strip()
        if allowed and 'string' not in allowed:                     # as Python spells them
            if 'boolean' in allowed and word.lower() in ('true', 'false'):
                return word.lower()
            if 'null' in allowed and word == 'None':
                return 'null'
        return json.dumps(raw, ensure_ascii=False)
    kind = _KINDS[type(value)]
    if allowed and 'string' in allowed and (kind == 'string' or kind not in allowed):
        return json.dumps(raw, ensure_ascii=False)
    if allowed and kind == 'number' and 'number' not in allowed and 'integer' in allowed and value.is_integer():
        return str(int(value))
    return raw.strip()


class TextArguments(ReplyParser):
    """For formats that write every argument as text of its own, whatever its type. Strings are streamed; an argument that may be
    something else becomes JSON when it is complete. ``arguments`` of a call is valid JSON also where the reply ends inside it."""

    def __init__(self, **options):
        super().__init__(**options)
        functions = [t['function'] for t in self.tools or ()]
        self.schemas = {f['name']: f['parameters'] if isinstance(f.get('parameters'), dict) else {} for f in functions}
        self.allowed = None             # kinds() of the argument that is being written, None when there is none
        self.value = None               # what there is of one that is no string

    def _argument(self, out, key):
        """An argument starts."""
        call = self.calls[-1]
        schema = self.schemas.get(call.name, {})
        properties = schema.get('properties')
        known = isinstance(properties, dict) and key in properties
        self.allowed = kinds(properties[key] if known else schema.get('additionalProperties'), schema)
        self.value = None if self.allowed == {'string'} else ''
        self._args(out, (', ' if call.params else '{') + json.dumps(key, ensure_ascii=False) + (': "' if self.value is None else ': '))
        call.params += 1

    def _value(self, out, text, end=False):
        if self.value is None:
            self._args(out, escape(text) + ('"' if end else ''))
        else:
            self.value += text
            if end:
                self._args(out, json_value(self.value, self.allowed))

    def _until(self, out, text, mark, end, state):
        """The value of an argument up to ``end``, after which ``state`` follows."""
        at = text.find(end)
        if at >= 0:
            self._value(out, text[:at], end=True)
            self.state = state
            return text[at+len(end):]
        at = len(text) - (held(text, end) if mark is None else 0)
        self._value(out, text[:at])
        return text[at:]

    def _end_call(self, out):
        call = self.calls[-1]
        self._args(out, '}' if call.params else '{}')
        call.complete = True

    def _abort(self, out):
        """Something else follows inside a call, or nothing: what there is of it stands."""
        if self.state == 'value':
            self._value(out, '', end=True)
        self._end_call(out)
        self.calls[-1].complete = False
        self._problem('incomplete tool call')


# ---- grammars made of marks ------------------------------------------------------------------------------------------------

_MARK = re.compile('[\ud800-\udfff]')


class MarkedParser(ReplyParser):
    """For formats whose control tokens divide a reply. Each state has a method _in_STATE(out, text, mark), which gets the text up to
    the next mark and returns what it leaves of it. ``mark`` is the one that follows, '' at the end of the reply, and None if the
    text may go on: then a method leaves what it cannot decide yet. The mark itself goes to _mark(out, mark, left), with the text
    that was left before it."""

    blank = True                        # there was only white space since the reasoning or the last call

    def _drain(self, out, final):
        while True:
            found = _MARK.search(self.buf)
            text, mark = (self.buf[:found.start()], found.group()) if found else (self.buf, '' if final else None)
            while text:
                state, size = self.state, len(text)
                text = getattr(self, '_in_'+state)(out, text, mark)
                if self.state == state and len(text) == size:
                    break
            if mark is None:
                self.buf = text
                return
            self.buf = self.buf[found.end():] if found else ''
            self._mark(out, mark, text)
            if not found:
                return

    def _in_reasoning(self, out, text, mark):
        self._reason(out, text)
        return ''

    def _in_content(self, out, text, mark):
        if self.blank and not text.strip():
            return text                 # white space before a call is no answer
        self.blank = False
        self._content(out, text)
        return ''

    def _spell(self, out, token):
        """A control token that makes no sense where it stands is text."""
        if self.state == 'reasoning':
            self._reason(out, token)
        else:
            self.state, self.blank = 'content', False
            self._content(out, token)

    @staticmethod
    def _unfinished(text, *tags):
        """Whether the text can be the beginning of a tag. One that has attributes stands in ``tags`` without its end."""
        return any(tag.startswith(text) or not tag.endswith('>') and text.startswith(tag) and '>' not in text for tag in tags)
