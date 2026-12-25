"""Texts with a number ahead of every line, as the tools of agents show files, without the numbers. Whoever writes such a file again, or a part of it, writes what the file has, and so
his drafts come from here (lookup.Copies) and not from what the tool has said. A model that writes the arguments of its tools as JSON writes \\n for the end of a line there, so for it
they come from the same texts as strings of JSON, with and without numbers.

    >>> plain('x.py:\\n     7\\tdef f():\\n     8\\t    return 1\\n     9\\t\\n')
    ['def f():\\n    return 1\\n\\n']"""
from collections import OrderedDict
import re
import threading

from .worker_proto import OTHERS

LEAST = 3                           # lines with the numbers n, n+1, n+2. Fewer can be anything
# What stands between the number and the line: a tab (cat -n, most agents), an arrow, a bar, or as grep -n has it, a colon, and a dash ahead of the lines around those that it has found.
# An empty line can be without it.
LINE = re.compile('[ \\t]*(\\d{1,7})(\\t|\u2192| ?[|\u2502]|[:-])?(.*)', re.S)
KINDS = {'\t': 'tab', '\u2192': 'arrow', '|': 'bar', '\u2502': 'bar', ':': 'grep', '-': 'grep'}


def plain(text):
    """What the numbered stretches of a text say without their numbers, one after the other."""
    found, lines, want, kind = [], [], 0, None
    for line in [*text.splitlines(True), '']:
        number, mark, rest = match.groups() if (match := LINE.fullmatch(line)) else (None, None, None)
        this = KINDS.get((mark or '').strip(' '))
        goes_on = number and int(number) == want and (this == kind or not this and not rest.strip())
        if not goes_on:
            if len(lines) >= LEAST:
                # Behind a bar or a colon there can be a space that is not of the line: then all have it.
                if kind in ('bar', 'grep') and all(x[0] == ' ' for x in lines if x.strip()):
                    lines = [x.removeprefix(' ') for x in lines]
                found.append(''.join(lines))
            lines, kind = [], this
        if goes_on or this:
            lines.append(rest)
            want = int(number)+1
    return found


def words(content):
    """The texts of a message: OpenAI has one, or a list of parts."""
    if isinstance(content, str):
        return [content]
    return [part['text'] for part in content if isinstance(part, dict) and isinstance(part.get('text'), str)] if isinstance(content, list) else []


class Shown:
    """The files that a conversation shows so, as IDs: what a request has as `others` (worker_proto.py). encode, argument: Tokenizer.encode_text and Tokenizer.argument. The same ones
    come again with every turn, so those of the last conversations are remembered."""
    KEPT = 4*OTHERS                 # tokens

    def __init__(self, encode, argument=None):
        self.encode, self.argument, self.known, self.size, self.lock = encode, argument, OrderedDict(), 0, threading.Lock()

    def said(self, text, tools):
        """What the reply can write again of a text, other than it stands there."""
        some = plain(text)
        if not tools or self.argument is None:
            return some
        return [self.argument(t) for t in some or ([text] if text.count('\n') >= LEAST else [])]

    def texts(self, messages, tools=False):
        """(IDs, ...) of what the tools and the user have shown, the newest behind the others: as many as fit into OTHERS, and none of which only a part does. tools: the reply can call some."""
        found, left = {}, OTHERS
        for message in reversed(messages):
            if not isinstance(message, dict) or message.get('role') not in ('tool', 'function', 'user'):
                continue
            for text in reversed([shown for part in words(message.get('content')) for shown in self.said(part, tools)]):
                if text in found or len(text) > 16*left:            # no language has so few tokens
                    continue
                ids = self.ids(text)
                if 0 < len(ids) <= left:
                    found[text] = ids
                    left -= len(ids)
        return (*reversed(found.values()),)

    def ids(self, text):
        with self.lock:
            if text in self.known:
                self.known.move_to_end(text)
                return self.known[text]
        ids = self.encode(text)
        with self.lock:
            if text not in self.known:
                self.known[text] = ids
                self.size += len(ids)
                while self.size > self.KEPT:
                    self.size -= len(self.known.popitem(last=False)[1])
        return ids
