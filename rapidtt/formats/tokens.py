"""The tokens of a model: the bytes of every ID, text to IDs and back.

Tokenizer is what every format has. MarkedTokenizer is for formats whose grammar is made of control tokens: it makes a prompt of
pieces, each a control token or a text, so that text which only spells a control token stays text. In the text of a reply such a
token is a mark, a character that no text has: a lone surrogate, which no UTF-8 decodes to.
"""
from __future__ import annotations

import codecs
import hashlib
import re
import threading
from array import array
from collections import OrderedDict
from pathlib import Path

FIRST_MARK = 0xD800
_SPELLED = re.compile(r'<\|[^<|>\s]+\|>|</?\w+>|\[/?[A-Z_]+\]')         # what control tokens look like, in all formats


def _bytes_to_unicode():
    # GPT-2 / tokenizers ByteLevel table.
    bs = list(range(ord('!'), ord('~') + 1)) + list(range(ord('¡'), ord('¬') + 1)) + list(range(ord('®'), ord('ÿ') + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


BYTE_ENCODER = _bytes_to_unicode()
BYTE_DECODER = {c: b for b, c in BYTE_ENCODER.items()}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def release_file(directory, name, digest, official):
    """A file of the release, which must be the one that its format was written for."""
    path = Path(directory)/name
    if not path.is_file():
        raise FileNotFoundError(f'missing {path}')
    if sha256(path) != digest:
        raise ValueError(f'{path} is not the tokenizer of {official}')
    return path


def tiktoken_bpe(ranks, pattern):
    """A Tokenizer of the tokenizers library that splits text as tiktoken does with these ranks, {bytes: ID}.

    tiktoken always joins the two neighbours whose joint token has the lowest rank. So every way to split a token in two others is
    a merge here, in the order of the joint tokens. It takes a whole word that is a token as it is, which is ignore_merges."""
    from tokenizers import Regex, Tokenizer as Fast, decoders, models, pre_tokenizers
    table = str.maketrans({chr(b): c for b, c in BYTE_ENCODER.items()})
    text = {token: token.decode('latin-1').translate(table) for token in ranks}
    merges = [(text[a], text[b]) for token in sorted(ranks, key=ranks.get) for i in range(1, len(token))
              if (a := token[:i]) in ranks and (b := token[i:]) in ranks]
    fast = Fast(models.BPE({text[token]: rank for token, rank in ranks.items()}, merges, ignore_merges=True))
    fast.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(pattern), 'isolated'),
                                                  pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    fast.decoder = decoders.ByteLevel()
    return fast


class TokenMemo:
    """Remember the exact IDs the model generated for an assistant turn (keyed by their decoded text).

    When a client sends that turn back verbatim, the prompt text is unchanged but its token split is the
    model's own instead of a fresh BPE split, so the KV prefix cache matches token for token. A hit is used
    only if the decoded IDs equal the rendered span exactly and the span starts and ends on template control
    tokens, so the result is the official prompt text with an equally valid tokenization of it.
    """
    LIMIT = 512

    def __init__(self):
        self.items: OrderedDict[str, tuple[str, tuple[int, ...]]] = OrderedDict()
        self.lock = threading.Lock()
        self.hits = self.stores = 0

    @staticmethod
    def key(text):
        return hashlib.sha256(text.encode('utf-8', 'surrogatepass')).hexdigest()

    def put(self, text, ids):
        if not text or not ids:
            return
        k = self.key(text)
        with self.lock:
            self.items[k] = (text, tuple(ids))
            self.items.move_to_end(k)
            self.stores += 1
            while len(self.items) > self.LIMIT:
                self.items.popitem(last=False)

    def get(self, text):
        k = self.key(text)
        with self.lock:
            item = self.items.get(k)
            if item is None or item[0] != text:
                return None
            self.items.move_to_end(k)
            return item[1]


class IncrementalDetokenizer:
    """IDs -> text deltas. Incomplete UTF-8 sequences wait for their continuation bytes."""

    def __init__(self, tokenizer: 'Tokenizer', *, skip_special_tokens: bool = True):
        self.t = tokenizer
        self.skip = tokenizer.special_ids if skip_special_tokens else frozenset()
        self.decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
        self.ids: list[int] = []
        self.text = ''

    def push(self, ids) -> str:
        data = []
        for i in ids:
            i = int(i)
            self.ids.append(i)
            if i not in self.skip:
                data.append(self.t.id_bytes[i])
        if not data:
            return ''
        delta = self.decoder.decode(b''.join(data))
        self.text += delta
        return delta

    def flush(self) -> str:
        delta = self.decoder.decode(b'', final=True)
        self.text += delta
        return delta


class MarkedDetokenizer(IncrementalDetokenizer):
    """The same, with a mark for every control token that the grammar of replies knows."""

    def push(self, ids) -> str:
        delta = ''
        for i in map(int, ids):
            self.ids.append(i)
            if i in self.t.marks:
                delta += self.decoder.decode(b'', final=True) + self.t.marks[i]     # which also resets the decoder
            elif i not in self.skip:
                delta += self.decoder.decode(self.t.id_bytes[i])
        self.text += delta
        return delta


class Tokenizer:
    """What the server needs of the tokens of any format. A format sets the fields and adds encode() and render_chat().

    ``plain``: a Tokenizer of the tokenizers library that knows no control tokens."""
    CACHED = 256                # characters from which the IDs of a text are kept for the next turn of its conversation
    KEEP = 16 << 20             # characters of the texts that are kept
    file: str                   # of the release, with the vocabulary
    id_bytes: list              # [ID]
    special_ids: frozenset      # not shown to clients, unless one asks for them
    eos_ids: frozenset          # a reply ends with any of them
    think_end: int              # ends the reasoning
    vocab_size: int
    versions: dict              # digests of the files that decide about prompts, for /version
    official: str               # the name of the format in errors
    defaults: dict              # DEFAULTS of the format

    def __init__(self, plain):
        self.plain = plain
        self.memo = TokenMemo()
        self.known: OrderedDict[str, array] = OrderedDict()
        self.known_size = 0
        self.lock = threading.Lock()

    def _split(self, text):
        """IDs of ordinary text. encode_batch_fast() lets other threads run meanwhile, encode() does not."""
        return self.plain.encode_batch_fast([text], add_special_tokens=False)[0].ids

    argument = None             # how a model writes a text into the argument of a tool, if other than it is: a function of the text

    def encode_text(self, text) -> list[int]:
        """The IDs of text, whatever control tokens it spells. Every turn of a conversation brings its long texts again."""
        if len(text) < self.CACHED:
            return self._split(text)
        with self.lock:
            ids = self.known.get(text)
            if ids is not None:
                self.known.move_to_end(text)
                return ids.tolist()
        ids = self._split(text)
        with self.lock:
            if text not in self.known:
                self.known[text] = array('i', ids)
                self.known_size += len(text)
            while self.known_size > self.KEEP:
                self.known_size -= len(self.known.popitem(last=False)[0])
        return ids

    def decode(self, ids, *, skip_special_tokens: bool = True) -> str:
        skip = self.special_ids if skip_special_tokens else ()
        data = b''.join(self.id_bytes[i] for i in ids if i not in skip)
        return data.decode('utf-8', errors='replace')

    def token_text(self, i: int) -> str:
        """Display form of one token (OpenAI logprobs ``token``); partial UTF-8 pieces decode with U+FFFD."""
        return self.id_bytes[i].decode('utf-8', errors='replace')

    def token_bytes(self, i: int) -> list[int]:
        """OpenAI logprobs ``bytes``: the raw UTF-8 bytes of one token."""
        return list(self.id_bytes[i])

    def detokenizer(self, *, skip_special_tokens: bool = True) -> IncrementalDetokenizer:
        return IncrementalDetokenizer(self, skip_special_tokens=skip_special_tokens)

    def reply_detokenizer(self, *, skip_special_tokens: bool = True) -> IncrementalDetokenizer:
        """For the parser of a reply."""
        return self.detokenizer(skip_special_tokens=skip_special_tokens)


class MarkedTokenizer(Tokenizer):
    """``ids``: {text of a control token: ID}. ``controls``: those of which prompts and replies are made; marks is {ID: character}
    for them."""
    JOIN = False                        # whether neighbouring texts of a prompt are one text for the tokenizer

    def __init__(self, plain, id_bytes, ids, controls, eos, bos=None):
        super().__init__(plain)
        self.id_bytes, self.control_ids, self.bos = id_bytes, ids, bos
        self.vocab_size = len(id_bytes)
        self.special_ids = frozenset(ids.values())
        self.eos_ids = frozenset(eos)
        self.marks = {ids[name]: chr(FIRST_MARK+n) for n, name in enumerate(controls)}

    def encode(self, text: str, *, add_bos: bool = False) -> list[int]:
        """Raw text -> IDs, with a control token where the text spells one (as vLLM does for /v1/completions)."""
        out, at = [], 0
        for match in _SPELLED.finditer(text):
            i = self.control_ids.get(match.group())
            if i is not None:
                out += self.encode_text(text[at:match.start()])
                out.append(i)
                at = match.end()
        out += self.encode_text(text[at:])
        return [self.bos]+out if add_bos and self.bos is not None and out[:1] != [self.bos] else out

    def reply_detokenizer(self, *, skip_special_tokens: bool = True) -> MarkedDetokenizer:
        return MarkedDetokenizer(self, skip_special_tokens=skip_special_tokens)

    # ---- prompts: lists of pieces, an ID of a control token or a text ----------------------------------------
    def _encode_pieces(self, pieces):
        out, texts = [], []
        for piece in (*pieces, None):
            if type(piece) is str:
                texts.append(piece)
                continue
            for text in (''.join(texts),) if self.JOIN else texts:
                out += self.encode_text(text)
            texts.clear()
            if piece is not None:
                out.append(piece)
        return out

    def marked(self, pieces) -> str:
        return ''.join(p if type(p) is str else self.marks[p] for p in pieces)

    def encode_pieces(self, pieces, replies=(), use_memo=True) -> tuple[list[int], int]:
        """The IDs of a prompt, and how many of them are of remembered replies. ``replies``: (start, end) in ``pieces`` of what the
        model wrote after a prompt like this one, up to the token that ended it. A reply that is remembered keeps the IDs that the
        model generated, so the KV of the last turn fits."""
        out, at, used = [], 0, 0
        for start, end in replies if use_memo and self.memo.items else ():
            ids = self.memo.get(self.marked(pieces[start:end]))
            if ids is not None:
                out += self._encode_pieces(pieces[at:start])
                out += ids
                at, used = end, used+len(ids)
        out += self._encode_pieces(pieces[at:])
        self.memo.hits += used > 0
        return out, used

    def remember(self, generated_ids) -> None:
        """Record a finished reply for the prompt of the next turn."""
        ids = list(generated_ids)
        if ids and ids[-1] in self.eos_ids and all(i in self.marks or i not in self.special_ids for i in ids):
            detok = self.reply_detokenizer()
            self.memo.put(detok.push(ids) + detok.flush(), ids)
