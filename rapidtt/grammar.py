from __future__ import annotations

import json
import os
import threading

import numpy as np

from .spec import MODEL

try:
    import llguidance
except ImportError:
    llguidance = None

_lock = threading.RLock()
_tok = _lltok = None


def available() -> bool:
    return llguidance is not None


def _enabled():
    if not available() and os.environ.get('RAPIDTT_REQUIRE_GRAMMAR') == '1':
        raise ValueError('grammar decoding requires llguidance')
    return available()


def register_tokenizer(tok):
    global _tok, _lltok
    with _lock:
        if tok is not _tok:
            _tok, _lltok = tok, None


def _eos(tok):
    return MODEL.eos if MODEL.eos in tok.eos_ids else next(iter(tok.eos_ids))


def get_lltokenizer(tok=None):
    global _lltok
    if not _enabled():
        return None
    with _lock:
        if tok is not None:
            register_tokenizer(tok)
        if _tok is None:
            from .chat_format import tokenizer
            register_tokenizer(tokenizer(os.environ.get('RAPIDTT_TOKENIZER_DIR')))
        if _lltok is None:
            data = json.loads(_tok.plain.to_str())
            data['added_tokens'] = [
                dict(id=i, content=_tok.id_bytes[i].decode('utf-8', 'replace'), special=True,
                     single_word=False, lstrip=False, rstrip=False, normalized=False)
                for i in range(len(data['model']['vocab']), _tok.vocab_size)]
            _lltok = llguidance.LLTokenizer(json.dumps(data), n_vocab=_tok.vocab_size, eos_token=_eos(_tok))
        return _lltok


def validate_json_schema(schema_json: str) -> None:
    if _enabled():
        try:
            grammar = llguidance.LLMatcher.grammar_from_json_schema(schema_json)
            err = llguidance.LLMatcher.validate_grammar(grammar)
        except Exception as exc:
            raise ValueError(f'invalid JSON schema: {exc}') from exc
        if err:
            raise ValueError(f'invalid JSON schema: {err}')


class GrammarState:
    def __init__(self, lltok, schema_json: str, *, vocab_size: int, eos_token: int, after_token: int | None = None):
        self.vocab_size, self.eos_token = vocab_size, eos_token
        self.active = after_token is None
        self.after_token = after_token
        self._failed = False
        self._mask_ready = False
        self._buf = np.empty((vocab_size + 31) // 32, dtype=np.uint32)
        self._matcher = llguidance.LLMatcher(lltok, llguidance.LLMatcher.grammar_from_json_schema(schema_json))

    def _ensure_mask(self) -> None:
        if not self._mask_ready:
            self._matcher.unsafe_compute_mask_ptr(self._buf.ctypes.data, self._buf.nbytes)
            self._mask_ready = True

    def is_allowed(self, tok: int) -> bool:
        if not self.active or self._failed:
            return True
        tok = int(tok)
        if not 0 <= tok < self.vocab_size:
            return False
        self._ensure_mask()
        if self._matcher.is_error():
            return tok == self.eos_token
        return bool((int(self._buf[tok >> 5]) >> (tok & 31)) & 1)

    def allowed_mask(self) -> np.ndarray | None:
        if not self.active or self._failed:
            return None
        self._ensure_mask()
        allowed = np.unpackbits(self._buf.view(np.uint8), bitorder='little')[:self.vocab_size]
        if self._matcher.is_error() or not allowed.any():
            allowed.fill(0)
            allowed[self.eos_token] = 1
        return allowed

    def mask_logits(self, row: np.ndarray) -> np.ndarray:
        allowed = self.allowed_mask()
        if allowed is None:
            return row
        masked = row.astype(np.float32, copy=True)
        masked[allowed == 0] = -np.inf
        return masked

    def consume(self, tok: int) -> None:
        self._mask_ready = False
        if not self.active:
            if int(tok) == self.after_token:
                self.active = True
            return
        if not self._failed and not self._matcher.is_stopped():
            self._failed = not self._matcher.consume_token(int(tok))


def create(schema_json: str, *, after_token: int | None = None) -> GrammarState | None:
    with _lock:
        lltok = get_lltokenizer()
        if lltok is None:
            return None
        tok = _tok
    return GrammarState(lltok, schema_json, vocab_size=tok.vocab_size, eos_token=_eos(tok), after_token=after_token)
