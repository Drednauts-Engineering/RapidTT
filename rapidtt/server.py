"""RapidTT OpenAI-compatible HTTP/SSE server (standard library, tokenizers and Pillow).

Routes
  GET  /health /healthz /ready /v1/health /ping  200 when both ranks are warm, else 503 (JSON body either way)
  GET  /v1/models  /v1/models/{id}             OpenAI model cards (max_model_len)
  POST /v1/chat/completions                    OpenAI chat (stream / tools / reasoning_content / logprobs ...)
  POST /v1/completions                         OpenAI legacy completions (string or token-ID prompts, echo)
  POST /v1/messages  /v1/messages/count_tokens Anthropic Messages API (Claude Code et al.)
  POST /tokenize /detokenize (+ /v1/...)       vLLM-style tokenizer endpoints
  GET  /version /metrics /                     build info, Prometheus text, index

``python -m rapidtt.server --backend mock`` serves the deterministic MockBackend (no device). ``bin/rapidtt serve``
builds the backend of the two ranks and calls ``run_app()``.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import signal
import sys
import time
import traceback
import urllib.parse
from dataclasses import replace
from email.utils import formatdate
from http import HTTPStatus

from . import grammar
from .chat_format import NAME, Delta, EncodingError, ReasoningMemo, StopMatcher, tokenizer, tools_from_request
from .engine import Engine
from .engine_service import EngineRequest, EngineService, MockBackend
from .image_input import ImageError, Ledger, expand, released
from .numbered import Shown
from .server_args import add_server_args  # noqa: F401 (re-export)
from .server_metrics import Metrics
from .server_protocol import (CONTEXT, APIError, bad, coalesce, common, finish_reason, legacy_functions,
                              logprobs_chat, logprobs_legacy, merge_extra_body, model_card, now,
                              response_format, response_format_grammar, rid, tool_choice, usage)
from .spec import LAYOUT, MODEL
from .think_guard import GuardConfig

VERSION = '1.0.0'
MAX_HEADER_BYTES = 64 << 10
MAX_HEADERS = 128


class EngineFailure(Exception):
    def __init__(self, message, fatal=False):
        super().__init__(message)
        self.fatal = fatal


# ==== HTTP plumbing ================================================================================================

class Conn:
    """One client connection with a small push-back buffer (pipelined bytes seen by the disconnect watcher)."""

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, write_timeout=None):
        self.reader, self.writer = reader, writer
        self.pending = bytearray()
        self.closed = False
        self.write_timeout = write_timeout     # a client that stops reading is dropped after this
        self.request_id = None
        peer = writer.get_extra_info('peername')
        self.peer = f'{peer[0]}:{peer[1]}' if isinstance(peer, tuple) else str(peer)

    async def readline(self, limit):
        i = self.pending.find(b'\n')
        if i >= 0:
            line = bytes(self.pending[:i + 1])
            del self.pending[:i + 1]
            return line
        head = bytes(self.pending)
        self.pending.clear()
        line = head + await self.reader.readuntil(b'\n')
        if len(line) > limit:
            raise APIError(431, 'request header too large')
        return line

    async def readexactly(self, n):
        if self.pending:
            take = bytes(self.pending[:n])
            del self.pending[:n]
            if len(take) == n:
                return take
            return take + await self.reader.readexactly(n - len(take))
        return await self.reader.readexactly(n)

    async def write(self, data: bytes):
        if self.closed:
            raise ConnectionResetError('client went away')
        self.writer.write(data)
        if self.write_timeout:
            try:
                await asyncio.wait_for(self.writer.drain(), self.write_timeout)
            except asyncio.TimeoutError:
                # A stalled reader: treat it like a disconnect (the handlers cancel the engine request).
                self.closed = True
                self.writer.transport.abort()
                raise ConnectionResetError(f'client did not read for {self.write_timeout}s') from None
        else:
            await self.writer.drain()


_HALF = re.compile('[\ud800-\udfff]')


def _whole(value):
    """JSON without halves of a character, which clients send that cut a text inside an emoji. No encoder takes them."""
    if isinstance(value, str):
        return value.encode('utf-16', 'surrogatepass').decode('utf-16', 'replace') if _HALF.search(value) else value
    if isinstance(value, list):
        return [_whole(v) for v in value]
    return {_whole(k): _whole(v) for k, v in value.items()} if isinstance(value, dict) else value


class Request:
    def __init__(self, method, target, version, headers, body, conn):
        self.method, self.target, self.version, self.headers, self.body, self.conn = (
            method, target, version, headers, body, conn)
        parts = urllib.parse.urlsplit(target)
        self.path = urllib.parse.unquote(parts.path) or '/'
        self.query = dict(urllib.parse.parse_qsl(parts.query))
        conn_hdr = headers.get('connection', '').lower()
        self.keep_alive = (version == 'HTTP/1.1' and 'close' not in conn_hdr) or 'keep-alive' in conn_hdr

    def json(self):
        if not self.body:
            raise bad('request body must be a JSON object')
        try:
            data = json.loads(self.body)
            if b'\\ud' in self.body.lower():
                data = _whole(data)
        except (ValueError, UnicodeDecodeError) as exc:
            raise bad(f'invalid JSON body: {exc}') from None
        except RecursionError:
            raise bad('invalid JSON body: nested too deeply') from None
        if not isinstance(data, dict):
            raise bad('request body must be a JSON object')
        return data


async def read_request(conn: Conn, max_body: int):
    try:
        line = await conn.readline(MAX_HEADER_BYTES)
    except (asyncio.IncompleteReadError, ConnectionError):
        return None
    except asyncio.LimitOverrunError:
        raise APIError(431, 'request line too long')
    if not line.strip():
        line = await conn.readline(MAX_HEADER_BYTES)
        if not line.strip():
            return None
    try:
        method, target, version = line.decode('latin-1').strip().split(' ', 2)
    except ValueError:
        raise APIError(400, 'malformed request line')
    if version not in ('HTTP/1.1', 'HTTP/1.0'):
        raise APIError(505, 'HTTP version not supported')
    headers, size = {}, 0
    while True:
        h = await conn.readline(MAX_HEADER_BYTES)
        size += len(h)
        if size > MAX_HEADER_BYTES or len(headers) > MAX_HEADERS:
            raise APIError(431, 'request headers too large')
        if h in (b'\r\n', b'\n'):
            break
        name, _, value = h.decode('latin-1').partition(':')
        if not _:
            raise APIError(400, 'malformed header')
        key = name.strip().lower()
        headers[key] = (headers[key] + ', ' + value.strip()) if key in headers else value.strip()
    body = b''
    te = headers.get('transfer-encoding', '').lower()
    if headers.get('expect', '').lower() == '100-continue' and (te or headers.get('content-length', '0') != '0'):
        await conn.write(b'HTTP/1.1 100 Continue\r\n\r\n')
    if 'chunked' in te:
        parts, total = [], 0
        while True:
            sz = (await conn.readline(4096)).split(b';')[0].strip()
            n = int(sz, 16)
            if n == 0:
                while (await conn.readline(MAX_HEADER_BYTES)) not in (b'\r\n', b'\n'):
                    pass
                break
            total += n
            if total > max_body:
                raise APIError(413, f'request body exceeds {max_body} bytes', code='payload_too_large')
            parts.append(await conn.readexactly(n))
            await conn.readexactly(2)
        body = b''.join(parts)
    elif 'content-length' in headers:
        try:
            n = int(headers['content-length'])
        except ValueError:
            raise APIError(400, 'invalid Content-Length')
        if n < 0:
            raise APIError(400, 'invalid Content-Length')
        if n > max_body:
            raise APIError(413, f'request body exceeds {max_body} bytes', code='payload_too_large')
        body = await conn.readexactly(n) if n else b''
    return Request(method.upper(), target, version, headers, body, conn)


def _reason(status):
    try:
        return HTTPStatus(status).phrase
    except ValueError:
        return 'Unknown'


class SSE:
    """Server-sent events over chunked transfer encoding (keeps HTTP/1.1 connections reusable)."""

    def __init__(self, conn: Conn, headers: dict):
        self.conn, self.headers, self.started = conn, headers, False

    async def start(self):
        head = ['HTTP/1.1 200 OK', 'Content-Type: text/event-stream; charset=utf-8', 'Cache-Control: no-cache',
                'X-Accel-Buffering: no', 'Transfer-Encoding: chunked', 'Connection: keep-alive']
        head += [f'{k}: {v}' for k, v in self.headers.items()]
        await self.conn.write(('\r\n'.join(head) + '\r\n\r\n').encode('latin-1'))
        self.started = True

    async def raw(self, text: str):
        data = text.encode('utf-8')
        await self.conn.write(b'%x\r\n%s\r\n' % (len(data), data))

    async def send(self, obj, event=None):
        payload = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False, separators=(',', ':'))
        await self.raw((f'event: {event}\n' if event else '') + f'data: {payload}\n\n')

    async def end(self):
        await self.conn.write(b'0\r\n\r\n')


# ==== one generated choice ========================================================================================

class Piece:
    __slots__ = ('deltas', 'text', 'lps')

    def __init__(self, deltas=None, text='', lps=None):
        self.deltas, self.text, self.lps = deltas or [], text, lps or []


def reading(done, text_s):
    """For the log: where the time until the first token of a long prompt has gone. done: what the engine said at the end. text_s: before it had
    the request, to make tokens of the text."""
    r, first = done['read'], done['ttft_s']
    waited, chunks, others, copies, cooled = (r[k] for k in ('waited', 'chunks_s', 'others_s', 'copies_s', 'cooled_s'))
    return (f'{done["id"]}: {done["prompt"]} tokens, {done["cached"]} of them cached. {text_s:.3f} s to tokenize, then {first:.3f} s to the first token: '
            f'waited {waited:.3f}, steps of others {others:.3f}, its own rows {first-waited-others:.3f}. Chunks of {" ".join(map(str, r["chunks"]))} rows take '
            f'{chunks:.3f} when nothing else runs. Copies kept the host busy for {copies:.3f}, and the cards rested for {cooled:.3f} (pace.py)')


class ChoiceRun:
    """Drives engine request(s) for one choice: detokenize, stop strings, reasoning/tool parsing, counts."""

    def __init__(self, app, *, prompt_ids, params, max_tokens, stop, include_stop, skip_special, cache,
                 parser=None, opening=(), forced_text='', forced_ids=(), forced_after_think=False,
                 parallel=True, priority=0, kind='chat', guard=None, images=(), others=(), text_s=0.):
        self.app, self.tok, self.text_s = app, app.tok, text_s
        self.prompt_ids, self.images, self.others = list(prompt_ids), images, others
        self.params, self.max_tokens = params, max_tokens
        self.cache, self.priority = cache, priority
        self.parser, self.chat = parser, parser is not None     # without one the reply is plain text
        self.opening = opening
        self.detok = (self.tok.reply_detokenizer if self.chat else self.tok.detokenizer)(skip_special_tokens=skip_special)
        self.stopm = StopMatcher(stop, include_stop)
        self.include_stop = include_stop
        self.forced_text, self.forced_ids = forced_text, list(forced_ids)
        self.forced_after_think = forced_after_think
        self.parallel = parallel
        self.user_stops = frozenset(params.stop_token_ids)
        self.eos_ids = frozenset() if params.ignore_eos else self.tok.eos_ids
        self.generated: list[int] = []
        self.lps: list = []
        self.count = 0
        self.reasoning_tokens = 0
        self.cached = 0
        self.cache_reason = None
        self.finish = None
        self.engine_finish = None
        self.stopped = False       # output complete (EOS, stop token, stop string, tool-call limit)
        self.cut = False           # ended by the frontend (stop string / tool-call limit): the engine is cancelled
        self.handle = None
        self.handles = []
        self.text = ''
        self.kind = kind
        self.dropped_calls = False
        self.on_start = None       # called once the engine reported the cached prefix length
        # think_guard.ThinkGuard, or None: nobody watches.
        self.guard = guard
        self.think_cut = None      # reason a guard ended the reasoning; the choice continues after a forced </think>
        self.guard_pending = None  # a budget hit inside an incomplete UTF-8 character waits for its last byte

    def cancel(self, reason='client'):
        if self.handle is not None:
            self.handle.cancel(reason)

    def _filter_parallel(self, deltas):
        if self.parallel:
            return deltas
        out = []
        for d in deltas:
            if d.kind in ('tool_start', 'tool_args') and d.index >= 1:
                self.dropped_calls = True
                continue
            out.append(d)
        return out

    def _consume(self, ids, lps, phase, forced=False):
        deltas, text_out, lp_out = [], [], []
        for k, t in enumerate(ids):
            if self.stopped or self.count >= self.max_tokens:
                break
            t = int(t)
            self.count += 1
            self.generated.append(t)
            phase.append(t)
            if lps and k < len(lps):
                lp_out.append(tuple(lps[k][:2]) + ([tuple(x) for x in lps[k][2]],))
            is_user_stop = t in self.user_stops
            if not is_user_stop or self.include_stop:
                text = self.detok.push([t])
            else:
                text = ''
            reasoning = self.chat and self.parser.in_reasoning
            if reasoning and not forced:
                self.reasoning_tokens += 1
            out = self.stopm.feed(text)
            if self.chat:
                deltas.extend(self.parser.feed(out))
            elif out:
                text_out.append(out)
            if self.stopm.hit is not None:
                self.finish, self.stopped, self.cut = 'stop', True, True
                break
            if is_user_stop or t in self.eos_ids:
                # The engine ends the request on these by itself; its 'done' event follows.
                self.finish, self.stopped = 'stop', True
                break
            if self.guard is not None and not forced and self._guard(t, reasoning):
                break
        deltas = self._filter_parallel(deltas)
        if self.dropped_calls and not self.stopped:
            self.finish, self.stopped, self.cut = 'stop', True, True
        lp_out = self._lps(lp_out)
        return Piece(deltas, ''.join(text_out), lp_out)

    def _guard(self, t, reasoning):
        """Thinking guards on one committed token; True when the choice must leave the current engine request."""
        g = self.guard
        if reasoning and self.parser.in_reasoning:
            why = g.reasoning(t, self.reasoning_tokens) or self.guard_pending
            if why and self.detok.decoder.getstate()[0]:
                self.guard_pending = why          # cut after the character is complete (UTF-8 safe reasoning)
                return False
            if why:
                self.guard_pending = None
                g.fired = {'reason': why, 'phase': 'reasoning', 'at': self.reasoning_tokens}
                if g.detector is not None and why == 'loop':
                    g.fired['repeat'] = round(g.detector.last, 3)
                self.think_cut, self.cut = why, True
                self.app.metrics.guard.inc(1, why)
                return True
        elif not reasoning and g.loop == 'all' and g.content(t):
            g.fired = {'reason': 'loop', 'phase': 'content', 'at': self.count, 'repeat': round(g.detector.last, 3)}
            self.finish, self.stopped, self.cut = 'length', True, True
            self.app.metrics.guard.inc(1, 'loop_content')
            return True
        return False

    def _lps(self, entries):
        self.lps.extend(entries)
        return entries

    def _feed_forced(self):
        return Piece(self._filter_parallel(self.parser.feed(self.forced_text)))

    def _initial(self):
        ids = list(self.prompt_ids)
        internal_think_stop = False
        if self.forced_text:
            if self.forced_after_think:
                internal_think_stop = self.tok.think_end not in self.user_stops
            else:
                ids += self.forced_ids
        return ids, internal_think_stop

    def _submit(self, ids, internal_think_stop):
        stops = self.user_stops | self.eos_ids-{MODEL.eos}      # of the engine's own only this one
        if internal_think_stop:
            stops |= {self.tok.think_end}
        params = replace(self.params, stop_token_ids=tuple(sorted(stops)),
                         grammar_after_token=None if self.handles else self.params.grammar_after_token)
        req = EngineRequest(id=rid('req-'), prompt=ids, max_tokens=self.max_tokens - self.count, params=params,
                            cache=self.cache, priority=self.priority, images=self.images, others=self.others)
        return self.app.service.submit(req)

    def prime(self):
        """Submit the first engine request now: a stream handler calls this before its 200 headers,
        so admission errors (429 queue full, 503 not ready) are real HTTP statuses, not events inside a stream."""
        if self.max_tokens > self.count:
            self._primed = self.handle = self._submit(*self._initial())

    async def pieces(self, return_ids=False):
        ids, internal_think_stop = self._initial()
        if self.forced_text and not self.forced_after_think:
            yield self._feed_forced()
        first = True
        while True:
            remaining = self.max_tokens - self.count
            if remaining <= 0:
                break
            primed, self._primed = getattr(self, '_primed', None), None
            self.handle = primed if primed is not None else self._submit(ids, internal_think_stop)
            self.handles.append(self.handle)
            phase: list[int] = []
            async for ev in self.handle.events():
                if ev.kind == 'start':
                    if first:
                        self.cached = int(ev.data.get('cached', 0))
                        self.cache_reason = ev.data.get('reason')
                        if self.on_start is not None:
                            self.on_start()
                elif ev.kind == 'tokens':
                    piece = self._consume(ev.data.get('ids', ()), ev.data.get('lp'), phase)
                    if piece.deltas or piece.text or piece.lps or return_ids:
                        yield piece
                    if self.cut:
                        self.handle.cancel('stop')
                        self.app.drain(self.handle, first)
                        break
                elif ev.kind == 'done':
                    self.engine_finish = ev.data.get('finish')
                    self.app.on_done(self, ev.data, first)
                elif ev.kind == 'error':
                    msg = ev.data.get('message', 'engine error')
                    if not ev.data.get('fatal') and 'exceeds the' in msg and 'context' in msg:
                        # The engine's own per-sequence bound (a multi-slot layout's slot context): a client error.
                        raise APIError(400, msg, 'invalid_request_error', 'context_length_exceeded', 'messages')
                    raise EngineFailure(msg, bool(ev.data.get('fatal')))
            self.handle.generated = len(phase)
            self.app.service.record(self.handle)
            first = False
            if self.think_cut and not self.stopped and self.count < self.max_tokens:
                # A thinking guard fired: end the reasoning with the model's own </think> and continue the choice as
                # a new engine request (prompt + kept reply + </think>: a prefix-cache append on the 1M engine).
                self.think_cut, self.cut, self.finish = None, False, None
                tail: list[int] = []
                piece = self._consume(self.tok.end_reasoning(self.parser), None, tail, forced=True)
                ids = ids + phase + tail
                if internal_think_stop and not self.stopped:
                    internal_think_stop = False
                    ids = ids + self.forced_ids
                    piece.deltas.extend(self._feed_forced().deltas)
                if piece.deltas or piece.text:
                    yield piece
                if self.stopped:
                    break
                continue
            if self.think_cut:
                self.think_cut = None
                if not self.stopped:
                    self.finish = 'length'      # the guard fired on the last token the budget allowed
            if (internal_think_stop and phase and phase[-1] == self.tok.think_end and not self.stopped
                    and self.count < self.max_tokens):
                # Thinking finished: append the forced tool-call opener and continue (prefix cache: an append).
                self.finish, self.stopped = None, False
                internal_think_stop = False
                ids = ids + phase
                if not self.parser.calls:
                    ids = ids + self.forced_ids
                    yield self._feed_forced()
                continue
            break
        tail = self.detok.flush()
        out = self.stopm.feed(tail) + self.stopm.flush() if self.stopm.hit is None else ''
        if self.chat:
            deltas = self._filter_parallel(self.parser.feed(out) + self.parser.finish())
            if deltas:
                yield Piece(deltas)
        elif out:
            yield Piece(text=out)

    def finish_reason(self):
        calls = bool(self.chat and self.parser.calls)
        if self.finish == 'stop':
            return finish_reason('stop', calls)
        if self.finish == 'length':
            return 'length'
        if self.engine_finish in ('length', 'cancelled') or self.count >= self.max_tokens:
            return 'length'
        return finish_reason('stop', calls)


# ==== application ===================================================================================================

class App:
    def __init__(self, tok, service: EngineService, metrics: Metrics, *, served=(NAME,),
                 api_key=None, cors='*', max_body=256 << 20, default_temperature=None, default_thinking='thinking',
                 strict_model=False, heartbeat=15.0, max_tokens_default=None, info=None, log=None,
                 reasoning_field='reasoning_content', restore_reasoning=False, guard=None, max_model_len=None,
                 force_include_usage=False, keep_alive_timeout=None, read_timeout=None, write_timeout=None,
                 max_connections=None):
        self.tok, self.service, self.metrics = tok, service, metrics
        grammar.register_tokenizer(self.tok)
        self.served = list(served)
        self.api_key = api_key
        self.cors = cors
        self.max_body = max_body
        self.sampling = tok.defaults if default_temperature is None else {**tok.defaults, 'temperature': default_temperature}
        self.default_thinking = default_thinking
        self.strict_model = strict_model
        self.heartbeat = heartbeat
        self.max_tokens_default = max_tokens_default
        self.info = info or {}
        self.started = time.time()
        self.log = log or (lambda *a: None)
        self.reasoning_field = reasoning_field
        self.reasoning_memo = ReasoningMemo() if restore_reasoning else None
        self.created = int(self.started)
        self.connections = set()
        self.background = set()
        self.ledger, self.shown = Ledger(), Shown(tok.encode_text, tok.argument)
        # Options that are off, or without a limit, by default.
        self.guard = guard if guard is not None and guard.active else None
        self.max_model_len = max_model_len
        self.force_include_usage = force_include_usage
        self.keep_alive_timeout, self.read_timeout, self.write_timeout = keep_alive_timeout, read_timeout, write_timeout
        self.max_connections = max_connections

    @property
    def context(self):
        """Positions one request may use: --max-model-len, else what the engine said when it was ready."""
        bound = int(self.service.backend.info.get('context', CONTEXT))
        return min(bound, self.max_model_len or bound)

    @property
    def takes_images(self):
        """As the engine said when it was ready."""
        return self.service.backend.info.get('image_tokens', 0) > 0

    def _card(self, name):
        return model_card(name, self.created, self.served[0], self.context, self.takes_images)

    # ---- connection loop -----------------------------------------------------------------------------------
    async def _next_request(self, conn):
        """The next request on a connection. Idle keep-alive connections close after keep_alive_timeout; once a
        request started, its headers and body must arrive within read_timeout (slow-loris bound)."""
        if self.keep_alive_timeout and not conn.pending:
            try:
                first = await asyncio.wait_for(conn.reader.read(1), self.keep_alive_timeout)
            except asyncio.TimeoutError:
                return None
            if not first:
                return None
            conn.pending.extend(first)
        if not self.read_timeout:
            return await read_request(conn, self.max_body)
        try:
            return await asyncio.wait_for(read_request(conn, self.max_body), self.read_timeout)
        except asyncio.TimeoutError:
            raise APIError(408, f'request not received within {self.read_timeout}s', 'invalid_request_error',
                           'request_timeout') from None

    async def handle(self, reader, writer):
        conn = Conn(reader, writer, self.write_timeout)
        if self.max_connections and len(self.connections) >= self.max_connections:
            self.metrics.failures.inc(1, 'too_many_connections')
            try:
                err = APIError(503, f'too many open connections ({self.max_connections})', 'server_error',
                               'too_many_connections', headers={'Retry-After': '1'})
                await self._send_json(conn, 503, err.body(), err.headers, keep_alive=False)
                writer.close()
            except (ConnectionError, OSError):
                pass
            return
        self.connections.add(conn)
        try:
            while True:
                try:
                    req = await self._next_request(conn)
                except APIError as exc:
                    await self._send_json(conn, exc.status, exc.body(), keep_alive=False)
                    return
                except (asyncio.IncompleteReadError, ConnectionError, asyncio.LimitOverrunError, ValueError):
                    return
                if req is None:
                    return
                keep = await self.dispatch(req)
                if not keep or not req.keep_alive:
                    return
        except (ConnectionError, asyncio.CancelledError):
            pass
        finally:
            conn.closed = True
            self.connections.discard(conn)
            try:
                writer.close()
                await writer.wait_closed()
            except (ConnectionError, OSError, asyncio.CancelledError):
                pass

    def _common_headers(self, conn=None):
        h = {'Server': f'rapidtt/{VERSION}', 'Date': formatdate(usegmt=True)}
        if conn is not None and conn.request_id:
            h['X-Request-Id'] = conn.request_id
        if self.cors:
            h.update({'Access-Control-Allow-Origin': self.cors,
                      'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
                      'Access-Control-Allow-Headers': 'Authorization, Content-Type, X-API-Key, OpenAI-Organization, '
                                                      'OpenAI-Project, anthropic-version, anthropic-beta, '
                                                      'X-Stainless-*, *',
                      'Access-Control-Max-Age': '86400'})
        return h

    async def _send(self, conn, status, body: bytes, ctype, headers=None, keep_alive=True):
        head = [f'HTTP/1.1 {status} {_reason(status)}', f'Content-Type: {ctype}', f'Content-Length: {len(body)}',
                'Connection: ' + ('keep-alive' if keep_alive else 'close')]
        for k, v in {**self._common_headers(conn), **(headers or {})}.items():
            head.append(f'{k}: {v}')
        await conn.write(('\r\n'.join(head) + '\r\n\r\n').encode('latin-1') + body)

    async def _send_json(self, conn, status, obj, headers=None, keep_alive=True):
        body = json.dumps(obj, ensure_ascii=False).encode('utf-8')
        await self._send(conn, status, body, 'application/json', headers, keep_alive)

    def _authorized(self, req):
        if not self.api_key:
            return True
        auth = req.headers.get('authorization', '')
        if auth.lower().startswith('bearer ') and auth[7:].strip() == self.api_key:
            return True
        return req.headers.get('x-api-key', '') == self.api_key

    async def dispatch(self, req: Request) -> bool:
        started = time.monotonic()
        route, status = req.path, 200
        anthropic = req.path.startswith('/v1/messages')
        rid_hdr = req.headers.get('x-request-id', '')
        req.conn.request_id = rid_hdr[:128] if rid_hdr and rid_hdr.isprintable() else None
        try:
            if req.method == 'OPTIONS':
                await self._send(req.conn, 204, b'', 'text/plain')
                return True
            handler, route = self._route(req)
            protected = route.startswith('/v1/') or route in ('/tokenize', '/detokenize')
            if protected and not self._authorized(req):
                raise APIError(401, 'Incorrect API key provided.', 'invalid_request_error', 'invalid_api_key')
            status = await handler(req) or 200
            return True
        except APIError as exc:
            status = exc.status
            body = exc.anthropic() if anthropic else exc.body()
            await self._send_json(req.conn, exc.status, body, exc.headers)
            return exc.status < 500 or exc.status == 503
        except (ConnectionError, asyncio.CancelledError):
            status = 499
            return False
        except Exception as exc:                 # noqa: BLE001 - last-resort 500
            status = 500
            self.log(f'internal error on {req.method} {req.path}: {exc!r}\n{traceback.format_exc()}')
            err = APIError(500, f'internal server error: {exc}', 'server_error', 'internal_error')
            try:
                await self._send_json(req.conn, 500, err.anthropic() if anthropic else err.body())
            except (ConnectionError, OSError):
                pass
            return False
        finally:
            self.metrics.http.inc(1, route, str(status))
            if route not in ('/metrics', '/health', '/healthz', '/ready', '/v1/health'):
                self.log(f'{req.conn.peer} {req.method} {req.path} {status} {time.monotonic() - started:.3f}s')

    def _route(self, req):
        p = req.path.rstrip('/') or '/'
        m = req.method
        table = {
            ('GET', '/health'): self.health, ('GET', '/healthz'): self.health, ('GET', '/ready'): self.health,
            ('GET', '/v1/health'): self.health, ('GET', '/ping'): self.health,
            ('GET', '/v1/models'): self.models, ('GET', '/models'): self.models,
            ('POST', '/v1/chat/completions'): self.chat, ('POST', '/chat/completions'): self.chat,
            ('POST', '/v1/completions'): self.completions, ('POST', '/completions'): self.completions,
            ('POST', '/v1/messages'): self.messages, ('POST', '/v1/messages/count_tokens'): self.count_tokens,
            ('POST', '/tokenize'): self.tokenize, ('POST', '/v1/tokenize'): self.tokenize,
            ('POST', '/detokenize'): self.detokenize, ('POST', '/v1/detokenize'): self.detokenize,
            ('GET', '/version'): self.version, ('GET', '/v1/version'): self.version,
            ('GET', '/metrics'): self.metrics_page, ('GET', '/'): self.index,
        }
        if (m, p) in table:
            return table[(m, p)], p
        if m == 'GET' and (p.startswith('/v1/models/') or p.startswith('/models/')):
            return self.model, '/v1/models/{id}'
        if any(path == p for (_, path) in table):
            raise APIError(405, f'method {m} not allowed for {p}', 'invalid_request_error', 'method_not_allowed')
        raise APIError(404, f'unknown route {m} {p}', 'invalid_request_error', 'not_found')

    # ---- simple endpoints ------------------------------------------------------------------------------------
    def _status(self):
        be = self.service.backend
        if not be.healthy:
            state = 'unhealthy'
        elif self.service.stopping:
            state = 'stopping'
        elif not be.ready:
            state = 'loading'
        else:
            state = 'ok'
        return state

    async def health(self, req):
        state = self._status()
        ready = state == 'ok'
        body = {'status': state, 'ready': ready, 'model': self.served[0], 'uptime_s': round(time.time() - self.started, 3),
                'context_length': self.context,
                'running': getattr(self.service, 'running_count', int(self.service.running is not None)),
                'waiting': len(self.service.waiting), 'engine': dict(self.service.backend.info)}
        probe = self.service.last_probe
        if probe is not None:
            body['engine']['last_probe'] = dict(probe, age_s=round(time.time() - probe['at'], 3))
        await self._send_json(req.conn, 200 if ready else 503, body)
        return 200 if ready else 503

    async def index(self, req):
        await self._send_json(req.conn, 200, {'service': 'rapidtt', 'version': VERSION, 'model': self.served[0],
                                              'openai_base': '/v1', 'docs': 'docs/server.md'})

    async def version(self, req):
        await self._send_json(req.conn, 200, {'version': VERSION, 'engine': 'rapidtt', 'model': self.served[0],
                                              **self.tok.versions, **self.info})

    async def metrics_page(self, req):
        self.metrics.waiting.set(len(self.service.waiting))
        self.metrics.ready.set(1 if self.service.ready else 0)
        self.metrics.healthy.set(1 if self.service.backend.healthy else 0)
        res = getattr(self.service.backend, 'resident', None)
        tokens = len(res.tokens) if hasattr(res, 'tokens') else (res or 0)
        self.metrics.resident.set(tokens)
        self.metrics.connections.set(len(self.connections))
        await self._send(req.conn, 200, self.metrics.render().encode(), 'text/plain; version=0.0.4; charset=utf-8')

    async def models(self, req):
        await self._send_json(req.conn, 200, {'object': 'list', 'data': [self._card(name) for name in self.served]})

    async def model(self, req):
        prefix = '/v1/models/' if req.path.startswith('/v1/models/') else '/models/'
        name = req.path[len(prefix):].rstrip('/')
        if name not in self.served:
            raise APIError(404, f'The model `{name}` does not exist.', 'invalid_request_error', 'model_not_found',
                           'model')
        await self._send_json(req.conn, 200, self._card(name))

    def _model(self, name):
        if name is None or name in self.served:
            return self.served[0] if name is None else name
        if self.strict_model:
            raise APIError(404, f'The model `{name}` does not exist.', 'invalid_request_error', 'model_not_found',
                           'model')
        return name

    async def tokenize(self, req):
        body = req.json()
        if 'messages' in body:
            tools = self._tools(legacy_functions(body))
            choice = tool_choice(body, tools)
            prompt = await self._render(body, body.get('messages'), tools=tools,
                                        choice='none' if choice == 'none' else 'auto', rf=response_format(body))
            ids = released(prompt.ids)
        else:
            text = body.get('prompt')
            if not isinstance(text, str):
                raise bad('prompt must be a string (or pass messages)', 'prompt')
            ids = await asyncio.to_thread(self.tok.encode, text, add_bos=bool(body.get('add_special_tokens', True)))
        out = {'count': len(ids), 'max_model_len': self.context, 'tokens': ids}
        if body.get('return_token_strs'):
            out['token_strs'] = [self.tok.token_text(i) for i in ids]
        await self._send_json(req.conn, 200, out)

    async def detokenize(self, req):
        body = req.json()
        ids = body.get('tokens')
        if not isinstance(ids, list) or any(type(t) is not int or not 0 <= t < self.tok.vocab_size for t in ids):
            raise bad('tokens must be an array of token IDs', 'tokens')
        await self._send_json(req.conn, 200, {'prompt': self.tok.decode(ids, skip_special_tokens=False)})

    # ---- helpers ------------------------------------------------------------------------------------------
    async def _render(self, body, messages, *, tools=None, choice='auto', rf=None):
        """The prompt of a conversation, with the IDs of its images."""
        if not isinstance(messages, list) or not messages:
            raise bad('messages must be a non-empty array', 'messages')
        kwargs = body.get('chat_template_kwargs') or {}
        if not isinstance(kwargs, dict):
            raise bad('chat_template_kwargs must be an object', 'chat_template_kwargs')
        if body.get('chat_template') is not None:
            raise bad(f'custom chat_template is not supported; the official {self.tok.official} encoding is used',
                      'chat_template')
        cont = bool(body.get('continue_final_message')) or body.get('add_generation_prompt') is False
        try:
            # A long text takes some hundred milliseconds. The replies of others go on meanwhile.
            prompt = await asyncio.to_thread(self.tok.render_chat, messages, tools=tools, tool_choice=choice, template_kwargs=kwargs,
                                             reasoning_effort=body.get('reasoning_effort'), response_format=rf,
                                             continue_final_message=cont, default_thinking_mode=self.default_thinking)
            if prompt.images:
                if self.service.backend.ready and not self.takes_images:
                    why = self.service.backend.info.get('no_images', Engine.no_images)
                    raise ImageError(f'{prompt.images[0].where}: this server takes no images: {why}')
                prompt.images = await self.ledger.load(prompt.images)
                prompt.ids = expand(prompt.ids, prompt.images)
            prompt.others = await asyncio.to_thread(self.shown.texts, messages, bool(tools))
            return prompt
        except (EncodingError, ImageError) as exc:
            raise bad(str(exc), 'messages') from None

    @staticmethod
    def _forced(prompt):
        """Text/IDs that force a tool call: 'required' opens the calls block, a named choice also the invoke."""
        return (*prompt.forced, prompt.thinking) if prompt.forced else ('', [], False)

    @staticmethod
    def _seeded(params, i):
        """Choice i of n: a distinct but reproducible stream when the request carries a seed."""
        return replace(params, seed=None if params.seed is None else (params.seed + i) % (1 << 64))

    def _check_len(self, n_prompt, max_tokens):
        CONTEXT = self.context
        if n_prompt < 1:
            raise bad('empty prompt', 'messages')
        if max_tokens is None:
            max_tokens = CONTEXT - n_prompt + 1
            if self.max_tokens_default:
                max_tokens = min(max_tokens, self.max_tokens_default)
        if n_prompt + max_tokens - 1 > CONTEXT:
            raise APIError(400, f"This model's maximum context length is {CONTEXT} tokens. However, you requested "
                                f'{n_prompt + max_tokens - 1} tokens ({n_prompt} in the messages, {max_tokens} in the '
                                'completion). Please reduce the length of the messages or completion.',
                           'invalid_request_error', 'context_length_exceeded', 'messages')
        if max_tokens < 1:
            raise APIError(400, f'the prompt ({n_prompt} tokens) fills the {CONTEXT}-token context',
                           'invalid_request_error', 'context_length_exceeded', 'messages')
        return max_tokens

    def drain(self, handle, first):
        """After the frontend ended a choice early, account the engine's 'done' in the background."""
        async def go():
            async for ev in handle.events():
                if ev.kind == 'done':
                    self.on_done(None, ev.data, first)
        task = asyncio.ensure_future(go())
        self.background.add(task)
        task.add_done_callback(self.background.discard)

    def on_done(self, run, data, first):
        m = self.metrics
        if data.get('read') and data.get('ttft_s'):
            self.log(reading(data, run.text_s if run else 0.))
        if first:
            m.cache_queries.inc(int(data.get('prompt', 0) or 0))
            m.cache_hits.inc(int(data.get('cached', 0) or 0))
            m.cache_requests.inc(1, str(data.get('reason') or 'none'))
        prefill = data.get('prefill_s')
        if prefill:
            m.prefill_time.observe(float(prefill))
        m.spec(int(data.get('proposed', 0) or 0), int(data.get('accepted', 0) or 0), int(data.get('n', 0) or 0),
               int(data.get('blocks', 0) or 0))
        res = data.get('resident')
        if res is not None:
            m.resident.set(res)

    @staticmethod
    async def _unwatch(task):
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):     # noqa: BLE001
            pass

    async def _watch(self, conn: Conn, runs):
        """Cancel the choice runs when the client disconnects (EOF on the socket)."""
        try:
            data = await conn.reader.read(1)
        except (ConnectionError, OSError):
            data = b''
        except asyncio.CancelledError:
            return
        if data:
            conn.pending.extend(data)      # a pipelined request: keep it for the next parse
            return
        conn.closed = True
        for r in runs:
            r.cancel('client')

    # ---- chat ------------------------------------------------------------------------------------------------
    def _tools(self, tools):
        """Validated OpenAI tools; malformed definitions are a 400, never a 500."""
        try:
            out = tools_from_request(tools)
        except EncodingError as exc:
            raise bad(str(exc), 'tools') from None
        for i, t in enumerate(out or ()):
            params = t['function'].get('parameters')
            if params is not None and not isinstance(params, dict):
                raise bad(f'tools[{i}].function.parameters must be a JSON Schema object', 'tools')
        return out

    def guard_for(self, body, prompt):
        """Per-choice thinking-guard factory for a chat request (None: no guard can fire)."""
        budget = body.get('thinking_budget', body.get('max_thinking_tokens'))
        if budget is not None and (isinstance(budget, bool) or not isinstance(budget, int) or budget < 1):
            raise bad('thinking_budget must be a positive integer', 'thinking_budget')
        if self.guard is None and budget is None:
            return lambda: None
        kw = body.get('chat_template_kwargs') or {}
        effort = body.get('reasoning_effort', kw.get('reasoning_effort') if isinstance(kw, dict) else None)
        try:
            effort = self.tok.effort_number(effort)
        except EncodingError:
            effort = None
        cfg = self.guard or GuardConfig(budgets={})
        return lambda: cfg.for_request(thinking=prompt.thinking, effort=effort, budget=budget)

    async def chat(self, req):
        body = merge_extra_body(req.json())
        c = common(body, self.served[0], self.sampling)
        model = self._model(body.get('model'))
        tools = self._tools(legacy_functions(body))
        choice = tool_choice(body, tools)
        rf = response_format(body)
        grammar_schema = response_format_grammar(body)
        messages = body.get('messages')
        if self.reasoning_memo is not None and isinstance(messages, list):
            messages = self.reasoning_memo.restore(messages)
        begin = time.monotonic()
        prompt = await self._render(body, messages, tools=tools, choice=choice, rf=rf)
        text_s = time.monotonic()-begin
        if grammar_schema is not None:
            try:
                c.params = replace(c.params, json_schema=grammar_schema,
                                   grammar_after_token=self.tok.think_end if prompt.thinking else None).validate()
                grammar.validate_json_schema(grammar_schema)
            except ValueError as exc:
                raise bad(str(exc), 'response_format') from None
        forced_text, forced_ids, after_think = self._forced(prompt)
        parallel = body.get('parallel_tool_calls', True) is not False
        max_tokens = self._check_len(len(prompt.ids) + (0 if after_think else len(forced_ids)), c.max_tokens)
        guard = self.guard_for(body, prompt)
        runs = [ChoiceRun(self, prompt_ids=prompt.ids, params=self._seeded(c.params, i), max_tokens=max_tokens,
                          stop=c.stop,
                          include_stop=c.include_stop, skip_special=c.skip_special, cache=c.cache,
                          parser=prompt.parser(), opening=prompt.opening, forced_text=forced_text,
                          forced_ids=forced_ids, forced_after_think=after_think, parallel=parallel,
                          priority=c.priority, guard=guard(), images=prompt.images, others=prompt.others, text_s=text_s)
                for i in range(c.n)]
        cid = rid('chatcmpl-')
        created = now()
        n_prompt = len(prompt.ids)
        if c.stream:
            return await self._chat_stream(req, c, runs, cid, created, model, n_prompt)
        return await self._chat_full(req, c, runs, cid, created, model, n_prompt, prompt)

    async def _collect(self, req, runs):
        watcher = asyncio.create_task(self._watch(req.conn, runs))
        try:
            for r in runs:
                async for _ in r.pieces():
                    pass
        finally:
            await self._unwatch(watcher)

    async def _chat_full(self, req, c, runs, cid, created, model, n_prompt, prompt):
        try:
            await self._collect(req, runs)
        except EngineFailure as exc:
            raise APIError(503 if exc.fatal else 500, str(exc), 'server_error', 'engine_error') from None
        if req.conn.closed:
            return 499
        choices = []
        for i, r in enumerate(runs):
            res = r.parser.result()
            if not r.parallel and len(res['tool_calls']) > 1:
                res['tool_calls'] = res['tool_calls'][:1]
            msg = {'role': 'assistant', 'content': res['content']}
            if res['reasoning_content'] is not None:
                msg.update(self._reasoning(res['reasoning_content']))
            if res['tool_calls']:
                msg['tool_calls'] = res['tool_calls']
            ch = {'index': i, 'message': msg, 'logprobs': None, 'finish_reason': r.finish_reason()}
            if r.guard is not None and r.guard.fired:
                ch['thinking_guard'] = dict(r.guard.fired)
            if c.return_ids:
                ch['prompt_token_ids'], ch['token_ids'] = released(r.prompt_ids), list(r.generated)
            if c.params.logprobs:
                ch['logprobs'] = {'content': logprobs_chat(self.tok, r.lps)}
            choices.append(ch)
            self._finished(r, ch['finish_reason'])
        comp = sum(r.count for r in runs)
        out = {'id': cid, 'object': 'chat.completion', 'created': created, 'model': model, 'choices': choices,
               'usage': usage(n_prompt, comp, runs[0].cached, sum(r.reasoning_tokens for r in runs)
                              if prompt.thinking else None),
               'system_fingerprint': f'rapidtt-{VERSION}'}
        await self._send_json(req.conn, 200, out)

    def _finished(self, run, reason):
        self.metrics.success.inc(1, reason)
        if self.reasoning_memo is not None and run.chat and run.parser.reasoning:
            res = run.parser.result()
            calls = res['tool_calls'] if run.parallel else res['tool_calls'][:1]
            self.reasoning_memo.put(res['content'], calls, res['reasoning_content'])
        if run.chat and len(run.handles) == 1 and run.generated and run.generated[-1] in self.tok.eos_ids and not run.forced_text:
            # TokenMemo: the client will send this turn back; keep the model's exact token split for the cache.
            self.tok.remember([*run.opening, *run.generated])

    def _reasoning(self, text):
        if self.reasoning_field == 'both':
            return {'reasoning_content': text, 'reasoning': text}
        return {self.reasoning_field: text}

    def _delta_obj(self, d: Delta):
        if d.kind == 'reasoning':
            return self._reasoning(d.text)
        if d.kind == 'content':
            return {'content': d.text}
        if d.kind == 'tool_start':
            call = {'index': d.index, 'id': d.id, 'type': 'function', 'function': {'name': d.name, 'arguments': ''}}
            if d.namespace is not None:
                call['namespace'] = d.namespace
            return {'tool_calls': [call]}
        return {'tool_calls': [{'index': d.index, 'function': {'arguments': d.text}}]}

    @staticmethod
    async def _start_stream(sse, runs):
        """Send the 200 headers of a stream whose first engine request is already admitted (ChoiceRun.prime): a
        client gone at this point must not leave that request running."""
        try:
            await sse.start()
        except (ConnectionError, OSError):
            for r in runs:
                r.cancel('client')
            raise

    async def _chat_stream(self, req, c, runs, cid, created, model, n_prompt):
        runs[0].prime()
        sse = SSE(req.conn, self._common_headers(req.conn))
        await self._start_stream(sse, runs)
        watcher = asyncio.create_task(self._watch(req.conn, runs))
        base = {'id': cid, 'object': 'chat.completion.chunk', 'created': created, 'model': model,
                'system_fingerprint': f'rapidtt-{VERSION}'}
        comp = 0

        def chunk(i, delta, finish=None, lps=None, use=None):
            nonlocal sent
            ch = {'index': i, 'delta': delta, 'logprobs': None, 'finish_reason': finish}
            if c.return_ids:                         # a block can make several deltas, or none (e.g. EOS)
                ch['token_ids'], sent = r.generated[sent:], len(r.generated)
            if lps is not None:
                ch['logprobs'] = {'content': logprobs_chat(self.tok, lps)}
            out = dict(base, choices=[ch])
            if use is not None:
                out['usage'] = use
            return out

        try:
            for i, r in enumerate(runs):
                sent = 0
                first = chunk(i, {'role': 'assistant', 'content': ''})
                if c.return_ids and not i:
                    first['prompt_token_ids'] = released(r.prompt_ids)
                await sse.send(first)
                pending_lps = []
                async for piece in self._heartbeat(sse, r.pieces(c.return_ids)):
                    if c.return_ids and not piece.deltas and sent < len(r.generated):
                        await sse.send(chunk(i, {}))
                    if c.params.logprobs:
                        pending_lps.extend(piece.lps)
                    for d in coalesce(piece.deltas):
                        lps = None
                        if c.params.logprobs and pending_lps:
                            lps, pending_lps = pending_lps, []
                        use = usage(n_prompt, comp + r.count, r.cached) if c.continuous_usage else None
                        await sse.send(chunk(i, self._delta_obj(d), lps=lps, use=use))
                fr = r.finish_reason()
                comp += r.count
                self._finished(r, fr)
                final = chunk(i, {}, fr, lps=pending_lps if (c.params.logprobs and pending_lps) else None,
                              use=usage(n_prompt, comp, r.cached) if c.continuous_usage else None)
                if r.guard is not None and r.guard.fired:
                    final['choices'][0]['thinking_guard'] = dict(r.guard.fired)
                await sse.send(final)
            if c.include_usage or self.force_include_usage:
                reasoning = sum(r.reasoning_tokens for r in runs) if runs[0].parser.thinking else None
                await sse.send(dict(base, choices=[], usage=usage(n_prompt, comp, runs[0].cached, reasoning)))
            await sse.send('[DONE]')
            await sse.end()
        except EngineFailure as exc:
            err = APIError(503 if exc.fatal else 500, str(exc), 'server_error', 'engine_error')
            await self._stream_error(sse, err)
        except APIError as exc:
            await self._stream_error(sse, exc)
        except (ConnectionError, OSError):
            for r in runs:
                r.cancel('client')
            return 499
        finally:
            await self._unwatch(watcher)
        return 200

    async def _stream_error(self, sse, err):
        try:
            await sse.send(err.body())
            await sse.send('[DONE]')
            await sse.end()
        except (ConnectionError, OSError):
            pass

    async def _heartbeat(self, sse, agen):
        """Re-yield pieces; while waiting (long prefill / queue), send SSE comments so proxies keep the stream."""
        it = agen.__aiter__()
        nxt = asyncio.ensure_future(it.__anext__())
        try:
            while True:
                done, _ = await asyncio.wait({nxt}, timeout=self.heartbeat if self.heartbeat else None)
                if not done:
                    await sse.raw(': keep-alive\n\n')
                    continue
                try:
                    piece = nxt.result()
                except StopAsyncIteration:
                    return
                yield piece
                nxt = asyncio.ensure_future(it.__anext__())
        finally:
            if not nxt.done():
                nxt.cancel()

    # ---- legacy completions -------------------------------------------------------------------------------
    def _prompts(self, body):
        p = body.get('prompt')
        add = body.get('add_special_tokens', True)
        if isinstance(p, str):
            return [(p, self.tok.encode(p, add_bos=bool(add)))]
        if isinstance(p, list) and p and all(type(t) is int for t in p):
            return [(None, self._ids(p))]
        if isinstance(p, list) and p and all(isinstance(s, str) for s in p):
            return [(s, self.tok.encode(s, add_bos=bool(add))) for s in p]
        if isinstance(p, list) and p and all(isinstance(s, list) and s and all(type(t) is int for t in s) for s in p):
            return [(None, self._ids(s)) for s in p]
        raise bad('prompt must be a string, an array of strings, or token ID arrays', 'prompt')

    def _ids(self, ids):
        if any(not 0 <= t < self.tok.vocab_size for t in ids):
            raise bad(f'prompt token IDs must be in [0, {self.tok.vocab_size})', 'prompt')
        return list(ids)

    async def completions(self, req):
        body = merge_extra_body(req.json())
        if body.get('suffix'):
            raise bad('suffix (fill-in-the-middle) is not supported by this model', 'suffix')
        c = common(body, self.served[0], self.sampling, legacy_logprobs=True, default_max=16)
        model = self._model(body.get('model'))
        echo = bool(body.get('echo'))
        if echo and c.params.logprobs:
            raise bad('echo with logprobs (prompt logprobs) is not supported', 'echo')
        prompts = await asyncio.to_thread(self._prompts, body)
        if len(prompts) * c.n > 64:
            raise bad('at most 64 choices per request', 'n')
        runs, meta = [], []
        for text, ids in prompts:
            mt = self._check_len(len(ids), c.max_tokens)
            for i in range(c.n):
                runs.append(ChoiceRun(self, prompt_ids=ids, params=self._seeded(c.params, i), max_tokens=mt, stop=c.stop,
                                      include_stop=c.include_stop, skip_special=c.skip_special, cache=c.cache,
                                      priority=c.priority, kind='text'))
                meta.append((text if text is not None else self.tok.decode(ids, skip_special_tokens=False), len(ids)))
        cid = rid('cmpl-')
        created = now()
        n_prompt = sum(len(ids) for _, ids in prompts)
        base = {'id': cid, 'object': 'text_completion', 'created': created, 'model': model,
                'system_fingerprint': f'rapidtt-{VERSION}'}
        if c.stream:
            runs[0].prime()
            sse = SSE(req.conn, self._common_headers(req.conn))
            await self._start_stream(sse, runs)
            watcher = asyncio.create_task(self._watch(req.conn, runs))
            comp = 0
            try:
                for i, r in enumerate(runs):
                    offset = 0
                    if echo:
                        await sse.send(dict(base, choices=[{'index': i, 'text': meta[i][0], 'logprobs': None,
                                                            'finish_reason': None}]))
                    async for piece in self._heartbeat(sse, r.pieces()):
                        lp = None
                        if c.params.logprobs and piece.lps:
                            lp, offset = logprobs_legacy(self.tok, piece.lps, offset)
                        if piece.text or lp:
                            await sse.send(dict(base, choices=[{'index': i, 'text': piece.text, 'logprobs': lp,
                                                                'finish_reason': None}]))
                    fr = r.finish_reason()
                    comp += r.count
                    self.metrics.success.inc(1, fr)
                    await sse.send(dict(base, choices=[{'index': i, 'text': '', 'logprobs': None, 'finish_reason': fr}]))
                if c.include_usage or self.force_include_usage:
                    await sse.send(dict(base, choices=[], usage=usage(n_prompt, comp, runs[0].cached)))
                await sse.send('[DONE]')
                await sse.end()
            except EngineFailure as exc:
                await self._stream_error(sse, APIError(503 if exc.fatal else 500, str(exc), 'server_error',
                                                       'engine_error'))
            except APIError as exc:
                await self._stream_error(sse, exc)
            except (ConnectionError, OSError):
                for r in runs:
                    r.cancel('client')
                return 499
            finally:
                await self._unwatch(watcher)
            return 200
        texts = []
        try:
            watcher = asyncio.create_task(self._watch(req.conn, runs))
            try:
                for r in runs:
                    parts = []
                    async for piece in r.pieces():
                        parts.append(piece.text)
                    texts.append(''.join(parts))
            finally:
                await self._unwatch(watcher)
        except EngineFailure as exc:
            raise APIError(503 if exc.fatal else 500, str(exc), 'server_error', 'engine_error') from None
        if req.conn.closed:
            return 499
        choices = []
        for i, (r, text) in enumerate(zip(runs, texts)):
            lp = None
            if c.params.logprobs:
                lp, _ = logprobs_legacy(self.tok, r.lps, len(meta[i][0]) if echo else 0)
            fr = r.finish_reason()
            self.metrics.success.inc(1, fr)
            choices.append({'index': i, 'text': (meta[i][0] if echo else '') + text, 'logprobs': lp,
                            'finish_reason': fr})
            if c.return_ids:
                choices[-1]['prompt_token_ids'], choices[-1]['token_ids'] = list(r.prompt_ids), list(r.generated)
        comp = sum(r.count for r in runs)
        await self._send_json(req.conn, 200, dict(base, choices=choices,
                                                  usage=usage(n_prompt, comp, runs[0].cached)))

    # ---- Anthropic Messages ------------------------------------------------------------------------------
    async def count_tokens(self, req):
        from .anthropic_adapter import to_chat
        body = req.json()
        chat = to_chat(body)
        prompt = await self._render(chat, chat['messages'], tools=self._tools(chat.get('tools')),
                                    choice=chat.get('tool_choice') if chat.get('tool_choice') == 'none' else 'auto')
        await self._send_json(req.conn, 200, {'input_tokens': len(prompt.ids)})

    async def messages(self, req):
        from .anthropic_adapter import AnthropicRun
        return await AnthropicRun(self, req).run()


# ==== process entry points ==========================================================================================

async def serve(app: App, hosts, port, *, ready_event=None, stop_event=None, sockets=None):
    servers = []
    if sockets:
        for s in sockets:
            servers.append(await asyncio.start_server(app.handle, sock=s, limit=1 << 20))
    else:
        for host in hosts:
            servers.append(await asyncio.start_server(app.handle, host=host, port=port, reuse_address=True,
                                                      limit=1 << 20))
    bound = [s.getsockname() for srv in servers for s in srv.sockets]
    app.bound = getattr(app, 'bound', []) + bound
    app.log(f'listening on {bound}')
    if ready_event is not None:
        ready_event.set()
    stop_event = stop_event or asyncio.Event()
    try:
        await stop_event.wait()
    finally:
        for srv in servers:
            srv.close()
        for conn in list(app.connections):
            conn.closed = True
            try:
                conn.writer.close()
            except (OSError, RuntimeError):
                pass
        for srv in servers:
            try:
                await asyncio.wait_for(srv.wait_closed(), 5)
            except (asyncio.TimeoutError, Exception):
                pass
    return bound


def make_logger(path=None):
    fh = open(path, 'a', buffering=1, encoding='utf-8') if path else None

    def log(msg):
        line = f'{time.strftime("%Y-%m-%dT%H:%M:%S")} {msg}'
        print(line, file=sys.stderr, flush=True)
        if fh:
            fh.write(line + '\n')
    return log


def build_app(args, backend, *, info=None, tok=None):
    log = make_logger(args.log_file)
    tok = tok or tokenizer(args.model_dir)
    metrics = Metrics()
    if args.max_batch > 1:
        # Several requests in the engine at once.
        from .batch_backend import BatchEngineService
        service = BatchEngineService(backend, metrics, max_running=args.max_batch, max_queue=args.max_queue_size,
                                     request_timeout=args.request_timeout, log=log, probe_interval=args.idle_probe)
    else:
        service = EngineService(backend, metrics, max_queue=args.max_queue_size,
                                request_timeout=args.request_timeout, log=log, probe_interval=args.idle_probe)
    served = args.served_model_name or [NAME]
    app = App(tok, service, metrics, served=served, api_key=args.api_key, cors=args.allowed_origins,
              max_body=args.max_body_bytes, default_temperature=args.default_temperature,
              default_thinking=args.default_thinking_mode, strict_model=args.strict_model_name,
              heartbeat=args.heartbeat, max_tokens_default=args.default_max_tokens, info=info or {}, log=log,
              reasoning_field=args.reasoning_field, restore_reasoning=args.restore_reasoning,
              guard=GuardConfig.from_args(args), max_model_len=args.max_model_len,
              force_include_usage=args.force_include_usage, keep_alive_timeout=args.keep_alive_timeout,
              read_timeout=args.read_timeout, write_timeout=args.write_timeout, max_connections=args.max_connections)
    return app


async def run_app(app, args, *, exit_on_failure=False):
    """Serve until SIGINT/SIGTERM. With ``exit_on_failure`` (bin/rapidtt serve) also stop when the engine fails
    to start or becomes unhealthy, so the cards are given back instead of being held by dead ranks."""
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop.set)
        except (NotImplementedError, RuntimeError):
            pass
    hosts = [h.strip() for h in args.host.split(',') if h.strip()]
    listening = asyncio.Event()
    server_task = asyncio.create_task(serve(app, hosts, args.port, ready_event=listening, stop_event=stop))
    waiting = asyncio.create_task(listening.wait())
    await asyncio.wait((server_task, waiting), return_when=asyncio.FIRST_COMPLETED)
    if server_task.done():
        waiting.cancel()
        server_task.result()                # the address is taken: no engine starts
    engine_task = asyncio.create_task(app.service.start())

    async def watch_engine():
        try:
            await engine_task
            app.log(f'engine ready: {app.service.backend.info}')
        except Exception as exc:                     # noqa: BLE001
            app.log(f'engine failed to start: {exc!r}')
            app.service.backend.healthy = False
        while exit_on_failure and not stop.is_set():
            if not app.service.backend.healthy:
                app.log('engine unhealthy: stopping the server (exit_on_failure)')
                stop.set()
            await asyncio.sleep(0.5)

    asyncio.create_task(watch_engine())
    await stop.wait()
    app.log('shutting down')
    await app.service.shutdown()
    await server_task


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--backend', choices=('mock', 'toy-pair'), default='mock',
                   help='mock: in-process MockBackend; toy-pair: two local serve_worker --toy ranks')
    p.add_argument('--mock-delay', type=float, default=0.02)
    p.add_argument('--toy-no-eos', action='store_true', help='toy-pair: ranks never emit EOS (long outputs)')
    add_server_args(p)
    args = p.parse_args(argv)
    if args.backend == 'mock':
        backend = MockBackend(echo_responder(tokenizer(args.model_dir)), block_delay=args.mock_delay)
    else:
        from .pair_transport import PairBackend, PairTransport
        import tempfile
        tmp = tempfile.mkdtemp(prefix='rapidtt-toy-')
        fifo = os.path.join(tmp, 'control.fifo')
        cmd = [sys.executable, '-B', '-m', 'rapidtt.serve_worker', '--toy', '--toy-delay', '0.01',
               *(['--toy-no-eos'] if args.toy_no_eos else []),
               '--batch', str(args.max_batch), '--kv-offload-gb', str(args.kv_offload_gb)]
        commands = [[*cmd, '--rank', str(rank)] for rank in range(LAYOUT.ranks)]
        commands[LAYOUT.head_rank] += ['--control', fifo]
        transport = PairTransport(commands, control_path=fifo, log_path=os.path.join(tmp, 'engine.log'),
                                  env=dict(os.environ, RAPIDTT_SERVE_LOG_DIR=tmp))
        if args.max_batch > 1:
            from .batch_backend import BatchPairBackend
            backend = BatchPairBackend(transport, max_batch=args.max_batch)
        else:
            backend = PairBackend(transport)
    app = build_app(args, backend)
    asyncio.run(run_app(app, args))


def echo_responder(tok):
    """Mock replies: reasoning + an echo of the last user text, in the reply format of the rendered prompt."""
    return lambda prompt, req: tok.mock_reply(released(prompt))


if __name__ == '__main__':
    main()
