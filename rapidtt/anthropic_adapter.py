"""Anthropic Messages API (``POST /v1/messages``) on top of the chat pipeline, for Claude Code and similar
harnesses (``ANTHROPIC_BASE_URL=http://HOST:8001``).

Mapping to the DeepSeek-V4.1 encoding: ``system`` -> system message; ``thinking`` blocks <-> reasoning_content
(V4.1 keeps reasoning across tool calls, so the thinking a harness sends back is rendered, as the official
encoding intends); ``tool_use`` <-> tool_calls; ``tool_result`` -> tool messages (merged into the user turn by
``encoding.merge_tool_messages``); ``image`` blocks, also in a tool result, -> ImageParts in the same place;
``tools[].input_schema`` -> function parameters; ``tool_choice`` any/tool/none -> required/named/none;
``thinking.type`` enabled/disabled -> thinking/chat mode (absent: server default); ``stop_sequences`` -> stop.
Thinking blocks carry a local integrity signature (sha256 of the text) because Anthropic clients require the field; it
is not verified on the way back.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace

from .chat_format import ImagePart
from .server_protocol import APIError, bad, common, rid, usage

STOP_REASON = {'length': 'max_tokens', 'tool_calls': 'tool_use', 'stop': 'end_turn'}


def _image(block, where):
    source = block.get('source') if isinstance(block.get('source'), dict) else {}
    if source.get('type') == 'url' and isinstance(source.get('url'), str):
        return ImagePart(where, source['url'])
    if source.get('type') == 'base64' and isinstance(source.get('data'), str):
        return ImagePart(where, 'data:;base64,'+source['data'])
    raise bad(f'{where}: an image needs a source of type base64 with data, or of type url with a url')


def _part(block, where):
    """The text of a text block, an ImagePart for an image, None for a block that is left out."""
    kind = block.get('type')
    if kind == 'text':
        return block.get('text') or ''
    if kind == 'image':
        return _image(block, where)
    if kind == 'document':
        raise bad(f'{where}: document blocks are not supported')
    return None


def _join(parts):
    """One text, or the texts and ImageParts if there are images."""
    return '\n\n'.join(parts) if all(isinstance(p, str) for p in parts) else parts


def _content(content, where):
    if isinstance(content, str):
        return content
    if not isinstance(content, list) or not all(isinstance(b, dict) for b in content):
        raise bad(f'{where}: content must be a string or an array of blocks')
    parts = [_part(b, f'{where}.content[{i}]') for i, b in enumerate(content)]
    return _join([p for p in parts if p is not None])


def signature(text):
    return 'rapidtt-' + hashlib.sha256(text.encode('utf-8')).hexdigest()


def to_chat(body: dict) -> dict:
    """Anthropic request -> an OpenAI-style chat body understood by ``App``."""
    if not isinstance(body.get('messages'), list):
        raise bad('messages must be an array', 'messages')
    out_msgs = []
    system = body.get('system')
    if system:
        text = _content(system, 'system')
        if not isinstance(text, str):
            raise bad('system: images can only be in user messages and tool results', 'system')
        out_msgs.append({'role': 'system', 'content': text})
    for i, m in enumerate(body['messages']):
        if not isinstance(m, dict) or m.get('role') not in ('user', 'assistant'):
            raise bad(f'messages[{i}]: role must be user or assistant', 'messages')
        content = m.get('content')
        if isinstance(content, str):
            out_msgs.append({'role': m['role'], 'content': content})
            continue
        if not isinstance(content, list):
            raise bad(f'messages[{i}]: content must be a string or an array of blocks', 'messages')
        if m['role'] == 'user':
            parts = []
            for j, b in enumerate(content):
                if not isinstance(b, dict):
                    continue
                where = f'messages[{i}].content[{j}]'
                if b.get('type') == 'tool_result':
                    res = b.get('content', '')
                    res = _content(res, where) if res is not None else ''
                    if b.get('is_error'):
                        res = f'[tool error] {res}' if isinstance(res, str) else ['[tool error]', *res]
                    out_msgs.append({'role': 'tool', 'tool_call_id': b.get('tool_use_id', ''), 'content': res})
                elif (part := _part(b, where)) is not None:
                    parts.append(part)
            if parts:
                out_msgs.append({'role': 'user', 'content': _join(parts)})
        else:
            reasoning, texts, calls = [], [], []
            for b in content:
                kind = b.get('type') if isinstance(b, dict) else None
                if kind == 'thinking':
                    reasoning.append(b.get('thinking') or '')
                elif kind == 'text':
                    texts.append(b.get('text') or '')
                elif kind == 'tool_use':
                    calls.append({'id': b.get('id', ''), 'type': 'function',
                                  'function': {'name': b.get('name', ''),
                                               'arguments': json.dumps(b.get('input') or {}, ensure_ascii=False)}})
            msg = {'role': 'assistant', 'content': ''.join(texts)}
            if reasoning:
                msg['reasoning_content'] = ''.join(reasoning)
            if calls:
                msg['tool_calls'] = calls
            out_msgs.append(msg)
    chat = {'model': body.get('model'), 'messages': out_msgs, 'max_tokens': body.get('max_tokens'),
            'stream': bool(body.get('stream'))}
    for k in ('temperature', 'top_p', 'top_k'):
        if body.get(k) is not None:
            chat[k] = body[k]
    if body.get('stop_sequences'):
        chat['stop'] = body['stop_sequences']
    tools = body.get('tools')
    if tools:
        conv = []
        for j, t in enumerate(tools):
            if not isinstance(t, dict) or not t.get('name'):
                raise bad(f'tools[{j}] needs a name', 'tools')
            if t.get('type') not in (None, 'custom') and 'input_schema' not in t:
                continue      # server tools (web_search, bash_2024...) have no client-side schema; skip them
            conv.append({'type': 'function', 'function': {'name': t['name'], 'description': t.get('description', ''),
                                                          'parameters': t.get('input_schema') or {'type': 'object'}}})
        chat['tools'] = conv or None
    tc = body.get('tool_choice')
    if isinstance(tc, dict):
        kind = tc.get('type')
        chat['tool_choice'] = {'auto': 'auto', 'any': 'required', 'none': 'none'}.get(kind) or (
            {'type': 'function', 'function': {'name': tc.get('name')}} if kind == 'tool' else 'auto')
        if tc.get('disable_parallel_tool_use'):
            chat['parallel_tool_calls'] = False
    th = body.get('thinking')
    if isinstance(th, dict):
        if th.get('type') == 'enabled':
            chat['chat_template_kwargs'] = {'thinking': True}
            budget = th.get('budget_tokens')
            if isinstance(budget, int):
                chat['reasoning_effort'] = 'max' if budget >= 32000 else ('high' if budget >= 4096 else 'low')
        elif th.get('type') == 'disabled':
            chat['chat_template_kwargs'] = {'thinking': False}
    return chat


class AnthropicRun:
    def __init__(self, app, req):
        self.app, self.req = app, req

    async def run(self):
        from .server import SSE, ChoiceRun, EngineFailure
        from .server_protocol import tool_choice as norm_choice, response_format
        app, req = self.app, self.req
        body = req.json()
        if not isinstance(body.get('max_tokens'), int) or body['max_tokens'] < 1:
            raise bad('max_tokens is required and must be a positive integer', 'max_tokens')
        chat = to_chat(body)
        c = common(chat, app.served[0], app.sampling)
        model = app._model(body.get('model'))
        tools = app._tools(chat.get('tools'))
        choice = norm_choice(chat, tools)
        prompt = await app._render(chat, chat['messages'], tools=tools, choice=choice, rf=response_format(chat))
        forced_text, forced_ids, after_think = app._forced(prompt)
        max_tokens = app._check_len(len(prompt.ids) + (0 if after_think else len(forced_ids)), c.max_tokens)
        run = ChoiceRun(app, prompt_ids=prompt.ids, params=replace(c.params), max_tokens=max_tokens, stop=c.stop,
                        include_stop=False, skip_special=True, cache=c.cache, parser=prompt.parser(), opening=prompt.opening,
                        forced_text=forced_text, forced_ids=forced_ids,
                        forced_after_think=after_think, parallel=chat.get('parallel_tool_calls', True) is not False,
                        priority=c.priority, kind='anthropic', guard=app.guard_for(chat, prompt)(), images=prompt.images)
        mid = rid('msg_')
        n_prompt = len(prompt.ids)
        if not c.stream:
            import asyncio
            watcher = asyncio.create_task(app._watch(req.conn, [run]))
            try:
                async for _ in run.pieces():
                    pass
            except EngineFailure as exc:
                raise APIError(503 if exc.fatal else 500, str(exc), 'server_error', 'engine_error') from None
            finally:
                await app._unwatch(watcher)
            if req.conn.closed:
                return 499
            res = run.parser.result()
            if not run.parallel and len(res['tool_calls']) > 1:
                res['tool_calls'] = res['tool_calls'][:1]
            content = []
            if res['reasoning_content']:
                content.append({'type': 'thinking', 'thinking': res['reasoning_content'],
                                'signature': signature(res['reasoning_content'])})
            if res['content']:
                content.append({'type': 'text', 'text': res['content']})
            for call in res['tool_calls']:
                content.append({'type': 'tool_use', 'id': call['id'], 'name': call['function']['name'],
                                'input': _json_obj(call['function']['arguments'])})
            fr = run.finish_reason()
            app._finished(run, fr)
            out = {'id': mid, 'type': 'message', 'role': 'assistant', 'model': model, 'content': content,
                   'stop_reason': self._stop(run, fr), 'stop_sequence': run.stopm.hit,
                   'usage': self._usage(n_prompt, run)}
            await app._send_json(req.conn, 200, out)
            return 200
        return await self._stream(run, mid, model, n_prompt)

    @staticmethod
    def _stop(run, fr):
        if run.stopm.hit is not None:
            return 'stop_sequence'
        return STOP_REASON.get(fr, 'end_turn')

    @staticmethod
    def _usage(n_prompt, run):
        cached = run.cached if run is not None else 0
        return {'input_tokens': n_prompt - cached, 'output_tokens': run.count if run is not None else 0,
                'cache_read_input_tokens': cached, 'cache_creation_input_tokens': 0}

    async def _stream(self, run, mid, model, n_prompt):
        import asyncio
        from .server import SSE, EngineFailure
        app, req = self.app, self.req
        run.prime()
        sse = SSE(req.conn, app._common_headers(req.conn))
        await app._start_stream(sse, [run])
        watcher = asyncio.create_task(app._watch(req.conn, [run]))
        state = {'index': -1, 'kind': None, 'tool': None, 'thinking': ''}

        async def send(kind, obj):
            await sse.send(dict(type=kind, **obj), event=kind)

        async def close_block():
            if state['kind'] is None:
                return
            if state['kind'] == 'thinking':
                await send('content_block_delta', {'index': state['index'], 'delta': {
                    'type': 'signature_delta', 'signature': signature(state['thinking'])}})
            await send('content_block_stop', {'index': state['index']})
            state['kind'] = state['tool'] = None

        async def open_block(kind, block, tool=None):
            await close_block()
            state['index'] += 1
            state['kind'], state['tool'] = kind, tool
            if kind == 'thinking':
                state['thinking'] = ''
            await send('content_block_start', {'index': state['index'], 'content_block': block})

        started = asyncio.Event()
        run.on_start = started.set
        agen = run.pieces().__aiter__()
        nxt = asyncio.ensure_future(agen.__anext__())

        async def rest():
            """The run's pieces, starting with the one already requested."""
            pending = nxt
            while True:
                try:
                    piece = await pending
                except StopAsyncIteration:
                    return
                yield piece
                pending = asyncio.ensure_future(agen.__anext__())

        try:
            # message_start carries the exact input/cache split once the engine reported its cached prefix (within
            # milliseconds of starting); a request still queued after one heartbeat interval gets prompt-only usage.
            waiter = asyncio.ensure_future(started.wait())
            await asyncio.wait({nxt, waiter}, timeout=app.heartbeat or 15.0, return_when=asyncio.FIRST_COMPLETED)
            waiter.cancel()
            usage = self._usage(n_prompt, run) if started.is_set() else self._usage(n_prompt, None)
            usage['output_tokens'] = 0
            await send('message_start', {'message': {
                'id': mid, 'type': 'message', 'role': 'assistant', 'model': model, 'content': [],
                'stop_reason': None, 'stop_sequence': None, 'usage': usage}})
            async for piece in app._heartbeat(_PingSSE(sse), rest()):
                for d in piece.deltas:
                    if d.kind == 'reasoning':
                        if state['kind'] != 'thinking':
                            await open_block('thinking', {'type': 'thinking', 'thinking': ''})
                        state['thinking'] += d.text
                        await send('content_block_delta', {'index': state['index'],
                                                           'delta': {'type': 'thinking_delta', 'thinking': d.text}})
                    elif d.kind == 'content':
                        if state['kind'] != 'text':
                            await open_block('text', {'type': 'text', 'text': ''})
                        await send('content_block_delta', {'index': state['index'],
                                                           'delta': {'type': 'text_delta', 'text': d.text}})
                    elif d.kind == 'tool_start':
                        await open_block('tool', {'type': 'tool_use', 'id': d.id, 'name': d.name, 'input': {}},
                                         tool=d.index)
                    elif d.kind == 'tool_args' and state['kind'] == 'tool' and state['tool'] == d.index:
                        await send('content_block_delta', {'index': state['index'], 'delta': {
                            'type': 'input_json_delta', 'partial_json': d.text}})
            await close_block()
            fr = run.finish_reason()
            app._finished(run, fr)
            await send('message_delta', {'delta': {'stop_reason': self._stop(run, fr), 'stop_sequence': run.stopm.hit},
                                         'usage': self._usage(n_prompt, run)})
            await send('message_stop', {})
            await sse.end()
        except EngineFailure as exc:
            err = APIError(503 if exc.fatal else 500, str(exc), 'server_error', 'engine_error')
            await self._error(sse, err)
        except APIError as exc:
            await self._error(sse, exc)
        except (ConnectionError, OSError):
            run.cancel('client')
            return 499
        finally:
            if not nxt.done():
                nxt.cancel()
            await app._unwatch(watcher)
        return 200

    @staticmethod
    async def _error(sse, err):
        try:
            await sse.send(err.anthropic(), event='error')
            await sse.end()
        except (ConnectionError, OSError):
            pass


class _PingSSE:
    """Heartbeats as Anthropic ``ping`` events."""
    def __init__(self, sse):
        self.sse = sse

    async def raw(self, _text):
        await self.sse.send({'type': 'ping'}, event='ping')


def _json_obj(text):
    try:
        v = json.loads(text)
    except ValueError:
        return {'arguments': text}
    return v if isinstance(v, dict) else {'value': v}
