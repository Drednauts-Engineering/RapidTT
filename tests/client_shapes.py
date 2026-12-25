"""Requests as the usual clients send them, as raw HTTP, each checked the way that client parses the reply. The clients
themselves are not needed: this reproduces their headers, body fields and rules for putting a stream together.
tests/test_srv_clients.py runs all of them against a server without cards. Against a live server:

  python3 -m tests.client_shapes --base http://127.0.0.1:8001 --key "$RAPIDTT_API_KEY" [--only codex_chat,claude_code]

One line of JSON per profile; the exit status is 1 if one fails.

Profiles (name -> what it reproduces):
  openai_sdk_tools     OpenAI Python SDK chat.completions.create(stream=True, tools=..., stream_options include_usage,
                       max_completion_tokens, parallel_tool_calls), X-Stainless-* headers; SDK accumulator rules
  codex_chat           Codex CLI wire_api="chat": system + user, tools, tool_choice auto, stream; assistant turn
                       echoed with content null + tool_calls, tool results as role "tool"; developer role
  vercel_ai_sdk        Vercel AI SDK openai-compatible (OpenCode): stream + include_usage, reasoning_content deltas
  langchain            LangChain ChatOpenAI: n=1, temperature, stream=False and stream=True
  cline_xml            Cline / Roo Code OpenAI-compatible: tool protocol in the system prompt text (no native tools)
  aider_plain          Aider via litellm: plain streaming chat, temperature 0
  claude_code          Claude Code /v1/messages: system blocks + cache_control, tools with input_schema, thinking
                       enabled with budget_tokens, stream=True, anthropic-version/-beta + x-api-key headers
  multi_turn_tools     a full tool loop: streamed calls -> tool results (string and parts) -> final answer
  thinking_on_off      chat_template_kwargs.thinking true/false, reasoning_effort none/low/high/max
  images               OpenAI SDK image_url with a data: URL; Claude Code after it has read an image file (in a tool result)
"""
import argparse
import base64
import http.client
import json
import os
import struct
import sys
import time
import urllib.parse
import zlib

UA = {'User-Agent': 'OpenAI/Python 1.99.0', 'X-Stainless-Lang': 'python', 'X-Stainless-Package-Version': '1.99.0',
      'X-Stainless-OS': 'Linux', 'X-Stainless-Arch': 'x64', 'X-Stainless-Runtime': 'CPython',
      'X-Stainless-Runtime-Version': '3.12.13', 'X-Stainless-Retry-Count': '0', 'X-Stainless-Async': 'false'}
WEATHER = {'type': 'function', 'function': {
    'name': 'get_weather', 'description': 'Get the current weather for a city.',
    'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city'],
                   'additionalProperties': False}, 'strict': True}}
SHELL = {'type': 'function', 'function': {
    'name': 'shell', 'description': 'Run a shell command.',
    'parameters': {'type': 'object', 'properties': {'command': {'type': 'array', 'items': {'type': 'string'}},
                                                     'workdir': {'type': 'string'}}, 'required': ['command']}}}


class Client:
    def __init__(self, base, key='', model=None, timeout=300):
        u = urllib.parse.urlsplit(base)
        self.host, self.port, self.key, self.timeout = u.hostname, u.port or 80, key, timeout
        self.model = model or self.models()[0]

    def connect(self):
        return http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)

    def models(self):
        c = self.connect()
        c.request('GET', '/v1/models', headers=dict(UA, Authorization='Bearer ' + self.key))
        out = [m['id'] for m in json.loads(c.getresponse().read())['data']]
        c.close()
        return out

    def _post(self, path, body, headers):
        c = self.connect()
        h = {'Content-Type': 'application/json', 'Accept': 'application/json'}
        h.update(headers)
        c.request('POST', path, body=json.dumps(body), headers=h)
        return c, c.getresponse()

    def openai(self, body, extra=None):
        h = dict(UA, Authorization='Bearer ' + self.key)
        h.update(extra or {})
        c, r = self._post('/v1/chat/completions', dict(body, model=self.model), h)
        try:
            if not body.get('stream'):
                return r.status, json.loads(r.read())
            if r.status != 200:
                return r.status, json.loads(r.read())
            return r.status, list(sse(r))
        finally:
            c.close()

    def anthropic(self, body, extra=None):
        h = {'x-api-key': self.key, 'anthropic-version': '2023-06-01',
             'anthropic-beta': 'interleaved-thinking-2025-05-14,fine-grained-tool-streaming-2025-05-14',
             'User-Agent': 'claude-cli/2.0.0 (external, cli)'}
        h.update(extra or {})
        c, r = self._post('/v1/messages', dict(body, model=self.model), h)
        try:
            if not body.get('stream') or r.status != 200:
                return r.status, json.loads(r.read())
            return r.status, list(sse(r, events=True))
        finally:
            c.close()


def sse(resp, events=False):
    event, data = None, []
    while True:
        line = resp.readline()
        if not line:
            return
        line = line.decode('utf-8').rstrip('\r\n')
        if line.startswith(':'):
            continue
        if line.startswith('event:'):
            event = line[6:].strip()
        elif line.startswith('data:'):
            data.append(line[5:].lstrip())
        elif line == '' and data:
            payload = '\n'.join(data)
            obj = payload if payload == '[DONE]' else json.loads(payload)
            yield (event, obj) if events else obj
            event, data = None, []


class Fail(AssertionError):
    pass


def need(cond, msg):
    if not cond:
        raise Fail(msg)


def accumulate_openai(chunks):
    """The OpenAI SDK / Vercel AI SDK stream accumulator: role once, content and reasoning_content concatenated,
    tool calls keyed by index (the first delta carries id, type and function.name), finish_reason last, an optional
    usage chunk with choices [] right before [DONE]."""
    need(chunks and chunks[-1] == '[DONE]', 'stream must end with [DONE]')
    out = dict(role=None, content='', reasoning='', calls={}, finish=None, usage=None)
    for ch in chunks[:-1]:
        need(ch.get('object') == 'chat.completion.chunk', f'chunk object {ch.get("object")}')
        if ch.get('usage') and not ch['choices']:
            out['usage'] = ch['usage']
            continue
        for c in ch['choices']:
            d = c.get('delta') or {}
            if 'role' in d:
                need(out['role'] is None, 'role sent twice')
                out['role'] = d['role']
            out['content'] += d.get('content') or ''
            out['reasoning'] += d.get('reasoning_content') or ''
            for tc in d.get('tool_calls') or []:
                i = tc['index']
                if i not in out['calls']:
                    need(tc.get('id') and tc.get('type') == 'function' and tc['function'].get('name'),
                         f'first delta of tool call {i} lacks id/type/name: {tc}')
                    out['calls'][i] = dict(id=tc['id'], name=tc['function']['name'], arguments='')
                else:
                    need('id' not in tc or tc['id'] == out['calls'][i]['id'], 'tool call id changed')
                out['calls'][i]['arguments'] += tc['function'].get('arguments') or ''
            if c.get('finish_reason'):
                out['finish'] = c['finish_reason']
    need(out['role'] == 'assistant', 'no assistant role delta')
    need(out['finish'] in ('stop', 'length', 'tool_calls'), f'finish_reason {out["finish"]}')
    for i, call in out['calls'].items():
        json.loads(call['arguments'])            # the SDKs json.loads the arguments
    need(sorted(out['calls']) == list(range(len(out['calls']))), 'tool call indices not contiguous from 0')
    if out['calls']:
        need(out['finish'] == 'tool_calls', 'tool calls without finish_reason tool_calls')
    return out


def check_anthropic(events):
    """Claude Code's event-order expectations."""
    kinds = [e for e, _ in events]
    need(kinds[0] == 'message_start' and kinds[-1] == 'message_stop', f'event order {kinds[:3]}..{kinds[-2:]}')
    need(kinds[-2] == 'message_delta', 'message_delta must precede message_stop')
    open_block, blocks, partial = None, [], ''
    for e, obj in events:
        if e == 'content_block_start':
            need(open_block is None, 'block started inside a block')
            open_block = obj['index']
            blocks.append(dict(obj['content_block']))
            partial = ''
        elif e == 'content_block_delta':
            need(obj['index'] == open_block, 'delta for a closed block')
            d, blk = obj['delta'], blocks[-1]
            if d['type'] == 'thinking_delta':
                blk['thinking'] += d['thinking']
            elif d['type'] == 'signature_delta':
                blk['signature'] = d['signature']
            elif d['type'] == 'text_delta':
                blk['text'] += d['text']
            elif d['type'] == 'input_json_delta':
                partial += d['partial_json']
        elif e == 'content_block_stop':
            need(obj['index'] == open_block, 'stop for another block')
            if blocks[-1]['type'] == 'tool_use':
                blocks[-1]['input'] = json.loads(partial or '{}')       # Claude Code parses the accumulated JSON
            open_block = None
    need(open_block is None, 'unclosed block')
    usage = events[-2][1]['usage']
    need({'input_tokens', 'output_tokens'} <= set(usage), f'usage {usage}')
    return blocks, events[-2][1]['delta']['stop_reason']


def openai_sdk_tools(cl):
    st, ch = cl.openai({'messages': [{'role': 'system', 'content': 'You are a helpful assistant.'},
                                     {'role': 'user', 'content': 'What is the weather in Tokyo?'}],
                        'tools': [WEATHER], 'tool_choice': 'auto', 'parallel_tool_calls': True, 'stream': True,
                        'stream_options': {'include_usage': True}, 'max_completion_tokens': 512, 'temperature': 0,
                        'user': 'harness-test', 'store': False, 'metadata': {'k': 'v'}})
    need(st == 200, f'status {st}: {ch}')
    acc = accumulate_openai(ch)
    need(acc['usage'] is not None, 'include_usage: no usage chunk')
    return dict(calls=[c['name'] for c in acc['calls'].values()], finish=acc['finish'])


def codex_chat(cl):
    msgs = [{'role': 'system', 'content': 'You are Codex, a coding agent.'},
            {'role': 'developer', 'content': 'Prefer short answers.'},
            {'role': 'user', 'content': 'List the files in the current directory.'}]
    st, ch = cl.openai({'messages': msgs, 'tools': [SHELL], 'tool_choice': 'auto', 'parallel_tool_calls': False,
                        'stream': True, 'temperature': 0})
    need(st == 200, f'status {st}: {ch}')
    acc = accumulate_openai(ch)
    need(len(acc['calls']) <= 1, 'parallel_tool_calls=false returned several calls')
    if acc['calls']:
        call = acc['calls'][0]
        function = {'name': call['name'], 'arguments': call['arguments']}
        msgs += [{'role': 'assistant', 'content': None,
                  'tool_calls': [{'id': call['id'], 'type': 'function', 'function': function}]},
            {'role': 'tool', 'tool_call_id': call['id'], 'content': 'README.md\nsrc\ntests\n'}]
        st, ch = cl.openai({'messages': msgs, 'tools': [SHELL], 'tool_choice': 'auto', 'stream': True,
                            'temperature': 0})
        need(st == 200, f'turn 2 status {st}: {ch}')
        accumulate_openai(ch)
    return dict(calls=len(acc['calls']))


def vercel_ai_sdk(cl):
    st, ch = cl.openai({'messages': [{'role': 'user', 'content': [{'type': 'text', 'text': 'Say hello.'}]}],
                        'stream': True, 'stream_options': {'include_usage': True}, 'max_tokens': 256},
                       extra={'User-Agent': 'ai-sdk/openai-compatible/1.0.0'})
    need(st == 200, f'status {st}')
    acc = accumulate_openai(ch)
    need(acc['usage'] and 'completion_tokens_details' in acc['usage'], 'usage without reasoning token details')
    return dict(reasoning_chars=len(acc['reasoning']), content_chars=len(acc['content']))


def langchain(cl):
    st, b = cl.openai({'messages': [{'role': 'user', 'content': 'Name a color.'}], 'n': 1, 'temperature': 0.7,
                       'stream': False, 'max_tokens': 64})
    need(st == 200 and b['object'] == 'chat.completion' and b['choices'][0]['message']['role'] == 'assistant',
         f'{st} {b}')
    need({'prompt_tokens', 'completion_tokens', 'total_tokens'} <= set(b['usage']), 'usage keys')
    st, ch = cl.openai({'messages': [{'role': 'user', 'content': 'Name a color.'}], 'n': 1, 'temperature': 0.7,
                        'stream': True, 'max_tokens': 64})
    need(st == 200, f'status {st}')
    accumulate_openai(ch)
    return {}


def cline_xml(cl):
    system = ('You are Cline. Use tools by writing XML like <read_file><path>x</path></read_file>. '
              'Available: read_file, write_to_file, execute_command, attempt_completion.')
    st, ch = cl.openai({'messages': [{'role': 'system', 'content': system},
                                     {'role': 'user', 'content': [{'type': 'text', 'text': '<task>Read main.py</task>'},
                                                                  {'type': 'text', 'text': '<env>cwd=/repo</env>'}]}],
                        'stream': True, 'stream_options': {'include_usage': True}, 'temperature': 0})
    need(st == 200, f'status {st}')
    acc = accumulate_openai(ch)
    need(not acc['calls'], 'no native tools declared, but tool calls returned')
    return dict(content_chars=len(acc['content']))


def aider_plain(cl):
    st, ch = cl.openai({'messages': [{'role': 'system', 'content': 'Act as an expert software developer.'},
                                     {'role': 'user', 'content': 'Write a one-line Python hello world.'}],
                        'stream': True, 'temperature': 0, 'chat_template_kwargs': {'thinking': False}},
                       extra={'User-Agent': 'litellm/1.70.0'})
    need(st == 200, f'status {st}')
    acc = accumulate_openai(ch)
    need(acc['reasoning'] == '', 'chat mode returned reasoning')
    return dict(content_chars=len(acc['content']))


def claude_code(cl):
    body = {'max_tokens': 32000, 'stream': True, 'metadata': {'user_id': 'user_abc'},
            'system': [{'type': 'text', 'text': 'You are Claude Code.', 'cache_control': {'type': 'ephemeral'}}],
            'tools': [{'name': 'Bash', 'description': 'Run a command',
                       'input_schema': {'type': 'object', 'properties': {'command': {'type': 'string'}},
                                        'required': ['command']}}],
            'thinking': {'type': 'enabled', 'budget_tokens': 4096},
            'messages': [{'role': 'user', 'content': [{'type': 'text', 'text': 'Run ls.',
                                                       'cache_control': {'type': 'ephemeral'}}]}]}
    st, ev = cl.anthropic(body)
    need(st == 200, f'status {st}: {ev}')
    blocks, stop = check_anthropic(ev)
    uses = [b for b in blocks if b['type'] == 'tool_use']
    if uses:
        need(stop == 'tool_use', f'tool_use block but stop_reason {stop}')
        turn2 = dict(body, messages=body['messages'] + [
            {'role': 'assistant', 'content': blocks},
            {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': uses[0]['id'],
                                          'content': [{'type': 'text', 'text': 'a.txt b.txt'}]}]}])
        st, ev = cl.anthropic(turn2)
        need(st == 200, f'turn 2 status {st}: {ev}')
        check_anthropic(ev)
    st, b = cl.anthropic(dict(body, stream=False, thinking={'type': 'disabled'}, max_tokens=256))
    need(st == 200 and b['type'] == 'message', f'{st} {b}')
    return dict(blocks=[b['type'] for b in blocks], stop=stop)


def multi_turn_tools(cl):
    msgs = [{'role': 'user', 'content': 'What is the weather in Tokyo and Paris?'}]
    st, ch = cl.openai({'messages': msgs, 'tools': [WEATHER], 'stream': True, 'temperature': 0})
    need(st == 200, f'status {st}')
    acc = accumulate_openai(ch)
    turns = 1
    while acc['calls'] and turns < 4:
        calls = [acc['calls'][i] for i in sorted(acc['calls'])]
        msgs.append({'role': 'assistant', 'content': acc['content'] or None, 'reasoning_content': acc['reasoning'],
                     'tool_calls': [{'id': c['id'], 'type': 'function',
                                     'function': {'name': c['name'], 'arguments': c['arguments']}} for c in calls]})
        for k, c in enumerate(calls):
            content = json.dumps({'weather': 'sunny', 'celsius': 20 + k})
            msgs.append({'role': 'tool', 'tool_call_id': c['id'],
                         'content': content if k % 2 == 0 else [{'type': 'text', 'text': content}]})
        st, b = cl.openai({'messages': msgs, 'tools': [WEATHER], 'temperature': 0})
        need(st == 200, f'turn {turns + 1} status {st}: {b}')
        m = b['choices'][0]['message']
        acc = dict(calls={i: dict(id=c['id'], name=c['function']['name'], arguments=c['function']['arguments'])
                          for i, c in enumerate(m.get('tool_calls') or [])},
                   content=m.get('content') or '', reasoning=m.get('reasoning_content') or '')
        cached = b['usage']['prompt_tokens_details']['cached_tokens']
        turns += 1
    return dict(turns=turns, final=acc['content'][:80])


def thinking_on_off(cl):
    out = {}
    for name, extra in (('on', {'chat_template_kwargs': {'thinking': True}}),
                        ('off', {'chat_template_kwargs': {'thinking': False}}),
                        ('effort_none', {'reasoning_effort': 'none'}), ('effort_low', {'reasoning_effort': 'low'}),
                        ('effort_high', {'reasoning_effort': 'high'}), ('effort_max', {'reasoning_effort': 'max'})):
        st, b = cl.openai(dict({'messages': [{'role': 'user', 'content': 'Is 7 prime?'}], 'temperature': 0,
                                'max_tokens': 128}, **extra))
        need(st == 200, f'{name}: {st} {b}')
        m = b['choices'][0]['message']
        has = m.get('reasoning_content') is not None
        if name in ('off', 'effort_none'):
            need(not has, f'{name}: reasoning in chat mode')
        out[name] = has
    return out


def png(width, height, *colour):
    """A picture of one colour, in base64."""
    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))
    rows = (b'\0' + bytes(colour) * width) * height
    return base64.b64encode(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)) +
                            chunk(b'IDAT', zlib.compress(rows)) + chunk(b'IEND', b'')).decode()


def images(cl):
    tokens = 212                    # of 560 x 560 pixels: 14 x 14 cells, the ends of 14 rows, a start and an end
    ask, seen = 'Which colour is this picture? Answer with one word.', {}
    for name, colour in (('red', (220, 20, 20)), ('blue', (20, 40, 220))):
        image = {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + png(560, 560, *colour), 'detail': 'auto'}}
        st, b = cl.openai({'messages': [{'role': 'user', 'content': [{'type': 'text', 'text': ask}, image]}], 'temperature': 0,
                           'max_tokens': 64, 'chat_template_kwargs': {'thinking': False}})
        need(st == 200, f'status {st}: {b}')
        need(b['usage']['prompt_tokens'] > tokens, f'the image is missing in {b["usage"]}')
        seen[name] = b['choices'][0]['message']['content'][:80]
    source = {'type': 'base64', 'media_type': 'image/png', 'data': png(560, 560, 20, 160, 40)}
    st, ev = cl.anthropic({
        'max_tokens': 1024, 'stream': True, 'thinking': {'type': 'disabled'},
        'tools': [{'name': 'Read', 'input_schema': {'type': 'object', 'properties': {'file_path': {'type': 'string'}}}}],
        'messages': [{'role': 'user', 'content': 'Read picture.png. ' + ask},
                     {'role': 'assistant', 'content': [{'type': 'tool_use', 'id': 'toolu_1', 'name': 'Read',
                                                        'input': {'file_path': 'picture.png'}}]},
                     {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 'toolu_1',
                                                   'content': [{'type': 'image', 'source': source}]}]}]})
    need(st == 200, f'status {st}: {ev}')
    blocks, _ = check_anthropic(ev)
    usage = ev[-2][1]['usage']
    need(usage['input_tokens'] + usage['cache_read_input_tokens'] > tokens, f'the image is missing in {usage}')
    seen['green'] = ''.join(b['text'] for b in blocks if b['type'] == 'text')[:80]
    return seen


PROFILES = [openai_sdk_tools, codex_chat, vercel_ai_sdk, langchain, cline_xml, aider_plain, claude_code,
            multi_turn_tools, thinking_on_off, images]


def run_all(base, key='', model=None, names=None, log=print):
    cl = Client(base, key, model)
    results = []
    for f in PROFILES:
        if names and f.__name__ not in names:
            continue
        t = time.monotonic()
        try:
            info = f(cl)
            results.append(dict(profile=f.__name__, ok=True, seconds=round(time.monotonic() - t, 3), info=info))
        except Exception as exc:          # noqa: BLE001 - report every profile
            results.append(dict(profile=f.__name__, ok=False, seconds=round(time.monotonic() - t, 3),
                                error=f'{type(exc).__name__}: {exc}'[:500]))
        log(json.dumps(results[-1], ensure_ascii=False))
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--base', default='http://127.0.0.1:8001')
    p.add_argument('--key', default=os.environ.get('RAPIDTT_API_KEY', ''))
    p.add_argument('--model', help='default: the first one that the server names')
    p.add_argument('--only', help='comma-separated names of profiles')
    a = p.parse_args()
    results = run_all(a.base, a.key, a.model, names=a.only and a.only.split(','))
    sys.exit(not all(r['ok'] for r in results))


if __name__ == '__main__':
    main()
