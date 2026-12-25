"""The conversation formats beside that of DeepSeek V4.1 (test_srv_tokenizer.py, test_srv_parser.py): prompts have the tokens of the
official code, and replies are read as they were meant, in whatever pieces they come. Then the HTTP server with each of the models
(formats_http.py), on an engine without cards."""
from functools import cache
import importlib
import json
from pathlib import Path
import random
import subprocess
import unittest
from unittest.mock import patch

from rapidtt.formats import glimmer, mistral5, qwen4
from rapidtt.formats.request import EncodingError
from rapidtt.formats.tokens import sha256
from rapidtt.spec import MACHINE
from tests.conversations import FIXTURE, FORMATS, Conversations, Text, broken, cases, digest, read, render
from tests.srv_harness import PYTHON

ROOT = Path(__file__).resolve().parents[1]
MODULES = {'glimmer': glimmer, 'qwen4': qwen4, 'mistral5': mistral5}
END = {'glimmer': '<|eot|>', 'qwen4': '<|im_end|>', 'mistral5': '</s>'}


@cache
def tokenizer(name):
    directory = Path(MACHINE.releases[FORMATS[name].model])
    if not (directory/MODULES[name].Tokenizer.file).is_file():
        raise unittest.SkipTest(f'needs the official release of {FORMATS[name].model}')
    return MODULES[name].Tokenizer(directory)


def tool(name, **properties):
    return {'type': 'function', 'function': {'name': name, 'parameters': {'type': 'object', 'properties': properties}}}


STRING, INTEGER = {'type': 'string'}, {'type': 'integer'}
TOOLS = [tool('get_weather', city=STRING, days=INTEGER), tool('write_file', path=STRING, content=STRING), tool('ping'),
         tool('Bash', timeout=INTEGER, wait={'type': 'boolean'})]
USER = [{'role': 'user', 'content': 'Hi'}]


def assistant(content=None, reasoning=None, *calls):
    return {'role': 'assistant', 'content': content, 'reasoning_content': reasoning, 'tool_calls': [
        {'id': f'call{i}', 'type': 'function', 'function': {'name': name, 'arguments': json.dumps(arguments)}}
        for i, (name, arguments) in enumerate(calls)]}


class Official(unittest.TestCase):
    """formats_official.py makes the digests, and shows the difference where one is wrong."""

    def test_the_release_is_the_one_that_was_compared(self):
        for name, known in json.loads(FIXTURE.read_text()).items():
            for file, theirs in known['files'].items():
                tokenizer(name)
                path = Path(MACHINE.releases[FORMATS[name].model])/file
                self.assertEqual(sha256(path), theirs, f'{path} has changed. Compare again: python3 -m tests.formats_official {name}')

    def test_prompts(self):
        for name, known in json.loads(FIXTURE.read_text()).items():
            form, tok, seed = FORMATS[name], tokenizer(name), known['seed']
            for n, (case, theirs) in enumerate(zip(cases(form, seed, len(known['prompts'])), known['prompts'], strict=True)):
                self.assertEqual(digest(render(tok, form, **vars(case)).ids), theirs, f'{name}: case {n} of seed {seed}: {case}')

    def test_replies(self):
        """A turn is read back as it was given. What is cut off or broken gives the same in any pieces, and arguments are JSON."""
        for name, form in FORMATS.items():
            tok, made = tokenizer(name), Conversations(12, form)
            for n in range(150):
                messages, tools = made.request()
                message = made.assistant([t['function'] for t in tools or ()], bool(tools) and made.r.random() < .7)
                message['content'] = message['content'] or (None if 'tool_calls' in message else 'Yes')
                prompt = render(tok, form, messages, tools)
                ids = render(tok, form, [*messages, message, *USER], tools).ids
                self.assertEqual(ids[:len(prompt.ids)], prompt.ids)
                whole = ids[len(prompt.ids):ids.index(tok.encode(END[name])[0], len(prompt.ids))+1]
                where = f'{name}, case {n}: {tok.decode(whole, skip_special_tokens=False)!r}'
                if not any(m in json.dumps(message) for m in form.markup):
                    _, (reasoning, content, calls), problem = read(tok, prompt, whole)
                    given = message.get('tool_calls') or []
                    again = {'role': 'assistant', 'reasoning_content': reasoning, 'content': content, 'tool_calls': [
                        {**c, 'function': {'name': called, 'arguments': json.dumps(arguments)}} for c, (called, arguments) in zip(given, calls)]}
                    self.assertEqual((problem, len(calls)), (None, len(given)), where)
                    self.assertEqual(render(tok, form, [*messages, again, *USER], tools).ids, ids, where)
                for k, reply in enumerate((whole, *broken(tok, made, whole))):
                    at_once = read(tok, prompt, reply)
                    if k < 2 or form.markup:
                        self.assertFalse(any(isinstance(arguments, Text) for _, arguments in at_once[1][2]), (where, at_once))
                    for _ in range(3):
                        self.assertEqual(read(tok, prompt, reply, made.r), at_once, where)


def atem(*calls):
    return '<atem:function_calls>\n' + ''.join(f'<atem:invoke name="{name}">\n' + ''.join(
        f'<atem:parameter name="{k}">{v}</atem:parameter>\n' for k, v in parameters.items()) + '</atem:invoke>\n'
        for name, parameters in calls) + '</atem:function_calls>'


def qwen(name, **parameters):
    return f'<tool_call>\n<function={name}>\n' + ''.join(f'<parameter={k}>\n{v}\n</parameter>\n' for k, v in parameters.items()) \
        + '</function>\n</tool_call>'


H, M, E = '<|start|>assistant', '<|message|>', '<|eom|>'
PARIS, TOKYO = ('get_weather', {'city': 'Paris'}), ('get_weather', {'city': 'Tokyo'})
CODE = "xml = '</function>'\nprint(xml)\n<parameter=fake>\n  <parameter=path>\nx </parameter>"
# {what the reply shows: (reply, reasoning, content, calls, whether something is wrong with it)}
REPLIES = {
    'glimmer': {
        'an answer': (f' to=self{M}Plan.{E}{H} to=user{M}Done.', 'Plan.', 'Done.', [], False),
        'news before the answer': (f' to=commentary{M}Wait.{E}{H} to=user{M}Ok.', '', 'Wait.\n\nOk.', [], False),
        'parallel calls': (f' to=self{M}Two.{E}{H} to=commentary{M}Checking.{E}{H} to=get_weather{M}{atem(PARIS)}{E}{H} to=get_weather{M}'
                           f'{atem(TOKYO)}', 'Two.', 'Checking.', [PARIS, TOKYO], False),
        'two calls in one message': (f' to=get_weather{M}{atem(PARIS, TOKYO)}', '', '', [PARIS, TOKYO], False),
        'reasoning again after a call': (f' to=self{M}first{E}{H} to=ping{M}{atem(("ping", {}))}{E}{H} to=self{M}second{E}{H} to=user{M}done',
                                         'first\nsecond', 'done', [('ping', {})], False),
        'no end before the next header': (f' to=self{M}Think. to=user{M}Done.', 'Think. ', 'Done.', [], False),
        'no end before a call': (f' to=self{M}Need it. to=ping{M}{atem(("ping", {}))}', 'Need it. ', '', [('ping', {})], False),
        'white space before a header': (f' to=self{M}r{E}\n{H} to=user{M}Ok.', 'r', 'Ok.', [], False),
        'no header': ('Plain text.', '', 'Plain text.', [], False),
        'text like a header': ('to=x is the syntax.', '', 'to=x is the syntax.', [], False),
        'text like a header, with a bracket': ('to=a<b is false', '', 'to=a<b is false', [], False),
        'text that ends like a header': (f' to=user{M}where to', '', 'where to', [], False),
        'the name of the tool twice': (f' to=ping.ping{M}{atem(("ping.ping", {}))}', '', '', [('ping', {})], False),
        'something behind the name': (f' to=Bash.{M}{atem(("Bash.run", {"timeout": 5}))}', '', '', [('Bash', {'timeout': 5})], False),
        'types of the tool': (f' to=Bash{M}{atem(("Bash", {"timeout": "7", "wait": "True"}), ("write_file", {"path": "7", "content": "null"}))}',
                              '', '', [('Bash', {'timeout': 7, 'wait': True}), ('write_file', {'path': '7', 'content': 'null'})], False),
        'a quoted call': (f' to=user{M}Write {atem(PARIS)} for it.', '', f'Write {atem(PARIS)} for it.', [], False),
        'cut off in a value': (f' to=get_weather{M}<atem:function_calls>\n<atem:invoke name="get_weather">\n<atem:parameter name="city">Par',
                               '', '', [('get_weather', {'city': 'Par'})], True),
        'cut off in a tag': (f' to=get_weather{M}<atem:function_calls>\n<atem:invoke na', '', '', [], False),
        'text for a tool': (f' to=ping{M}just do it', '', 'just do it', [], True),
    },
    'qwen4': {
        'an answer': ('Plan.</think>Done.', 'Plan.', 'Done.', [], False),
        'no reasoning': ('</think>Done.', '', 'Done.', [], False),
        'parallel calls': ('Two.</think>Checking.' + qwen('get_weather', city='Paris') + qwen('get_weather', city='Tokyo'),
                           'Two.', 'Checking.', [PARIS, TOKYO], False),
        'white space around calls': ('</think>\n\n' + qwen('ping') + '\n' + qwen('ping') + '\n', '', '', [('ping', {})]*2, False),
        'text behind a call': ('</think>pre ' + qwen('ping') + ' post', '', 'pre  post', [('ping', {})], False),
        'a call inside the reasoning': ('Hm.' + qwen('ping'), 'Hm.', '', [('ping', {})], False),
        'the reasoning ends twice': ('a</think></think>b', 'a', 'b', [], False),
        'markup in a value': ('</think>' + qwen('write_file', path='a.py', content=CODE), '', '',
                              [('write_file', {'path': 'a.py', 'content': CODE})], False),
        'line ends of Windows': ('</think>' + qwen('get_weather', city='Paris', days='3').replace('\n', '\r\n'), '', '',
                                 [('get_weather', {'city': 'Paris', 'days': 3})], False),
        'an empty value': ('</think>' + qwen('get_weather', city=''), '', '', [('get_weather', {'city': ''})], False),
        'white space in a value': ('</think>' + qwen('get_weather', city='\n Paris \n'), '', '', [('get_weather', {'city': '\n Paris \n'})], False),
        'types of the tool': ('</think>' + qwen('Bash', timeout='7', wait='True') + qwen('write_file', path='7', content='null'), '', '',
                              [('Bash', {'timeout': 7, 'wait': True}), ('write_file', {'path': '7', 'content': 'null'})], False),
        'all in one line': ('</think><tool_call><function=get_weather><parameter=city>Paris</parameter></function></tool_call>', '', '',
                            [PARIS], False),
        'no end of the last value': ('</think>' + qwen('get_weather', city='Paris').replace('\n</parameter>', ''), '', '', [PARIS], False),
        'two functions in a call': ('</think>' + qwen('ping').replace('\n</tool_call>', '\n<function=ping>\n</function></tool_call>'), '', '',
                                    [('ping', {})]*2, False),
        'cut off in a value': ('</think>' + qwen('get_weather', city='Paris', days='12').split('2\n')[0], '', '',
                               [('get_weather', {'city': 'Paris', 'days': 1})], True),
        'cut off before the name': ('</think>x<tool_call>\n<func', '', 'x', [], True),
        'no function': ('</think><tool_call>\nis a tag', '', '<tool_call>is a tag', [], True),
    },
    'mistral5': {
        'an answer': ('[THINK]Plan.[/THINK]Done.', 'Plan.', 'Done.', [], False),
        'no reasoning': ('Done.', '', 'Done.', [], False),
        'reasoning twice': ('[THINK]a[/THINK]b[THINK]c[/THINK]d', 'a\nc', 'bd', [], False),
        'parallel calls': ('[THINK]Two.[/THINK]Checking.[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}[TOOL_CALLS]get_weather[ARGS]'
                           '{"city": "Tokyo"}', 'Two.', 'Checking.', [PARIS, TOKYO], False),
        'white space before a call': ('[THINK]a[/THINK]\n\n[TOOL_CALLS]ping[ARGS]{}', 'a', '', [('ping', {})], False),
        'a call inside the reasoning': ('[THINK]Hm.[TOOL_CALLS]ping[ARGS]{}', 'Hm.', '', [('ping', {})], False),
        'no mark before the arguments': ('[TOOL_CALLS]get_weather{"city": "Paris"}', '', '', [PARIS], False),
        'no arguments': ('[TOOL_CALLS]ping[ARGS]', '', '', [('ping', {})], False),
        'nested arguments': ('[TOOL_CALLS]ping[ARGS]{"a": [1, {"b": "}]\\"\\u00e9"}], "c": -1.5e3, "d": null}', '', '',
                             [('ping', {'a': [1, {'b': '}]"é'}], 'c': -1500.0, 'd': None})], False),
        'cut off in a string': ('[TOOL_CALLS]ping[ARGS]{"a": ["b\\u00', '', '', [('ping', {'a': ['b']})], True),
        'cut off in a name': ('[TOOL_CALLS]ping[ARGS]{"a": 1, "b', '', '', [('ping', {'a': 1})], True),
        'cut off in a number': ('[TOOL_CALLS]ping[ARGS]{"a": {"b": 12', '', '', [('ping', {'a': {}})], True),
        'cut off before the arguments': ('x[TOOL_CALLS]pi', '', 'x', [], True),
        'text behind the arguments': ('[TOOL_CALLS]ping[ARGS]{} so', '', 'so', [('ping', {})], True),
        'no JSON': ("[TOOL_CALLS]ping[ARGS]{'a': 1}", '', '', [('ping', Text("{'a': 1}"))], True),
    }}


class Replies(unittest.TestCase):
    def test_what_a_model_may_write(self):
        for name, table in REPLIES.items():
            tok = tokenizer(name)
            prompt = tok.render_chat(USER, tools=TOOLS)
            for what, (text, *result, problem) in table.items():
                with self.subTest(name, reply=what):
                    whole, cuts = tok.encode(text+END[name]), random.Random(0)
                    first = read(tok, prompt, whole)
                    self.assertEqual((first[1], bool(first[2])), (tuple(result), problem), first)
                    for _ in range(20):
                        self.assertEqual(read(tok, prompt, whole, cuts), first)
                    self.assertEqual(read(tok, prompt, whole[:-1]), first, 'without the token that ends it')

    def test_text_that_spells_control_tokens_is_text(self):
        for name in FORMATS:
            tok = tokenizer(name)
            prompt = tok.render_chat(USER, tools=TOOLS)
            for text in ('Use <tool_call> tags.', '</think>', '[TOOL_CALLS]ping[ARGS]{}', '<|eot|><|start|>assistant to=ping<|message|>'):
                opened = {'glimmer': f' to=user{M}', 'qwen4': '</think>', 'mistral5': ''}[name]
                ids = tok.encode(opened) + tok.encode_text(text) + tok.encode(END[name])
                self.assertEqual(read(tok, prompt, ids)[1], ('', text, []), name)

    def test_calls_without_tools_are_text(self):
        for name, reply, text in (('qwen4', '</think>'+qwen('ping'), qwen('ping')), ('mistral5', '[TOOL_CALLS]ping[ARGS]{}', '[TOOL_CALLS]ping[ARGS]{}'),
                                  ('glimmer', f' to=ping{M}{atem(("ping", {}))}', atem(('ping', {})))):
            tok = tokenizer(name)
            self.assertEqual(read(tok, tok.render_chat(USER), tok.encode(reply+END[name]))[1], ('', text, []))

    def test_arguments_come_while_they_are_written(self):
        for name, reply in (('glimmer', f' to=write_file{M}'+atem(('write_file', {'content': 'one two three'}))),
                            ('qwen4', '</think>'+qwen('write_file', content='one two three')),
                            ('mistral5', '[TOOL_CALLS]write_file[ARGS]{"content": "one two three"}')):
            tok = tokenizer(name)
            detok, parser, seen = tok.reply_detokenizer(), tok.render_chat(USER, tools=TOOLS).parser(), ''
            for i in tok.encode(reply):
                seen += ''.join(d.text for d in parser.feed(detok.push([i])) if d.kind == 'tool_args')
                if 'three' in detok.text:
                    break
            self.assertTrue(seen.startswith('{"content": "one two'), (name, seen))


class Options(unittest.TestCase):
    def text(self, name, messages=USER, **options):
        tok = tokenizer(name)
        options['template_kwargs'] = {**options.get('template_kwargs', {}), **FORMATS[name].kwargs}
        prompt = tok.render_chat(messages, **options)
        return tok.decode(prompt.ids, skip_special_tokens=False), prompt

    def test_effort(self):
        for name, wanted in (('glimmer', {None: ': 512.', 'minimal': ': 8.', 'medium': ': 32.', 'high': ': 256.', 'max': ': 512.'}),
                             ('qwen4', {None: ' to high.', 'low': ' to low.', 'medium': ' to high.', 'max': ' to xhigh.'}),
                             ('mistral5', {None: ': "high"}', 'minimal': ': "low"}', 'medium': ': "high"}', 'max': ': "max"}'})):
            for effort, words in wanted.items():
                text, prompt = self.text(name, reasoning_effort=effort)
                self.assertIn(words, text)
                self.assertTrue(prompt.thinking)
            with self.assertRaisesRegex(EncodingError, 'Invalid reasoning effort: 7'):
                self.text(name, reasoning_effort=7)

    def test_without_reasoning(self):
        """What the model reasons all the same is not shown."""
        for name, plain, tooled, reply in (
                ('glimmer', f'{H} to=user{M}', H, f' to=self{M}hidden{E}{H} to=user{M}Hi'),
                ('qwen4', '<think></think>', '<think></think>', 'Hi'), ('mistral5', '[/INST]', '[/INST]', '[THINK]hidden[/THINK]Hi')):
            tok = tokenizer(name)
            for off in (dict(reasoning_effort='none'), dict(template_kwargs={'enable_thinking': False}), dict(default_thinking_mode='chat')):
                text, prompt = self.text(name, **off)
                self.assertTrue(text.endswith(plain), text[-80:])
                self.assertFalse(prompt.thinking)
                text, prompt = self.text(name, tools=TOOLS, **off)
                self.assertTrue(text.endswith(tooled), text[-80:])
                self.assertIn({'glimmer': 'strength: 8.', 'qwen4': 'set to off.', 'mistral5': '"low"'}[name], text)
                self.assertEqual(read(tok, prompt, tok.encode(reply+END[name]))[1], ('', 'Hi', []))
                self.assertIsNone(prompt.parser().result()['reasoning_content'])

    def test_schema_of_the_answer(self):
        schema = {'type': 'object', 'properties': {'a': {'type': 'integer'}}}
        for name, words in (('glimmer', f'json schema: {json.dumps(schema)}'), ('mistral5', f'{{"json_schema": {json.dumps(schema)}, "reasoning_effort"'),
                            ('qwen4', f'<|im_end|>\n<|im_start|>system\n{qwen4.SCHEMA}{json.dumps(schema)}<|im_end|>\n<|im_start|>user')):
            self.assertIn(words, self.text(name, response_format=schema)[0])
        self.assertIn('{"json_schema": {"anyOf": [{"type": "object"}, {"type": "array"}]}', self.text('mistral5', response_format={'type': 'object'})[0])

    def test_reasoning_of_earlier_turns(self):
        messages = [*USER, assistant('A', 'old'), *USER, assistant('B', 'older', ('ping', {})), {'role': 'tool', 'tool_call_id': 'call0', 'content': 'x'}]
        self.assertEqual([word in self.text('qwen4', messages, tools=TOOLS)[0] for word in ('old<', 'older<')], [True, True])
        text = self.text('qwen4', messages, tools=TOOLS, template_kwargs={'preserve_thinking': False})[0]
        self.assertEqual([word in text for word in ('old<', 'older<')], [False, True])

    def test_an_image_is_one_token(self):
        messages = [{'role': 'user', 'content': [{'type': 'text', 'text': 'What is it?'}, {'type': 'image_url', 'image_url': {'url': 'data:x'}}]}]
        for name, shown in (('glimmer', 'What is it?<|patch|><|eot|>'), ('qwen4', 'What is it?<|vision_start|><|image_pad|><|vision_end|><|im_end|>'),
                            ('mistral5', '[INST][IMG]What is it?[/INST]')):
            text, prompt = self.text(name, messages)
            self.assertIn(shown, text)
            self.assertEqual([image.url for image in prompt.images], ['data:x'])

    def test_go_on_with_the_last_message(self):
        for name, answer, thought in (('glimmer', f' to=self{M}Because{E}{H} to=user{M}The answer is', f' to=self{M}Because'),
                                      ('qwen4', '<think>Because</think>The answer is', '<think>Because'),
                                      ('mistral5', '[THINK]Because[/THINK]The answer is', '[THINK]Because[/THINK]')):
            tok = tokenizer(name)
            text, prompt = self.text(name, [*USER, assistant('The answer is', 'Because')], continue_final_message=True)
            self.assertTrue(text.endswith(answer), text[-90:])
            self.assertEqual(read(tok, prompt, tok.encode(' 42.'+END[name]))[1], ('', ' 42.', []))
            text, prompt = self.text(name, [*USER, assistant('', 'Because')], template_kwargs={'add_generation_prompt': False})
            self.assertTrue(text.endswith(thought), text[-90:])
            if name != 'mistral5':
                self.assertEqual(read(tok, prompt, tok.encode(' of that.'))[1], (' of that.', '', []))
            with self.assertRaisesRegex(EncodingError, 'set continue_final_message to extend it'):
                self.text(name, [*USER, assistant('The answer is')])
            with self.assertRaisesRegex(EncodingError, 'cannot be extended'):
                self.text(name, [*USER, assistant('x', None, ('ping', {}))], continue_final_message=True)

    def test_a_call_that_is_asked_for(self):
        """The IDs that force it are those which the model would write itself."""
        call = {'glimmer': f' to=get_weather{M}{atem(PARIS)}', 'qwen4': qwen(PARIS[0], **PARIS[1]), 'mistral5': '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}'}
        for name, words in call.items():
            tok = tokenizer(name)
            whole = tok.encode(words+END[name])
            for choice, tools in (({'name': 'get_weather'}, TOOLS), ('required', TOOLS[:1]), ('required', TOOLS)):
                for thinking in (True, False):
                    text, prompt = self.text(name, tools=tools, tool_choice=choice, template_kwargs={'thinking': thinking})
                    shown, ids = prompt.forced
                    begun = tok.encode({'glimmer': f'because{E}', 'qwen4': 'because</think>', 'mistral5': 'because[/THINK]'}[name]) if thinking else []
                    if begun:
                        self.assertTrue(prompt.parser().in_reasoning)
                        self.assertEqual(begun[-1], tok.think_end)
                    if name == 'glimmer':
                        whole = tok.encode((H if thinking else '')+(words if len(tools) == 1 or choice != 'required' else words.replace('to=get_weather', 'to=tool'))+END[name])
                    self.assertEqual(ids, whole[:len(ids)], (name, choice, thinking))
                    detok, parser = tok.reply_detokenizer(), prompt.parser()
                    parser.feed(detok.push(begun))
                    parser.feed(shown)
                    parser.feed(detok.push(whole[len(ids):]))
                    parser.finish()
                    result = parser.result()
                    self.assertEqual([c['function'] for c in result['tool_calls']], [{'name': 'get_weather', 'arguments': '{"city": "Paris"}'}])
                    self.assertEqual(result['reasoning_content'], 'because' if thinking else None)
            for choice in (None, 'auto', 'none'):
                self.assertIsNone(self.text(name, tools=TOOLS, tool_choice=choice)[1].forced)
            self.assertNotIn('get_weather', self.text(name, tools=TOOLS, tool_choice='none')[0])

    def test_the_end_of_reasoning(self):
        """What a guard writes behind it. Muse Glimmer may start another message to itself: then the next is for the user."""
        for name in FORMATS:
            tok = tokenizer(name)
            for tools in (None, TOOLS):
                parser, detok = tok.render_chat(USER, tools=tools).parser(), tok.reply_detokenizer()
                parser.feed(detok.push(tok.encode({'glimmer': f' to=self{M}Hm', 'qwen4': 'Hm', 'mistral5': '[THINK]Hm'}[name])))
                self.assertTrue(parser.in_reasoning)
                parser.feed(detok.push(tok.end_reasoning(parser)))
                self.assertFalse(parser.in_reasoning)
                if name == 'glimmer' and tools:
                    parser.feed(detok.push(tok.encode(f'{H} to=self{M}and')))
                    self.assertTrue(parser.in_reasoning)
                    parser.feed(detok.push(tok.end_reasoning(parser)))
                parser.feed(detok.push(tok.encode_text('So')))
                parser.finish()
                self.assertEqual(parser.content, 'So')

    def test_requests_that_are_refused(self):
        image = {'type': 'image_url', 'image_url': {'url': 'data:x'}}
        for name in FORMATS:
            for messages, options, why in (
                    (USER, dict(template_kwargs={'nonsense': 1}), r"unsupported chat_template_kwargs: \['nonsense'\]"),
                    (USER, dict(template_kwargs={'thinking': 'yes'}), 'thinking must be a boolean'),
                    ([{'role': 'system', 'content': [image]}, *USER], {}, r'messages\[0\]: images can only be in user messages and tool results'),
                    ([{'role': 'critic', 'content': 'x'}], {}, 'unsupported role'), ([], {}, 'non-empty')):
                with self.assertRaisesRegex(EncodingError, why):
                    self.text(name, messages, **options)

    def test_arguments_of_a_client_that_are_no_json(self):
        for name, shown in (('glimmer', '<atem:parameter name="arguments">{"a": </atem:parameter>'), ('qwen4', '<parameter=arguments>\n{"a": \n</parameter>'),
                            ('mistral5', '[ARGS]"{\\"a\\": "')):
            message = assistant(None, None, ('ping', {}))
            message['tool_calls'][0]['function']['arguments'] = '{"a": '
            self.assertIn(shown, self.text(name, [*USER, message, {'role': 'tool', 'tool_call_id': 'call0', 'content': 'x'}], tools=TOOLS)[0])


class Tokens(unittest.TestCase):
    def test_the_next_turn_has_the_tokens_of_the_model(self):
        """A model can write a text in other tokens than its tokenizer would. The prompt of the next turn keeps those, so the KV fits."""
        for name in FORMATS:
            tok = tokenizer(name)
            for message in (assistant('Hello there', 'I think'), assistant('Checking', 'I think', PARIS, ('ping', {})), assistant('Hello there')):
                results = [{'role': 'tool', 'tool_call_id': c['id'], 'content': 'x'} for c in message['tool_calls']]
                kwargs = FORMATS[name].kwargs if message['reasoning_content'] else {**FORMATS[name].kwargs, 'thinking': False}
                options = dict(tools=TOOLS if results else None, template_kwargs=kwargs)
                prompt = tok.render_chat(USER, **options)
                history = tok.render_chat([*USER, message, *results, *USER], use_memo=False, **options).ids
                end = history.index(tok.encode(END[name])[0], len(prompt.ids))
                text = history[len(prompt.ids):end+1]
                reply = [k for i in text for k in ([i] if i in tok.special_ids else [j for c in tok.decode([i]) for j in tok.encode_text(c)])]
                self.assertGreater(len(reply), len(text))
                tok.remember([*prompt.opening, *reply])
                again = tok.render_chat([*USER, message, *results, *USER], **options)
                self.assertEqual(again.ids, prompt.ids+reply+history[end+1:], (name, message))
                self.assertEqual(again.memo_tokens, len(prompt.opening)+len(reply))
                self.assertEqual(tok.render_chat([*USER, message, *results, *USER], use_memo=False, **options).ids, history)

    def test_bytes(self):
        for name, spelled in (('glimmer', '<|begin_of_text|>'), ('qwen4', '<|im_start|>'), ('mistral5', '<s>')):
            tok = tokenizer(name)
            self.assertEqual(len(tok.id_bytes), tok.vocab_size)
            self.assertTrue(all(tok.id_bytes))
            text = 'naïve 日本語 🙂\r\n\t12345 <|nope|> [/NOPE]'
            self.assertEqual(tok.decode(tok.encode_text(text)), text)
            self.assertEqual([len(tok.encode(spelled)), len(tok.encode_text(spelled)) > 1], [1, True])
            self.assertEqual(tok.decode(tok.encode(f'a{spelled}b')), 'ab')
            self.assertEqual(tok.decode(tok.encode(f'a{spelled}b'), skip_special_tokens=False), f'a{spelled}b')
            face = tok.encode_text('🫠')
            self.assertEqual(bytes(b for i in face for b in tok.token_bytes(i)).decode(), '🫠')

    def test_a_long_text_is_split_once(self):
        tok = tokenizer('qwen4')
        text = 'word '*1000
        ids = tok._split(text)
        self.assertEqual(tok.encode_text(text), ids)
        with patch.object(tok, '_split', side_effect=AssertionError):
            self.assertEqual(tok.encode_text(text), ids)
        tok.KEEP, keep = len(text), tok.KEEP
        try:
            tok.encode_text(text+'more')
            self.assertLessEqual(tok.known_size, len(text)+4)
        finally:
            tok.KEEP = keep

    def test_a_long_number(self):
        """The pattern of Mistral counts all digits behind each three: the time would grow with the square of their number."""
        tok = tokenizer('mistral5')
        for n in (99, 100, 101, 298, 299, 300):
            text = f'x{"7"*n}²{"1"*n} y'
            self.assertEqual(tok._split(text), tok.plain.encode(text, add_special_tokens=False).ids)
        self.assertEqual(len(tok._split('7'*1_000_000)), 333334)


class Server(unittest.TestCase):
    def test_every_model(self):
        """One process has one model (config/active.json)."""
        for name in ('muse-glimmer-1.5', 'qwen4-35b-a3b', 'mistral-5-nano'):
            with self.subTest(name):
                done = subprocess.run([PYTHON, '-B', '-m', 'tests.formats_http', name], cwd=ROOT, capture_output=True, text=True, timeout=600)
                self.assertEqual(done.returncode, 0, done.stderr[-8000:])


if __name__ == '__main__':
    unittest.main()
