"""Compares rapidtt/formats with the official code of the models, on random conversations: the prompt token by token, and what is
read back from a reply. The runtime does not have what this needs: transformers 5.27, tiktoken, mistral-common 2.0.0rc1.

  python3 -m tests.formats_official glimmer|qwen4|mistral5 [RELEASE] [--cases 3000] [--seed 0] [--write]

RELEASE is the directory of the official release; without it the one that the machine has. --write puts digests of the official
prompts, and of the files that made them, into tests/fixtures/formats.json for tests/test_srv_formats.py. docs/spec.md says what to do
when a release has changed.
"""
import argparse
import copy
import importlib
import json
from pathlib import Path
import sys

from rapidtt.formats.tokens import sha256
from rapidtt.spec import MACHINE
from tests.conversations import DATE, FIXTURE, FORMATS, Conversations, Text, broken, cases, digest, read, render

CUT = 'CUT-HERE'


def with_objects(messages):
    """Arguments of calls as objects, which Jinja templates want."""
    out = copy.deepcopy(messages)
    for m in out:
        for call in m.get('tool_calls') or ():
            call['function']['arguments'] = json.loads(call['function']['arguments'])
    return out


def decoded(value):
    """The value that a string spells as JSON."""
    try:
        return json.loads(value) if isinstance(value, str) else value
    except ValueError:
        return value


# ---- the official code ---------------------------------------------------------------------------------------------------

class Glimmer:
    files = 'chat_template.jinja', 'tokenizer_config.json'      # of the release, beside the vocabulary

    def __init__(self, release):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(release)

    def prompt(self, messages, tools, effort=None, schema=None, extend=False):
        kw = {'reasoning_effort': effort} if effort else {}
        if schema:
            kw['response_format'] = {'type': 'json_schema', 'json_schema': {'schema': schema}}
        messages = with_objects(messages)
        if extend:
            messages[-1]['content'] += CUT
        text = self._render(messages, tools, add_generation_prompt=not extend, **kw)
        return self.tok.encode(text[:text.rindex(CUT)] if extend else text, add_special_tokens=False)

    def _render(self, messages, tools, **kw):
        return self.tok.apply_chat_template(messages, tools=tools, current_date=DATE, tokenize=False, **kw)

    def reply(self, messages, tools, message):
        """What the model writes to say this message."""
        head = self._render(messages := with_objects(messages), tools, add_generation_prompt=True)
        whole = self._render(messages+with_objects([message]), tools)
        if not whole.startswith(head):
            raise ValueError('the message is not at the end of the conversation')
        return self.tok.encode(whole[len(head):], add_special_tokens=False)

    @staticmethod
    def alike(reasoning, content, calls):
        """Our result as the official code gives it: that one strips texts, leaves out what the user reads before a call, and reads JSON
        also where the tool wants a string."""
        return reasoning.strip(), '' if calls else content.strip(), [
            (name, {k: decoded(v) for k, v in arguments.items()}) for name, arguments in calls]

    @staticmethod
    def clean(text):
        """What the template does to texts of others."""
        return text.replace('<|', '< |').replace('<image>', '< image>')

    def read(self, prompt, reply, tools):
        """(reasoning, content, [(name, arguments)])"""
        m = self.tok.parse_response(reply, prefix=prompt, tools=tools)
        return m.get('reasoning_content') or '', m.get('content') or '', [
            (c['function']['name'], c['function']['arguments']) for c in m.get('tool_calls') or ()]


class Qwen4:
    files = 'encoding_qwen4.py', 'tokenization_qwen4.py'
    clean = staticmethod(str)

    def __init__(self, release):
        import tiktoken
        from tiktoken.load import load_tiktoken_bpe
        sys.path.insert(0, str(Path(release).parent))           # the module of the tokenizer is one of a package, and wants xgrammar
        self.code = importlib.import_module(Path(release).name+'.encoding_qwen4')
        names = json.loads((Path(release)/'tokenizer_config.json').read_text())['added_tokens_decoder']
        source = (Path(release)/'tokenization_qwen4.py').read_text()
        split = eval(source[source.index('pat_str = (')+10:source.index('def __init__')].strip())
        ranks = load_tiktoken_bpe(str(Path(release)/'tiktoken.model'))
        special = {names.get(str(i), {'content': f'<|reserved_token_{i}|>'})['content']: i for i in range(len(ranks), len(ranks)+276)}
        self.model = tiktoken.Encoding('qwen4', pat_str=split, mergeable_ranks=ranks, special_tokens=special)
        self.encoder = self.code.Qwen4ChatEncoder(self)

    def tokenize_segment(self, text, *, allow_special=False):
        return self.model.encode(text, **({'allowed_special': 'all'} if allow_special else {'disallowed_special': ()}))

    def decode(self, ids):
        return self.model.decode(ids)

    def prompt(self, messages, tools, effort=None, schema=None, extend=False, **kwargs):
        segments = self.encoder.encode(messages, tools, add_generation_prompt=not extend, reasoning_effort=effort, **kwargs)
        if extend:                      # the official code does not extend a turn: that is the same without its end
            end = segments.pop(), segments.pop()
            if [s.text for s in end] != ['\n', '<|im_end|>']:
                raise ValueError(f'a turn that ends with {end}')
        return self.encoder.to_tokens(segments)

    def reply(self, messages, tools, message):
        head, whole = self.prompt(messages, tools), self.prompt([*messages, message], tools, extend=True)
        if whole[:len(head)] != head:
            raise ValueError('the message is not at the end of the conversation')
        return whole[len(head):] + self.tokenize_segment('<|im_end|>', allow_special=True)

    @staticmethod
    def alike(reasoning, content, calls):
        return reasoning, content, [(name, {k: decoded(v) for k, v in arguments.items()}) for name, arguments in calls]

    def read(self, prompt, reply, tools):
        m = self.code.parse_assistant_response_ids(prompt[-1:]+reply, self)
        return m['reasoning_content'] or '', m['content'] or '', [(c['name'], c['arguments']) for c in m['tool_calls']]


class Mistral5:
    files = ()                          # the encoding is in the package mistral-common
    clean = staticmethod(str)

    def __init__(self, release):
        import numpy
        from mistral_common.protocol.instruct.validator import ValidationMode
        from mistral_common.tokens.tokenizers.image import ImageEncoding
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
        self.tok = MistralTokenizer.from_file(str(Path(release)/'tekken.json'), mode=ValidationMode.agnostic)
        pixels = numpy.zeros((3, 1, 1))
        self.tok.instruct_tokenizer.image_encoder = lambda chunk: ImageEncoding(tokens=[10], image=pixels)      # images.py has the rest

    def prompt(self, messages, tools, effort=None, schema=None, extend=False):
        from mistral_common.protocol.instruct.request import ChatCompletionRequest
        kw = {'response_format': {'type': 'json_schema', 'json_schema': {'name': 'x', 'schema': schema}}} if schema else {}
        return self.tok.encode_chat_completion(ChatCompletionRequest.from_openai(
            messages, tools, continue_final_message=extend, reasoning_effort=effort, **kw)).tokens

    def reply(self, messages, tools, message):
        head, whole = self.prompt(messages, tools), self.prompt([*messages, message], tools)
        if whole[:len(head)] != head:
            raise ValueError('the message is not at the end of the conversation')
        return whole[len(head):]

    @staticmethod
    def alike(reasoning, content, calls):
        return reasoning, content, calls

    def read(self, prompt, reply, tools):
        from mistral_common.experimental.think import _split_content_and_think_chunks
        from mistral_common.experimental.tools import _decode_tool_calls, _split_content_and_tool_calls
        tok = self.tok.instruct_tokenizer.tokenizer
        content, calls = _split_content_and_tool_calls(reply[:-1], 9)
        parts = [(think, tok.decode(ids)) for ids, think in _split_content_and_think_chunks(content, 34, 35)]
        return ''.join(text for think, text in parts if think), ''.join(text for think, text in parts if not think), [
            (c.function.name, json.loads(c.function.arguments)) for c in _decode_tool_calls(calls, tok)]


OFFICIAL = {'glimmer': Glimmer, 'qwen4': Qwen4, 'mistral5': Mistral5}


def compare_prompts(official, tok, form, seed, count):
    for n, case in enumerate(cases(form, seed, count)):
        theirs = list(official.prompt(case.messages, case.tools, case.effort, case.schema, case.extend, **case.kwargs))
        ours = render(tok, form, **vars(case)).ids
        if theirs != ours:
            at = next((i for i, (a, b) in enumerate(zip(theirs, ours)) if a != b), min(len(theirs), len(ours)))
            show = lambda ids: f'{tok.decode(ids[max(0, at-20):at+20], skip_special_tokens=False)!r} {ids[max(0, at-3):at+5]}'
            sys.exit(f'case {n} of seed {seed} differs at token {at} of {len(theirs)} and {len(ours)}\n{case}\n'
                     f'official: {show(theirs)}\nours:     {show(ours)}')
        yield theirs


def compare_replies(official, tok, form, seed, count):
    """Replies as the model should write them: what the official code reads. And broken ones: the same however they come in pieces,
    and arguments are JSON."""
    made = Conversations(seed, form)
    for n in range(count):
        messages, tools = made.request()
        message = made.assistant([t['function'] for t in tools or ()], bool(tools) and made.r.random() < .7)
        prompt = render(tok, form, messages, tools)
        whole = official.reply(messages, tools, message)
        show = lambda ids: f'case {n} of seed {seed}\n{json.dumps([message, tools], ensure_ascii=False)}\n{tok.decode(ids, skip_special_tokens=False)!r}'
        if not any(m in json.dumps(message) for m in form.markup):
            _, result, problem = read(tok, prompt, whole)
            theirs = official.read(prompt.ids, whole, tools)
            if official.alike(*result) != theirs or problem:
                sys.exit(f'{show(whole)}\nofficial: {theirs}\nours:     {result} {problem}')
            reasoning, content, calls = result
            said = [(f['name'], json.loads(official.clean(f['arguments']))) for f in (c['function'] for c in message.get('tool_calls') or ())]
            if calls != said:
                sys.exit(f'{show(whole)}\nsaid: {said}\nours: {calls}')
            again = {'role': 'assistant', 'reasoning_content': reasoning, 'content': content, 'tool_calls': [
                {'id': c['id'], 'function': {'name': name, 'arguments': json.dumps(arguments)}}
                for c, (name, arguments) in zip(message.get('tool_calls') or (), calls)]}
            then = [{'role': 'user', 'content': 'x'}]
            if official.prompt([*messages, message, *then], tools) != official.prompt([*messages, again, *then], tools):
                sys.exit(f'{show(whole)}\nthe next prompt is another one if a client sends this back:\n{again}')
        for k, ids in enumerate((whole, *broken(tok, made, whole))):
            ours = read(tok, prompt, ids)
            if (k < 2 or form.markup) and any(isinstance(arguments, Text) for _, arguments in ours[1][2]):
                sys.exit(f'{show(ids)}\narguments are not JSON: {ours}')
            for _ in range(3):
                if (pieces := read(tok, prompt, ids, made.r)) != ours:
                    sys.exit(f'{show(ids)}\nat once: {ours}\nin pieces: {pieces}')
        yield message


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('format', choices=FORMATS)
    p.add_argument('release', nargs='?')
    p.add_argument('--cases', type=int, default=3000)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--write', action='store_true')
    a = p.parse_args()
    form = FORMATS[a.format]
    release = a.release or MACHINE.releases[form.model]
    official = OFFICIAL[a.format](release)
    tok = importlib.import_module('rapidtt.formats.'+a.format).Tokenizer(release)
    prompts = list(compare_prompts(official, tok, form, a.seed, a.cases))
    print(f'{len(prompts)} prompts, {sum(map(len, prompts)):,} tokens: all the same')
    if a.write:
        known = json.loads(FIXTURE.read_text()) if FIXTURE.exists() else {}
        known[a.format] = {'files': {name: sha256(Path(release)/name) for name in official.files}, 'seed': a.seed,
                           'prompts': [digest(ids) for ids in prompts]}
        FIXTURE.write_text(json.dumps(known, indent=1)+'\n')
    replies = sum(1 for _ in compare_replies(official, tok, form, a.seed, a.cases))
    print(f'{replies} replies, each whole, cut off and broken in 2 ways, and each of them in one piece and in pieces of 3 kinds: all the same')


if __name__ == '__main__':
    main()
