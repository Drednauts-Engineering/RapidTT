"""The texts that a conversion is calibrated with, as (kind, text): what a path on the command line holds, or the standard ones.

A path is a file of text, a file of JSON lines, or a folder of such files (all below it, but hidden ones). A line has "text", or "messages" and possibly
"tools" as the API of the server takes them; then the template of the model makes the text of the conversation, with its control tokens spelled out. A line
can name its "kind"; otherwise the kind is the name of the file, in a folder its path there. A set records of the texts their kinds, their sizes and hashes.
"""
import json
from pathlib import Path

STANDARD = Path(__file__).with_name('standard.jsonl')
MISTRAL = Path(__file__).with_name('mistral5_texts.json')       # eight excerpts that the published compact sets were made with; not in every copy
DATE = '2026-12-23'                 # that a template writes into the system prompt: today would make another set every day
END = dict(glimmer='<|eot|>', qwen4='<|im_end|>', mistral5='</s>', deepseek_v41='<｜end▁of▁sentence｜>')    # behind a last answer


def standard(format=None):
    if format == 'mistral5':
        if MISTRAL.exists():
            return list(json.loads(MISTRAL.read_text()).items())
        # It takes 8,192 rows (tokens): a little of every text.
        return [(kind, text[:1600]) for kind, text in read([STANDARD], None)]
    return read([STANDARD], None)


def renderer(tokenizer, format):
    """render(messages, tools) for read(). tokenizer: of the format, a module of rapidtt/formats."""
    def render(messages, tools):
        last = messages[-1]['role'] == 'assistant'
        if last and messages[-1].get('tool_calls'):             # the turn of the call is whole: it is shown behind a result that says nothing
            messages, last = [*messages, *(dict(role='tool', tool_call_id=call.get('id', ''), content='') for call in messages[-1]['tool_calls'])], False
        more = dict(template_kwargs=dict(current_date=DATE)) if format == 'glimmer' else {}
        ids = list(tokenizer.render_chat(messages, tools=tools, continue_final_message=last, use_memo=False, **more).ids)
        if ids[:1] == [getattr(tokenizer, 'bos', None)]:        # whoever splits the text again adds it
            ids = ids[1:]
        return tokenizer.decode(ids, skip_special_tokens=False)+END[format]*last
    return render


def files(path):
    """[(name, file)]"""
    if path.is_file():
        return [(path.name, path)]
    if not path.is_dir():
        raise ValueError(f'{path}: there is no such file or folder')
    found = sorted(p for p in path.rglob('*') if p.is_file() and not any(part.startswith('.') for part in p.relative_to(path).parts))
    return [(p.relative_to(path).as_posix(), p) for p in found]


def read(paths, render):
    """[(kind, text)] of all files of all paths, in this order. Empty texts are left out."""
    out = []
    for path in map(Path, paths):
        for name, file in files(path):
            try:
                content = file.read_text(encoding='utf-8-sig')
            except UnicodeDecodeError:
                raise ValueError(f'{file}: not text in UTF-8') from None
            if file.suffix != '.jsonl':
                out.append((name, content))
                continue
            for number, line in enumerate(content.splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                    if 'messages' in item:
                        text = render(item['messages'], item.get('tools'))
                    else:
                        text = item['text']
                        if not isinstance(text, str):
                            raise ValueError('"text" is not a string')
                except (ValueError, KeyError, TypeError, IndexError) as error:
                    raise ValueError(f'{file}:{number}: a line needs "text" or "messages" ({type(error).__name__}: {error})') from None
                out.append((str(item.get('kind', name)), text))
    out = [(kind, text) for kind, text in out if text.strip()]
    if not out:
        raise ValueError(f'no text in {", ".join(map(str, paths))}')
    return out
