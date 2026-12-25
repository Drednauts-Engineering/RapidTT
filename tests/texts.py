"""Long texts to read, the same ones for every model, test and client. A model with experts takes longer for some texts than for others: the rows of
one choose the same experts more often, and then one core, or one card, has more to do than the rest.

    from tests import texts
    texts.text('code')                                      # a str, of 140,000 tokens at least with the tokenizer of every model: enough for a chunk
                                                            # of 8,192 rows behind 131,072
    texts.ids('code', 'qwen4-35b-a3b')                      # the same as token IDs [n], as the model gets them. They begin with its BOS, if it has one

    english     Charles Darwin, On the Origin of Species, 1859 (Project Gutenberg, eBook 1228)
    japanese    夏目漱石「吾輩は猫である」、1905-1906年（青空文庫 789。ルビと注記を除いた）
    code        the standard library of Python 3, from asyncio to http (PSF licence)
    tools       what an agent reads: commands in this repository, and what they printed, a third of it as JSON
    words       150 English words in no order. No text is like that: it is the worst that is known of how unevenly experts are chosen

The first four are real. With the texts that the models were calibrated with they have ruled lines and one line of code in common, and nothing else. Keep it
so: do not calibrate with them.

The hosts have no tokenizers. ids() reads the IDs of a model from texts/<model>.npz beside its weights (MACHINE.weights). To make that file:

    python3 -B -m tests.texts OUT muse-glimmer-1.5 ...      # then copy OUT/*.npz to ~/.local/share/rapidtt/texts/ on every host
"""
from importlib import import_module
import lzma
from pathlib import Path
import random
import sys

import numpy as np

from rapidtt.spec import CONFIG, MACHINE

REAL = 'english', 'japanese', 'code', 'tools'
KINDS = *REAL, 'words'
WORDS = ('time year people way day man thing woman life child world school state family student group country problem hand part place case week company system '
         'program question work government number night point home water room mother area money story fact month lot right study book eye job word business '
         'issue side kind head house service friend father power hour game line end member law car city community name president team minute idea kid body '
         'information back parent face others level office door health person art war history party result change morning reason research girl guy moment air '
         'teacher force education').split()

# And what a model is asked for answers of its own: eight kinds of them
PASSAGE = """The harbour town of Vik had no bank until 1924. Before that, the fishermen kept their savings in the co-operative store, \
where the manager, a widow named Ingrid Solheim, wrote every deposit into a green ledger. Nobody asked for a receipt. When a boat was \
lost, she would close the shop for a day, open the ledger, and work out what the family was owed and what the town could add to it. The \
sums were small, but they were paid within the week.

The bank changed this in ways that people noticed only slowly. Loans became easier to get, and larger boats appeared in the harbour. But \
the manager of the bank came from the city, and he did not know who had lent a net to whom, or whose roof had been repaired by the \
neighbours. He asked for papers. Some families had none, and for the first time there were people in Vik who could not borrow.

Historians like to tell this as a story about progress and its price. Ingrid Solheim, who lived until 1961, told it differently. In an \
interview near the end of her life she said that the ledger had never been about money. It was a list of promises, and a bank, she said, \
is simply a place where promises are kept by strangers. She did not think that this was worse. She only thought that it was colder, and \
that someone ought to write down what the town had been like before."""
QUESTIONS = {
    'code': """Write a Python module with a class LRUCache that has a maximum size and a time to live for every entry, is safe to use \
from several threads, and counts hits and misses. With type hints, docstrings, and tests with unittest.""",
    'mathematics': """Find all pairs of positive integers (a, b) for which a^2 + b^2 is divisible by a*b + 1, with a <= b <= 100, and \
prove that the quotient is always a perfect square.""",
    'Japanese': """冷蔵庫が中を冷やす仕組みを、高校生に分かるように、1,000字くらいの文章で説明してください。見出しや箇条書きは使わないでください。""",
    'English': """Explain to a curious adult why the sky is blue, why sunsets are red and why clouds are white. About 500 words of plain \
prose, without headings or lists.""",
    'JSON': """Make up 12 employees of a company that builds bicycles. Answer with a JSON array only. Every element has the fields id, \
name, email, department, title, hired (a date), salary (a number), skills (three strings) and address (an object with street, city, zip \
and country).""",
    'translation': 'Translate this text into Japanese. Answer with the translation only.\n\n'+PASSAGE,
    'summary': '次の文書を、日本語の箇条書き12個に要約してください。1個は1〜2文で、大事な数字は残してください。\n\n',
    'conversation': [
        dict(role='user', content='週末に、京都へ1泊2日で行きます。初めてで、寺と庭が好きです。人混みは苦手です。どう回るとよいですか。'),
        dict(role='assistant', reasoning_content='初めての京都、寺と庭、人混みは苦手。朝早く動くことと、少し外れた場所を勧める。東と西で1日ずつに分ける。',
             content="""人混みを避けるなら、有名な場所は朝早くに、昼は少し外れた静かな庭に行くのがおすすめです。

**1日目（東山と北）**：朝7時に南禅寺、続けて法然院と銀閣寺。昼から電車で一乗寺へ移り、詩仙堂と圓光寺の庭をゆっくり見ます。

**2日目（西）**：朝8時に龍安寺の石庭、続けて仁和寺。午後は嵐山の奥の祇王寺と、苔の庭がきれいな寺を回ります。

宿は、どちらにも行きやすい烏丸御池のあたりが便利です。"""),
        dict(role='user', content='2日目は雨の予報になりました。雨でも楽しめる計画に変えて、移動のしかたと時間、かかる費用の目安も付けてください。')]}


def questions():
    """{name: messages}"""
    found = {name: asked if isinstance(asked, list) else [dict(role='user', content=asked)] for name, asked in QUESTIONS.items()}
    found['summary'][0]['content'] += (Path(__file__).parents[1]/'docs/engine.md').read_text()[:6000]          # longer than the window of a model
    return found


def text(kind):
    if kind == 'words':
        rng = random.Random(1225)
        return ' '.join(rng.choice(WORDS) for _ in range(141000))
    return lzma.decompress((Path(__file__).parent/f'fixtures/texts/{kind}.txt.xz').read_bytes()).decode()


def ids(kind, model):
    with np.load(MACHINE.weights/f'texts/{model}.npz') as file:
        return file[kind]


def which(some, model):
    """The kind of the text that these IDs are from, or ''. Its pieces can begin anywhere."""
    middle = np.asarray(some[len(some)//2:][:16], 'u4').tobytes()
    return next((kind for kind in KINDS if middle in ids(kind, model).tobytes()), '')


def main(out, *models):
    from rapidtt.chat_format import MODULES
    from rapidtt.spec.model import load
    Path(out).mkdir(parents=True, exist_ok=True)
    for model in models:
        module = MODULES[load(CONFIG/f'models/{model}.json').name]
        tokenizer = import_module(f'rapidtt.formats.{module}').Tokenizer(MACHINE.releases[model])
        found = {kind: np.array(tokenizer.encode('', add_bos=True)+tokenizer.encode_text(text(kind)), 'u4') for kind in KINDS}
        np.savez_compressed(Path(out)/f'{model}.npz', **found)
        print(model, {kind: len(a) for kind, a in found.items()})


if __name__ == '__main__':
    main(*sys.argv[1:])
