"""A copy of rapidtt/ and config/ with another active model, to start processes with it."""
from dataclasses import replace
import inspect
import json
from pathlib import Path
import shutil
from unittest.mock import patch

import numpy as np

from rapidtt.spec import ACTIVE, CONFIG
from rapidtt.spec.model import BUILDERS, deepseek_v41, load as load_model

ROOT = CONFIG.parent


def bare(config):
    """Qwen4 and the Mistral models have neither n-grams nor a draft nor records that a layer looks up."""
    m = deepseek_v41(config)
    return replace(m, layers=tuple(replace(l, ngram=None, mixer=replace(l.mixer, lookup=None)) for l in m.layers), draft=None)


def tree(dest, *, builder=deepseek_v41, **changes):
    """changes: of text_config. builder: goes into the copy of spec/model.py. The n-gram hash fits the vocabulary."""
    dest = Path(dest)
    for name in ('rapidtt', 'config'):
        shutil.copytree(ROOT/name, dest/name, ignore=shutil.ignore_patterns('__pycache__', 'kernels'))
    if builder is not deepseek_v41:
        with (dest/'rapidtt/spec/model.py').open('a') as f:
            f.write(f'\n\n{inspect.getsource(builder)}\n\nBUILDERS[{builder.__name__!r}] = {builder.__name__}\n')
    path = description(dest)
    config = json.loads(path.read_text())
    config['model_type'] = builder.__name__
    text = config['text_config']
    text.update(changes)
    with np.load(path.with_suffix('.npz')) as data:
        data = dict(data)
    data['tokens'] = np.resize(data['tokens'], text['vocab_size'])
    text['engram_compressed_vocab_size'] = int(data['tokens'].max())+1
    np.savez(path.with_suffix('.npz'), **data)
    path.write_text(json.dumps(config))
    return dest


def description(dest):
    return dest/f'config/models/{ACTIVE["model"]}.json'


def load(dest):
    with patch.dict(BUILDERS, bare=bare):
        return load_model(description(dest))
