"""The conversation format of the model: how messages become token IDs, and how a reply is read back.

A format is a module in formats/. The server and the API adapters take everything of it from here.
"""
from importlib import import_module

from .formats.reply import Delta, StopMatcher
from .formats.request import EncodingError, ImagePart, ReasoningMemo, tools_from_request
from .spec import ACTIVE, MACHINE, MODEL

MODULES = {'deepseek_v41': 'deepseek_v41', 'muse_glimmer': 'glimmer', 'qwen4_moe': 'qwen4', 'mistral_large5': 'mistral5'}    # MODEL.name ->
if MODEL.name not in MODULES:
    raise ValueError(f'no conversation format for {MODEL.name}: add one to {__file__}')
FORMAT = import_module(f'.formats.{MODULES[MODEL.name]}', __package__)
NAME = FORMAT.NAMES[ACTIVE['model']]            # that clients see


def tokenizer(directory=None):
    """The Tokenizer of the format, with the files of the release in ``directory``, or where the machine has it."""
    tok = FORMAT.Tokenizer(directory or MACHINE.releases[ACTIVE['model']])
    if tok.vocab_size != MODEL.vocab or MODEL.eos not in tok.eos_ids:
        raise ValueError(f'{ACTIVE["model"]} has {MODEL.vocab} tokens and ends a text with {MODEL.eos}, its tokenizer has '
                         f'{tok.vocab_size} and {sorted(tok.eos_ids)}')
    return tok
