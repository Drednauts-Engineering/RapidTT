"""The description this process runs. The engine reads it instead of numbers of its own.

model.py says what is computed (ngram.py the hash of its table), layout.py where, precision.py how values are stored,
state.py what is remembered between steps, machine.py what the hosts have, room.py what DeepSeek V4.1 takes of their cards,
kernels.py which implementation is used.
config/active.json names the model, one of its precisions and the machine of this deployment. "layout", RANKSxCARDS, can say that
only some of its cards are used: "1x2" is one host with two of them. If there are more ranks than hosts a host runs several, each
with cards of its own and a part of the RAM: "2x2" is all of one host with four cards. Without it there is a rank on every host, with
all of its cards.
"""
import json
from pathlib import Path

from . import machine, model, ngram, precision
from .layout import HUB, LEAF, Layout
from .state import declare

CONFIG = Path(__file__).resolve().parents[2]/'config'
ACTIVE = json.loads((CONFIG/'active.json').read_text())
MODEL = model.load(CONFIG/f'models/{ACTIVE["model"]}.json')
NGRAM = ngram.load(CONFIG/f'models/{ACTIVE["model"]}.npz', MODEL)
PRECISIONS, HERE = CONFIG/f'precision/{ACTIVE["model"]}', CONFIG/f'machines/{ACTIVE["machine"]}.json'
LAYOUT = Layout(MODEL, *map(int, (ACTIVE.get('layout') or machine.whole(machine.read(HERE))).split('x')))
STATE = declare(MODEL)
PRECISION = precision.load(PRECISIONS/f'{ACTIVE["precision"]}.json', MODEL)
MACHINE = machine.load(HERE, ACTIVE['model'], LAYOUT)
