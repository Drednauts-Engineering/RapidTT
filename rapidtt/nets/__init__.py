"""The graphs of the models on nn/: a Net (nn/engine.py) for each."""
import importlib
import importlib.util

from ..paged_kv import PAGE_TOKENS, short_pool
from ..spec import ACTIVE, CONFIG, LAYOUT, MACHINE, MODEL, NGRAM, PRECISION, PRECISIONS
from ..spec import precision
from ..spec.model import load
from ..spec.room import NN, REAL

# What a release calls its model -> the module here with its graph, and the Net there. DeepSeek V4.1 has an engine of its own
# (executor.py).
GRAPHS = {'muse_glimmer': ('glimmer', 'Glimmer'), 'qwen4_moe': ('qwen4', 'Qwen4'), 'mistral_large5': ('mistral5', 'Mistral5')}


GB, REST, OWN = 1.073741824, 1., 18              # of a GiB. GB that a card needs besides the weights at least: programs, their recordings, some KV.
                                                # GiB of the RAM that a host keeps for the process (SPARE of nn/tiers.py)


def missing(level, hosts, cards, gddr_gib=MACHINE.gddr_gib, ram_gib=MACHINE.ram_gib):
    """The GB that the weights of a level of precision lack on so many hosts with so many cards each, at least. 0: they may fit. The KV, the encoder of
    images and copies of matrices for the chunks take what is left, and the engine says if that is too little."""
    if not level.gb:
        return 0
    experts = max(0, level.gb.get('experts', 0)-hosts*max(0, ram_gib-OWN)*GB)           # those that no RAM can have
    return max(0, level.gb['cards']+experts-hosts*cards*(gddr_gib*GB-REST))


def capacity(model, level, hosts, cards, gddr_gib, ram_gib, slots=8, images=True):
    """(positions, bytes per page) before opening any set. None for a graph without a memory profile."""
    n = hosts*cards
    profile = NN.get(model, {}).get(n)
    if not profile or level.name not in ('standard', 'compact', 'high'):
        return None
    page, slot, encoder, *fixed = profile
    kept = fixed[level.name != 'standard']
    if kept is None:
        return None
    room = (gddr_gib << 30)-REAL-kept-slots*slot+(0 if images else encoder)
    if 'experts' in (level.gb or {}):
        from ..nn import tiers
        layers = net_of(load(CONFIG/f'models/{model}.json')).experts()
        name, shape = layers[0]
        room -= tiers.minimum(shape, len(layers), level.of(name+'.up'), hosts, cards, ram_gib)
    return max(0, room//page)*PAGE_TOKENS, page


def pool_room(minimum, slots, images):
    """Called by both the frontend's check and the ranks before the first weight (even Qwen4's n-grams)."""
    plan = capacity(ACTIVE['model'], PRECISION, LAYOUT.ranks, LAYOUT.cards, MACHINE.gddr_gib, MACHINE.ram_gib//MACHINE.processes, slots, images)
    if plan is not None:
        maximum, page = plan
        if maximum < max(minimum, slots*PAGE_TOKENS):
            raise SystemExit(short_pool(max(minimum, slots*PAGE_TOKENS), maximum, page))
    return plan


def require():
    """Whether the active model can start, before a card is taken."""
    name = f'{__name__}.{GRAPHS[MODEL.name][0]}'
    if importlib.util.find_spec(name) is None:
        raise ValueError(f'there is no graph for {MODEL.name}: {name.replace(".", "/")}.py')
    if lack := missing(PRECISION, LAYOUT.ranks, LAYOUT.cards):
        model, on = ACTIVE['model'], f'{LAYOUT.ranks*LAYOUT.cards} card{"s"*(LAYOUT.ranks*LAYOUT.cards > 1)}'
        others = [path.stem for path in sorted(PRECISIONS.glob('*.json')) if not missing(precision.load(path, MODEL), LAYOUT.ranks, LAYOUT.cards)]
        more = next((f'--cards {"all" if hosts > 1 else cards}' for hosts in range(1, len(MACHINE.hosts)+1) for cards in range(1, MACHINE.cards+1)
                     if hosts*cards in (1, 2, 4) and not missing(PRECISION, hosts, cards)), 'no number of cards here')
        raise ValueError(f'{model} in the precision {PRECISION.name} does not fit on {on} of {MACHINE.gddr_gib} GiB: {lack:.0f} GB are missing for its weights alone. '
                         f'It takes {more}. On {on} there is room for {" and ".join(others) or "none of its levels"} (docs/spec.md, 3)')


def kind(spec):
    """The class of the Net of a ModelSpec"""
    module, net = GRAPHS[spec.name]
    return getattr(importlib.import_module(f'{__name__}.{module}'), net)


def net_of(spec, **options):
    """The Net of a ModelSpec"""
    return kind(spec).of(spec, **options)


def graph():
    """The Net of the active model."""
    options = {}
    if NGRAM:                       # their rows stay on the host
        from .ngrams import NGrams
        place = MACHINE.place(f'{ACTIVE["model"]}/ngrams', 'config/active.json').path
        options['table'] = NGrams(place, NGRAM, image=MODEL.vision.token if MODEL.vision else None, load=True)
    return net_of(MODEL, **options)


def close(net):
    """What graph() has opened. The thread that brings the table of the n-grams into memory would hold the process, and its cards, for a minute."""
    if NGRAM:
        net.table.close()
