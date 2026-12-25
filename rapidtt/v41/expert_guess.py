"""Experts from the RAM of the host for a layer before anybody knows which ones its rows need.

A card that holds nearly all experts in the RAM of its host waits for them longer than it computes. The borrowed cores (aside.py) can bring them beside all
programs, but the router knows them only behind the attention of their layer. So the router also looks at the input of the attention, as if that had the norm
of the experts' input: of the six experts that it chooses there for a row, 72 % are among those that the row needs. A few of those that are not on the card,
the ones that the rows would take most from, are on their way during the attention (kernels/v41_expert_guess.cpp). Whether they are right changes no answer:
v41_expert_jobs.cpp asks for the rest."""
import numpy as np

from . import expert_jobs, expert_packets
from ..spec import LAYOUT, MODEL
from .expert_jobs import _GUESS_WORDS, _PANEL_WORDS, _QUEUE, _bank, _panel_cache
from .fpu_products import _pages, project

ROWS = 8            # at most: a tile of the product


def experts(g):
    """Leave at most one expert on the way at dispatch (Queue::SOON), or the programs have to read the rest themselves. An expert takes 155 us.
    On two cards the layers we guess have 248–316 us of attention, enough to finish one expert, not two."""
    if not 7 <= g.batch <= ROWS or not expert_jobs.guessing(g.layer):
        return 0
    return 3 if LAYOUT.shards == 1 else 2


def fits(g):
    """Only the rows that wait for host RAM nearly every layer. A card with no replaceable homes never asks for guesses."""
    return bool(experts(g) and expert_packets.aside(g.dev, g.card, g.layer) is not None)


def append(g, x, routes):
    """The router, and what goes along with the next projection: Q_a. x: the input of the attention, before anybody writes there again. routes: a page of
    32 words for every row."""
    prefix = f'blk.{g.layer}.'
    name = prefix+'ffn_gate_inp.foresee'
    if ('vec_mfpu', name) not in g.weights:
        matrix, ffn, attn = (g.dev.weight(prefix+part+'.weight') for part in ('ffn_gate_inp', 'ffn_norm', 'attn_norm'))
        ratio = np.divide(ffn, attn, out=np.zeros(ffn.shape, 'f'), where=attn != 0)         # the input is 0 there
        g.weights['vec_mfpu', name] = g.const(_pages((matrix*ratio).astype('f')))
    project(g, x, name, routes, MODEL.moe.experts, MODEL.hidden, tail=(g.input(prefix+'exp_probs_b.bias'),))
    _ask(g, routes)


def across(g, owner, direct, transfers):
    """The two hubs sharing misses have homes in every layer. Send the same rows beside Q_a; each side guesses only from its own shard."""
    if not experts(g):
        return
    routes = g.temp('v41_expert_guess', g.batch, 32)
    transfers.append(direct.across(g, owner, routes, 'v41_expert_guess'))
    if g.rank != owner:
        _ask(g, routes)


def _ask(g, routes):
    """One core beside Q_a on the owner or Q_b on the other hub, after its wait for the rows."""
    (homes, _), bounds = _panel_cache(g, g.dev.panel_slots[g.layer])
    fetch = expert_packets.aside(g.dev, g.card, g.layer)
    g.op('v41_expert_guess', [routes, _bank(g), homes], [g.batch, *bounds, fetch.queue, *(x | y << 16 for x, y in fetch.places)], work=1,
         scratch=4*(_PANEL_WORDS+_GUESS_WORDS+4*MODEL.moe.experts+32*g.batch)+_QUEUE+4*64,
         defines={'RAPIDTT_PANEL_CACHE': '1', 'RAPIDTT_ASIDE': str(len(fetch.places)), 'RAPIDTT_FORESEE': '1', 'FORESEE': str(experts(g))},
         wire=lambda op: setattr(g, 'beside', op))
