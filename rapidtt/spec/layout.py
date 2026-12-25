"""Where the parts of a model run.

A rank is one host process and its cards. Card 0 of a rank is the hub: it holds the residual streams of the layers the
rank owns, their records and index keys, and the link to the other host, and it alone reads host RAM. The other cards
are leaves.

Results are sums of FP32 numbers, so their last bits depend on how the terms are split and on the order in which the
parts are added. `stages` and `expert_shards` fix both. They belong to the arithmetic, not to the machine: keep them,
and a model gives the same logits however many ranks and cards share the work.

The matrices around the attention heads are divided by their outputs, and every output is a sum over all inputs. So `parts`
changes no result: it is how much a program of the prefill computes. A card with several parts computes them one after the
other there, and all of them at once in a step of the decoder if its programs can.
"""
from dataclasses import dataclass
from functools import cached_property

from .model import ModelSpec

HUB, LEAF = 0, 1                    # card numbers within a rank


@dataclass(frozen=True)
class Layout:
    model: ModelSpec
    ranks: int = 2
    cards: int = 2                  # of one rank
    stages: int = 2                 # runs of consecutive layers, equally long
    expert_shards: int = 2          # expert e is in shard e % expert_shards
    parts: int = 4                  # of the attention heads, and of the matrices before and behind them

    def __post_init__(self):
        if self.model.depth % self.stages or self.stages % self.ranks or self.expert_shards % self.ranks:
            raise ValueError(f'{self.stages} stages and {self.expert_shards} expert shards do not divide over '
                             f'{self.ranks} ranks')
        if self.parts % self.shards:
            raise ValueError(f'{self.parts} parts do not divide over {self.shards} cards')

    @property
    def name(self):
        """How config/ calls so many hosts and cards."""
        return f'{self.ranks}x{self.cards}'

    # Layers
    def stage(self, layer):
        return layer*self.stages//self.model.depth

    def layer_rank(self, layer):
        """The rank that owns a layer: its attention state, residual streams, router and shared expert."""
        return self.stage(layer)*self.ranks//self.stages

    def layers(self, rank):
        n = self.model.depth//self.ranks
        return range(n*rank, n*(rank+1))

    def ends_run(self, layer):
        """The next layer cannot join this layer's last residual update: it first adds n-gram rows, runs on another
        rank, or does not exist."""
        after = layer+1
        return (after == self.model.depth or self.model.layers[after].ngram is not None
                or self.layer_rank(after) != self.layer_rank(layer))

    # Experts
    def expert_rank(self, expert):
        return expert % self.expert_shards*self.ranks//self.expert_shards

    def experts(self, rank):
        """IDs of the experts a rank computes, in the order their results are added."""
        ids = range(self.model.moe.experts)
        return ids[rank::self.ranks] if self.ranks == self.expert_shards else \
            [e for e in ids if self.expert_rank(e) == rank]

    def shards_of(self, rank):
        """The expert shards that a rank computes. The files of the converted experts are divided in the same way."""
        return [s for s in range(self.expert_shards) if s*self.ranks//self.expert_shards == rank]

    @property
    def shared_card(self):
        """Of the rank that owns a layer: it computes the shared expert."""
        return self.cards-1

    def first_shard(self, layer):
        """The sum of a layer begins with the results of this shard. If the ranks share the experts, it is that of the owner."""
        return self.stage(layer)*self.expert_shards//self.stages

    # Columns of the dense matrices, attention heads and vocabulary: one shard per card, in this order.
    @property
    def shards(self):
        return self.ranks*self.cards

    def shard(self, rank, card):
        return rank*self.cards + card

    def parts_of(self, rank, card):
        """The parts that a card computes, in this order."""
        n = self.parts//self.shards
        return range(n*self.shard(rank, card), n*(self.shard(rank, card)+1))

    def heads(self, part):
        """The attention heads of a part, in every layer."""
        n = self.model.attention.heads//self.parts
        return range(n*part, n*(part+1))

    # Planes of the state (state.py)
    def plane_rank(self, plane):
        """The rank whose layers write a plane."""
        return self.draft_rank if plane.layer is None else self.layer_rank(plane.layer)

    def has_plane(self, rank, card, plane):
        """Every card computes some heads of every layer, so all cards have what the heads read."""
        return not plane.hub or (rank, card) == (self.plane_rank(plane), HUB)

    # Single parts
    @property
    def embed_rank(self):
        return self.layer_rank(0)

    @property
    def head_rank(self):
        """Holds the last residual streams, so it also samples and decides what runs next."""
        return self.layer_rank(self.model.depth-1)

    @cached_property
    def ngram_rank(self):
        """Reads the n-gram table, for all layers that use it."""
        ranks = {self.layer_rank(l) for l in self.model.ngram_layers}
        if len(ranks) != 1:
            raise ValueError('the n-gram layers are on several ranks')
        return ranks.pop()

    @cached_property
    def draft_rank(self):
        """The draft model reads the residual streams of its taps and the head, without a transfer."""
        ranks = {self.layer_rank(l) for l in self.model.draft.taps} | {self.head_rank}
        if len(ranks) != 1:
            raise ValueError('the draft model needs its taps and the head on one rank')
        return ranks.pop()
