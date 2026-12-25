"""Which kernel computes an operation, and which models the kernels can compute at all.

A fast kernel is written for certain row counts, positions, shapes and formats. KERNELS has the operations for which
there are several, each from fast to general: choose() takes the first one that fits the case. All kernels of an
operation give the same bits, so the choice changes the speed and nothing else. A kernel with other rounding is another
number format in effect and belongs into the precision profile.

Many kernels also have numbers of the model compiled in, and some modules place their programs for one shape only. LIMITS
names these numbers, so that a model they cannot compute is refused at the start, with all reasons at once, and not by a
wrong result. A number without a limit is an argument: tests/test_spec_kernels.py changes every field of a description, and has
the reason for every field that may change. The formats that the weights can have are in precision.py.

The choice is made while a graph is built. Nothing here runs for every step.
"""
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Kernel:
    name: str
    fits: Callable = lambda **case: True
    why: str = ''                       # the reason for the condition


def _on_hub(rows, alone=True, **_):
    """The programs that share a launch with a transfer over both links (direct_wire.py)."""
    return alone and 4 <= rows <= 8


# rows: of the microbatch, or the positions that a card computes at once. alone: it is the only microbatch of its step.
KERNELS = {
    # What goes first in a layer: the query projection Q_b on all cards, or the owner's index search (lookup), whose
    # result every card needs. alone: there is no other card.
    'attention.query': (
        Kernel('split', lambda rows, lookup, alone=False, whole=True, **_: lookup and whole and not alone and rows >= 3,
               'the queries of the index take 25 us for three rows and more: the other cards compute most of them, and the owner its Q_b meanwhile. whole: '
               'the rows of a step are not in several panels, for which there would be too many kinds of transfer (direct_wire.py)'),
        Kernel('beside', lambda rows, lookup, **_: lookup and rows >= 6,
               'the owner computes both at once on two parts of the grid, with tiles of 8 rows'),
        Kernel('before', lambda rows, lookup, alone=False, **_: (lookup or alone) and rows >= 3,
               'the input of Q_b fills whole 2 KiB pages'),
        Kernel('packet', lambda rows, **_: rows >= 3, 'the input of Q_b fills whole 2 KiB pages, the new records follow in them'),
        Kernel('apart')),
    # One launch for the attention of a card's heads, or several. parts: of the heads, on this card.
    'attention.heads': (
        Kernel('crush', lambda rows, parts=1, **_: 4 <= rows <= 8 if parts == 1 else rows <= 6,
               'keys, values and products of so many rows fit into L1; fewer rows of one part are as quick in several launches'),
        Kernel('parts')),
    # A card's columns of the vocabulary and of the n-gram projection.
    'projection.linear': (
        Kernel('pipeline', lambda rows, **_: 5 <= rows <= 8, 'tiles of 8 rows'),
        Kernel('plain')),
    # Which records are scored, and where. The executor records a step three times: short (all rows are below position
    # 2,048), far (one sequence, from a quarter of the context on) and for the positions between.
    'index.scan': (
        Kernel('short', lambda short, **_: short, 'one page has the scores of all records'),
        Kernel('cards', lambda far, **_: far, 'every card has the keys of a quarter of the positions'),
        Kernel('hub')),
    # The scores of the records. Rows of one sequence have the same keys: group is the number of such rows next to each
    # other, solo a step of one sequence. records: the 'full' prefix, a 'short' one, a 'subset' of nominated blocks.
    'index.score': (
        Kernel('cast', lambda records, group, **_: records == 'full' and 2 <= group <= 6,
               'the queries of a group are multicast, every core reads other keys'),
        Kernel('pairs', lambda records, rows, solo, **_: records != 'subset' and solo and rows > 1, 'two rows share the keys'),
        Kernel('rows')),
    # The best 512 of them, equal scores by position. mode: a list of scores as above, all 'blocks' of the prefix, or the
    # 'merge' of the lists of four cards. pages: of 2,048 scores in the list of a row.
    'index.top': (
        Kernel('fused', lambda mode, rows, **_: mode in ('full', 'blocks') and 2 <= rows <= 8, '16 cores for each row: seven and eight of them take two launches'),
        Kernel('short', lambda mode, rows, pages, beside, **_: pages <= 8 and rows*pages <= 16*110 and
               not beside and (mode == 'short' or mode == 'subset' and (rows <= 8 or rows == 32)),
               'the lists fit into L1; Q_b does not take a part of the grid'),
        Kernel('levels')),
    # Where the gates of the hyper-connections are computed: next to the residual streams, or on the other card.
    'gates.card': (
        Kernel('hub', _on_hub, 'they run while O_b and the router use the links, and the leaf can return its experts early'),
        Kernel('leaf')),
    # The gates of the hyper-connections: a product, and the function of it on cores that the product leaves free.
    'gates': (
        Kernel('tail', lambda rows, **_: rows <= 8, 'a tile of the FPU product has eight rows'),
        Kernel('slices')),
    # A product with an FP32 matrix, which needs the SFPU. strips: of four outputs. The gates of the draft have 6, its router 32, and the learned index has
    # 8 for the weights of its heads, 32 for its keys and up to 1,024 for the queries.
    'product.fp32': (
        Kernel('grid', lambda rows, strips, **_: rows <= 8 and strips <= 10, 'a core for each strip and row; reads are shared by multicast'),
        Kernel('once', lambda rows, **_: rows <= 8, 'the rows and their sums fit into the registers, so every core reads its part of the matrix once'),
        Kernel('panels')),
    # The router: a product, top-k on the cores that it leaves free, and the sends of the experts' input beside it.
    'router': (
        Kernel('sends', _on_hub, 'needs the input in L1, and packets for four to eight rows'),
        Kernel('tail', lambda rows, **_: rows <= 8, 'a tile of the FPU product has eight rows'),
        Kernel('slices')),
    # The update of the residual streams and the norm after it. All cores hold their part in L1, or it goes through DRAM.
    'residual': (
        Kernel('six', lambda rows, target, **_: target and rows == 6, '16 parts of each row fill 96 of 110 cores'),
        Kernel('spill', lambda rows, target, **_: target and rows in (7, 8), 'up to 18 extra parts fit behind the router cores in L1'),
        Kernel('any')),
    # Gate and Up of the routed experts: who reads the input, and where it is rotated.
    'experts.gate': (
        Kernel('multicast', lambda rows, **_: 5 <= rows <= 8, 'full tiles: senders read, rotate and multicast it once'),
        Kernel('root', lambda rows, **_: rows == 1, 'a row needs no staging: one core reads it for all'),
        Kernel('each')),
    # How the results of the leaf's experts reach the hub.
    'experts.return': (
        Kernel('early', lambda rows, alone=True, **_: alone and 5 <= rows <= 8,
               'it shares the launch of Down and sends what is finished: needs the multicast of Gate, and no gates in the queue before it'),
        Kernel('links', lambda rows, **_: rows > 8, 'a program behind Down sends the rows that are there'),
        Kernel('whole')),
    # The sum of the experts' results on the hub that has the residual streams.
    'experts.sum': (
        Kernel('residual', lambda last, **_: not last, 'the next layer runs on the same hub'),
        Kernel('alone')),
    # The gates of the n-gram layers. halves: the projected entry comes in one buffer or in two.
    'ngram.gate': (
        Kernel('rows', lambda rows, **_: rows >= 110, 'every one of the 110 cores computes whole rows'),
        Kernel('passes', lambda rows, halves=1, **_: halves == 1 and rows <= 16, 'a few rows: the cores share each row')),
    # The vocabulary head.
    'head': (
        Kernel('ids', lambda alone, **_: alone, 'the step ends with the head, so the logits can follow the IDs'),
        Kernel('logits')),
}


@dataclass(frozen=True)
class Limit:
    kernels: str                        # the files that have the number, in rapidtt/kernels/ or rapidtt/
    holds: Callable                     # (model, layout) -> bool
    text: str                           # what is compiled in


def _lookups(model):
    return [l.mixer.lookup for l in model.layers if l.mixer.lookup]


def _each(part, test):
    """Every layer, those of the draft model too, has this part, and its numbers pass."""
    return lambda m, y: all(p is not None and test(p) for l in (*m.layers, *(m.draft.layers if m.draft else ()))
                            for p in (getattr(l, part),))


def _experts(layers, experts, top_k):
    return all(l.ffn is not None and (l.ffn.experts, l.ffn.top_k) == (experts, top_k) for l in layers)


def _ranking(m, y):
    """The layer that writes records ranks all of them, for the ranking appends their index keys. Later rankings read the
    blocks that this one nominated in the same step, on the same hub."""
    def ranks(layer):
        look = m.layers[layer].mixer.lookup if layer < m.depth else None
        return look is not None and look.selector == layer
    return all(ranks(k.source) and ranks(k.selector) and m.layers[k.source].mixer.lookup.ratio == k.ratio and
               y.layer_rank(k.source) == y.layer_rank(k.selector) and
               (k.candidates.layer if k.candidates else k.selector) == k.source and
               (k.candidates is None) == (k.selector == k.source) for k in _lookups(m))


LIMITS = (
    # Attention
    Limit('v41_rope_keys_io.cpp v41_rope_io.cpp v41_attention_products_io.cpp v41_attention_softmax_io.cpp v41_attention_heads.hpp v41_attention_heads_io.cpp v41_attention_slab.hpp',
          lambda m, y: all(len(y.heads(part)) == 16 for part in range(y.parts)),
          'a part has 16 heads, and a program computes one or several'),
    Limit('v41_rope_keys_io.cpp v41_attention_softmax.hpp v41_attention_heads_compute.cpp v41_rope.hpp', lambda m, y: m.attention.head_dim == 512,
          'heads of 512 numbers, scores divided by the root of 512'),
    Limit('v41_attention_inputs_io.cpp v41_compressor.hpp v41_record_values_io.cpp v41_kv_delta.cpp', lambda m, y: m.attention.kv_dim == 512,
          'a key and value of 512 numbers for all heads'),
    Limit('v41_rope.hpp v41_attention_inputs_compute.cpp', lambda m, y: m.attention.q_rank == 1280,
          'queries come from 1,280 numbers'),
    Limit('v41_attention_inputs_io.cpp v41_rope_io.cpp',
          lambda m, y: m.attention.heads*m.attention.head_dim + m.attention.q_rank + m.attention.kv_dim == 34560,
          'the projections of a token fill a row of 34,560 words: Q, Q_a, KV'),
    Limit('v41_rope_sfpu.hpp v41_compressor.hpp',
          lambda m, y: {m.attention.rope.dims, *(k.rope.dims for k in _lookups(m))} == {64},
          'RoPE turns the last 64 numbers of a head'),
    Limit('v41_attention_products.hpp v41_rope_keys_io.cpp v41_attention_heads_io.cpp v41_attention_inputs_io.cpp v41_kv_delta.cpp',
          lambda m, y: m.attention.window == 128,
          'a window of 128 positions in a ring of 160'),
    Limit('v41_rope_io.cpp v41_attention_heads_io.cpp v41_attention_slab.hpp', lambda m, y: m.attention.heads == 8*m.attention.out_groups,
          'eight heads for each group of the output projection'),
    Limit('weight_stream.py', lambda m, y: m.attention.out_rank == 1024,
          'groups with 1,024 results: 64 cores for the two, four or eight of a card'),
    # Records from the whole context, and their index
    Limit('v41_attention_products.hpp v41_record_values_io.cpp v41_index_top_io.cpp v41_index_blocks.hpp v41_kv_delta.cpp v41_index_quarters_pack.cpp',
          lambda m, y: all(k.keep == 512 for k in _lookups(m)), 'a query keeps 512 records'),
    Limit('v41_attention_softmax_compute.cpp', lambda m, y: all(m.attention.window+k.keep <= 992 for k in _lookups(m)),
          'the scores of a head have room for 992 keys, those of the window included'),
    Limit('v41_attention_rope.hpp v41_index_blocks.hpp v41_kv_pages.hpp v41_index_blocks_keys.cpp v41_index_quarters_inputs.cpp', lambda m, y: m.context == 1 << 20,
          'a context of 1,048,576 positions'),
    Limit('v41_attention_rope.hpp v41_compressor.hpp v41_kv_delta.cpp', lambda m, y: all(k.ratio in (1, 2) for k in _lookups(m)),
          'a record for each position or for two'),
    Limit('v41_index_query_io.cpp v41_index_keys_io.cpp v41_index_score_io.cpp v41_index_score_compute.cpp v41_index_quarters_inputs.cpp',
          lambda m, y: all((k.heads, k.dim) == (32, 128) for k in _lookups(m)),
          'an index of 32 heads with 128 numbers, scores divided by 64'),
    Limit('v41_index_blocks.hpp v41_index_top_io.cpp v41_index_blocks_keys.cpp',
          lambda m, y: all((k.candidates.blocks, k.candidates.block, k.ratio) == (2048, 8, 1)
                           for k in _lookups(m) if k.candidates),
          'candidates are 2,048 blocks of eight records, one record for each position'),
    Limit('v41_index_blocks_keys.cpp draft_tree.py', lambda m, y: len(m.nominators) == 1,
          'one layer nominates the candidates of all later ones'),
    Limit('index.py v41_index_keys_io.cpp v41_index_blocks_keys.cpp', _ranking,
          'the layer that writes records ranks all of them, another one only the candidates it nominated, on the same host'),
    Limit('executor.py', lambda m, y: len({k.rope for k in _lookups(m)}) == 1,
          'one rotation for all records: a row carries the angles for its window and for one more'),
    # The cards
    Limit('parallel.py v41_columns_join.cpp v41_index_quarters_join.cpp v41_index_quarters_pack.cpp v41_index_score_io.cpp v41_index_top_io.cpp v41_index_blocks_io.cpp '
          'v41_expert_reply_wire.cpp direct_wire.py v41_expert_jobs.cpp',
          lambda m, y: y.ranks <= 2 and y.cards <= 2, 'one or two ranks with one or two cards share the columns: a hub has one leaf or none. Four cards of '
          'one host are two ranks: "layout": "2x2" in config/active.json'),
    Limit('v41_slice_copy.cpp direct_wire.py',
          lambda m, y: all(n % 1024 == 0 for n in (m.hidden, *(l.ngram.width for l in m.layers if l.ngram))),
          'the BF16 input of a divided projection fills whole pages of 2 KiB'),
    # Residual streams
    Limit('v41_expert_fold.hpp v41_engram_gates.hpp v41_engram_gates_compute.cpp v41_hyper_gates.hpp v41_hyper_streams_io.cpp v41_hyper_slab.hpp '
          'v41_hyper_begin.cpp v41_fpu_products_io.cpp v41_fpu_products_compute.cpp v41_expert_reply_wire.cpp v41_weight_stream_io.cpp v41_expert_products_io.cpp '
          'v41_expert_input_cast.hpp v41_expert_shared.hpp v41_expert_shared_io.cpp v41_draft_fold.hpp v41_draft_features_io.cpp v41_draft_features_compute.cpp '
          'v41_draft_expert_fold_io.cpp v41_draft_router_io.cpp v41_draft_router_compute.cpp v41_draft_wire.cpp',
          lambda m, y: m.hidden == 5120, 'rows of 5,120 numbers'),
    Limit('v41_hyper_streams.hpp v41_engram_gates.hpp v41_hyper_gates.hpp v41_hyper_gates_io.cpp v41_fpu_products_io.cpp v41_hyper_begin.cpp v41_draft_fold.hpp '
          'v41_draft_fold_io.cpp', _each('residual', lambda r: r.streams == 4),
          'four residual streams, mixed by 24 gates'),
    Limit('v41_hyper_gates_compute.cpp', _each('residual', lambda r: (r.iterations, r.eps) == (20, 1e-6)),
          'the matrix that mixes them comes from 20 rounds of normalisation, with 1e-6'),
    Limit('v41_hyper_streams_compute.cpp v41_hyper_gates_compute.cpp v41_engram_gates_compute.cpp v41_attention_inputs_compute.cpp v41_compressor_compute.cpp '
          'v41_draft_inputs_compute.cpp v41_draft_features_compute.cpp', lambda m, y: m.norm_eps == 1e-20,
          'every norm adds 1e-20 to the mean of the squares'),
    # Router and experts
    Limit('v41_expert_router_row.hpp v41_fpu_products_io.cpp v41_expert_jobs.cpp v41_expert_replacement.hpp v41_expert_guess.cpp v41_expert_fold.hpp v41_expert_fold_io.cpp v41_hyper_streams.hpp '
          'v41_hyper_streams_io.cpp v41_hyper_streams_compute.cpp v41_expert_reply_wire.cpp v41_status_gather.cpp', lambda m, y: _experts(m.layers, 384, 6),
          '384 experts, six of them for a token: in the packet of a row the state follows as word 12'),
    Limit('v41_expert_router_compute.cpp v41_draft_router_select_compute.cpp', _each('ffn', lambda f: (f.score, f.scale) == ('sqrtsoftplus', 1.5)),
          'the score of an expert is the root of softplus, and the weights of a token add up to 1.5'),
    Limit('v41_expert_products_io.cpp v41_expert_jobs.cpp v41_expert_shared.hpp v41_expert_shared_io.cpp',
          _each('ffn', lambda f: f.inner == f.shared_inner == 2304), 'experts with 2,304 numbers inside, the shared one too'),
    Limit('v41_expert_products_compute.cpp v41_expert_shared_compute.cpp v41_weight_stream_compute.cpp', _each('ffn', lambda f: f.clamp == 10),
          'the SwiGLU of TT-Metal (clamped_silu_glu), which clamps at 10'),
    Limit('v41_expert_fold_io.cpp v41_hyper_streams_io.cpp', lambda m, y: y.expert_shards == 2,
          'the results of the experts with even IDs are added apart from those with odd IDs'),
    Limit('v41_status_gather.cpp', lambda m, y: m.depth == 40, '40 layers'),
    # N-grams
    Limit('v41_engram_gather.cpp engram.py',
          lambda m, y: all((n.order, n.heads, n.dim) == (4, 8, 256) for n in (l.ngram for l in m.layers) if n),
          '24 rows of 256 numbers for a token, from the hashes of two, three and four tokens'),
    Limit('l1_slab.py', lambda m, y: len(m.ngram_layers) == 2 and m.ngram_layers[0] < 3 and m.ngram_layers[1] > 11 and
          y.ngram_rank == y.embed_rank,
          'two n-gram layers on the first host: the layers 3, 5, 7, 9 and 11 leave time for a fifth of the second projection each'),
    # Embeddings and head
    Limit('executor.py', lambda m, y: not m.embed_norm, 'the first layer reads the embeddings of the tokens as they are'),
    Limit('parallel.py', lambda m, y: m.softcap is None, 'the logits are what the head gives'),
    Limit('parallel.py host_sampler.py', lambda m, y: m.vocab == 129280,
          'a vocabulary of 129,280 tokens: 1,008, 1,008, 1,016 and 1,008 times 32 in the four parts'),
    Limit('v41_greedy.hpp v41_greedy_compute.cpp',
          lambda m, y: all(-(-n//2048) in range(4, 65, 4) for n in (m.vocab, m.vocab//y.shards)),
          '128 windows of up to 1,024 logits for a row, on one card or a part on each, and token IDs of 17 bits'),
    # Images
    Limit('vision.py', lambda m, y: m.vision is None or all(getattr(m.vision, k) == v for k, v in dict(
              activation='swiglu', norm='rms', eps=1e-6, first_norm=False, alternate=False, table=0, window=0, whole=(),
              projection=((m.hidden, 'gelu'), (m.hidden, None)), final_eps=None, marks=None).items()),
          'an encoder with SwiGLU and RMS norms, one behind the last layer, but no table of positions and no windows, and between it '
          'and the model a matrix, GELU and another matrix'),
    # Draft model
    Limit('expert_homes.py draft_tree.py', lambda m, y: m.draft is not None, 'a target with a draft model'),
    Limit('v41_draft_inputs_io.cpp v41_draft_inputs_compute.cpp', lambda m, y: m.draft is None or len(m.draft.layers) == 3,
          'a draft model of three layers'),
    Limit('v41_draft_attention_io.cpp v41_draft_attention_compute.cpp v41_attention_softmax.hpp',
          lambda m, y: m.draft is None or all(l.mixer == m.attention and l.ngram is None for l in m.draft.layers),
          'a draft model that attends like the target, but to its window only, and has no n-grams'),
    Limit('v41_expert_router_row.hpp v41_draft_expert_jobs.cpp v41_draft_expert_fold_io.cpp v41_draft_expert_fold_compute.cpp v41_draft_router_io.cpp v41_draft_fold_io.cpp '
          'v41_draft_wire.cpp', lambda m, y: m.draft is None or _experts(m.draft.layers, 128, 3),
          'a draft model with 128 experts, three of them for a token'),
    Limit('v41_draft_features_io.cpp v41_draft_features_compute.cpp v41_draft_fold.hpp',
          lambda m, y: m.draft is None or len(m.draft.taps) == 3 and y.draft_rank == y.head_rank,
          'a draft model that reads the residual streams of three layers on the host of the head'),
    Limit('v41_draft_wire.cpp v41_draft_attention_io.cpp v41_draft_router_io.cpp v41_draft_router_compute.cpp v41_draft_expert_fold_io.cpp', lambda m, y: m.draft is None or m.draft.block == 5, 'a draft model that proposes five tokens'),
    Limit('v41_draft_markov_io.cpp v41_draft_markov_compute.cpp v41_draft_markov_choose.cpp',
          lambda m, y: m.draft is None or (m.draft.markov_rank, m.vocab) == (256, 129280),
          'a Markov head of rank 256, for 202 windows of 640 tokens'),
)


def _every(part, **numbers):
    """Every layer has this part, with these numbers."""
    return lambda m, y: all(getattr(getattr(l, part), k, None) == v for l in m.layers for k, v in numbers.items())


# The chunked prefill has kernels of its own. A *.py file is a builder in rapidtt/. It is named where no kernel has the number,
# but a table of the builder or the size and place of a buffer.
PREFILL_LIMITS = (
    # The rows of a chunk, and who computes what
    Limit('chunk_layer_four.py chunk_extras.py chunk_attention.py chunk_edges.py chunk_send.py chunk_front.py chunk_index_products.py chunk_index_four.py v41_chunk_matrix_io.cpp chunk_layer_few.py',
          lambda m, y: (y.ranks, y.cards) in ((2, 2), (2, 1), (1, 2), (1, 1)),
          'two hosts with two cards, where each card has the residual streams of 1,024 of the 4,096 rows of a chunk, or fewer cards, '
          'which have more of them'),
    Limit('v41_chunk_expert_lists.cpp v41_chunk_expert_partial.hpp v41_chunk_expert_partial_io.cpp chunk_experts_few.py', lambda m, y: y.expert_shards == 2,
          'the results of the experts with even IDs are added apart from those with odd IDs'),
    # Residual streams
    Limit('v41_chunk_streams.hpp v41_chunk_attention_add_io.cpp v41_chunk_attention_add_compute.cpp v41_chunk_gates_io.cpp v41_chunk_router_io.cpp v41_chunk_expert_add_io.cpp v41_chunk_collapse_io.cpp '
          'v41_chunk_gates_pack_io.cpp v41_chunk_gates_product_io.cpp v41_chunk_gates_fold_io.cpp v41_chunk_expert_rows.cpp v41_chunk_expert_products_io.cpp v41_chunk_expert_products_compute.cpp v41_chunk_send_sparse.cpp '
          'v41_chunk_exchange.cpp v41_draft_features_io.cpp v41_draft_features_compute.cpp',
          lambda m, y: m.hidden == 5120, 'rows of 5,120 numbers'),
    Limit('v41_chunk_streams.hpp v41_chunk_attention_add_io.cpp v41_chunk_gates_io.cpp v41_chunk_expert_add_io.cpp v41_chunk_collapse.hpp v41_chunk_gates_pack_io.cpp v41_chunk_gates_product_io.cpp '
          'v41_chunk_gates_fold_io.cpp', _every('residual', streams=4), 'four residual streams, mixed by 24 gates'),
    Limit('v41_chunk_streams.hpp', _every('residual', iterations=20, eps=1e-6),
          'the matrix that mixes them comes from 20 rounds of normalisation, with 1e-6'),
    Limit('v41_chunk_streams.hpp v41_chunk_attention_add_compute.cpp v41_chunk_collapse_compute.cpp', lambda m, y: m.norm_eps == 1e-20,
          'every norm adds 1e-20 to the mean of the squares'),
    # Attention
    Limit('v41_chunk_heads_window_io.cpp v41_chunk_heads_pool_io.cpp v41_chunk_heads_slab_io.cpp', lambda m, y: all(l.mixer.heads == 16*y.parts for l in m.layers),
          'a part has 16 heads, of which a program computes all'),
    Limit('v41_chunk_heads_window_compute.cpp v41_chunk_heads_slab_compute.cpp v41_chunk_rope_128_io.cpp v41_chunk_rope_32_io.cpp v41_chunk_heads_pool_io.cpp v41_chunk_heads_slab_io.cpp',
          _every('mixer', head_dim=512), 'heads of 512 numbers, scores divided by the root of 512'),
    Limit('v41_chunk_heads_window_io.cpp v41_chunk_heads_pool_io.cpp v41_chunk_heads_slab.hpp v41_chunk_heads_records_io.cpp v41_chunk_records_expand_io.cpp', _every('mixer', kv_dim=512),
          'a key and value of 512 numbers for all heads, in a record of 384 bytes'),
    Limit('v41_chunk_matrix_io.cpp v41_chunk_matrix_compute.cpp v41_chunk_index_products_io.cpp', _every('mixer', q_rank=1280),
          'queries come from 1,280 numbers'),
    Limit('v41_chunk_matrix_io.cpp', _every('mixer', out_groups=8, out_rank=1024),
          'eight groups of the output projection with 1,024 numbers each: no other matrix than the second has 8,192 inputs'),
    Limit('v41_chunk_heads_window_compute.cpp v41_chunk_heads_slab_compute.cpp v41_chunk_rope_128_compute.cpp v41_chunk_rope_32_compute.cpp',
          lambda m, y: {k.rope.dims for k in (*(l.mixer for l in m.layers), *_lookups(m))} == {64},
          'RoPE turns the last 64 numbers of a head'),
    Limit('v41_chunk_heads_window_io.cpp v41_chunk_heads_pool_io.cpp v41_chunk_heads_slab.hpp', _every('mixer', window=128),
          'a window of 128 positions in a ring of 160, where a panel of 32 rows takes the place of the oldest'),
    # Records from the whole context, and their index
    Limit('v41_chunk_heads_pool_io.cpp v41_chunk_heads_slab.hpp v41_chunk_index_panel.hpp v41_chunk_index_top_io.cpp v41_chunk_records_compact.cpp v41_chunk_live.hpp',
          lambda m, y: all(k.keep == 512 for k in _lookups(m)), 'a query keeps 512 records'),
    Limit('v41_chunk_index_panel.hpp v41_chunk_records_compact.cpp v41_chunk_key_pages.hpp v41_chunk_live.hpp', lambda m, y: m.context == 1 << 20,
          'a context of 1,048,576 positions'),
    Limit('v41_chunk_key_pages.hpp', lambda m, y: all(k.ratio in (1, 2) for k in _lookups(m)), 'a record for each position or for two'),
    Limit('v41_chunk_index_score_io.cpp v41_chunk_index_score_fused.hpp', lambda m, y: {(k.heads, k.dim) for k in _lookups(m)} == {(32, 128)},
          'an index of 32 heads with 128 numbers, scores divided by 64'),
    Limit('v41_chunk_index_score_io.cpp v41_chunk_index_best_io.cpp v41_chunk_index_top_io.cpp v41_chunk_live.hpp chunk_layer_four.py',
          lambda m, y: len(m.nominators) == 1 and {(k.candidates.blocks, k.candidates.block, k.ratio)
                                                   for k in _lookups(m) if k.candidates} == {(2048, 8, 1)},
          'one layer nominates candidates for later ones: 2,048 blocks of eight records, one record for each position'),
    Limit('chunk_index.py chunk_index_four.py', lambda m, y: all(y.layer_rank(k.source) == y.layer_rank(k.selector) for k in _lookups(m)),
          'the host that ranks records has written them'),
    Limit('chunk_prime.py', lambda m, y: set(m.selectors) <= {2, 8, 14, 20, 24, 28, 32, 36},
          'the layers that rank are 2, 8, 14, 20, 24, 28, 32 and 36: the memory for their traces was measured'),
    # Router and experts
    Limit('v41_chunk_router_io.cpp v41_chunk_router_compute.cpp v41_chunk_expert_jobs.cpp v41_chunk_expert_lists.cpp v41_chunk_expert_partial.hpp v41_chunk_expert_partial_io.cpp',
          _every('ffn', experts=384), '384 experts'),
    Limit('v41_chunk_expert_jobs.cpp v41_chunk_expert_lists.cpp v41_chunk_expert_rows.cpp v41_chunk_expert_places.cpp v41_chunk_expert_partial.hpp v41_chunk_expert_add_io.cpp v41_chunk_send_sparse.cpp v41_chunk_exchange.cpp',
          _every('ffn', top_k=6), 'six experts for a token'),
    Limit('v41_chunk_expert_products_io.cpp v41_chunk_expert_products_compute.cpp', _every('ffn', inner=2304), 'experts with 2,304 numbers inside'),
    Limit('chunk_layer_four.py', _every('ffn', shared_inner=2304), 'a shared expert with 2,304 numbers inside'),
    Limit('v41_chunk_expert_products_compute.cpp v41_chunk_matrix_compute.cpp', _every('ffn', clamp=10),
          'the SwiGLU of TT-Metal (clamped_silu_glu), which clamps at 10'),
    # N-grams, head and draft
    Limit('chunk_extras.py', lambda m, y: {l.ngram.width for l in m.layers if l.ngram} == {6144},
          'n-gram rows of 6,144 numbers: 512 of them fill the 6 MiB between two buffers with fixed places'),
    Limit('engram.py', lambda m, y: all((l.ngram.order, l.ngram.dim) == (4, 256) for l in m.layers if l.ngram),
          'n-grams of up to four tokens, and a table with rows of 256 numbers (native/engram.cpp)'),
    Limit('chunk_layer_four.py', lambda m, y: y.ranks == 1 or all(y.layer_rank(l) != y.head_rank for l in m.ngram_layers) and
          max(m.ngram_layers, default=-1) < min(m.nominators, default=m.depth),
          'the n-gram layers are on the host without the draft model, and before the layer that nominates candidates: '
          'the candidates take the place of the n-gram table'),
    Limit('chunk_layer_four.py chunk_front.py', lambda m, y: y.shards < 4 or m.layers[-1].mixer.lookup is not None and m.depth-1 not in m.selectors,
          'the last layer reads records that a layer before it has selected. A chunk only makes the rows of its window: every card '
          'projects its own'),
    Limit('v41_chunk_plain_matrix_io.cpp parallel.py', lambda m, y: m.vocab == 129280,
          'a vocabulary of 129,280 tokens: 1,008, 1,008, 1,016 and 1,008 stripes of 32 on the four cards'),
    Limit('v41_draft_features_io.cpp v41_draft_features_compute.cpp chunk_run.py',
          lambda m, y: m.draft is not None and len(m.draft.taps) == 3 and m.draft.taps[-1] == m.depth-1,
          'a draft model with three taps, the last of them in the last layer'),
)


def choose(operation, **case):
    for kernel in KERNELS[operation]:
        if kernel.fits(**case):
            return kernel.name
    raise ValueError(f'no kernel for {operation} with {case}, only ' +
                     '; '.join(f'{k.name}: {k.why}' for k in KERNELS[operation]))


def _holds(limit, model, layout):
    try:
        return limit.holds(model, layout)
    except ValueError:                  # ModelSpec: the layers of this model differ here
        return False


def check(model, layout, precision, prefill=False):
    """Refuse a model that the kernels cannot compute, and a precision that they cannot read. prefill: those of the chunked
    prefill too."""
    limits = LIMITS+PREFILL_LIMITS if prefill else LIMITS
    broken = [f'{limit.kernels}: {limit.text}' for limit in limits if not _holds(limit, model, layout)]
    if prefill:
        broken += precision.against_prefill()
    if broken:
        raise ValueError(f'there are no kernels for {model.name} in precision {precision.name}:\n  ' + '\n  '.join(broken))
