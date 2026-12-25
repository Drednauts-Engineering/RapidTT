"""What a model computes: its dimensions and, for every layer, the parts the layer is made of.

A ModelSpec comes from the official config.json and holds no choice of ours. Where the parts run is layout.py, how
their values are stored is precision.py, what they remember between steps is state.py. A part that a layer does not
have is None. A new model needs a function in BUILDERS, and a new class here for every kind of part that is new.

A builder decides about every key of its config.json: it reads the key, or names the one value that we compute, or says
that nothing depends on it. A key that it does not mention is an error. Which values of the fields here the kernels of
DeepSeek V4.1 can compute is kernels.py, LIMITS.

A layer has a mixer, which looks at other positions, a feed-forward part, and the residual that both read and write.

              mixer               feed-forward part    residual           drafts
DeepSeek V4.1 Attention           MoE                  HyperConnection    Draft
Muse Glimmer  GroupedAttention    FeedForward          Residual           BlockDraft
Qwen4         LinearAttention     Mixture              GatedStreams       NextToken
              or GroupedAttention
Mistral 5     the same two        Mixture, FeedForward ScaledStreams      NextToken
                                  or None
"""
from dataclasses import dataclass, replace
from functools import cached_property
import json
from math import isqrt
from pathlib import Path

from . import vision
from .vision import Vision


# ---- attention -----------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Rope:
    theta: int
    dims: int                               # rotated dimensions of each head: the last ones in Attention and Lookup, else the first
    factor: int = 1                         # YaRN stretch; 1 = plain RoPE
    original_context: int = 0
    beta_fast: int = 0
    beta_slow: int = 0


@dataclass(frozen=True)
class ImageRope(Rope):
    """A position is three numbers: time, row and column. They are the same in text. In an image the row and the column count its
    tokens, and the text goes on behind the largest of the three. The pairs of dimensions follow the three in turns."""


@dataclass(frozen=True)
class Candidates:
    """The ranking reads only the blocks of records that an earlier layer nominated."""
    layer: int                              # the layer that nominates, after its scan of all records
    blocks: int
    block: int                              # records per block

    @property
    def records(self):
        return self.blocks*self.block


@dataclass(frozen=True)
class Lookup:
    """Attention to `keep` records from the whole context, ranked by a learned index."""
    source: int                             # layer that writes the records and their index keys
    selector: int                           # layer whose ranking this layer uses
    ratio: int                              # positions per record
    keep: int
    heads: int                              # of the index
    dim: int                                # of one index head
    rope: Rope                              # of the records
    candidates: Candidates | None = None

    @property
    def ranked_from(self):
        """The first position that sees more records than it keeps. Below it nothing is ranked."""
        return (self.keep+1)*self.ratio - 1


@dataclass(frozen=True)
class Attention:
    heads: int
    head_dim: int
    kv_dim: int                             # one key and value per position, shared by all heads
    q_rank: int
    out_groups: int
    out_rank: int                           # of one group
    window: int                             # most recent positions, always attended
    rope: Rope
    lookup: Lookup | None = None            # None: the window only


@dataclass(frozen=True)
class HeadNorm:
    """The RMS norm of every query and every key, before they are rotated."""
    scaled: bool                            # then each of its numbers has a factor: one set for the queries, one for the keys
    queries: float = 1.                     # a factor of all queries


@dataclass(frozen=True)
class Index:
    """How a layer finds the positions of the whole context that it attends to. A key stands for `block` positions next to each
    other: they are kept or left out together. The score of a key is the sum of relu(query·key) over the heads of the queries."""
    keep: int                               # positions that a query attends to at most ...
    block: int                              # ... besides those of the last block while it is not full. Its key is the mean of theirs
    heads: int                              # of the queries. A key has one
    dim: int                                # of a head
    rope: Rope | None                       # of queries and keys. A key has the position of the first in its block
    weighted: bool                          # each head has a weight in the sum, which is a projection of the input
    centered: bool                          # the input of the queries, and the keys, go through a LayerNorm with a scale and a bias.
                                            # Otherwise the queries and the keys through an RMS norm with a scale
    norm_eps: float


@dataclass(frozen=True)
class GroupedAttention:
    """Attention in which a few heads next to each other share a key and a value."""
    heads: int
    head_dim: int                           # the scores are divided by its root
    kv_heads: int                           # keys and values of a position
    rope: Rope | None                       # None: the positions make no difference
    norm: HeadNorm | None
    gated: bool                             # the result is multiplied, number by number, by the sigmoid of a projection of the input
    window: int | None = None               # sees only so many positions, the current one included. None: all
    index: Index | None = None              # sees only those that the index ranks highest. None: all


@dataclass(frozen=True)
class LinearAttention:
    """Attention to the whole text through a matrix S for every head [key_dim, value_dim], which each token changes.

    First S fades: S *= exp(max(fade, -exp(A)*softplus(a))). Then come the updates, each with a key, a value and a strength b
    of its own: S += b*k*(v - S'k)'. Then the query reads: S'q/root(key_dim). A and a bias of `a` are weights, `a`, b (through a
    sigmoid) and the gate are projections of the input. Queries, keys and values are projections too, then go through a
    convolution over the last positions, number by number, and a silu. Queries and keys are scaled to length 1 (eps 1e-6)."""
    heads: int                              # matrices, fades and strengths
    key_heads: int                          # queries and keys. Each serves heads/key_heads matrices next to each other
    key_dim: int
    value_dim: int
    updates: int                            # for one token
    conv: int                               # positions that the convolution sees, the current one included
    gate: str                               # function of the gate: 'sigmoid' or 'silu'
    norm_first: bool                        # what a head reads goes through its RMS norm and then the gate, and the norm has the same
                                            # scale for all heads. Otherwise first the gate, and every head has a scale of its own
    fade: float | None = None

    @property
    def channels(self):
        """Numbers that go through the convolution: queries, keys, values."""
        return self.key_heads*self.key_dim*(1+self.updates) + self.heads*self.value_dim*self.updates

    @property
    def state(self):
        """Numbers of all matrices."""
        return self.heads*self.key_dim*self.value_dim


# ---- feed-forward parts --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class FeedForward:
    inner: int
    activation: str                         # 'silu', or 'relu2': the square of relu(clamp*tanh(x/clamp))
    gated: bool                             # three matrices: down(activation(gate(x))*up(x)). Otherwise two: down(activation(up(x)))
    clamp: float | None = None


@dataclass(frozen=True)
class Mixture:
    """Experts that a router chooses for every token, and one that every token uses. Their results are added."""
    experts: int
    top_k: int
    expert: FeedForward                     # each of them
    shared: FeedForward                     # the one for every token
    score: str                              # of the logits of the router: 'softmax' over all experts, or 'sigmoid'
    bias: str | None                        # every expert has a bias for the choice, not for its weight: on the 'logit' or on the 'score'
    scale: float                            # sum of the weights of the chosen ones, which are in proportion to their scores
    shared_gated: bool = False              # the result of the shared expert has a factor: the sigmoid of a projection of the input
    latent: int | None = None               # the experts read and write so many numbers: a projection goes before them, an RMS norm
                                            # and another projection behind their sum. None: they are as wide as the model
    early: bool = False                     # the router and the experts read the residual before the mixer of their layer has written,
                                            # with a norm of their own. The shared expert reads it afterwards


@dataclass(frozen=True)
class MoE:
    experts: int
    top_k: int
    inner: int
    shared_inner: int                       # of the expert that every token uses
    score: str                              # router activation, before the bias
    scale: float                            # of the normalised top-k weights
    clamp: float                            # limit of the SwiGLU gate


# ---- residuals -----------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class HyperConnection:
    """Several residual streams, mixed by gates that every layer computes from the streams."""
    streams: int
    iterations: int                         # of the Sinkhorn normalisation
    eps: float

    @property
    def gates(self):
        """Outputs of the gate projection: read weights, write weights, mixing matrix."""
        return 2*self.streams + self.streams**2


@dataclass(frozen=True)
class Residual:
    """x += part(norm(x))"""
    post_eps: float | None = None           # what a part adds goes through an RMS norm with this eps. None: it does not
    streams = 1


@dataclass(frozen=True)
class GatedStreams:
    """Several residual streams. x are all of them, each through an RMS norm of its own. A part reads the mean over the streams of
    sigmoid(up(silu(down(x)/streams)))*x and adds its result to every stream with the factor 2*sigmoid(inject(x)/streams)."""
    streams: int
    rank: int                               # numbers between down and up


@dataclass(frozen=True)
class ScaledStreams:
    """Several residual streams, with a few numbers as weights. A part reads the RMS norm of their sum, each times sigmoid(read). It
    writes to every stream s: s*(1 - forget*sigmoid(-retention)) + 2*sigmoid(write)*result."""
    streams: int
    forget: float


@dataclass(frozen=True)
class NGram:
    """Table rows looked up by the hashes of the last 2..order tokens."""
    order: int
    heads: int                              # hashes per order
    dim: int                                # of one table row
    pad: int                                # token before the start of the text
    tokens: int                             # that the hash tells apart: ngram.py, Hash.tokens
    table: int | None                       # rows of the whole table; None where the layers are taken together

    @property
    def rows(self):
        """Looked up for one token."""
        return (self.order-1)*self.heads

    @property
    def width(self):
        return self.rows*self.dim


@dataclass(frozen=True)
class ConvNGram(NGram):
    """What the rows add to the residual streams also goes through an RMS norm, a convolution, number by number, and a silu, and is
    added once more. No n-gram reaches over the end of a text: the tokens before it count as `pad`."""
    first: int                              # the primes of the hash are the first ones from here on (ngram.py)
    conv: int                               # positions that the convolution sees ...
    dilation: int                           # ... each so many behind the next


def primes(first, count):
    """So many primes from `first` on."""
    found, n = [], max(first, 2)
    while len(found) < count:
        if n == 2 or n % 2 and all(n % d for d in range(3, isqrt(n)+1, 2)):
            found.append(n)
        n += 1
    return found


@dataclass(frozen=True)
class LayerSpec:
    mixer: Attention | GroupedAttention | LinearAttention
    ffn: MoE | Mixture | FeedForward | None
    residual: HyperConnection | Residual | GatedStreams | ScaledStreams
    ngram: NGram | None = None              # its rows are added before the mixer reads


# ---- draft models --------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Draft:
    """DSpark: a small model that proposes `block` tokens from the residual streams after the layers in `taps`."""
    layers: tuple[LayerSpec, ...]
    block: int
    taps: tuple[int, ...]
    noise_token: int
    markov_rank: int


@dataclass(frozen=True)
class BlockDraft:
    """DFlash-2: a small model that proposes `block` tokens at once. Its layers see the last token and `block` times the noise
    token, all of them each other, and before them the text as a projection of the residual after the layers in `taps`."""
    layers: tuple[LayerSpec, ...]
    block: int
    taps: tuple[int, ...]
    noise_token: int
    conv: int                               # rows that the convolutions before and behind every part see, the current one included
    group: int                              # numbers next to each other whose kernels change together with the input
    candidates: int                         # for each row, by the head of the target. A walk through them takes the best pairs
    rank: int                               # of the two tables that rate a pair of tokens


@dataclass(frozen=True)
class NextToken:
    """Multi-token prediction: layers that make the residual behind the last layer, and the embedding of the token that was chosen
    there, into the residual for the next position. They run again on their own result. The head is that of the target."""
    layers: tuple[LayerSpec, ...]
    depth: int | None                       # times that they run. None: the release does not say


# ---- a model -------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SoftCap:
    """logits = limit*tanh(scale*logits/limit)"""
    scale: float
    limit: float


@dataclass(frozen=True)
class ModelSpec:
    name: str
    hidden: int
    vocab: int
    context: int                            # longest sequence
    bos: int
    eos: int
    pad: int | None
    norm_eps: float                         # of every RMS norm that does not have its own
    layers: tuple[LayerSpec, ...]
    draft: Draft | BlockDraft | NextToken | None = None
    vision: Vision | None = None
    embed_norm: bool = False                # the embeddings of tokens go through an RMS norm without a scale. Rows of images: Vision.final_eps
    softcap: SoftCap | None = None          # of the logits

    @property
    def depth(self):
        return len(self.layers)

    @property
    def streams_dim(self):
        """All residual streams of one row."""
        return self.hc.streams*self.hidden

    @property
    def ngram_kv_dim(self):
        """Outputs of the n-gram projection: a key for every residual stream and one value."""
        return (self.hc.streams+1)*self.hidden

    def _common(self, parts):
        kinds = {p for p in parts if p is not None}
        if len(kinds) != 1:
            raise ValueError(f'the layers of {self.name} differ here: read model.layers[l]')
        return kinds.pop()

    # The parts of code that is not written per layer. They raise for a model whose layers differ.
    @cached_property
    def attention(self):
        return self._common(replace(l.mixer, lookup=None) if isinstance(l.mixer, Attention) else l.mixer for l in self.layers)

    @cached_property
    def routed(self):
        """Layers with experts to choose from."""
        return tuple(i for i, l in enumerate(self.layers) if isinstance(l.ffn, (MoE, Mixture)))

    @cached_property
    def moe(self):
        return self._common(self.layers[l].ffn for l in self.routed)

    @cached_property
    def hc(self):
        return self._common(l.residual for l in self.layers)

    @cached_property
    def ngram(self):
        """None if no layer has n-gram rows."""
        return self._common(l.ngram and replace(l.ngram, table=None) for l in self.layers) if self.ngram_layers else None

    @cached_property
    def lookups(self):
        """The lookup of every layer that has one."""
        return [l.mixer.lookup for l in self.layers if isinstance(l.mixer, Attention) and l.mixer.lookup]

    @cached_property
    def index(self):
        """Any lookup, for the fields all of them share: keep, heads, dim, rope."""
        self._common((k.keep, k.heads, k.dim, k.rope) for k in self.lookups)
        return self.lookups[0]

    @cached_property
    def candidates(self):
        """The blocks that the nominators keep for every row."""
        return self._common(k.candidates for k in self.lookups)

    @cached_property
    def ngram_layers(self):
        return tuple(i for i, l in enumerate(self.layers) if l.ngram)

    @cached_property
    def sources(self):
        """Layers that write records and index keys."""
        return tuple(sorted({k.source for k in self.lookups}))

    @cached_property
    def selectors(self):
        """Layers that rank the records."""
        return tuple(sorted({k.selector for k in self.lookups}))

    @cached_property
    def nominators(self):
        """Selectors whose scan also nominates the candidate blocks of later selectors."""
        return tuple(sorted({k.candidates.layer for k in self.lookups if k.candidates}))


# ---- from the official files to a ModelSpec ---------------------------------------------------------------------------------
class Section(dict):
    """One level of a config.json, which knows the keys that nobody has asked for yet."""
    def __init__(self, values):
        super().__init__({k: Section(v) if isinstance(v, dict) else v for k, v in values.items()})
        self.left = set(self)

    def __getitem__(self, key):
        self.left.discard(key)
        return super().__getitem__(key)

    def built_in(self, **values):
        """What we compute without being asked. A model that needs something else is refused."""
        for key, value in values.items():
            if self[key] != value:
                raise ValueError(f'{key} is {self[key]!r}, but we compute only {value!r}')
        self.without_effect(*values)

    def without_effect(self, *keys):
        self.left.difference_update(keys)
        for section in map(self.get, keys):
            if isinstance(section, Section):
                section.without_effect(*section)

    def one_of(self, key, table, value=None):
        """What table has for the value of the key, or for one of its values."""
        value = self[key] if value is None else value
        if value not in table:
            raise ValueError(f'{key} is {value!r}, but we compute only {", ".join(map(repr, table))}')
        return table[value]

    def undecided(self):
        inner = (f'{k}.{u}' for k, v in self.items() if isinstance(v, Section) and k not in self.left for u in v.undecided())
        return sorted(self.left) + sorted(inner)


def deepseek_v41(config):
    c = config['text_config']
    yarn = c['rope_scaling']
    c.built_in(hidden_act='silu', attention_bias=False, tie_word_embeddings=False, topk_method='noaux_tc', norm_topk_prob=True)
    yarn.built_in(rope_type='yarn')
    config.built_in(dtype='bfloat16', quantization_config=dict(
        quant_method='fp8', activation_scheme='dynamic', weight_block_size=[32, 32], scale_fmt='ue8m0', expert_dtype='fp4'))
    # Names, training and the library. The primes of the n-gram hash are searched from engram_vocab_size on, and
    # engram_num_embeddings is their sum.
    config.without_effect('architectures', 'transformers_version')
    c.without_effect('model_type', 'attention_dropout', 'initializer_range', 'use_cache', 'engram_vocab_size')
    dims = c['qk_rope_head_dim']
    records = Rope(c['compress_rope_theta'], dims, yarn['factor'], yarn['original_max_position_embeddings'],
                   yarn['beta_fast'], yarn['beta_slow'])
    attention = Attention(c['num_attention_heads'], c['head_dim'], c['num_key_value_heads']*c['head_dim'],
                          c['q_lora_rank'], c['o_groups'], c['o_lora_rank'], c['sliding_window'],
                          Rope(c['rope_theta'], dims))
    moe = MoE(c['n_routed_experts'], c['num_experts_per_tok'], c['moe_intermediate_size'],
              c['n_shared_experts']*c['moe_intermediate_size'], c['scoring_func'], c['routed_scaling_factor'],
              c['swiglu_limit'])
    hc = HyperConnection(c['hc_mult'], c['hc_sinkhorn_iters'], c['hc_eps'])
    ngram = {l: NGram(c['engram_max_ngram_size'], c['engram_n_heads'], c['engram_head_dim'], c['engram_pad_token_id'],
                      c['engram_compressed_vocab_size'], rows)
             for l, rows in zip(c['engram_layer_ids'], c['engram_num_embeddings'], strict=True)}
    nominated = Candidates(c['candidate_source_layer_id'], c['candidate_topk_blocks'], c['candidate_block_size'])
    depth, extra = c['num_hidden_layers'], c['num_nextn_predict_layers']
    if len(c['compress_ratios']) != depth+extra:
        raise ValueError(f'compress_ratios has {len(c["compress_ratios"])} entries for {depth} layers and {extra} of the draft model')

    def mixer(layer):
        ratio = c['compress_ratios'][layer]
        if not ratio:
            return attention
        source = max(i for i in c['kv_source_layer_ids'] if i <= layer)
        selector = max(i for i in c['index_source_layer_ids'] if i <= layer)
        return replace(attention, lookup=Lookup(source, selector, ratio, c['index_topk'], c['index_n_heads'],
                                                c['index_head_dim'], records,
                                                nominated if selector > nominated.layer else None))

    layers = tuple(LayerSpec(mixer(l), moe, hc, ngram.get(l)) for l in range(depth))
    small = replace(moe, experts=c['dspark_n_routed_experts'], top_k=c['dspark_num_experts_per_tok'])
    draft = Draft(tuple(LayerSpec(mixer(depth+i), small, hc) for i in range(extra)),
                  c['dspark_block_size'], tuple(c['dspark_target_layer_ids']), c['dspark_noise_token_id'],
                  c['dspark_markov_rank'])
    return ModelSpec(config['model_type'], c['hidden_size'], c['vocab_size'], c['max_position_embeddings'],
                     config['bos_token_id'], config['eos_token_id'], config['pad_token_id'], c['rms_norm_eps'], layers,
                     draft if extra else None, vision.deepseek_v41(config) if config['vision_config']['num_hidden_layers'] else None)


def _share(whole, parts):
    if whole % parts:
        raise ValueError(f'{whole} does not divide into {parts} equal parts')
    return whole//parts


def muse_glimmer(config, processor, draft):
    """draft: the config.json of its DFlash-2 model, a release of its own."""
    c, rope = config['text_config'], config['text_config']['rope_parameters']
    config.built_in(dtype='bfloat16')
    config.without_effect('architectures', 'transformers_version', 'video_token_id')            # there are no videos here
    c.built_in(attention_bias=False, tie_word_embeddings=False)
    c.without_effect('model_type', 'attention_dropout', 'initializer_range', 'use_cache')
    rope.built_in(rope_type='default')
    hidden, depth, head = c['hidden_size'], c['num_hidden_layers'], c['head_dim']
    turn = {rope['rope_theta']: Rope(int(rope['rope_theta']), head), 0: None}                   # 0: a layer without RoPE
    window = {'sliding_attention': c['sliding_window'], 'full_attention': None}
    ffn = FeedForward(c['intermediate_size'], c.one_of('hidden_activation', {'silu': 'silu'}), gated=True)
    residual = Residual(c['post_norm_eps'])
    layers = tuple(LayerSpec(GroupedAttention(c['num_attention_heads'], head, c['num_key_value_heads'],
                                              c.one_of('layer_rope_theta', turn, theta), HeadNorm(False, c['qk_scale_factor']), True,
                                              c.one_of('layer_types', window, kind)), ffn, residual)
                   for theta, kind in zip(c['layer_rope_theta'], c['layer_types'], strict=True))
    if len(layers) != depth:
        raise ValueError(f'layer_types has {len(layers)} entries for {depth} layers')
    return ModelSpec(config['model_type'], hidden, c['vocab_size'], c['max_position_embeddings'], c['bos_token_id'],
                     c['eos_token_id'], c['pad_token_id'], c['rms_norm_eps'], layers, _dflash2(draft, c),
                     vision.muse_glimmer(config, processor), embed_norm=True, softcap=SoftCap(c['output_multiplier'], c['final_logit_softcapping']))


def _dflash2(d, target):
    """The draft model of a DFlash-2 release. target: the text_config of the model that it drafts for."""
    f, rope = d['dflash_config'], d['rope_parameters']
    d.built_in(attention_bias=False, tie_word_embeddings=False, is_causal=False, dtype='bfloat16', use_sliding_window=True,
               num_target_layers=target['num_hidden_layers'], max_window_layers=d['num_hidden_layers'],
               layer_types=['sliding_attention']*d['num_hidden_layers'],
               **{k: target[k] for k in ('hidden_size', 'vocab_size', 'max_position_embeddings', 'rms_norm_eps')})
    d.without_effect('architectures', 'model_type', 'use_cache', 'bos_token_id', 'eos_token_id', 'pad_token_id')
    rope.built_in(rope_type='default')
    layer = LayerSpec(GroupedAttention(d['num_attention_heads'], d['head_dim'], d['num_key_value_heads'],
                                       Rope(int(rope['rope_theta']), d['head_dim']), HeadNorm(True), False, d['sliding_window']),
                      FeedForward(d['intermediate_size'], d.one_of('hidden_act', {'silu': 'silu'}), gated=True), Residual())
    return BlockDraft((layer,)*d['num_hidden_layers'], f['block_size']-1, tuple(f['target_layer_ids']), f['mask_token_id'],
                      f['conv_kernel_size'], f['conv_group_size'], f['selector_top_k'], f['selector_rank'])


def qwen4_moe(config, processor):
    c = config['text_config']
    rope, mtp = c['rope_parameters'], c['mtp']
    config.built_in(language_model_only=False, tie_word_embeddings=False)
    # The format of a conversation puts the tokens before and behind an image, and there are no videos here.
    config.without_effect('architectures', 'transformers_version', 'video_token_id', 'vision_start_token_id', 'vision_end_token_id')
    c.built_in(attention_bias=False, tie_word_embeddings=False, dtype='bfloat16', mamba_ssm_dtype='float32', indexer_kv_heads=1,
               partial_rotary_factor=rope['partial_rotary_factor'], mtp_use_dedicated_embeddings=False)
    # Training, the library, and how the table of the n-grams is cut into files. layer_types says what full_attention_interval says.
    c.without_effect('model_type', 'attention_dropout', 'initializer_range', 'use_cache', 'output_router_logits',
                     'router_aux_loss_coef', 'full_attention_interval', 'make_ngram_vocab_size_divisible_by', 'split_ngram_parts')
    hidden, depth, act, eps = c['hidden_size'], c['num_hidden_layers'], c.one_of('hidden_act', {'silu': 'silu'}), c['rms_norm_eps']
    turn = ImageRope(int(rope['rope_theta']), int(c['head_dim']*rope['partial_rotary_factor']))
    rope.built_in(rope_type='default', mrope_interleaved=True, mrope_section=[len(range(i, turn.dims//2, 3)) for i in range(3)])
    index = Index(c['indexer_budget'], c['indexer_compress_ratio'], c['indexer_n_heads'], c['indexer_head_dim'], turn, False, False,
                  eps)
    sparse = GroupedAttention(c['num_attention_heads'], c['head_dim'], c['num_key_value_heads'], turn, HeadNorm(True), True, index=index)
    linear = LinearAttention(c['linear_num_value_heads'], c['linear_num_key_heads'], c['linear_key_head_dim'],
                             c['linear_value_head_dim'], 1, c['linear_conv_kernel_dim'],
                             c.one_of('output_gate_type', {'sigmoid': 'sigmoid', 'silu': 'silu'}), True)
    ffn = Mixture(c['num_experts'], c['num_experts_per_tok'], FeedForward(c['moe_intermediate_size'], act, True),
                  FeedForward(c['shared_expert_intermediate_size'], act, True), 'softmax', None, 1., shared_gated=True)
    residual = GatedStreams(c['hc_count'], c['hc_lowrank'])
    order, heads, first, at = c['ngram_size'], c['heads_per_ngram'], c['ngram_vocab_size_base'], c['ple_layer_ids']
    rows = (order-1)*heads
    sizes = primes(first, rows*len(at))
    ngrams = {l-1: ConvNGram(order, heads, _share(c['ple_embed_dim'], rows), c['eos_token_id'], c['vocab_size'],
                             sum(sizes[i*rows:(i+1)*rows]), first, c['ple_conv_kernel_size'], order)
              for i, l in enumerate(at)}                    # there the first layer is 1
    kinds = {'linear_attention': linear, 'full_attention': sparse}
    layers = tuple(LayerSpec(c.one_of('layer_types', kinds, kind), ffn, residual, ngrams.get(l))
                   for l, kind in enumerate(c['layer_types']))
    if len(layers) != depth:
        raise ValueError(f'layer_types has {len(layers)} entries for {depth} layers')
    draft = NextToken(tuple(LayerSpec(mtp.one_of('layer_types', kinds, kind), ffn, residual) for kind in mtp['layer_types']), None)
    mtp.built_in(hybrid=True, mtp_use_hidden_state_from_layer=None, rope_theta=rope['rope_theta'], num_hidden_layers=len(draft.layers))
    c.built_in(mtp_num_hidden_layers=len(draft.layers))
    return ModelSpec(config['model_type'], hidden, c['vocab_size'], c['max_position_embeddings'], c['bos_token_id'],
                     c['eos_token_id'], c['pad_token_id'], eps, layers, draft, vision.qwen4(config, processor))


def mistral_large5(c):
    """Mistral's own params.json. A layer here is a mixer with the feed-forward part behind it; there both count."""
    moe, gdp, mtp, wide = c['moe'], c['gdp'], c['mtp'], c['residual']['wide_residual']
    c.built_in(tied_embeddings=False, ragged_attention=None, nope='nope', softmax_tanh_gating=None, llama_4_scaling=None,
               q_lora_rank=None, qk_rope_head_dim=None, qk_nope_head_dim=None, kv_lora_rank=None, v_head_dim=None, ssmax_scaling=False,
               lerope=False, yarn=None, kv_sharing=None, layer_naming_convention='megatron', ffn_type='squared_relu',
               unemb_logits_in_fp32=True)
    # Nothing turns with the position. How the release rounds its numbers is a matter of precision.py.
    c.without_effect('rope_theta', *(k for k in ('quantization', 'converted') if k in c))
    moe.built_in(route_every_n=1, first_k_dense_replace=0, num_expert_groups=1, num_expert_groups_per_tok=1,
                 expert_latent_rms_norm=True, renorm_strategy='NORMALIZED_SIGMOID', use_load_balancing_bias=True)
    moe.without_effect('expert_parallel', 'expert_model_parallel', 'experts_fake_quant')
    clamp = c['squared_relu_tanh_clamp_scale']

    def dense(inner):
        return FeedForward(inner, 'relu2', False, clamp)

    def mixture(early):
        return Mixture(moe['num_experts'], moe['num_experts_per_tok'], dense(moe['expert_hidden_dim']),
                       dense(moe['num_shared_experts']*moe['expert_hidden_dim']), 'sigmoid',
                       moe.one_of('router_bias_space', {'score': 'score', 'logit': 'logit'}), moe['routed_scale'],
                       latent=moe['expert_latent_dim'], early=early)

    def sparse(dsa):
        dsa.built_in(rope_head_dim=0, match_nope=True, ssmax_scaling=False)
        dsa.without_effect('fp8_indexer', 'fp8_kv_cache')
        index = Index(dsa['topk'], 1, dsa['n_heads'], dsa['head_dim'], None, True, True, dsa['norm_eps'])
        return GroupedAttention(c['n_heads'], c['head_dim'], c['n_kv_heads'], None, None, False, index=index)

    gdp.built_in(output_gate='mamba2')
    gdp['decay'].built_in(activation='softplus')
    linear = LinearAttention(gdp['n_v_heads'], gdp['n_qk_heads'], gdp['qk_head_dim'], gdp['v_head_dim'], gdp['num_householder'],
                             gdp['conv_kernel_size'], 'silu', False, gdp['decay']['lower_bound'])
    c['residual'].built_in(residual_discount=None)
    wide.built_in(wide_embedding=False)
    wide.without_effect('write_init_scale')
    wide['retention'].without_effect('init')
    residual = ScaledStreams(wide['num_residuals'], wide['retention']['max_forget'])
    mixers, parts = {'M': linear, '*': sparse(c['dsa'])}, {'-': dense(c['hidden_dim']), 'E': mixture(moe['shortcut_moe_pos1'])}
    pattern, layers = c['hybrid_layer_pattern'], []
    c.built_in(n_layers=len(pattern))
    c['dsa'].built_in(sharing=','.join('full' if kind == '*' else 'off' for kind in pattern))      # every layer has an index of its own
    for kind in pattern:
        if kind in mixers:
            layers.append(LayerSpec(mixers[kind], None, residual))
        elif kind in parts and layers and layers[-1].ffn is None:
            layers[-1] = replace(layers[-1], ffn=parts[kind])
        else:
            raise ValueError(f'hybrid_layer_pattern {pattern} is not a row of mixers (M or *), each with one part (- or E) at most')
    mtp.built_in(ragged_attention=None, target_activation_layers='-1', norm_strategy='megatron', dspark=None, is_moe=True, nope='nope')
    mtp['dsa'].built_in(sharing=None)
    early = mtp['shortcut_moe'] if 'shortcut_moe' in mtp else False
    draft = NextToken((LayerSpec(sparse(mtp['dsa']), mixture(early), Residual()),)*mtp['n_layers'], mtp['depth'])
    # The special tokens are those of the release's tekken.json: params.json does not have them.
    return ModelSpec('mistral_large5', c['dim'], c['vocab_size'], c['max_position_embeddings'], 1, 2, 11, c['norm_eps'], tuple(layers),
                     draft, vision.mistral5(c))


BUILDERS = {b.__name__: b for b in (deepseek_v41, muse_glimmer, qwen4_moe, mistral_large5)}


def load(path):
    """path: the config.json of the release. A directory of the same name has further files of it, for the builder's other arguments."""
    path = Path(path)
    files = {None: path, **{f.stem: f for f in sorted(path.with_suffix('').glob('*.json'))}}
    config, *others = sections = [Section(json.loads(f.read_text())) for f in files.values()]
    kind = config['model_type'] if 'model_type' in config else 'mistral_large5'         # only Mistral's params.json does not say
    if kind not in BUILDERS:
        raise ValueError(f"no ModelSpec for {kind}: {path}")
    model = BUILDERS[kind](config, **dict(zip(list(files)[1:], others)))
    for f, section in zip(files.values(), sections):
        if section.undecided():
            raise ValueError(f'{f}: the builder of {model.name} does not say what these keys mean: {", ".join(section.undecided())}')
    return model
