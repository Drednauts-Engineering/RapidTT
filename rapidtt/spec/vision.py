"""The encoder of images of a model: how a file becomes pixels, what is computed of them, and where the results stand in a prompt.

Like the rest of a ModelSpec this comes from the files of the release and holds no choice of ours. The encoders are alike: a
transformer over the patches of one image, and a projection that makes a token of merge x merge patches. Vision says where they
differ. Every release has a function here, which reads what its files say about images; model.py reads the rest of them.
"""
from dataclasses import dataclass
from math import isqrt


@dataclass(frozen=True)
class Vision:
    # The transformer
    layers: int
    dim: int
    heads: int
    inner: int                              # of the MLP
    activation: str                         # of the MLP: swiglu, or gelu or gelu_tanh between two matrices
    norm: str                               # rms, or layer, which also takes the mean away and has a bias
    eps: float                              # of every norm
    first_norm: bool                        # the patches go through a norm before the first layer
    theta: int                              # of the RoPE: half of the pairs of a head turn with the row of a patch, half with its column
    alternate: bool                         # rows and columns take the speeds of one series in turns. False: each has the same series
    table: int                              # learned positions: a square with so many on a side, stretched over the image. 0: none
    corners: bool                           # its outer positions belong to the outer patches. False: its edges are the edges of the image
    window: int                             # patches on a side of the squares within which a layer attends. 0: to the whole image
    whole: tuple[int, ...]                  # the layers that attend to the whole image all the same
    # From patches to tokens
    patch: int                              # pixels on a side
    merge: int                              # patches on a side of a token
    projection: tuple[tuple[int, str | None], ...]  # of each matrix the outputs, and what follows it: gelu, gelu_tanh or nothing
    final_eps: float | None                 # of an RMS norm without a scale behind the last matrix, whose result goes into the first layer
    #                                         of the model like the embeddings of its tokens. None: there is no such norm
    # Pictures and prompts
    scaling: str                            # whose steps make the pixels: images.plan() and image_input.scale() know them by this name
    pixels: int                             # of an image at least: a smaller one is enlarged
    side: int | None                        # pixels of the longer side at most
    ratio: int | None                       # of width to height at most; None: any
    tokens: int                             # rows of embeddings of an image at most
    token: int                              # that stands for an image in the text of a prompt
    marks: tuple[int | None, ...] | None    # tokens of the text before an image, after each of its rows and at its end; None: nothing.
    #                                         None instead of the three: the encoder has rows of its own for these places


def deepseek_v41(config):
    v, hidden = config['vision_config'], config['text_config']['hidden_size']
    v.without_effect('model_type')
    return Vision(
        layers=v['num_hidden_layers'], dim=v['hidden_size'], heads=v['num_attention_heads'], inner=v['intermediate_size'],
        activation='swiglu', norm='rms', eps=1e-6, first_norm=False, theta=v['rope_theta'], alternate=False, table=0, corners=False,
        window=0, whole=(),
        patch=v['patch_size'], merge=v['downsample_ratio'], projection=((hidden, 'gelu'), (hidden, None)), final_eps=None,
        scaling='deepseek', pixels=v['min_pixels'], side=None, ratio=v['max_wh_ratio'], tokens=v['max_image_tokens'],
        token=config['image_token_id'], marks=None)


ACTIVATIONS = {'gelu': 'gelu', 'gelu_pytorch_tanh': 'gelu_tanh'}        # as Transformers calls them


def qwen4(config, processor):
    """config.json and preprocessor_config.json. What stands around an image comes from the template of the conversation."""
    v, p = config['vision_config'], processor
    side, cell = isqrt(v['num_position_embeddings']), (v['patch_size']*v['spatial_merge_size'])**2
    tokens = p['size']['longest_edge']//cell
    v.built_in(in_channels=3, temporal_patch_size=2, deepstack_visual_indexes=[], num_position_embeddings=side**2,
               out_hidden_size=config['text_config']['hidden_size'])
    v.without_effect('model_type', 'initializer_range')
    p.built_in(image_mean=[.5]*3, image_std=[.5]*3, image_processor_type='Qwen2VLImageProcessorFast', patch_size=v['patch_size'],
               temporal_patch_size=2, merge_size=v['spatial_merge_size'])
    p['size'].built_in(longest_edge=tokens*cell)
    p.without_effect('processor_class', 'auto_map')
    return Vision(
        layers=v['depth'], dim=v['hidden_size'], heads=v['num_heads'], inner=v['intermediate_size'],
        activation=v.one_of('hidden_act', ACTIVATIONS), norm='layer', eps=1e-6, first_norm=False, theta=10000, alternate=False,
        table=side, corners=True, window=0, whole=(),
        patch=v['patch_size'], merge=v['spatial_merge_size'],
        projection=((v['hidden_size']*v['spatial_merge_size']**2, 'gelu'), (v['out_hidden_size'], None)), final_eps=None,
        scaling='qwen', pixels=p['size']['shortest_edge'], side=None, ratio=None, tokens=tokens,
        token=config['image_token_id'], marks=(None,)*3)


def mistral5(params):
    """params.json. The rest is code: mistral_common makes the pixels, and vLLM has the encoder."""
    v, hidden = params['vision_encoder'], params['dim']
    cells = v['image_size']//(v['patch_size']*v['spatial_merge_size'])
    v.built_in(num_channels=3, mm_projector_id='patch_merge', add_pre_mm_projector_layer_norm=True, adapter_bias=False,
               max_image_size=v['image_size'], image_size=cells*v['patch_size']*v['spatial_merge_size'])
    return Vision(
        layers=v['num_hidden_layers'], dim=v['hidden_size'], heads=v['num_attention_heads'], inner=v['intermediate_size'],
        activation='swiglu', norm='rms', eps=1e-5, first_norm=True, theta=v['rope_theta'], alternate=True, table=0, corners=False,
        window=0, whole=(),
        patch=v['patch_size'], merge=v['spatial_merge_size'],
        projection=((v['hidden_size'], None), (hidden, 'gelu_tanh' if v['projector_gelu_tanh_approximate'] else 'gelu'), (hidden, None)),
        final_eps=None,
        scaling='mistral', pixels=0, side=v['image_size'], ratio=None, tokens=cells**2,
        token=v['image_token_id'], marks=(None, v['image_break_token_id'], v['image_end_token_id']))


def muse_glimmer(config, processor):
    """config.json and processor_config.json. The processor of the release puts <|image_start|> and <|image_end|> around an image.

    use_ij_pos_encoding is new in 1.5: the table of positions has a row for a row of patches. Transformers 5.28 does not read this
    key and computes as for 1.0, where rows and columns change places. vLLM has both."""
    v, p = config['vision_config'], processor['image_processor']
    side, rope, kinds = v['pos_emb_height'], v['rope_parameters'], v['layer_types']
    v.built_in(use_ij_pos_encoding=True, patch_temporal=2, pos_emb_width=side, max_position_embeddings=side**2)
    rope.built_in(rope_type='default')
    v.without_effect('model_type', 'video_compression_ratio')
    config.built_in(out_hidden_size=v['hidden_size']*v['merge_size']**2)
    p.built_in(image_mean=[.5]*3, image_std=[.5]*3, do_convert_rgb=True, do_normalize=True, do_rescale=True, do_resize=True, resample=1,
               rescale_factor=1/255, image_processor_type='MuseGlimmerImageProcessor', patch_size=v['patch_size'], temporal_patch_size=2,
               merge_size=v['merge_size'])
    processor.without_effect('processor_class', 'video_processor')
    if len(kinds) != v['num_hidden_layers'] or set(kinds)-{'window_attention', 'full_attention'}:
        raise ValueError(f'layer_types has {len(kinds)} entries for {v["num_hidden_layers"]} layers: {", ".join(sorted(set(kinds)))}')
    inner, gelu = config['projector_hidden_size'], config.one_of('projector_hidden_act', ACTIVATIONS)
    return Vision(
        layers=v['num_hidden_layers'], dim=v['hidden_size'], heads=v['num_attention_heads'], inner=v['intermediate_size'],
        activation=v.one_of('hidden_act', ACTIVATIONS), norm='layer', eps=v['layer_norm_eps'], first_norm=True, theta=rope['rope_theta'],
        alternate=False, table=side, corners=False, window=side,
        whole=tuple(i for i, kind in enumerate(kinds) if kind == 'full_attention'),
        patch=v['patch_size'], merge=v['merge_size'],
        projection=((inner, gelu), (inner, gelu), (config['text_config']['hidden_size'], None)), final_eps=config['text_config']['rms_norm_eps'],
        scaling='muse', pixels=0, side=None, ratio=None, tokens=p['max_image_tokens'],
        token=config['image_token_id'], marks=(200080, None, 200081))
