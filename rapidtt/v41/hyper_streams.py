"""Native FP32 mHC on four 5120-wide streams and [pre, post, comb] gates."""
from .index import program
from .l1_gammas import gamma
from .compressor_inputs import _rows
from .expert_fold import _Layout, _PAGES, _SLOTS, fold
from ..spec import MODEL
from ..spec.kernels import choose
from .weight_stream import tile_m
from .l1_slab import slab


_WIDTH = MODEL.hidden
_BANDS = _WIDTH//64       # four 16-word rows, even/odd SFPU vectors
_NORM_BANDS = _WIDTH//320
_SPLIT = 5  # spread the 16 identical RMS reads per row over more banks


def _retained(g):
    layout = choose('residual', rows=g.batch, target=g.target)
    return {'any': 0, 'six': 1, 'spill': 2}[layout]


def _split(g):
    return _SPLIT if _retained(g) == 1 else 1


def _program(g, mode, *edges, activation=None, local=0, attention=False):
    normalize = mode == 'Normalize'
    # Five adjacent 64-lane bands per mix task. Both 320-column SFPU tiles
    # receive the same gates; only 16 tasks per row rather than 80. The same bits, in
    # 13 us for 1 row, 19 for 6 and 33 for 16; one band per task took 17, 29 and 51.
    wide = mode=='ResidualCollapse'
    bands = _NORM_BANDS if normalize or wide else _BANDS
    config = {'RAPIDTT_STATE_MODE': mode, 'RAPIDTT_STATE_BANDS': _BANDS,
              'RAPIDTT_STATE_NORM_BANDS': _NORM_BANDS}
    if _split(g) > 1:
        config['RAPIDTT_NORM_PAGES'] = _split(g)
    fp32 = g.tt.float32
    buffers = {0: (fp32, 4096, 4 if normalize else 2), 16: (fp32, 4096, 2)}
    if wide:
        config['RAPIDTT_STATE_WIDE'] = 1
        buffers = {i: (fp32, 4096, 4) for i in (0,16)}
    if activation is not None:
        config['RAPIDTT_STATE_ACTIVATION'] = 1
        buffers[17] = (g.tt.bfloat16, 2048, 2)
        edges += (activation,)
        if g.emit_request:
            config['RAPIDTT_STATE_REQUEST'] = 1
            edges += (g.micro_request,)
            if g.draft_mid:
                config['DRAFT_ROUTER'] = 1
    args=()
    if local:
        config['TURBO_STATE']=local
        base=slab(g)
        args=(base,)
        if normalize and attention:
            config['TURBO_TILE_A']=1
            g.next_a=base
        if normalize and g.emit_request:
            config['TURBO_TILE_ROUTER']=1
            g.next_router=base
    elif normalize and attention and tile_m(g.batch) == 8:
        # Only the output, too: the tiles of Q_a's input, which the cores of that product would make otherwise.
        g.next_a = slab(g)
        config['TURBO_TILE_A'] = 1
        args = (g.next_a,)
    elif normalize and g.emit_request and g.router_sends:
        # Only the output uses the M8 slab.
        g.next_router = slab(g)
        config['TURBO_TILE_ROUTER'] = 1
        args = (g.next_router,)
    if 'DRAFT_ROUTER' in config:
        if local:
            raise ValueError('DSpark face shards exclude the retained state slab')
        args=(g.draft_mid,)
    if normalize and activation is not None:
        config['RAPIDTT_DUAL_NOC'] = 1
        config['RAPIDTT_DUAL_DRAIN'] = 1
        alias = {0: 1, 16: 18, 17: 19}
    elif not normalize:
        config['RAPIDTT_DUAL_NOC'] = 1
        config['RAPIDTT_DUAL_DRAIN'] = 1
        alias = {0: 1, 16: 18}
    else:
        config['RAPIDTT_DUAL_NOC'] = 1
        alias = {0: 1}
    program(g,'v41_hyper_streams',edges,work=g.batch*bands,config=config,unpack=(0,),buffers=buffers,args=args,alias=alias)


def _collapse(g, mode, inputs, scale_name, dst, activation, attention=False):
    if activation is not None:
        _rows(g, dst, _WIDTH, g.tt.uint32)
        _rows(g, activation, _WIDTH, g.tt.bfloat16)
    # One aligned 16-value sum-of-squares strip per producer. Every output
    # band folds the same strips, avoiding a serial RMS dispatch per row.
    partials = g.temp('hyper.squares', g.batch*_split(g), _BANDS*16//_split(g))
    local = _retained(g) if mode=='ResidualCollapse' and g.emit_request else 0
    if local == 2 and not g.router_sends:
        local = 0
    _program(g,mode,*inputs,dst,partials,local=local)
    _program(g,'Normalize',dst,gamma(g,scale_name),partials,activation=activation,local=local,attention=attention)


def collapse(g, h, gates, scale_name, dst, head=False, *, activation=None, attention=False):
    """attention: this is the input of Q_a, which wants it in L1, too."""
    _collapse(g, 'Head' if head else 'Collapse', (h, gates), scale_name, dst, activation, attention)


def residual(g, h, gates, y):
    _program(g, 'Residual', h, gates, y)


def residual_collapse(g, h, gates, y, scale_name, dst, activation):
    if activation is None:
        raise ValueError('native FFN requires BF16 activation rows')
    _collapse(g, 'ResidualCollapse', (h, gates, y), scale_name, dst, activation)


def residual_head(g, h, gates, y, scale_name, dst, activation):
    """residual(g, h, gates, y) and then collapse(..., head=True), in one program: behind the last layer of the model, and
    of the draft model. The updated streams stay in DEST for the collapse, and are the same words that residual() writes."""
    if activation is None:
        raise ValueError('ResidualHead emits the BF16 head input')
    _collapse(g, 'ResidualHead', (h, gates, y), scale_name, dst, activation)


def combine_collapse(g, h, gates, route, index, packet, local, reply, scale_name, dst, activation, *, shared=None, reply_map=None):
    """Add the results of the experts to the streams in the same program that sums them. packet: None without a leaf, then shared has the
    rows of the shared expert. reply: None if this rank has all experts."""
    b = g.batch
    for x, shape in zip((h,gates,route,index,packet,local,reply if reply_map is None else None,shared,dst,activation),
                        ((b,MODEL.streams_dim),(b,32),(b,32),(b,16),_Layout(b,True).shape,
                         (_SLOTS*b,_WIDTH),(_PAGES*b,512),(b,_WIDTH),(b,_WIDTH),(b,_WIDTH)),strict=True):
        if x is not None and tuple(x.shape) != shape:
            raise ValueError('invalid fused FFN edge')
    partials = g.temp('hyper.squares',b*_split(g),_BANDS*16//_split(g))
    retained = _retained(g)
    (packet,local,reply), flags, shard = fold(g,packet,local,shared,reply,reply_map)
    args = shard,b
    grid = g.device.compute_with_storage_grid_size()
    if ahead := b*_NORM_BANDS > grid.x*grid.y:          # some cores read their second task while they compute the first one
        flags['RAPIDTT_STATE_AHEAD']=1
    if retained:
        flags['TURBO_STATE']=retained
        args+=(slab(g),)
    if reply_map is not None:
        flags['EP_TERMS'] = 9+len(args)
        args+=(reply_map.buffer_address(),)
    program(g,'v41_hyper_streams',[h,gates,route,dst,partials,index,packet,local,reply],work=b*_NORM_BANDS,
            config={'RAPIDTT_STATE_MODE':'ResidualCollapse','RAPIDTT_STATE_BANDS':_BANDS,
                    'RAPIDTT_STATE_NORM_BANDS':_NORM_BANDS,'RAPIDTT_STATE_WIDE':1,'EP_FOLD':1,**flags,
                    'RAPIDTT_NORM_PAGES':_split(g),'RAPIDTT_DUAL_NOC':1},
            buffers={0:(g.tt.float32,4096,4*(1+ahead)),16:(g.tt.float32,4096,2)},args=args,unpack=(0,),alias={0:1})
    _program(g,'Normalize',dst,gamma(g,scale_name),partials,activation=activation,local=retained,attention=True)
