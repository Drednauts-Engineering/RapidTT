"""The heads of a card in one launch for up to six rows; one part per launch for seven or eight."""
from ..kernel_files import KERNELS
from ..spec import LAYOUT
from .graph import _source
from .weight_stream import PARTS, host_u32
import numpy as np


def local(g, key, words):
    if key not in g.weights:
        tt = g.tt
        data = np.zeros((110, words), np.uint32)
        cfg = tt.create_sharded_memory_config(data.shape, tt.CoreGrid(y=10, x=11), tt.ShardStrategy.HEIGHT,
                                              orientation=tt.ShardOrientation.ROW_MAJOR)
        g.weights[key] = host_u32(tt, data).to(g.device, cfg)
    return g.weights[key]


def signals(g):
    # Queue-private L1 semaphore per worker, independent of EP state.
    return local(g, 'heads.sync', 16)


def positions(g):
    """One L1 row for each position, shared by every layer. Pieces of a step keep disjoint rows."""
    from . import kv_plan
    key = 'tp.controls'
    first = getattr(g, 'control_start', 0)
    if key not in g.locals:
        assert first+g.batch <= 16 and 1 <= g.slots <= 32
        table = local(g, key, 16*16)
        g.op('v41_attention_controls', [g.ctrl, table], [first, g.batch, g.slots, kv_plan.MAX_SEQ_CONTEXT], work=1, scratch=64,
             defines=dict(RAPIDTT_ATTN_CONTEXT=kv_plan.LONG_CONTEXT, RAPIDTT_ATTN_PREFIX=0,
                          RAPIDTT_TILED_PITCH=20, RAPIDTT_TILED_CHUNKS=4))
        g.locals[key] = table
    return g.locals[key].buffer_address()+first*64


def attention(g,slab,sinks,config,coeffs,window,panels,piece=0):
    # One full 11x10 rectangle. kernels/v41_attention_heads.hpp says who does what: 18 workers for each of four to six rows, 13 for each of seven or eight.
    # - Stage 0: while turning the queries cache the union of visible pages for each slot. Only after tilizing
    #   the panels of keys do the workers read back Q from L1 (the two reads compete for the NoC).
    # - Stage 1..3: QK (col < live, Dual-NoC + direct-push P), Softmax, PV.
    # - The last two columns undo RoPE in DEST before the BF16 pack. Every column writes directly to dsa_l1::middle.
    from .kv_plan import SLOTS
    parts = 1 if g.batch > 6 else PARTS
    assert g.batch <= 8 and piece+parts <= PARTS and g.slots == SLOTS and 'RAPIDTT_ATT_L1' in config
    tt=g.tt
    tensors=[g.ctrl,slab,sinks,signals(g),coeffs,window]
    base=[x.buffer_address() for x in tensors]
    base[4:4]=[positions(g),LAYOUT.heads(LAYOUT.parts_of(g.rank,g.card)[piece]).start*4]
    extra=[('RAPIDTT_CRUSH_BATCH',str(g.batch)),('RAPIDTT_CRUSH_ROTATE','1'),('RAPIDTT_CRUSH_BUNDLE',str(panels))]
    if parts != PARTS:
        extra.append(('RAPIDTT_CRUSH_PIECE',str(piece)))
    cores=tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(0,0),tt.CoreCoord(10,9))])
    data,math=tt.RuntimeArgs(),tt.RuntimeArgs()
    for i in range(110):
        data[i%11][i//11]=[i,110,110,*base]
        math[i%11][i//11]=[i]
    def kernel(name,cfg,rt,static,side=0):
        path,rev=_source('v41_attention_heads_'+name)
        return tt.KernelDescriptor(kernel_source=path,core_ranges=cores,compile_time_args=static,
              runtime_args=rt,config=cfg,compiler_include_paths=[str(KERNELS)],
              defines=[('GRAPH_REV',rev),('GRAPH_SIDE',str(side)),*extra,*[(k,str(v)) for k,v in config.items()]])
    args=tt.TensorAccessorArgs(g.ctrl).get_compile_time_args()
    # The phase tile follows the products in DEST: five FP32 tiles on a single card.
    cfg=tt.ComputeConfigDescriptor(math_fidelity=tt.MathFidelity.HiFi4,
                                   fp32_dest_acc_en=True,dst_full_sync_en=parts==4,math_approx_mode=False)
    mode=tt.UnpackToDestMode
    cfg.unpack_to_dest_mode=[mode.UnpackToDestFp32 if i in (2,13) else mode.Default for i in range(64)]
    ks=[kernel('io',tt.ReaderConfigDescriptor(),data,args),
        kernel('io',tt.WriterConfigDescriptor(),data,args,1),kernel('compute',cfg,math,[])]
    each=1+(g.batch>6)                          # columns of V on a core that has them
    turns=-(-16*g.batch*parts//110)             # heads that a core rotates at the start
    pages=1+int(config['RAPIDTT_TILED_CHUNKS'])//8
    def cb(ids,size,n,dtype):
        tile=tt.TileDescriptor(16,32,False) if size==2048 and dtype==tt.float32 else None
        return tt.CBDescriptor(n*size,cores,[tt.CBFormatDescriptor(i,dtype,size,tile) for i in ids])
    cbs=[cb([0,3],2048,20*parts,tt.float32),cb([1,4],4096,20*each,tt.float32),cb([16],2048,2*parts,tt.float32),
         cb([2,5],4096,pages,tt.float32),cb([18,19],4096,pages,tt.float32),
         cb([8],64,2,tt.uint32),cb([9],64,2,tt.uint32),cb([11],64,2,tt.uint32),cb([22,23],2048,each*parts,tt.bfloat16),
         cb([10],4096,min(g.batch,g.slots),tt.uint32),cb([12],64,1,tt.uint32),cb([13],4096,turns,tt.float32),
         cb([24,25],4096,turns,tt.float32),cb([6,7],4096,8,tt.float32),cb([20,21],4096,8,tt.float32)]
    g.append(tt.generic_op,tensors,tt.ProgramDescriptor(kernels=ks,cbs=cbs))
