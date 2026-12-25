"""Wrap only this prefill graph's cross-RISC scalar readers, not the SDK or Executor.

Keys are from the instantiated 40-layer descriptors. Keep the original GRAPH_REV
and add the fence source hash; never edit Y headers (part of decode cache keys).
"""
from pathlib import Path
from .graph import _source

BOTH=('v41_attention_inputs','v41_index_query','v41_index_score','v41_compressor','v41_index_keys','v41_index_top','v41_index_blocks',
      'v41_hyper_streams','v41_greedy','v41_draft_fold','v41_chunk_index_products')
NAMES={f'{name}_{kind}':(kind,i) for kind in ('io','compute')
       for i,name in enumerate(BOTH+(('v41_hyper_gates','v41_chunk_gates_pack','v41_chunk_gates_product','v41_expert_router') if kind=='io' else ()))}


class Fenced:
    def __init__(self,tt):self.tt=tt

    def __getattr__(self,name):return getattr(self.tt,name)

    def KernelDescriptor(self,*args,**kw):
        name=Path(kw.get('kernel_source','')).stem
        if name=='v41_expert_rotate_io':
            path,rev=_source('v41_chunk_expert_rotate_io')
            kw.update(kernel_source=path,defines=[*kw['defines'],('FENCED_REV',rev)])
        if name in NAMES:
            kind,i=NAMES[name]
            path,rev=_source('v41_chunk_fenced_'+kind)
            kw.update(kernel_source=path,defines=[*kw['defines'],('FENCED_BRIDGE',str(i)),('FENCED_REV',rev)])
        return self.tt.KernelDescriptor(*args,**kw)
