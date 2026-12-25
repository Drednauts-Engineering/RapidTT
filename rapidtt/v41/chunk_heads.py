"""What the attention programs of the prefill share: the mailbox of their workers and the circular buffers."""
import numpy as np
from .weight_stream import host_u32


BOX_BYTES=320


def mailbox(g):
    tt=g.tt
    if 'scratch.box' not in g.weights:
        data=np.zeros((110,BOX_BYTES//4),'I')
        cfg=tt.create_sharded_memory_config(data.shape,tt.CoreGrid(y=10,x=11),tt.ShardStrategy.HEIGHT,
                                             orientation=tt.ShardOrientation.ROW_MAJOR)
        g.weights['scratch.box']=host_u32(tt,data).to(g.device,cfg)
    return g.weights['scratch.box']


def layout(tt,adaptive=False):
    u,f=tt.uint32,tt.float32
    return {0:(u,4096,2),1:(tt.bfloat16,2048,2),2:(f,4096,16),3:(f,4096,32),
            4:(f,4096,2),24:(f,4096,2),25:(f,4096,2),26:(f,4096,32),
            8:(u,64,1),9:(u,64,2),10:(u,64,8),11:(u,4096,136 if adaptive else 17),
            16:(f,4096,4),17:(f,4096,2)}
