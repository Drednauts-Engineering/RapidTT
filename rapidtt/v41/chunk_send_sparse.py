"""Two existing page-credit links, one 32-page sparse stream per chunk. Only a quarter of a chunk returns this way (chunk_layer_four.retire)."""
from .chunk_send import LOCAL, pack
from .graph import _source, KERNELS
from ..spec import LAYOUT


GROUP = 16  # payload pages per credit notification (v41_chunk_send_sparse.cpp)


def program(g, sock, packet, *, sources=(), sender_card=1):
    workers = LOCAL[sender_card]
    g.chunk_sparse = g.empty(2, 16)  # one independent buffer per return chunk/side
    batch = getattr(g, "expert_frame", 512)
    tt = g.tt
    sending = bool(sources)
    if ((g.card == sender_card) != sending or tt.get_fabric_config(g.device) != tt.FabricConfig.FABRIC_2D or
            tt.get_tt_fabric_max_payload_size_bytes() < 2048 or batch % 32 or
            (not sending and (packet.buffer_page_size() != 2048 or tuple(packet.shape) != (batch // 32 * (1 + 320 * 6), 512)))):
        raise ValueError('unexpected EP wire ABI')
    sender, receiver = tt.SocketEndpoint.SENDER, tt.SocketEndpoint.RECEIVER
    active = {(q.core_coord.x, q.core_coord.y): q for q in sock.get_active_cores()}
    if set(active) != set(workers) or len(sock.get_connection_config()) != 2:
        raise ValueError('expected a connection on both cores for the links')
    src, dst = (sender, receiver) if sending else (receiver, sender)
    sem = tt.ProgramDescriptor()
    rt = tt.RuntimeArgs()
    for i, xy in enumerate(workers):
        q = active[xy]
        node = lambda e: sock.get_fabric_node_id(e, q.device_coord)
        args = list(tt.setup_fabric_connection(g.device, node(src), node(dst), i, sem, q.core_coord))
        if len(args) != 3:
            raise ValueError('expected TENSIX VC0 channel, teardown and cursor')
        meta = [a.buffer_address() if a is not None else 0 for a in sources] if sending else [0, 0]
        rt[xy[0]][xy[1]] = [packet.buffer_address(), batch, sock.get_config_buffer_address(), *args, i,
                            *meta, 0, g.chunk_sparse.buffer_address(), g.weights['links.rx'][LAYOUT.shard(g.rank, 1 - sender_card)]]
    cores = tt.CoreRangeSet([tt.CoreRange(v.core_coord, v.core_coord) for v in active.values()])
    from .graph import _backing
    access = tt.TensorAccessorArgs(_backing(packet))
    path, rev = _source('v41_chunk_send_sparse')

    def kernel(read):
        cfg = (tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_1, tt.NOC.NOC_1) if read else
               tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_0, tt.NOC.NOC_0))
        defs = [('GRAPH_REV', rev), ('RAPIDTT_WIRE_TX', str(int(sending))), ('RAPIDTT_WIRE_READER', str(int(read))),
                ('RAPIDTT_COMBINE_OWNER', '0')] + ([('RAPIDTT_WIRE_PACK', str(pack(tt)))] if sending and not read else [])
        if not read:
            from . import chunk_fifos
            defs.append(('RAPIDTT_WIRE_FIFO', str(chunk_fifos.SIZE)))
            defs += list(tt.get_fabric_kernel_defines(g.device, 'Mesh'))
        return tt.KernelDescriptor(
            kernel_source=path, core_ranges=cores, config=cfg, runtime_args=rt,
            compile_time_args=access.get_compile_time_args(), common_runtime_args=access.get_common_runtime_args(),
            compiler_include_paths=[str(KERNELS)], defines=defs,
        )

    tx = [kernel(True)] if sending else []
    bufs = [(0, 32768, 3)] if sending else []
    cbs = [tt.CBDescriptor(page * n, cores, [tt.CBFormatDescriptor(i, tt.uint32, page)])
           for i, page, n in bufs + [(31, 128, 2), (30, 64, 1)]]
    return tt.ProgramDescriptor(kernels=tx + [kernel(False)], cbs=cbs, semaphores=sem.semaphores)
