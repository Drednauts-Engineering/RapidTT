"""Both directions of a link at once (v41_chunk_exchange.cpp): NCRISC reads and writes DRAM on NOC_1, BRISC owns the fabric on NOC_0.

A transfer gives up when the other card has not come after DEADLINE, long before the host takes the card for dead (card_mesh.py). What
it leaves is garbage, and the programs behind it go on with that. So it notes it on the board of the card, and overdue() says it before
anybody uses the results.

program(...)         2 KiB pages on `lanes`: WIDE[0] between the hosts, LOCAL[1] between the cards of a host.
sparse_program(...)  the live 256-row frames of the expert results on LOCAL[1], in the format of v41_chunk_send_sparse.cpp.

pipe, co, defer: as in chunk_send.program. co can also be a reduction of the expert results (v41_chunk_expert_partial).
"""
import numpy as np

from .graph import _backing, _source, KERNELS
from .chunk_log import TICKS_MS, card
from .chunk_send import BURST, _cores, pack
from ..spec import LAYOUT


DEADLINE = 20_000*TICKS_MS >> 10        # units of 1,024 ticks
# Bursts that a lane has in L1: on their way from GDDR, or waiting for the link. At most 14. A frame of results took 211 us with 3, 208 with 4 and with 6.
SEATS = 4


def board(g):
    """The page of each lane where a transfer says why it has given up. Zeros: none has."""
    if 'links.board' not in g.weights:
        g.weights['links.board'] = g.const(np.zeros((2, 16), 'I'))
    return g.weights['links.board']


def overdue(graphs):
    """Raises if a transfer of these cards has given up. The cards have to be idle."""
    for g in graphs:
        said = g.weights['links.board'].cpu().to_numpy() if 'links.board' in g.weights else np.zeros((2, 16), 'I')
        if said.any():
            raise RuntimeError(f'card {card(g.rank, g.card)}: a transfer to or from another card did not end in time: {said[:, :11].tolist()}')


def _merge(ks, cbs, semaphores, io, extra, label):
    if not extra:
        return ks, cbs, semaphores, io
    pio, pdesc = extra
    lane_set = set().union(*(_cores(k.core_ranges) for k in ks))
    other_set = set().union(*(_cores(k.core_ranges) for k in pdesc.kernels))
    if lane_set & other_set:
        raise ValueError((f'{label} program overlaps duplex lanes', sorted(lane_set & other_set)))
    ks = list(pdesc.kernels) + ks
    cbs = list(pdesc.cbs) + cbs
    semaphores = list(pdesc.semaphores) + semaphores
    io = [t for t in pio if all(t is not u for u in io)] + io
    return ks, cbs, semaphores, io


def program(g, tx_sock, rx_sock, out_packet, in_packet, lanes, peer, *, defer=False, pages=None, pipe=None, co=None):
    tt = g.tt
    if (tt.get_fabric_config(g.device) != tt.FabricConfig.FABRIC_2D or
            tt.get_tt_fabric_max_payload_size_bytes() < 2048 or
            out_packet.buffer_page_size() != 2048 or in_packet.buffer_page_size() != 2048):
        raise ValueError('unsupported duplex payload path')
    sender, receiver = tt.SocketEndpoint.SENDER, tt.SocketEndpoint.RECEIVER
    act = {(q.core_coord.x, q.core_coord.y): q for q in tx_sock.get_active_cores()}
    if set(act) != set(lanes) or {(q.core_coord.x, q.core_coord.y) for q in rx_sock.get_active_cores()} != set(lanes):
        raise ValueError('duplex sockets must use the same lane cores')
    from . import chunk_fifos
    fsize = str(chunk_fifos.SIZE)
    mine = LAYOUT.shard(g.rank, g.card)
    n_out, n_in = pages if pages is not None else (out_packet.shape[0], in_packet.shape[0])
    sem = tt.ProgramDescriptor()
    rt = tt.RuntimeArgs()
    for i, xy in enumerate(lanes):
        q = act[xy]
        node = lambda e: tx_sock.get_fabric_node_id(e, q.device_coord)
        args = list(tt.setup_fabric_connection(g.device, node(sender), node(receiver), i, sem, q.core_coord))
        if len(args) != 3:
            raise ValueError('expected TENSIX VC0 channel, teardown and cursor')
        rt[xy[0]][xy[1]] = [
            out_packet.buffer_address(), n_out, in_packet.buffer_address(), n_in,
            tx_sock.get_config_buffer_address(), rx_sock.get_config_buffer_address(),
            *args, i, g.weights['links.rx'][peer], g.weights['links.rx'][mine],
            board(g).buffer_address(), DEADLINE,
        ]
    cores = tt.CoreRangeSet([tt.CoreRange(v.core_coord, v.core_coord) for v in act.values()])
    access = tt.TensorAccessorArgs(_backing(out_packet))
    path, rev = _source('v41_chunk_exchange')
    use_pipe_cbs = bool(pipe or co)

    def kernel(read):
        cfg = (tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_1, tt.NOC.NOC_1) if read else
               tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_0, tt.NOC.NOC_0))
        defs = [('GRAPH_REV', rev), ('MATRIX_BURST', str(BURST)), ('RAPIDTT_WIRE_READER', str(int(read))),
                ('RAPIDTT_WIRE_FIFO', fsize)]
        if use_pipe_cbs:
            defs.append(('EXPERTS_PIPE', '1'))
        if read:
            defs.append(('MATRIX_SEATS', str(SEATS)))
        else:
            defs.append(('RAPIDTT_WIRE_PACK', str(pack(tt))))
            defs += list(tt.get_fabric_kernel_defines(g.device, 'Mesh'))
        return tt.KernelDescriptor(
            kernel_source=path, core_ranges=cores, config=cfg, runtime_args=rt,
            compile_time_args=access.get_compile_time_args(),
            common_runtime_args=access.get_common_runtime_args(),
            compiler_include_paths=[str(KERNELS)], defines=defs,
        )

    data_id, hdr_id, flag_id, ack_id = (27, 28, 29, 30) if use_pipe_cbs else (0, 31, 30, 29)
    cbs = [
        tt.CBDescriptor(2048 * BURST * SEATS, cores, [tt.CBFormatDescriptor(data_id, tt.uint32, 2048)]),
        tt.CBDescriptor(128 * 4, cores, [tt.CBFormatDescriptor(hdr_id, tt.uint32, 128)]),
        tt.CBDescriptor(128, cores, [tt.CBFormatDescriptor(flag_id, tt.uint32, 128)]),
        tt.CBDescriptor(64 * 8, cores, [tt.CBFormatDescriptor(ack_id, tt.uint32, 64)]),
    ]
    ks = [kernel(True), kernel(False)]
    semaphores = list(sem.semaphores)
    io = [out_packet, in_packet, board(g)]
    if pipe:
        ks, cbs, semaphores, io = _merge(ks, cbs, semaphores, io, pipe, 'piped')
    if co:
        ks, cbs, semaphores, io = _merge(ks, cbs, semaphores, io, co, 'co-issued')
    desc = tt.ProgramDescriptor(kernels=ks, cbs=cbs, semaphores=semaphores)
    if defer:
        return io, desc
    g.append(tt.generic_op, io, desc)


def sparse_program(g, tx_sock, rx_sock, y, inv, in_packet, lanes, peer, *, defer, co):
    tt, batch = g.tt, 256       # rows of a frame
    if (tt.get_fabric_config(g.device) != tt.FabricConfig.FABRIC_2D or
            tt.get_tt_fabric_max_payload_size_bytes() < 2048 or
            in_packet.buffer_page_size() != 2048 or tuple(in_packet.shape) != (batch // 32 * (1 + 320 * 6), 512)):
        raise ValueError('unsupported sparse duplex EP wire ABI')
    sender, receiver = tt.SocketEndpoint.SENDER, tt.SocketEndpoint.RECEIVER
    act = {(q.core_coord.x, q.core_coord.y): q for q in tx_sock.get_active_cores()}
    if set(act) != set(lanes) or {(q.core_coord.x, q.core_coord.y) for q in rx_sock.get_active_cores()} != set(lanes):
        raise ValueError('sparse duplex sockets must use the same lane cores')
    from . import chunk_fifos
    fsize = str(chunk_fifos.SIZE)
    mine = LAYOUT.shard(g.rank, g.card)
    sem = tt.ProgramDescriptor()
    rt = tt.RuntimeArgs()
    for i, xy in enumerate(lanes):
        q = act[xy]
        node = lambda e: tx_sock.get_fabric_node_id(e, q.device_coord)
        args = list(tt.setup_fabric_connection(g.device, node(sender), node(receiver), i, sem, q.core_coord))
        if len(args) != 3:
            raise ValueError('expected TENSIX VC0 channel, teardown and cursor')
        rt[xy[0]][xy[1]] = [
            y.buffer_address(), batch, in_packet.buffer_address(), batch,
            tx_sock.get_config_buffer_address(), rx_sock.get_config_buffer_address(),
            *args, i, g.weights['links.rx'][peer], g.weights['links.rx'][mine],
            board(g).buffer_address(), DEADLINE, inv.buffer_address(),
        ]
    cores = tt.CoreRangeSet([tt.CoreRange(v.core_coord, v.core_coord) for v in act.values()])
    access = tt.TensorAccessorArgs(_backing(in_packet))
    path, rev = _source('v41_chunk_exchange')
    use_pipe_cbs = bool(co)

    def kernel(read):
        cfg = (tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_1, tt.NOC.NOC_1) if read else
               tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_0, tt.NOC.NOC_0))
        defs = [('GRAPH_REV', rev), ('MATRIX_BURST', str(BURST)), ('RAPIDTT_WIRE_READER', str(int(read))),
                ('RAPIDTT_WIRE_SPARSE', '1'), ('RAPIDTT_WIRE_FIFO', fsize)]
        if use_pipe_cbs:
            defs.append(('EXPERTS_PIPE', '1'))
        if read:
            defs.append(('MATRIX_SEATS', str(SEATS)))
        else:
            defs.append(('RAPIDTT_WIRE_PACK', str(pack(tt))))
            defs += list(tt.get_fabric_kernel_defines(g.device, 'Mesh'))
        return tt.KernelDescriptor(
            kernel_source=path, core_ranges=cores, config=cfg, runtime_args=rt,
            compile_time_args=access.get_compile_time_args(),
            common_runtime_args=access.get_common_runtime_args(),
            compiler_include_paths=[str(KERNELS)], defines=defs,
        )

    data_id, hdr_id, flag_id, ack_id = (27, 28, 29, 30) if use_pipe_cbs else (0, 31, 30, 29)
    cbs = [
        tt.CBDescriptor(2048 * BURST * SEATS, cores, [tt.CBFormatDescriptor(data_id, tt.uint32, 2048)]),
        tt.CBDescriptor(128 * 4, cores, [tt.CBFormatDescriptor(hdr_id, tt.uint32, 128)]),
        tt.CBDescriptor(128, cores, [tt.CBFormatDescriptor(flag_id, tt.uint32, 128)]),
        tt.CBDescriptor(64 * 8, cores, [tt.CBFormatDescriptor(ack_id, tt.uint32, 64)]),
        tt.CBDescriptor(64 * batch, cores, [tt.CBFormatDescriptor(26 if use_pipe_cbs else 28, tt.uint32, 64)]),       # the index
    ]
    ks = [kernel(True), kernel(False)]
    semaphores = list(sem.semaphores)
    io = [inv, y, in_packet, board(g)]
    if co:
        ks, cbs, semaphores, io = _merge(ks, cbs, semaphores, io, co, 'co-issued')
    desc = tt.ProgramDescriptor(kernels=ks, cbs=cbs, semaphores=semaphores)
    if defer:
        return io, desc
    g.append(tt.generic_op, io, desc)
