"""Endpoint-only, bounded dual-link DMA straight to or from bank-aligned panel views, 16 pages per burst.

A program that shares a launch with others is not queued but passed on as (io, desc), by all modules of the prefill:
  defer   program() returns its own pair
  pipe    another wire program
  co      a program on other cores: chunk_matrix, chunk_matrix_shapes (x <= 9)
"""
from ..spec import LAYOUT
from .graph import _backing, _source, KERNELS


# All lanes are in column 10, outside of the rectangles of chunk_matrix (x <= 9): a wire and a dense program can share a launch.
# No kernel of these lanes may send credits without blocking: on Blackhole that races with the fabric's own writes.
LOCAL = (((10, 4), (10, 5)), ((10, 8), (10, 9)))
WIDE = (((10, 0), (10, 1)), ((10, 2), (10, 3)))
BURST = 16  # pages
PACK = 2    # pages that a packet of the fabric takes at most


def pack(tt):
    """Pages in a packet: as many of 2 KiB as the fabric allows."""
    return max(1, min(PACK, int(tt.get_tt_fabric_max_payload_size_bytes())//2048))


def program(g, sock, packet, tx, rx, pipe=None, defer=False, co=None, stream=None):
    tt = g.tt
    sending = LAYOUT.shard(g.rank, g.card) == tx
    local = tx // LAYOUT.cards == rx // LAYOUT.cards  # both cards on one host
    lane = LOCAL[tx % LAYOUT.cards] if local else WIDE[tx // LAYOUT.cards]
    if (tt.get_fabric_config(g.device) != tt.FabricConfig.FABRIC_2D or
            tt.get_tt_fabric_max_payload_size_bytes() < 2048 or packet.buffer_page_size() != 2048):
        raise ValueError('unsupported payload path')
    sender, receiver = tt.SocketEndpoint.SENDER, tt.SocketEndpoint.RECEIVER
    active = {(q.core_coord.x, q.core_coord.y): q for q in sock.get_active_cores()}
    if set(active) != set(lane) or len(sock.get_connection_config()) != 2:
        raise ValueError('expected a connection on both cores for the links')
    src, dst = (sender, receiver) if sending else (receiver, sender)
    sem = tt.ProgramDescriptor()
    if pipe:
        if local: raise ValueError('overlap requires disjoint links, FIFOs and cores')
        sem = pipe[1]; g.expert_rows = g.empty(2, 16)
    rt = tt.RuntimeArgs()
    for i, xy in enumerate(lane):
        q = active[xy]
        node = lambda e: sock.get_fabric_node_id(e, q.device_coord)
        args = list(tt.setup_fabric_connection(g.device, node(src), node(dst), i, sem, q.core_coord))
        if len(args) != 3:
            raise ValueError('expected TENSIX VC0 channel, teardown and cursor')
        words = ([packet.buffer_address(), packet.shape[0], sock.get_config_buffer_address(),
                             *args, i, g.weights['links.rx'][rx]] + ([g.expert_rows.buffer_address()] if pipe else []))
        if stream is not None:
            ctrl,pt,unit,block,physical=stream
            if not pipe:words += [0]
            words += [ctrl.buffer_address(),pt.buffer_address() if pt is not None else 0,block]
        rt[xy[0]][xy[1]] = words
    cores = tt.CoreRangeSet([tt.CoreRange(v.core_coord, v.core_coord) for v in active.values()])
    access = tt.TensorAccessorArgs(_backing(packet))
    path, rev = _source('v41_chunk_send')

    def kernel(read):
        cfg = (tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_1, tt.NOC.NOC_1) if read else
               tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_0, tt.NOC.NOC_0))
        defs = [('GRAPH_REV', rev), ('MATRIX_BURST', str(BURST)), ('RAPIDTT_WIRE_TX', str(int(sending))),
                ('RAPIDTT_WIRE_READER', str(int(read))), ('MATRIX_SRC', str(tx)), ('MATRIX_DST', str(rx))]
        if stream is not None:
            defs.extend([('RECORDS_KT',str(unit)),('RECORDS_PT',str(physical if pt is not None else 0))])
        if sending and not read:
            defs.append(('RAPIDTT_WIRE_PACK', str(pack(tt))))
        if pipe: defs.append(('EXPERTS_PIPE', '1'))
        if not read:
            from . import chunk_fifos
            defs.append(('RAPIDTT_WIRE_FIFO', str(chunk_fifos.SIZE)))
            defs += list(tt.get_fabric_kernel_defines(g.device, 'Mesh'))
        return tt.KernelDescriptor(
            kernel_source=path, core_ranges=cores, config=cfg, runtime_args=rt,
            compile_time_args=access.get_compile_time_args(), common_runtime_args=access.get_common_runtime_args(),
            compiler_include_paths=[str(KERNELS)], defines=defs,
        )

    readers = [kernel(True)] if sending else []
    bufs = [(27 if pipe else 0, 2048 * BURST, 3)] if sending else []
    bufs += ([(28, 128, 2), (29, 64, 1)] if pipe else [(31, 128, 2)])
    if stream is not None:bufs.append((22 if pipe else 21,1152,2))
    cbs = [tt.CBDescriptor(page * n, cores, [tt.CBFormatDescriptor(i, tt.uint32, page)]) for i, page, n in bufs]
    xs = [packet, g.temp('windows.anchor', 1, 16)]
    if stream is not None:xs += [ctrl]+([pt] if pt is not None else [])
    ks = readers + [kernel(False)]
    if pipe:
        xs = pipe[0] + xs + [g.expert_rows]; ks = list(sem.kernels) + ks; cbs = list(sem.cbs) + cbs
    semaphores = list(sem.semaphores)
    if co:
        cio, cdesc = co
        lanes = set().union(*(_cores(k.core_ranges) for k in ks))
        other = set().union(*(_cores(k.core_ranges) for k in cdesc.kernels))
        if lanes & other:
            raise ValueError(('co-issued program overlaps wire lanes', sorted(lanes & other)))
        ks = list(cdesc.kernels) + ks
        cbs = list(cdesc.cbs) + cbs
        semaphores = list(cdesc.semaphores) + semaphores
        xs = [t for t in cio if all(t is not u for u in xs)] + xs
    desc = tt.ProgramDescriptor(kernels=ks, cbs=cbs, semaphores=semaphores)
    if defer: return xs, desc
    g.append(tt.generic_op, xs, desc)


def _cores(ranges):
    """Every core of a CoreRangeSet as (x, y)."""
    return {(x, y) for r in ranges.ranges() for x in range(r.start.x, r.end.x + 1) for y in range(r.start.y, r.end.y + 1)}
