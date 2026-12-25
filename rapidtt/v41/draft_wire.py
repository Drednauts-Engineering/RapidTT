"""The transfers of the draft model between the two cards of its rank, over the same local sockets as those of the experts, with
credits of 2 KiB pages. Each shares a launch with a program that leaves its cores free:

  ring        the new rows of the windows, with the gates of the attention. DRAFT_SPARSE_RING: only the rows that changed, up
              to 12, or all 160
  x           the input of the experts, with the router
  qa          the output of Q_a (17 pages)
  shared mid  what lies between the two programs of the shared expert (18 pages)
  reply       the results of the experts, with Down of the hub, also if that has no experts itself. DRAFT_SHARED_REPLY: behind
              the 50 pages of the shared expert, in one launch
"""
from ..kernel_files import KERNELS
from ..spec import HUB, LAYOUT, LEAF, MODEL
from .graph import _source

ROWS = MODEL.draft.block
RING, X, REPLY, OUT, QA, COMMON = range(6)
# edges.Edges: sender 0 -> positions 7 and 12; sender 1 -> 8 and 13.
CORES = (((7, 0), (4, 1)), ((0, 1), (5, 1)))
# 2 KiB pages of each role. draft_graph.py sizes the buffers from the model, append() compares them with this table, and
# v41_draft_wire.cpp has the numbers of RING, REPLY (15 rows of 10) and COMMON compiled in.
PAGES = (160, 25, 150, 25, 17, 50)
COMMON_PAGES = PAGES[COMMON]
SENDERS = (HUB, HUB, LEAF, LEAF, HUB, LEAF)


def _check_env(g, *, multi_ring=False):
    tt = g.tt
    ok_batch = 2 <= g.batch <= 8 if multi_ring else g.batch == ROWS
    if (not ok_batch or g.rank != LAYOUT.draft_rank or tt.get_fabric_config(g.device) != tt.FabricConfig.FABRIC_2D or
            tt.get_tt_fabric_max_payload_size_bytes() < 2048):
        raise ValueError('bad DSpark local wire configuration')


def append(g, edges, role, tensor, *, op=None, rowmap=None, ring_sync=None, common=None, ring_ctrl_off=0, ring_ctrl_row=0):
    """ring_sync, ring_ctrl_row, ring_ctrl_off: the controls of a step, and the row and the bytes there that say which rows of a window go (draft.Draft._copy)."""
    tt = g.tt
    _check_env(g, multi_ring=(role == RING and ring_sync is not None and op is None))
    sender = SENDERS[role]
    tx = g.card == sender
    sock = edges.local[sender, 2048][int(not tx)]
    bf16, fp32 = 2*MODEL.hidden, 4*MODEL.hidden     # bytes of an activation row
    pitch = (2048, 2048 if tx else bf16, fp32 if tx else 2048, 2048 if tx else fp32,
             2048, fp32)[role]
    pages = PAGES[role]
    sparse_ring = role == RING and ring_sync is not None
    if sparse_ring and (ring_ctrl_off % 64 or ring_sync.buffer_page_size() != 1024 or ring_ctrl_off + 64 > 1024 or not 0 <= ring_ctrl_row < ring_sync.shape[0]):
        raise ValueError('DSpark sparse RING requires 64 aligned bytes in a row of the controls')
    if sparse_ring:
        if tensor.buffer_page_size() != pitch or tensor.shape[0] < 160 or tensor.shape[0] % 160 != 0:
            raise ValueError('DSpark wire pitch/count mismatch')
    elif (tensor.buffer_page_size() != pitch or tensor.shape[0] * pitch !=
            (2 if not tx and role == OUT else 1) * pages * 2048):
        raise ValueError('DSpark wire pitch/count mismatch')
    sparse = role == REPLY and rowmap is not None
    if sparse and (tuple(rowmap.shape) != (ROWS, 16) or rowmap.buffer_page_size() != 64):
        raise ValueError('DSpark sparse REPLY requires (5, 16) 64B rowmap')
    shared_reply = sparse and common is not None
    if common is not None and not shared_reply:
        raise ValueError('DSpark common payload requires sparse REPLY')
    if shared_reply:
        if tuple(common.shape) != (ROWS, MODEL.hidden) or common.buffer_page_size() != fp32:
            raise ValueError('DSpark SHARED_REPLY common requires (5, 5120) 20480B FP32 tensor')
        pages = COMMON_PAGES + PAGES[REPLY]
    if op is not None:
        tensors, desc = op
        kernels, cbs = list(desc.kernels), list(desc.cbs)
        if (role, tx) not in ((X, True), (RING, True), (REPLY, False), (QA, True), (COMMON, True)):
            raise ValueError('unexpected DSpark overlap')
    else:
        tensors, kernels, cbs = [g.temp('drafting.anchor', 1, 16)], [], []
    qa_wait = role == QA and tx and op is not None
    qa_box = getattr(g, 'draft_box', 0) if qa_wait else 0
    if qa_wait and not qa_box:
        raise ValueError('DSpark QA overlap requires draft_box')
    if sparse_ring and all(ring_sync is not x for x in tensors):
        tensors = [*tensors, ring_sync]
    if sparse and all(rowmap is not x for x in tensors):
        tensors = [*tensors, rowmap]
    if shared_reply and all(common is not x for x in tensors):
        tensors = [*tensors, common]
    if all(tensor is not x for x in tensors):
        tensors = [*tensors, tensor]
    xy = CORES[sender]
    active = {(q.core_coord.x, q.core_coord.y): q for q in sock.get_active_cores()}
    if set(active) != set(xy) or len(sock.get_connection_config()) != 2:
        raise ValueError('expected 2 local payload links')
    src, dst = tt.SocketEndpoint.SENDER, tt.SocketEndpoint.RECEIVER
    if not tx:
        src, dst = dst, src
    rt, sem = tt.RuntimeArgs(), tt.ProgramDescriptor()
    for i, (x, y) in enumerate(xy):
        q = active[x, y]
        node = lambda who: sock.get_fabric_node_id(who, q.device_coord)
        args = list(tt.setup_fabric_connection(g.device, node(src), node(dst), i, sem, q.core_coord))
        if len(args) != 3:
            raise ValueError('expected TENSIX VC0 worker')
        rta = [tensor.buffer_address(), pages, sock.get_config_buffer_address(), *args, i]
        if sparse_ring:
            rta += ring_sync.buffer_address(), ring_ctrl_row
        elif sparse:
            rta.append(rowmap.buffer_address())
        rt[x][y] = rta
    cores = tt.CoreRangeSet([tt.CoreRange(q.core_coord, q.core_coord) for q in active.values()])
    access = tt.TensorAccessorArgs(tensor)
    access_cra = list(getattr(access, 'get_common_runtime_args', lambda: [])())
    if shared_reply:
        cra = [*access_cra, common.buffer_address()]
    elif qa_wait:
        cra = [*access_cra, qa_box]
    else:
        cra = access_cra
    path, rev = _source('v41_draft_wire')
    for reader in ((True, False) if tx else (False,)):
        cfg = (tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_1, tt.NOC.NOC_1) if reader else
               tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_0, tt.NOC.NOC_0))
        defs = [('GRAPH_REV', rev), ('RAPIDTT_WIRE_TX', str(int(tx))), ('RAPIDTT_WIRE_READER', str(int(reader))),
                ('DRAFT_ROLE', str(role)), ('DRAFT_PITCH', str(pitch))]
        if tx and not reader and tt.get_tt_fabric_max_payload_size_bytes() >= 4096:
            defs.append(('DRAFT_PACK4K', '1'))
        if sparse_ring:
            defs += ('DRAFT_SPARSE_RING', '1'), ('DRAFT_RING_CTRL_OFF', str(int(ring_ctrl_off)))
            if g.slots > 1:
                defs.append(('DRAFT_RING_SLOTS', str(g.slots)))
        if sparse:
            defs.append(('DRAFT_SPARSE_REPLY', '1'))
        if shared_reply:
            defs.append(('DRAFT_SHARED_REPLY', '1'))
            defs.append(('DRAFT_CRA_BASE', str(len(access_cra))))
        if qa_wait:
            defs.append(('DRAFT_QA_WAIT', '1'))
            defs.append(('DRAFT_CRA_BASE', str(len(access_cra))))
        if not reader:
            defs.extend(tt.get_fabric_kernel_defines(g.device, 'Mesh'))
        kernels.append(tt.KernelDescriptor(kernel_source=path, core_ranges=cores, config=cfg, runtime_args=rt,
                         compile_time_args=access.get_compile_time_args(),
                         common_runtime_args=cra,
                         compiler_include_paths=[str(KERNELS)], defines=defs))
    cb0_pages = 16 if qa_wait else 8
    cb1_pages = 5 if sparse else 2
    for i, size, n in ([(0, 2048, cb0_pages)] if tx else []) + [(1, 128, cb1_pages)]:
        cbs.append(tt.CBDescriptor(n*size, cores, [tt.CBFormatDescriptor(i, tt.uint32, size)]))
    g.append(tt.generic_op, tensors, tt.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sem.semaphores))
