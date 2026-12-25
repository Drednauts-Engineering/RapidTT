"""The vocabulary head and Markov chain of the draft, with the columns divided over all cards.

A host alone puts the first and last columns on its two cards. For each step the row of the Markov head for the
last token is added to the logits; the two cards exchange their best three (128 bytes) and choose the next token.
A single card scans twice as many columns. With two hosts we cut each such part in half. The cards facing each other
exchange their best three first, restoring the original parts for the same choice and the same scores page.

Poison (a number that is not finite) wins over everything, then the first maximum in sign-magnitude order, equal scores
by the lowest ID, so the split changes no choice. No candidate is discarded before the Markov addition.
"""
import numpy as np

from . import parallel, weight_shares
from ..kernel_files import KERNELS
from ..spec import HUB, LAYOUT, MODEL
from .direct_wire import Place, Way
from .draft_formats import FORMATS
from .graph import Graph, Storage, _source
from .step_commands import Commands
from .weight_stream import LINEAR, awaited, descriptor

STRIPES = parallel.HEAD_STRIPES
K, RANK, STEPS, VOCAB = MODEL.hidden, MODEL.draft.markov_rank, MODEL.draft.block, MODEL.vocab
WINDOWS = 2//LAYOUT.cards       # of 640 columns for a core
SPAN = 640*WINDOWS
SYNC_CORES = ((6, 0), (1, 1))   # edges.local[0, 128] on (6,0), edges.local[1, 128] on (1,1)
ACROSS = (10, 9)                # past the 101 scanners, on a core that never uses the direct-wire board
META = 128                      # bytes of a page there
OUT_WORDS = (1+4*STEPS)*META//4     # the IDs, and for every step the best three of each card and of both
_LAST = len(MODEL.draft.layers)-1
EMBED = f'mtp.{_LAST}.markov_head.embed.weight'
HEAD = f'mtp.{_LAST}.markov_head.head.weight'


def moved():
    """The two matrices that leave the draft rank: BFP4 with odd page pitch per stripe, as in Split."""
    return tuple((n//2)*((K//256 | 1)+1)*4608 for n in STRIPES)


class Split:
    """Addresses on the cards of this host. Only the draft host has files. Its first half of each part leaves at startup."""
    def __init__(self, dev, rank=None, received=None):
        self.rank, self.away = rank, {}
        self.columns = [n*(32 if rank is None else 16) for n in STRIPES]
        self.offsets = [sum(STRIPES[:c])*32 + (rank or 0)*n for c, n in enumerate(self.columns)]

        def pin(name, k):
            if received is not None:
                pages, rows = received[name].reshape(-1, 1152), VOCAB//2
                offsets = [sum(self.columns[:c]) for c in range(LAYOUT.cards)]
            else:
                pages, rows, offsets = dev.stored(name), VOCAB, self.offsets
                if rank is not None:
                    self.away[name] = np.concatenate([parallel.slice_pages(pages, VOCAB, k, sum(STRIPES[:c]), n//2)
                                                      for c, n in enumerate(STRIPES)])
            return [dev.pin(c, parallel.slice_pages(pages, rows, k, first//32, width//32))
                    for c, (first, width) in enumerate(zip(offsets, self.columns, strict=True))]
        self.head, self.markov = pin('head', K), pin(HEAD, RANK)


def exchange(link, away=None):
    """Once the draft has loaded, use the same checked startup frames as the target. The embedding is FP32 before TT-NN."""
    words = sum(moved())//4
    sizes = {'head': words - VOCAB//64*1152, HEAD: VOCAB//64*1152, EMBED: VOCAB*RANK}
    received = {}
    with weight_shares._fenced(link):
        for name, n in sizes.items():
            received[name] = weight_shares._exchange(link, LAYOUT.draft_rank, name, n, lambda: away.pop(name))
    link.tt.synchronize_device(link.device)
    link.drained()
    return received


def _embed(tt, device, data):
    if tuple(data.shape) != (VOCAB, RANK):
        raise ValueError('invalid draft Markov embedding')
    embed = tt.Tensor(data, tt.bfloat16).to(device)
    if embed.buffer_page_size() != 2*RANK:
        raise ValueError('invalid draft Markov embedding pitch')
    return embed


def embedding(g):
    """The [VOCAB, 256] BF16 Markov embedding on this graph's card."""
    if EMBED not in g.weights:
        g.weights[EMBED] = _embed(g.tt, g.device, g.dev.weight(EMBED))
    return g.weights[EMBED]


class Words:
    """A trace per shape behind the draft layers. Only a confirmed proposal runs it, never a launch that may be discarded."""
    def __init__(self, storage, edges, split, data=None):
        self.storage, self.edges, self.split = storage, edges, split
        self.commands = {}
        if data is None:
            data = split.away[EMBED] = storage.dev.weight(EMBED)
        for device, weights in zip(storage.dev.cards, storage.fixed, strict=True):
            weights[EMBED] = _embed(storage.dev.tt, device, data)

    def send(self, link):
        exchange(link, self.split.away)

    @classmethod
    def receive(cls, owner, edges, link):
        data = exchange(link)
        return cls(Storage(owner, link.rank, 1), edges, Split(owner, link.rank, data), data[EMBED].view('f').reshape(VOCAB, RANK))

    def build(self, count, depth, inputs=None, tokens=None):
        from .draft_graph import TOKEN_AT
        rows, order, edges = count*depth, [], self.edges
        cards = [Graph(self.storage, i, rows, order) for i in range(LAYOUT.cards)]
        here, owner = self.split.rank, LAYOUT.draft_rank
        dev = self.storage.dev.owner if here == owner else self.storage.dev
        if here != owner:
            inputs = [q.bf16(rows, K) for q in cards]
            tokens = [q.empty(count, 16) if count > 1 else q.empty(rows, 256) for q in cards]
        transfers = edges.begin(*cards)
        for q, x, token in zip(cards, inputs, tokens, strict=True):
            q.draft_box, q.draft_mid = dev.draft_l1[q.card]
            if count == 1:
                q.ctrl = token
            seed = token if count > 1 else Place.of(token, TOKEN_AT, 64, rows=1)
            for_send = [edges.direct.one(cards, (owner, q.card), (1-owner, q.card), t, t, key)
                        for t, key in ((x, 'draft.x'), (seed, 'draft.token'))]
            (edges.direct.send if here == owner else edges.direct.wait)(q, *for_send)
        edges.finish()
        scores = logits(cards, self.split, inputs)
        output = (chain(cards, edges, self.split, scores, TOKEN_AT) if count == 1 else
                  chains(cards, edges, self.split, scores, tokens, count, depth))
        cmd = self.commands[count, depth] = Commands(cards, order)
        cmd.transfers, cmd.output = transfers, output
        return output

    def recorded(self, count=1, depth=STEPS):
        return (count, depth) in self.commands and bool(self.commands[count, depth].segments)

    def submit(self, count=1, depth=STEPS):
        if (count, depth) not in self.commands:
            self.build(count, depth)
        cmd = self.commands[count, depth]
        if not cmd.segments:
            # The peer must not wait in v41_direct_wait during the first JIT of the three layers.
            self.storage.dev.tt.distributed_context_barrier()
        if cmd.submit():
            cmd.capture()
        return cmd.output

    def read(self, count=1, depth=STEPS):
        """On the host without draft layers, the local hub has the same output as the draft's hub."""
        dev = self.storage.dev
        return awaited(dev.tt, dev.cards[HUB], self.submit(count, depth)).to_numpy().reshape(count, -1).view('<i4')

    def close(self):
        for cmd in self.commands.values():
            cmd.close()
            for q in cmd.queues:
                q.close()
            cmd.order.clear()
        self.commands.clear()
        if self.split.rank == 0:
            self.storage.close()


def logits(cards, split, inputs):
    """[rows, columns] FP32 on each card. cards: its graph on every card, here and below. inputs: the BF16 rows there."""
    out = [q.alloc(q.batch, n, q.tt.float32) for q, n in zip(cards, split.columns, strict=True)]
    for q, x, n, pointer, y in zip(cards, inputs, split.columns, split.head, out, strict=True):
        jobs = parallel._jobs(q,(pointer,0,0))
        q.append(q.tt.generic_op, [x,y], descriptor(q.tt,q.device,(n,K,1,LINEAR),x,y,jobs,1,y,8,
                                                         bits=FORMATS['head'],for_draft=True))
    return out


def chain(cards, edges, split, logits, token_at):
    """The tokens of one block: a page of OUT_WORDS on the hub. token_at: byte of the token before it in the controls."""
    embeds = [embedding(q) for q in cards]
    ids = cards[HUB].empty(1, OUT_WORDS)
    for q in cards:
        _chain(q, edges, split, logits, embeds, q.ctrl, ids, STEPS, token_at=token_at)
    return ids


def chains(cards, edges, split, logits, tokens, k, d):
    """The d tokens of each of k blocks, whose rows are in the logits one after the other: [k, 16] on the hub, five IDs and then the best two scores of every step."""
    ids = cards[HUB].empty(k, 16)
    embeds = [embedding(q) for q in cards]
    for group in range(k):
        for q in cards:
            _chain(q, edges, split, logits, embeds, tokens[q.card], ids, d, group=group)
    return ids


def _scanners(tt, grid, count):
    """The first cores by rows that do not drive a link."""
    cores = [(x, y) for y in range(grid.y) for x in range(grid.x) if (x, y) not in SYNC_CORES][:count]
    if len(cores) < count:
        raise ValueError(f'need {count} cores to scan the logits, have {len(cores)}')
    runs = []
    for x, y in cores:
        if runs and runs[-1][3] == y and runs[-1][2] == x-1:
            runs[-1][2] = x
        else:
            runs.append([x, y, x, y])
    merged = []
    for x0, y0, x1, y1 in runs:
        if merged and merged[-1][0::2] == [x0, x1] and merged[-1][3] == y0-1:
            merged[-1][3] = y1
        else:
            merged.append([x0, y0, x1, y1])
    return tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(x0, y0), tt.CoreCoord(x1, y1)) for x0, y0, x1, y1 in merged])


def _choosers(q, edges, sem, access, pages):
    """The cores of a card that find the next token in what the scanners send: (core, sends to the other card?, arguments,
    defines). access: the common arguments of the accessors; pages: the addresses of what they read and write in DRAM."""
    tt, card = q.tt, q.card
    first, second = SYNC_CORES[card], SYNC_CORES[1-card]
    if LAYOUT.cards == 1:
        return [(first, 0, dict(runtime_args=tt.RuntimeArgs(), common_runtime_args=[*access, q.draft_box, q.draft_mid, *pages]),
                 [('MARKOV_SYNC_ALONE', '1'), ('MARKOV_CRA_BASE', str(len(access)))])]
    if tt.get_fabric_config(q.device) != tt.FabricConfig.FABRIC_2D or tt.get_tt_fabric_max_payload_size_bytes() < META:
        raise ValueError('the Markov chain needs both cards of the draft and the fabric')
    out = []
    for sends, sock, xy, link in ((1, edges.local[card, META][0], first, card), (0, edges.local[1-card, META][1], second, 1-card)):
        active = {(c.core_coord.x, c.core_coord.y): c for c in sock.get_active_cores()}
        if set(active) != {xy}:
            raise ValueError('expected 128B metadata socket cores (6,0) and (1,1)')
        end = active[xy]
        src, dst = tt.SocketEndpoint.SENDER, tt.SocketEndpoint.RECEIVER
        if not sends:
            src, dst = dst, src
        node = lambda who: sock.get_fabric_node_id(who, end.device_coord)
        args = list(tt.setup_fabric_connection(q.device, node(src), node(dst), link, sem, end.core_coord))
        if len(args) != 3:
            raise ValueError('expected TENSIX VC0 worker')
        rt = tt.RuntimeArgs()
        rt[xy[0]][xy[1]] = [sock.get_config_buffer_address(), *args, q.draft_box, q.draft_mid, *(second if sends else pages)]
        out.append((xy, sends, dict(runtime_args=rt, common_runtime_args=access), tt.get_fabric_kernel_defines(q.device, 'Mesh')))
    return out


def _chain(q, edges, split, logits, embeds, token, ids, steps, *, group=None, token_at=0):
    """One card's part of `steps` steps. group: of several blocks, this one."""
    tt, card = q.tt, q.card
    grid = q.device.compute_with_storage_grid_size()
    across = split.rank is not None
    windows = 1 if across else WINDOWS
    width, offset = split.columns[card], split.offsets[card]
    parts, rows = width//(640*windows), 0 if group is None else group*steps
    x, embed, multi = logits[card], embeds[card], group is not None
    scanners = _scanners(tt, grid, parts)
    access_obj = tt.TensorAccessorArgs(x)
    access_cta = list(access_obj.get_compile_time_args())
    access_cra = list(getattr(access_obj, 'get_common_runtime_args', lambda: [])())
    addresses = [t.buffer_address() for t in (x, embed, token)]
    cra_dm = [*access_cra, *addresses, split.markov[card], 0, *(ACROSS if across else SYNC_CORES[card]), q.draft_mid, q.draft_box]
    rt_empty = tt.RuntimeArgs()
    common = [*([('MARKOV_ROW_BASE', str(rows))] if rows else []), ('MARKOV_PERSISTENT_STEPS', str(steps))]
    defs = [('SAMPLE_WIDTH', str(width)), ('SAMPLE_PARTS', str(parts)), ('SAMPLE_OFFSET', str(offset)), ('MARKOV_FUSED_SYNC', '1'),
            ('MARKOV_FUSED_PROJ', '1'), ('MARKOV_TOP3', '1'), ('RAPIDTT_BFP_PHASE', '2'),
            ('MARKOV_COMMON_ARGS', '1'), ('MARKOV_CRA_BASE', str(len(access_cra))), *common]
    if multi:
        defs.append(('MARKOV_SYNC_MULTI', '1'))
    resident = steps > 1 or windows > 1
    if resident:
        defs.append(('MARKOV_RESIDENT', '1'))       # the weights of a core stay in L1 for the next step
    if windows > 1:
        defs.append(('MARKOV_WINDOWS', str(windows)))

    def kernel(name, cores, cfg, defines, **args):
        path, rev = _source(name)
        return tt.KernelDescriptor(kernel_source=path, core_ranges=cores, config=cfg, compiler_include_paths=[str(KERNELS)],
                                   defines=[('GRAPH_REV', rev), *defines], **args)

    kernels = [kernel('v41_draft_markov_io', scanners, tt.DataMovementConfigDescriptor(risc, noc), [('GRAPH_SIDE', str(side)), *defs],
                      compile_time_args=access_cta, runtime_args=rt_empty, common_runtime_args=cra_dm)
               for side, (risc, noc) in enumerate(((tt.DataMovementProcessor.RISCV_0, tt.NOC.NOC_0),
                                                   (tt.DataMovementProcessor.RISCV_1, tt.NOC.NOC_1)))]
    cfg = tt.ComputeConfigDescriptor(math_fidelity=tt.MathFidelity.HiFi2,
                                     fp32_dest_acc_en=True, math_approx_mode=False)
    unpack = tt.UnpackToDestMode
    cfg.unpack_to_dest_mode = [unpack.UnpackToDestFp32 if i in (2, 3) else unpack.Default for i in range(64)]
    kernels.append(kernel('v41_draft_markov_compute', scanners, cfg, defs,
                          compile_time_args=[], runtime_args=rt_empty, common_runtime_args=[]))
    u32 = tt.uint32
    row = tt.TileDescriptor(1, 32, False)
    weights = 160*windows if resident else 48
    cbs = [
        tt.CBDescriptor(8 * 64, scanners, [tt.CBFormatDescriptor(0, tt.bfloat16, 64, row)]),
        tt.CBDescriptor(weights * 576, scanners, [tt.CBFormatDescriptor(1, tt.bfloat4_b, 576),
                                                  tt.CBFormatDescriptor(4, tt.bfloat4_b, 576)]),
        tt.CBDescriptor(4096, scanners, [tt.CBFormatDescriptor(2, u32, 4096)]),
        tt.CBDescriptor(4096, scanners, [tt.CBFormatDescriptor(16, tt.float32, 128, row),
                                         tt.CBFormatDescriptor(3, u32, 4096)]),
        tt.CBDescriptor(4096, scanners, [tt.CBFormatDescriptor(17, u32, 4096)]),
        tt.CBDescriptor(64, scanners, [tt.CBFormatDescriptor(8, u32, 64)]),
    ]

    sem = tt.ProgramDescriptor()
    if across:
        direct = edges.direct
        way = Way((q.rank, card), (1-q.rank, card))
        xy = tt.CoreCoord(*ACROSS)
        tx = q.device.worker_core_from_logical_core(tt.CoreCoord(*SYNC_CORES[card]))
        core = tt.CoreRangeSet([tt.CoreRange(xy, xy)])
        rt = tt.RuntimeArgs()
        rt[xy.x][xy.y] = [*direct._connect(q, way, 0, sem, *ACROSS), *direct._route(way.receiver),
                          direct.address, q.draft_box, q.draft_mid, tx.x, tx.y]
        cfg = tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_0, tt.NOC.NOC_0)
        flags = [('MARKOV_SYNC_PARTS', str(parts)), *common, *tt.get_fabric_kernel_defines(q.device, 'Mesh')]
        kernels.append(kernel('v41_draft_markov_exchange', core, cfg, flags, runtime_args=rt))
        cbs.extend([direct._buffer(0, 64, 1, core), direct._buffer(1, 128, 1, core)])
    pages = [*addresses[1:], *([ids.buffer_address()] if card == HUB else [])]
    for xy, sends, args, way in _choosers(q, edges, sem, access_cra, pages):
        core = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(*xy), tt.CoreCoord(*xy))])
        sync = [('MARKOV_FUSED_SYNC', '1'), ('MARKOV_SYNC_TX', str(sends)), ('MARKOV_SYNC_CARD', str(card)),
                ('MARKOV_SYNC_PARTS', str(2 if across else parts*windows)), ('MARKOV_SCAN_ROWS', str((parts+12)//11)),
                ('MARKOV_SYNC_INLINE_PACK', str(int(not sends and card == HUB and not multi))),
                ('MARKOV_SYNC_LAST', '0'), ('MARKOV_SYNC_STEPS', str(steps)), ('MARKOV_SYNC_VOCAB', str(VOCAB)), *common, *way]
        if multi and not sends:
            sync.append(('MARKOV_SYNC_MULTI', '1'))
        if token_at and not sends:
            sync.append(('MARKOV_TOK_CTRL_OFF', str(token_at)))
        cfg = tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_0, tt.NOC.NOC_0)
        kernels.append(kernel('v41_draft_markov_choose', core, cfg, sync, compile_time_args=access_cta, **args))
        size = 256 if sends else 2048
        cbs.append(tt.CBDescriptor(size, core, [tt.CBFormatDescriptor(0, u32, size)]))
        if LAYOUT.cards > 1:
            cbs.append(tt.CBDescriptor(256, core, [tt.CBFormatDescriptor(1, u32, 128)]))       # headers of the fabric
    q.append(tt.generic_op, [x, embed, token, *([ids] if card == HUB else [])],
             tt.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sem.semaphores))
