"""An accepted leaf of a tree (draft_tree.py) lies behind the chain. Its rows go to the place that it has in the text, and the panels of
keys with them are built again. The programs for it are recorded in warm(), if TT-NN can record, and close() releases them before the
graphs.
"""
from collections import deque

import numpy as np

from . import draft_tree
from ..kernel_files import KERNELS
from ..spec import HUB, LAYOUT, MODEL, STATE
from ..spec.state import PAGES, RING
from .graph import Graph, _source
from .kv_plan import PAGE_ROWS, plan
from .kv_slot import planes

FAST_RELOC = True
CARDS = range(LAYOUT.cards)


def _writable_host_pair(tt, shape, template=None):
    """Allocate a 2-slot reusable writable host_u32 tensor pair if TT-NN exposes shared memory, else None."""
    from .weight_stream import host_u32
    pair = []
    for _ in range(2):
        arr = np.zeros(shape, np.uint32) if template is None else template.copy()
        tensor = host_u32(tt, arr)
        if tensor is arr:
            return None
        view = tensor.to_numpy() if hasattr(tensor, 'to_numpy') else None
        if (view is None or not view.flags.writeable or not view.flags.c_contiguous
                or view.dtype != np.uint32 or view.shape != arr.shape
                or not np.shares_memory(view, tensor.to_numpy())):
            return None
        pair.append((view, tensor))
    return [pair, 0]


class Relocator:
    """Holds the engine's storage (and rank 1's draft storage), never the Executor.

    build() makes two host buffers for the arguments of every card, which take turns. There is one trace for each kind of
    move on a card, (card, fork_groups, tile_sources): two on rank 1 and four on rank 0. warm() records them, or the first
    use.
    """
    def __init__(self, storage, draft_storage=None):
        self.storage, self.draft_storage = storage, draft_storage
        self.forks = None       # [(card, group) -> (graph, descriptor tensor, template [2+n, 16], op, planes)]
        self.tiles = None       # [(source) -> (graph, op list)]
        self.fork_traces = {}   # legacy compat (empty when card_traces active)
        self.tile_traces = {}   # legacy compat
        self.card_traces = {}   # [(card, fkeys, tsources) -> (tt, device, trace_id)]
        self._fork_hosts = {}   # [(card, group) -> [((view, tensor), ...), idx]]
        self._tile_hosts = {}   # [source -> [((view, tensor), ...), idx]]
        self._fork_strides = {} # [(card, group) -> per-slot row stride]
        self.hold = deque(maxlen=64)
        self.count = 0

    def _planes(self, card):
        """{name: (buffer, slots)} of the planes to move on a card."""
        owners = [self.storage]
        if card == HUB and self.draft_storage is not None:
            owners.append(self.draft_storage)           # the draft renews the leaf's copy of its rings itself
        return {k: (v, int(getattr(st, 'slots', 1))) for st in owners for k, v in planes(st.pages[card]).items()}

    def build(self):
        if self.forks is not None:
            return
        if any(p.kind not in (PAGES, RING) for p in STATE):
            raise ValueError('a leaf moves by rows; the state has planes without a row per position')
        forks = {}
        for card in CARDS:
            pages = self._planes(card)
            for group, names in draft_tree.GROUPS.items():
                moved = sorted(k for k in names if k in pages)
                if not moved:
                    continue
                bufs = [pages[k][0] for k in moved]
                records = np.array([[b.buffer_address(), b.buffer_page_size(), 1, 1] for b in bufs], np.uint32)
                if (records[:, 1] > 4096).any() or len(records) > 62:
                    raise ValueError('tree relocation plane out of v41_fork range')
                g = Graph(self.storage, card, 1, [])
                desc = g.empty(2+len(records), 16)
                if FAST_RELOC and getattr(g.tt, '__name__', '') == 'ttnn':
                    tt = g.tt
                    n = len(records)
                    gx = min(n, 11)
                    gy = (n + gx - 1) // gx
                    cores = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(0, 0), tt.CoreCoord(gx - 1, gy - 1))])
                    access = tt.TensorAccessorArgs(desc)
                    access_cra = list(getattr(access, 'get_common_runtime_args', lambda: [])())
                    path, rev = _source('v41_draft_tree_move')
                    k = tt.KernelDescriptor(
                        kernel_source=path, core_ranges=cores,
                        compile_time_args=list(access.get_compile_time_args()),
                        runtime_args=tt.RuntimeArgs(),
                        common_runtime_args=[*access_cra, desc.buffer_address(), n, gx],
                        config=tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_0, tt.NOC.NOC_0),
                        compiler_include_paths=[str(KERNELS)],
                        defines=[('GRAPH_REV', rev), ('DRAFT_RELOC_CRA_BASE', str(len(access_cra)))])
                    cb = tt.CBDescriptor(4352, cores, [tt.CBFormatDescriptor(0, tt.uint32, 64)])
                    g.append(tt.generic_op, [desc, bufs[0]], tt.ProgramDescriptor(kernels=[k], cbs=[cb]))
                else:
                    g.op('v41_fork', [desc, bufs[0]], args=[len(records), 1], work=1, scratch=4352)
                template = np.zeros((2+len(records), 16), np.uint32)
                template[2:, :4] = records
                forks[card, group] = (g, desc, template, g.ops[-1], tuple(moved))
                strides = set()
                for buf, nslots in map(pages.get, moved):
                    strides.add(0 if nslots <= 1 else int(buf.shape[0]) // nslots)
                if len(strides) != 1:
                    raise ValueError(f'heterogeneous per-slot strides in relocation group {group}: {strides}')
                self._fork_strides[card, group] = next(iter(strides))
        tiles = {}
        pages = self.storage.pages[HUB]
        for source in MODEL.sources:
            keys, packed = pages.get(f'attn.keys.{source}'), pages.get(f'attn.tiles.{source}')
            if keys is None or packed is None:
                continue
            from .index_keys import append
            g = Graph(self.storage, HUB, 1, [])
            append(g, keys, packed, plan(source, 1).key_config)
            tiles[source] = (g, list(g.ops))
        self.forks, self.tiles = forks, tiles
        for key, (g, _, template, _, _) in forks.items():
            if hasattr(g.tt, 'begin_trace_capture'):
                slot = _writable_host_pair(g.tt, template.shape, template)
                if slot is not None:
                    self._fork_hosts[key] = slot
        for source, (g, _) in tiles.items():
            if hasattr(g.tt, 'begin_trace_capture'):
                slot = _writable_host_pair(g.tt, (1, 256))
                if slot is not None:
                    self._tile_hosts[source] = slot

    def planes(self):
        """{(card, group): plane names} of this rank (tests and the stats line)."""
        self.build()
        return {key: value[4] for key, value in self.forks.items()}

    def _upload(self, g, data, tensor):
        from .weight_stream import host_u32
        host = host_u32(g.tt, data)
        self.hold.append((data, host))
        g.tt.copy_host_to_device_tensor(host, tensor)

    def _upload_fork(self, key, src, dst):
        g, desc, template, _, _ = self.forks[key]
        slot = self._fork_hosts.get(key)
        if slot is not None:
            pair, idx = slot
            slot[1] = 1 - idx
            view, host = pair[idx]
            view[0, 0] = src
            view[0, 1] = dst
            g.tt.copy_host_to_device_tensor(host, desc)
        else:
            words = template.copy()
            words[0, 0] = src
            words[0, 1] = dst
            self._upload(g, words, desc)

    def _upload_tile(self, source, pos, slot=0):
        g, _ = self.tiles[source]
        slot_idx = self._tile_hosts.get(source)
        if slot_idx is not None:
            pair, idx = slot_idx
            slot_idx[1] = 1 - idx
            view, host = pair[idx]
            view[0, 0] = pos
            view[0, 1] = slot
            g.tt.copy_host_to_device_tensor(host, g.ctrl)
        else:
            ctrl = np.zeros((1, 256), np.uint32)
            ctrl[0, 0] = pos
            ctrl[0, 1] = slot
            self._upload(g, ctrl, g.ctrl)

    def _run_card_ops(self, card, fkeys, tsources):
        for group in fkeys:
            _, _, _, (fn, data, program), _ = self.forks[card, group]
            fn(data, program)
        for source in tsources:
            _, ops = self.tiles[source]
            for fn, data, program in ops:
                fn(data, program)

    def _capture_card(self, card, fkeys, tsources):
        sig = (card, fkeys, tsources)
        if sig in self.card_traces:
            return
        g = self.forks[card, fkeys[0]][0] if fkeys else self.tiles[tsources[0]][0]
        tt = g.tt
        if not hasattr(tt, 'begin_trace_capture'):
            return
        if hasattr(tt, 'synchronize_device'):
            tt.synchronize_device(g.device)
        tid = tt.begin_trace_capture(g.device)
        self._run_card_ops(card, fkeys, tsources)
        tt.end_trace_capture(g.device, tid)
        self.card_traces[sig] = (tt, g.device, tid)

    def __call__(self, s, l, slot=0):
        """Queue the relocation of one accepted leaf on both cards (non-blocking, in queue order)."""
        self.build()
        slot = int(slot)
        groups, refresh = draft_tree.relocation(s, l)
        # Upload all per-group descriptors and per-source controls first (all distinct device buffers).
        by_card_f = [[] for _ in CARDS]
        paged = getattr(self.storage, 'paged_kv', None)
        for src, dst, group in groups:
            rows = None if paged is None else PAGE_ROWS.get(group)
            if rows:
                # A speculative leaf and its accepted position may straddle a page.
                pages = paged.pages_of(slot)
                src = pages[src // rows] * rows + src % rows
                dst = pages[dst // rows] * rows + dst % rows
            for card in CARDS:
                key = card, group
                if key not in self.forks:
                    continue
                base = 0 if rows else slot * self._fork_strides[key]
                self._upload_fork(key, base + src, base + dst)
                by_card_f[card].append(group)
        tsources0 = []
        for source, pos in refresh:
            if source not in self.tiles:
                continue
            self._upload_tile(source, pos, slot=slot)
            tsources0.append(source)
        # Execute 1 combined trace per card (or compile eagerly + lazily capture once per signature).
        for card in CARDS:
            fkeys = tuple(by_card_f[card])
            tsources = tuple(tsources0) if card == HUB else ()
            if not fkeys and not tsources:
                continue
            sig = (card, fkeys, tsources)
            rec = self.card_traces.get(sig)
            if rec is not None:
                tt, dev, tid = rec
                tt.execute_trace(dev, tid, blocking=False)
            else:
                self._run_card_ops(card, fkeys, tsources)
                self._capture_card(card, fkeys, tsources)
        self.count += 1

    def warm(self):
        """Compile every program once and capture combined per-card parity traces. A sequence may be in slot 0 by now, and its state must stay as it is: a row goes onto itself, and the
        programs for the panels get a position behind the end, for which they write nothing. For another one they would take the keys from the ring, which has only the newest."""
        self.build()
        if self.card_traces:
            return
        devs = {}
        for key, (g, _, _, (fn, data, program), _) in self.forks.items():
            self._upload_fork(key, 0, 0)
            fn(data, program)
            devs[id(g.device)] = (g.tt, g.device)
        for source, (g, ops) in self.tiles.items():
            self._upload_tile(source, MODEL.context)
            for fn, data, program in ops:
                fn(data, program)
            devs[id(g.device)] = (g.tt, g.device)
        for tt, dev in devs.values():
            if hasattr(tt, 'synchronize_device'):
                tt.synchronize_device(dev)
        # Capture 1 combined trace per distinct (card, fkeys, tsources) across odd (3->1) and even (4->2) parities.
        for l in range(1, draft_tree.PAIR+1):
            groups, refresh = draft_tree.relocation(l+draft_tree.PAIR, l)
            for card in CARDS:
                fkeys = tuple(group for _, _, group in groups if (card, group) in self.forks)
                tsources = tuple(src for src, _ in refresh if card == HUB and src in self.tiles)
                if fkeys or tsources:
                    self._capture_card(card, fkeys, tsources)

    def close(self):
        """Release captured traces, then drop the relocation programs, descriptors and staged host words."""
        for tt, dev, tid in list(self.card_traces.values()):
            if hasattr(tt, 'release_trace'):
                tt.release_trace(dev, tid)
        self.card_traces.clear()
        if self.forks is not None:
            for key, tid in list(self.fork_traces.items()):
                item = self.forks.get(key)
                if item is not None and hasattr(item[0].tt, 'release_trace'):
                    item[0].tt.release_trace(item[0].device, tid)
            for item in list(self.forks.values()):
                item[0].close()
        if self.tiles is not None:
            for source, tid in list(self.tile_traces.items()):
                item = self.tiles.get(source)
                if item is not None and hasattr(item[0].tt, 'release_trace'):
                    item[0].tt.release_trace(item[0].device, tid)
            for g, _ in list(self.tiles.values()):
                g.close()
        self.fork_traces.clear()
        self.tile_traces.clear()
        self._fork_hosts.clear()
        self._tile_hosts.clear()
        self._fork_strides.clear()
        self.forks = self.tiles = None
        self.hold.clear()
        self.storage = self.draft_storage = None
