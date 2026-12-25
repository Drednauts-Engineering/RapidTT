"""The Blackhole cards of a rank: opened as a mesh, driven one by one, closed in order."""
import os
import sys

from .. import ports
from ..aside import close_all
from ..ops import weight
from ..spec import LAYOUT

# Worker L1 beside TT-Metal's own memory map and its ring of kernel configurations of 70,688 B.
WORKER_L1 = 1536*1024 - 41888 - 70688
# What the ring gets on top. The chunked prefill has its FIFOs in the same L1. Its compact gamma image (l1_gammas) reclaims
# 3,584 B on card 0, so one page of 4 KiB leaves the 128 KiB RX and CB guards as they are.
KERNEL_RING, HEADS_KERNEL_RING = 20480, 4096


def close_submeshes(tt, mesh, subs=()):
    """TT-Metal closes the physical devices - dispatch teardown and the fabric routers' termination - only when the LAST
    MeshDevice holding them, parent or submesh, is closed or destroyed. Closing the parent alone leaves that to the per-card
    submesh handles (Resident's host_pages.device holds one too), i.e. to Python object lifetimes, and one handle that
    survives until the interpreter exits leaves the routers of all four cards running until a reset. Close every submesh
    explicitly, each once, right after the parent; a failing close never skips the others and never raises here.
    tools and gates look for the line that this prints."""
    live = list(subs)
    get = getattr(mesh, 'get_submeshes', None)
    if callable(get):
        try:
            for extra in get():
                if not any(extra is known for known in live):
                    live.append(extra)
        except Exception:                         # noqa: BLE001 - the captured cards are still closed
            pass
    errors = []
    for handle in live:
        try:
            tt.close_mesh_device(handle)
        except Exception as exc:                  # noqa: BLE001 - close the others, then report
            errors.append(f'{type(exc).__name__}: {exc}'[:200])
    print(f'blackhole devices-closed submeshes={len(live)-len(errors)} errors={len(errors)}'
          + (f' {errors}' if errors else ''), file=sys.stderr, flush=True)


class Blackhole:
    """chunked: these cards also read prompts in chunks, which needs L1, weight images and room of its own."""
    def __init__(self, store, trace_bytes=0, chunked=False):
        self.store, self.chunked = store, chunked
        os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "30")
        import ttnn as tt
        self.tt = tt
        self.mesh = tt.open_mesh_device(mesh_shape=tt.MeshShape(1, LAYOUT.cards), trace_region_size=trace_bytes,
                                        worker_l1_size=WORKER_L1 - (HEADS_KERNEL_RING if chunked else KERNEL_RING))
        try:
            self.cards = self.mesh.create_submeshes(tt.MeshShape(1, 1))
            ports.alike(tt, [chip for card in self.cards for chip in card.get_device_ids()])
            # Before fabric, preload or any trace: see weight_stream.allocate_expert_mailbox.
            from .direct_wire import Board
            from .weight_stream import allocate_expert_mailbox
            self.expert_mailboxes = [allocate_expert_mailbox(tt, c) for c in self.cards]
            self.boards = [Board.make(tt, c) for c in self.cards] if LAYOUT.shards > 1 else []
        except BaseException:           # the caller gets no object that it could close
            self._close_mesh()
            raise
        self.constants = {}

    def close(self, meet):
        """meet: waits for the other host, called when the mesh is next."""
        try:
            meet()
        finally:
            self.constants.clear()
            self.expert_mailboxes, self.boards = [], []
            subs = list(self.cards)
            self.cards.clear()
            self._close_mesh(subs)

    def _close_mesh(self, subs=()):
        try:
            close_all()
        finally:
            try:
                self.tt.close_mesh_device(self.mesh)
            finally:
                close_submeshes(self.tt, self.mesh, subs)

    def weight(self, name, index=None):
        """A row of a weight in FP32, or a whole small one (a scale, bias, sink or norm), which stays in memory."""
        if index is not None:
            return weight(self.store, name, index)
        if name not in self.constants:
            value = weight(self.store, name)
            value.flags.writeable = False
            self.constants[name] = value
        return self.constants[name]
