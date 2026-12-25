"""Can multicasts without path reservation (kernels/mcast.hpp) block each other for good? Model of the Blackhole NoC.

    flow = (noc, sender, rectangle[, vc[, bytes]])     logical coordinates, rectangle = (x0, y0, x1, y1)
    check([flow, ...]) -> None                         they may be in flight together, any number of times, in any order
                          [(flow, resource), ...]      possible deadlock: a circle, each flow waits at the resource for the next flow

A multicast runs along a tree (tt-isa-documentation, Diagrams/Src/NoC.py, plot_broadcast_path): along the sender's row to the first
column of the rectangle, if the sender's column is outside of it; down through all rows; in each row to the right until all columns are
covered. NoC 1 runs left and up. Every link and every receiver on the way is a resource, one per virtual channel. The channel includes
the dateline bit, which changes when the packet crosses the edge of the chip.

Two packets get their order where they meet: at a resource that both need, but reach over different links. If they reach it over the
same link, one is behind the other already, and that order holds for everything they share from there on. A packet that does not fit
into a router buffer keeps each output it has got until its tail has passed, and it gets them in no fixed order. So it can be first at
one meeting point and wait at another one.

  own row        A packet on the ring needs the next link and the receiver, the packet of the core there needs only the link.
  (safe)         One meeting point: whoever is first there is first everywhere.
  next row       Both need the link and the receiver. Two meeting points: each packet can get one of them and wait for the other.
  rows, columns  A row and a column meet in one receiver, but two rows and two columns close a circle over four receivers.

A packet that fits into a router buffer, like a flag, keeps no output while it waits. It only stops the packets behind it, that is, those
that it met on the way to the place where it waits.

In a deadlock these waits form a circle. check() drops every wait for a packet that has nothing to wait for itself. If no wait is left, all
packets arrive, whatever the packet and buffer sizes are: a proof within this model. If some are left, they contain a circle, which is
nearly always a deadlock that can happen.
"""
from collections import defaultdict
from itertools import permutations
from typing import NamedTuple

WIDTH, HEIGHT = 17, 12                                       # routers
COLUMNS = (1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16)  # Tensix columns in the order of logical x; fused-off ones drop out
TOP = 2                                                      # router row of logical y = 0
FITS = 256                                                   # bytes that fit into a router buffer (measured: rows and columns, 512 hangs)


class Flow(NamedTuple):
    noc: int
    sender: tuple
    rect: tuple
    vc: int = 4
    size: int = 8192


def tree(flow, columns=COLUMNS):
    """{resource: the resource before it on the way}, for the first ones the sender. Resource = (noc, vc, X | Y | L, x, y, dateline bit):
    the link to the right / down (NoC 1: left / up) of router (x, y), or its receiver."""
    noc, (sx, sy), (x0, y0, x1, y1), vc, _ = Flow(*flow)
    step = -1 if noc else 1

    def span(a, b, n):
        return {(a+step*i) % n for i in range((step*(b-a)) % n + 1)}
    xs = span(*(columns[x] for x in ((x1, x0) if noc else (x0, x1))), WIDTH)
    ys = span(*(TOP+y for y in ((y1, y0) if noc else (y0, y1))), HEIGHT)
    out = {}

    def need(kind, at, before):
        resource = (noc, vc, kind, *at)
        assert resource not in out, (flow, resource)
        out[resource] = before
        return resource

    def hop(kind, at, before):
        x, y, bit = at
        v, n = (x, WIDTH) if kind == 'X' else (y, HEIGHT)
        bit ^= v == (0 if noc else n-1)
        link = need(kind, (x, y, bit), before)
        return ((v+step) % n, y, bit) if kind == 'X' else (x, (v+step) % n, bit), link

    sender = (noc, sx, sy)
    trunk = (columns[sx], TOP+sy, 0), sender
    while trunk[0][0] not in xs:
        trunk = hop('X', *trunk)
    while ys:
        if trunk[0][1] in ys:
            ys.remove(trunk[0][1])
            branch, left = trunk, set(xs)
            while True:
                (x, y, bit), before = branch
                if x in left and x in columns and (x, y) != (columns[sx], TOP+sy):
                    need('L', (x, y, bit), before)
                left.discard(x)
                if not left:
                    break
                branch = hop('X', *branch)
        if ys:
            trunk = hop('Y', *trunk)
    return out


def meetings(a, b):
    """Where packets on the trees a and b get their order: resources, or the queue of their common sender."""
    return {r if a[r] != b[r] else a[r] for r in a.keys() & b.keys() if a[r] != b[r] or a[r] not in a}


def on_the_way(tree, r, s):
    """Does the packet pass r before it gets to s?"""
    while s in tree:
        s = tree[s]
        if s == r:
            return True
    return False


def check(flows, columns=COLUMNS):
    # Packets on the same way keep one order everywhere: they count as one flow, of the largest size.
    flows = list({f[:4]: f for f in sorted((Flow(*f) for f in flows), key=lambda f: f.size)}.values())
    trees = [tree(f, columns) for f in flows]
    met = defaultdict(list)
    for a, b in permutations(range(len(flows)), 2):
        met[a] += [(b, r) for r in meetings(trees[a], trees[b])]
    waits = {(a, b, r) for a in met for b, r in met[a]}         # a waits for b, which was first at r

    def after(wait):
        """What the packet ahead can be waiting for."""
        _, b, r = wait
        return [w for c, s in met[b] if s != r and (w := (b, c, s)) in waits
                and (flows[b].size > FITS or on_the_way(trees[b], r, s))]
    while ends := {w for w in waits if not after(w)}:
        waits -= ends
    if not waits:
        return None
    w, seen = min(waits, key=repr), set()
    while w not in seen:                                        # follow the waits into a circle, then find the shortest one from there
        seen.add(w)
        w = after(w)[0]
    before = {}
    for v in (queue := [w]):
        for n in after(v):
            if n not in before:
                before[n] = v
                queue.append(n)
        if w in before:
            break
    circle = [w]
    while before[circle[-1]] != w:
        circle.append(before[circle[-1]])
    return [(flows[a], r) for a, _, r in reversed(circle)]
