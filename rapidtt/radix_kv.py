"""Rank-local, immutable KV prefixes. A node is a full page of 4K positions. Behind it there can be tails: copies of a sequence that
goes on for a part of the next page."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from hashlib import sha256

import numpy as np

from .paged_kv import PAGE_TOKENS
from .spec import STATE

BLOCK_TOKENS = PAGE_TOKENS
ROOT_HASH = bytes(32)


def hash_block(prev_hash: bytes, block_tokens) -> bytes:
    return sha256(prev_hash + np.asarray(block_tokens, '<i4').tobytes()).digest()


@dataclass(eq=False)
class RadixNode:
    block_hash: bytes
    parent: RadixNode | None
    depth: int
    phys_page: int | None
    children: dict[bytes, RadixNode] = field(default_factory=dict)
    snapshot: object | None = None
    snapshot_bytes: int = 0
    last_used: int = 0
    snapshot_used: int = 0
    tails: dict[bytes, Tail] = field(default_factory=dict)

    @property
    def n_tokens(self):
        return self.depth * BLOCK_TOKENS


@dataclass(eq=False)
class Tail:
    """What follows the pages of a node up to a position where a copy was made. The snapshot also has the page that is not full."""
    node: RadixNode
    tokens: np.ndarray
    snapshot: object
    snapshot_bytes: int


class RadixKVTree:
    """One pin per canonical page. A separate node-count LRU keeps both ranks in step."""

    def __init__(self, max_snapshots=256):
        if type(max_snapshots) is not int or max_snapshots < 0:
            raise ValueError('max_snapshots must be a nonnegative integer')
        self.max_snapshots = max_snapshots
        self.root = RadixNode(ROOT_HASH, None, 0, None)
        # Insertion order is topological, including after leaf eviction and re-insertion.
        self._nodes: dict[int, RadixNode] = {}
        self.snapshots: OrderedDict[bytes, RadixNode | Tail] = OrderedDict()     # by the hash of all tokens up to there
        self.hits = self.dedups = self.evictions = 0

    def _drop_snapshot(self, key):
        """key: of the snapshot of a node or of a tail."""
        owner = self.snapshots.pop(key, None)
        if isinstance(owner, Tail):
            del owner.node.tails[key]
        elif owner is not None:
            owner.snapshot = None
            owner.snapshot_bytes = 0
            owner.snapshot_used = 0

    def _drop_snapshots(self, node):
        for key in (node.block_hash, *node.tails):
            self._drop_snapshot(key)

    def _keep(self, key, owner):
        self.snapshots[key] = owner
        if len(self.snapshots) > self.max_snapshots:
            self._drop_snapshot(next(iter(self.snapshots)))

    def _store_snapshot(self, node, snapshot, tick):
        size = snapshot[2] if isinstance(snapshot, tuple) else len(snapshot)
        node.snapshot, node.snapshot_bytes = snapshot, size
        node.snapshot_used = tick
        self._keep(node.block_hash, node)

    def register_chain(self, tokens, phys_pages, *, paged_kv, capture_fn=None, tick=0,
                       hw=None, rewind_limit=STATE.rewind) -> int:
        """Pin newly completed blocks, retaining the original page on duplicate prefills."""
        count = len(tokens) // BLOCK_TOKENS
        pages = phys_pages[:count]
        if len(pages) < count or len(set(pages)) != count:
            raise ValueError('missing or duplicate physical pages for radix chain')
        for pg in pages:
            if (type(pg) is not int or not 0 <= pg < paged_kv.total_pages
                    or paged_kv.refcount[pg] < 1):
                raise ValueError('radix registration requires allocated pages')
        parent, added = self.root, 0
        for depth, pg in enumerate(pages, 1):
            end = depth * BLOCK_TOKENS
            key = hash_block(parent.block_hash, tokens[end - BLOCK_TOKENS:end])
            node = parent.children.get(key)
            if pg in self._nodes and self._nodes[pg] is not node:
                raise ValueError('a pinned page cannot hold a different KV prefix')
            if node is None:
                paged_kv.pin_page(pg)
                node = RadixNode(key, parent, depth, pg)
                parent.children[key] = self._nodes[pg] = node
                added += 1
            node.last_used = tick
            if (self.max_snapshots and node.snapshot is None and capture_fn is not None
                    and hw is not None and end <= hw <= end + rewind_limit):
                snapshot = capture_fn(end)
                if snapshot is not None:
                    self._store_snapshot(node, snapshot, tick)
            parent = node
        return added

    def _path(self, tokens):
        """The nodes of these tokens, from the root on. The last token never ends a block."""
        node = self.root
        yield node
        for end in range(BLOCK_TOKENS, len(tokens), BLOCK_TOKENS):
            node = node.children.get(hash_block(node.block_hash, tokens[end - BLOCK_TOKENS:end]))
            if node is None:
                return
            yield node

    def known(self, prompt):
        """How many tokens of a prompt have pages here, whether or not a copy makes them of use."""
        *_, node = self._path(prompt)
        return node.n_tokens

    def copied(self, tokens):
        """Whether there is a copy behind these tokens, which end in the middle of a page."""
        node = next((n for n in self._path([*tokens, 0]) if n.depth == len(tokens) // BLOCK_TOKENS), None)
        return node is not None and hash_block(node.block_hash, np.asarray(tokens[node.n_tokens:], '<i4')) in node.tails

    def add_tail(self, tokens, snapshot):
        """A copy of a slot behind these tokens, and of its page that is not full. Their full pages are registered."""
        node = next((n for n in self._path([*tokens, 0]) if n.depth == len(tokens) // BLOCK_TOKENS), None)
        if node is None or not self.max_snapshots:
            return
        rest = np.asarray(tokens[node.n_tokens:], '<i4')
        key = hash_block(node.block_hash, rest)
        if key not in self.snapshots:
            node.tails[key] = tail = Tail(node, rest, snapshot, snapshot[2])
            self._keep(key, tail)

    def match(self, prompt, *, live_match_fn=None, tick=0):
        """The deepest restorable prefix, leaving at least the logits row unfed: (its node, the pages, tokens, the slot that has it
        on the cards or None, the tail behind the node or None)."""
        pages = []
        best, n, src, tail = None, 0, None, None
        for node in self._path(prompt):
            end = node.n_tokens
            if node is not self.root:
                node.last_used = tick
                pages.append(node.phys_page)
                slot = live_match_fn(node) if live_match_fn is not None else None
                if type(slot) is not int or slot < 0:
                    slot = None
                if slot is not None or node.snapshot is not None:
                    best, n, src, tail = node, end, slot, None
            for t in node.tails.values():
                m = end + len(t.tokens)
                if n < m < len(prompt) and np.array_equal(t.tokens, prompt[end:m]):
                    best, n, src, tail = node, m, None, t
        if best is None:
            return None, [], 0, None, None
        self.hits += 1
        if tail is not None:
            self.snapshots.move_to_end(hash_block(best.block_hash, tail.tokens))
        elif src is None:
            best.snapshot_used = tick
            self.snapshots.move_to_end(best.block_hash)
        return best, pages[:best.depth], n, src, tail

    def contains_path(self, node, pages):
        """Revalidate an admission after reclaiming a destination slot."""
        if node is None or len(pages) != node.depth:
            return False
        for pg in reversed(pages):
            if self._nodes.get(pg) is not node:
                return False
            node = node.parent
        return node is self.root

    def _remove(self, node, paged_kv):
        del node.parent.children[node.block_hash]
        del self._nodes[node.phys_page]
        self._drop_snapshots(node)
        paged_kv.unpin_page(node.phys_page)

    def forget(self, tokens, paged_kv):
        """Nobody goes on from these tokens any more: without the tails on their way, and without all that begins with their first page."""
        tokens, gone = np.asarray(tokens, '<i4'), set()
        for key, tail in list(self.root.tails.items()):
            if np.array_equal(tail.tokens, tokens[:len(tail.tokens)]):
                self._drop_snapshot(key)
        first = self.root.children.get(hash_block(ROOT_HASH, tokens[:BLOCK_TOKENS]))
        for node in self._nodes.values():                       # a parent comes before its children
            if node is first or node.parent in gone:
                gone.add(node)
        for node in reversed([node for node in self._nodes.values() if node in gone]):
            self._remove(node, paged_kv)

    def evict_one_leaf(self, paged_kv) -> int | None:
        leaf = min((node for pg, node in self._nodes.items()
                    if not node.children and paged_kv.refcount[pg] == 1),
                   key=lambda node: node.last_used, default=None)
        if leaf is None:
            return None
        self._remove(leaf, paged_kv)
        self.evictions += 1
        return leaf.phys_page

    def evictable_count(self, paged_kv) -> int:
        """A referenced descendant prevents every ancestor from becoming an evictable leaf."""
        blocked = set()
        count = 0
        for pg, node in reversed(self._nodes.items()):
            if node in blocked or paged_kv.refcount[pg] != 1:
                blocked.add(node.parent)
            else:
                count += 1
        return count

    def clear(self, paged_kv):
        for node in reversed(list(self._nodes.values())):
            self._remove(node, paged_kv)
        self._drop_snapshots(self.root)

    def stats(self, paged_kv=None) -> dict:
        return dict(nodes=len(self._nodes), snapshots=len(self.snapshots),
                    snapshot_bytes=sum(n.snapshot_bytes for n in self.snapshots.values()),
                    hits=self.hits, dedups=self.dedups, evictions=self.evictions,
                    shared_pages=sum(paged_kv.refcount[pg] > 1 for pg in self._nodes) if paged_kv else 0)
