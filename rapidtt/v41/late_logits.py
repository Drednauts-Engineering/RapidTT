"""Rank 1 reads the logits of a drafted block (--verify-logits) while the next block runs.

To read the FP32 logits of six rows (3.1 MB) and check them (finite, argmax == the graph IDs) takes 0.4 ms, and the next
draft need not wait for that. So a step only holds its logits tensors, and the draft is queued right after the IDs. The
read is queued (non-blocking) by the next block's Executor.run, right after rank 1's HELLO-42 send and before its
HELLO-42 receive and traces: there the queue of rank 1's first card is idle, between the exchange of the proposals and
rank 0's staging (the messages of the link share that queue, so rank 1's HELLO is sent first and rank 0 never waits for
the read), and no later command can overwrite those logits first. The check runs while the next block executes.
graph_greedy emits a deferred block after the next block's IDs (Verify.take raises FloatingPointError on a bad block,
before any of its outputs).
"""
import numpy as np


class Ticket:
    """One verify step's logits: held (tensors), queued (host copies + event) or resolved (array or error).

    A group whose head left its logits in pieces on the cards (headfirst.Pieces: rank 0's pair and the first card's own
    quarter on the first card, the last quarter on the second one) is read piece by piece, on both cards' queues, and joined
    on the host in the order of the vocabulary, as v41_columns_join joins them."""
    __slots__ = ('groups', 'ids', 'tt', 'device', 'hosts', 'event', 'logits', 'error', 'pieces')

    def __init__(self, groups, ids):
        self.pieces = [getattr(g, 'logit_pieces', None) for g in groups]
        self.groups = [g.logits if p is None else [(q, t) for q, t, *_ in p.parts] for g, p in zip(groups, self.pieces)]
        self.ids = np.array(ids, copy=True)
        first = groups[0].g
        self.tt, self.device = first.tt, first.device
        self.hosts = self.event = self.logits = self.error = None

    @property
    def resolved(self):
        return self.logits is not None or self.error is not None


class Verify:
    """Tickets in step order: at most one resolved ticket waits for graph_greedy while the next step holds its own."""

    def __init__(self):
        self.tickets = []
        self.spare = {}           # (rows, VOCAB) -> two host tensors used alternately (to_numpy borrows them)
        self.flip = {}
        self.reads = 0

    def hold(self, groups, ids):
        if any(not t.resolved and t.hosts is None for t in self.tickets) or len(self.tickets) > 1:
            raise RuntimeError('previous deferred verify was neither read nor taken')
        ticket = Ticket(groups, ids)
        self.tickets.append(ticket)
        return ticket

    @staticmethod
    def is_ticket(value):
        return isinstance(value, Ticket)

    def _host(self, tt, shape, words=False):
        key = shape, words
        pair = self.spare.get(key)
        if pair is None:
            dtype, kind = (np.uint32, tt.uint32) if words else (np.float32, tt.float32)
            pair = self.spare[key] = [tt.Tensor(np.empty(shape, dtype), kind) for _ in range(2)]
        self.flip[key] = flip = 1 - self.flip.get(key, 1)
        return pair[flip]

    def _enqueue(self, t):
        tt = t.tt
        try:
            hosts, devices = [], []
            for src in t.groups:
                if isinstance(src, list):
                    # head-first pieces: each on its own card's queue (r1c0 first, then r1c1)
                    part = []
                    for q, piece in src:
                        host = self._host(tt, tuple(piece.shape), words=piece.dtype != tt.float32)
                        tt.copy_device_to_host_tensor(piece, host, blocking=False)
                        part.append(host)
                        if all(q.device is not d for d in devices):
                            devices.append(q.device)
                    hosts.append(part)
                    continue
                host = self._host(tt, tuple(src.shape))
                tt.copy_device_to_host_tensor(src, host, blocking=False)
                hosts.append(host)
                if all(t.device is not d for d in devices):
                    devices.append(t.device)
            t.hosts = hosts
            t.event = [tt.record_event(d) for d in devices]
            self.reads += 1
        except BaseException as exc:
            t.error, t.groups = exc, None

    def enqueue(self):
        """Queue every held step's logits reads (no wait). graph_greedy calls it right after the next proposal's
        read, so on r1c0 the order is draft -> proposal read -> logits read -> the next block's writes and traces."""
        for t in self.tickets:
            if t.hosts is None and not t.resolved:
                self._enqueue(t)

    def resolve(self, late=False):
        """Wait for every queued read and check it, as Step.execute does. Never raises: take() does.
        A read still unqueued is an error unless late (no verify step was queued after it: take() at the end)."""
        for t in self.tickets:
            if t.resolved:
                continue
            if t.hosts is None:
                if not late:
                    # A later step may already overwrite the same logits buffer: never read it now.
                    t.error, t.groups = RuntimeError('deferred verify read was not queued in time'), None
                    continue
                self._enqueue(t)
                if t.error is not None:
                    continue
            try:
                for event in t.event:
                    t.tt.event_synchronize(event)
                # to_numpy() is borrowed until its host tensor is reused: keep an owned copy.
                rows = [np.array(h.to_numpy(), copy=True) if pieces is None else
                        pieces.join([np.array(x.to_numpy(), copy=True) for x in h])
                        for h, pieces in zip(t.hosts, t.pieces)]
                logits = rows[0] if len(rows) == 1 else np.concatenate(rows)
                if not np.isfinite(logits).all() or not np.array_equal(t.ids, logits.argmax(axis=-1)):
                    raise FloatingPointError('graph argmax mismatch')
                t.logits = logits
            except BaseException as exc:
                t.error = exc
            finally:
                t.groups = t.hosts = t.event = None

    def take(self, ticket):
        """The checked logits of the oldest ticket (read and checked first when still pending)."""
        if not self.tickets or ticket is not self.tickets[0]:
            raise RuntimeError('deferred verify out of order')
        if not ticket.resolved:
            if len(self.tickets) > 1 and ticket.hosts is None:
                ticket.error, ticket.groups = RuntimeError('deferred verify read was not queued in time'), None
            else:
                rest, self.tickets = self.tickets[1:], [ticket]
                self.resolve(late=True)
                self.tickets += rest
        self.tickets.pop(0)
        if ticket.error is not None:
            raise ticket.error
        return ticket.logits

    def drop(self):
        """Release tickets that will never be emitted (request end after an error)."""
        tickets, self.tickets = self.tickets, []
        for t in tickets:
            if t.event is not None:
                try:
                    for event in t.event:
                        t.tt.event_synchronize(event)      # never free a host tensor under a queued read
                except BaseException:
                    pass
            t.groups = t.hosts = t.event = None
