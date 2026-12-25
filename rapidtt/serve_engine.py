"""Request loop of one engine rank behind the HTTP frontend (both ranks run this in lockstep).

* Prefix cache: the KV of the previous request stays on the cards. A new prompt reuses its longest common
  prefix with the resident tokens when the rewind is ring-safe (``prefix_cache``), otherwise it starts over.
  Prefill of the remainder uses ``Executor.prefill`` in the same pieces as a fresh prompt.
* Greedy requests run ``lookup.graph_greedy`` (DSpark; of a step only the IDs are read back).
  Sampled requests (temperature > 0, penalties, logprobs, ignore_eos...) run ``_decode_sampled``: the same
  DSpark proposals and verifier graph with full logits readback on rank 1, exact speculative sampling there
  (``host_sampler``) and the committed tokens sent to rank 0 in a decision frame.
* Cancellation: at every block (and prefill segment) boundary rank 1 polls its control FIFO and sends a
  decision frame; both ranks stop on the same block, retire the sequence and return to the READY barrier.
* Shutdown (an empty line at the READY barrier, or op ``shutdown``): ``serve_teardown`` step 1 (drain every card,
  SHUTDOWN digest both ways, drain); EOF on the request channel raises ``ChannelClosed`` instead (frontend gone:
  the error teardown, which never waits for the peer). Op ``ping``: one digest round trip over the engine link
  (idle probe of the fabric and of lockstep).
"""
from __future__ import annotations

import gc
import hashlib
import json
import sys
import time

import numpy as np

from .engine import Sequence
from .host_sampler import EOS, HostSampler, SamplingParams
from .link import HEARD, IDS, Link
from .lookup import HISTORY, graph_greedy
from .prefix_cache import REWIND_LIMIT, Resident
from .serve_teardown import Teardown
from .spec import LAYOUT
from .worker_proto import (AGREE, DECISION, PING, READY, SHUTDOWN, ControlSource, ProtocolError, check_id,
                           agreement, encode_request, event_line, pack_decision, read_request, shutdown_digest,
                           unpack_decision)

MODES = ('greedy', 'sample')
PROGRESS_EVERY = 8                                  # pieces of a prompt between two progress events
HEAD = LAYOUT.head_rank                             # samples, holds the request FIFO and decides; the others follow


class Driver:
    image_tokens = 0            # positions that an image can have. 0: requests with images are refused

    def __init__(self, model, link, *, requests=None, control=None, lookahead=None, chunk=16,
                 rewind_limit=REWIND_LIMIT, out=None, teardown=None):
        self.IDS = IDS
        self.model, self.link = model, link
        self.rank = link.rank
        self.requests = requests if requests is not None else link.source
        self.control = control if control is not None else ControlSource(None)
        # Of two ranks (serve_worker: requests on the link stream) rank 1 takes the requests from its FIFO and forwards
        # them to rank 0 (next_request).
        self.forward = (self.rank == HEAD and requests is None and isinstance(link, Link)
                        and getattr(self.control, 'fd', None) is not None)
        self.lookahead = model.draft_block if lookahead is None else lookahead
        self.chunk = chunk
        self.resident = Resident(rewind_limit)
        self.counter = 0
        self.out = out
        self.served = 0
        self.teardown = teardown if teardown is not None else Teardown(rank=self.rank)

    # ---- output -----------------------------------------------------------------------------------------------
    def emit(self, kind, **fields):
        print(event_line(kind, rank=self.rank, **fields), file=self.out or sys.stderr, flush=True)

    def emit1(self, kind, **fields):
        if self.rank == HEAD:
            self.emit(kind, **fields)

    def info(self):
        model = self.model
        return dict(context=model.slot_positions, micro=model.micro, dspark=bool(model.draft_block),
                    lookahead=self.lookahead, rewind_limit=self.resident.limit, warm=model.warm, image_tokens=self.image_tokens,
                    no_images=model.no_images, executor=f'{type(model).__module__}.{type(model).__qualname__}')

    # ---- lockstep helpers -------------------------------------------------------------------------------------
    def exchange(self, rid, keep=0, outs=(), stop=False):
        """Rank 1 decides (stop flag, committed tokens); rank 0 follows. One frame per boundary."""
        if self.rank == HEAD:
            stop = stop or self.control.should_stop(rid) or self.teardown.stop_requested
            self.link.send(self.IDS, DECISION, 16, pack_decision(stop, keep, outs, self.counter))
        else:
            stop, keep, outs = unpack_decision(self.link.recv(self.IDS, DECISION, 16, 64), self.counter)
        self.counter += 1
        return stop, keep, outs

    def resident_digest(self):
        """The KV state that the ranks compare before a request and at shutdown."""
        tokens = hashlib.sha256(np.asarray(self.resident.tokens, '<i4').tobytes()).hexdigest()
        return f'{tokens}:{self.resident.hw}'

    def agree(self, header, prompt, plan):
        self.link.agree(AGREE, agreement(header, prompt, self.resident_digest(), plan),
                        'ranks disagree on the request or the resident prefix')

    # ---- loop ----------------------------------------------------------------------------------------------
    def next_request(self):
        """The next request at the READY barrier: (header, ids, pixels), or None (an empty line: shutdown).

        With ``forward`` the frontend writes requests only into rank 1's FIFO: rank 1 waits there (EOF on its link
        input also ends the session) and writes the same request to rank 0 on the link stream before using it. So
        rank 0's input has one writer, and no frame of rank 1 can land in front of a request or inside it. Rank 0, and
        drivers with their own request streams, read them from there.

        Rank 1 goes on when rank 0 has said that it has the request. The way there leads over the machine of the frontend,
        and if that stands still, the cards of rank 1 would wait for those of rank 0: TT-Metal gives up after 15 s."""
        if not self.forward:
            req = read_request(self.requests, eof_ok=False)
            if req and req[0].pop('answer', False):
                self.link.pass_on(HEARD)
            return req
        header, *rest = req = self.control.next_request(watch=self.requests)
        self.link.pass_on(encode_request(dict(header, answer=True), *rest))
        self.link.heard()
        return req

    def serve_forever(self):
        td = self.teardown
        self.emit('ready', info=self.info())
        while True:
            td.check_stop()                       # a signal arrived during the last request
            print(READY, file=self.out or sys.stderr, flush=True)
            with td.waiting():
                req = self.next_request()
            if req is None:
                self.shutdown('line')
                return
            header, prompt, _ = req             # images are refused
            op = header.get('op')
            if op == 'shutdown':
                self.shutdown('op')
                return
            if op == 'ping':
                self.ping(header)
                continue
            if op == 'reset':
                self.resident.reset()
                self.emit1('reset')
                continue
            if op != 'generate':
                self.emit1('error', id=header.get('id'), fatal=False, message=f'unknown op {op!r}')
                continue
            self.generate(header, prompt)

    def shutdown(self, how):
        """serve_teardown step 1, on both ranks: nothing queued on any card, both ranks at the same frame position
        with the same request count and KV state, both link directions consumed."""
        td = self.teardown
        td.phase = 'shutdown'
        td.mark('shutdown', how=how, served=self.served)
        gc.collect()                              # device objects in cycles are freed while the mesh is open
        cards = self.model.drain()
        self.link.agree(SHUTDOWN, shutdown_digest(self.served, self.counter, self.resident_digest()),
                        'ranks disagree at shutdown (request count, decision counter or KV state)')
        self.model.drain()
        td.graceful = True
        td.mark('drained', cards=cards)

    def ping(self, header):
        """Idle probe: a digest round trip over the engine link (fabric alive, ranks in lockstep)."""
        started = time.monotonic()
        rid = header.get('id')
        body = json.dumps({'ping': rid, 'served': self.served, 'counter': self.counter}, sort_keys=True)
        self.link.agree(PING, hashlib.sha256(body.encode()).digest(), 'ranks disagree on the idle probe')
        self.emit1('pong', id=rid, ms=round(1000 * (time.monotonic() - started), 3), served=self.served)

    def _validate(self, header, prompt):
        rid = check_id(header.get('id'))
        count = header.get('max_tokens')
        if type(count) is not int or count < 1:
            raise ProtocolError('max_tokens must be a positive integer')
        if not prompt:
            raise ProtocolError('empty prompt')
        if header.get('images') and not self.image_tokens:
            raise ProtocolError(f'this engine takes no images: {self.model.no_images}')
        context = self.model.slot_positions
        if len(prompt) + count - 1 > context:
            raise ProtocolError(f'prompt ({len(prompt)}) + max_tokens ({count}) exceeds the {context} context')
        mode = header.get('mode', 'greedy')
        if mode not in MODES:
            raise ProtocolError(f'mode must be one of {MODES}')
        params = SamplingParams.from_wire(header.get('sampling') or ({'temperature': 0} if mode == 'greedy' else {}))
        if mode == 'greedy' and not params.device_greedy:
            raise ProtocolError('greedy mode requires unprocessed greedy sampling parameters')
        stop_ids = frozenset(params.stop_token_ids)
        return rid, count, mode, params, bool(header.get('cache', True)), stop_ids

    def generate(self, header, prompt):
        try:
            rid, count, mode, params, cache, stop_ids = self._validate(header, prompt)
        except (ProtocolError, ValueError) as exc:
            # Both ranks reject the identical bytes; nothing touched the engine.
            self.emit1('error', id=header.get('id'), fatal=False, message=str(exc))
            return
        plan = self.resident.plan(prompt, enabled=cache)
        self.agree(header, prompt, plan)
        cached, reason = plan
        model = self.model
        started = time.monotonic()
        seq = Sequence()
        model.reserve([seq])
        if cached:
            seq.tokens = list(self.resident.tokens[:cached])
        else:
            self.resident.reset()
        self.emit1('start', id=rid, cached=cached, prompt=len(prompt), reason=reason)
        stats = dict(produced=0, proposed=0, accepted=0, blocks=0, ttft=None)
        finish = 'error'
        try:
            if self._prefill(seq, prompt, cached, rid):
                finish = 'cancelled'
            else:
                stats['prefill_s'] = time.monotonic() - started
                if mode == 'greedy':
                    finish = self._decode_greedy(seq, prompt[-1], count, rid, stats, started, stop_ids)
                else:
                    finish = self._decode_sampled(seq, prompt, count, rid, params, stats, started)
        except BaseException as exc:
            self.emit('error', id=rid, fatal=True, message=f'{type(exc).__name__}: {exc}'[:2000])
            raise
        finally:
            self.resident.commit(seq.tokens)
            model.retire([seq])
            self.control.forget(rid)
            self.served += 1
        self.emit1('done', id=rid, finish=finish, n=stats['produced'], cached=cached, reason=reason,
                   prompt=len(prompt), prefill_s=round(stats.get('prefill_s', 0.0), 6),
                   ttft_s=None if stats['ttft'] is None else round(stats['ttft'], 6),
                   total_s=round(time.monotonic() - started, 6), resident=len(self.resident.tokens),
                   hw=self.resident.hw, proposed=stats['proposed'], accepted=stats['accepted'],
                   blocks=stats['blocks'])

    # ---- prefill ---------------------------------------------------------------------------------------------
    def _prefill(self, seq, prompt, pos, rid):
        """Positions [pos, len-1); the last prompt token is the first decode input (as in run.generate)."""
        model = self.model
        hi = len(prompt) - 1
        chunk = model.ngram_ahead or self.chunk
        segments = 0
        while pos < hi:
            # The same pieces as a fresh prompt, so a cached prompt runs the same Executor.prefill groups for
            # every full one.
            end = min(hi, (pos // chunk + 1) * chunk)
            model.prefetch([prompt], end, min(hi + 1, end + chunk))
            self.resident.wrote(pos, end - pos)
            model.prefill([seq], [prompt[pos:end]])
            pos = end
            segments += 1
            stop, _, _ = self.exchange(rid)
            if self.rank == HEAD and (segments % PROGRESS_EVERY == 0 or pos >= hi):
                self.emit('prefill', id=rid, done=pos, total=hi)
            if stop:
                return True
        return False

    # ---- decode ----------------------------------------------------------------------------------------------
    def _decode_greedy(self, seq, last, count, rid, stats, started, stop_ids):
        metrics = {}
        block = []
        finish = 'length'
        gen = graph_greedy(self.model, [seq], [last], count, self.lookahead, (), metrics, True)
        try:
            for _rows, tokens, _logits, _seconds in gen:
                block.extend(int(t) for t in tokens)
                if metrics.get('block_offset', 0) != metrics.get('block_emitted', 1) - 1:
                    continue
                if stats['ttft'] is None:
                    stats['ttft'] = time.monotonic() - started
                stats['blocks'] += 1
                proposed = int(metrics.get('proposed', 0) or 0)
                # The block wrote a row for each proposal, also for those that it did not keep.
                self.resident.wrote(len(seq.tokens) - metrics['block_emitted'], 1 + proposed)
                if proposed:
                    stats['proposed'] += proposed
                    stats['accepted'] += min(len(block) - 1, proposed)
                hit = next((i for i, t in enumerate(block) if t in stop_ids), None)
                if hit is not None:
                    # Rows after a stop token stay in the KV (the next prompt rewinds them); report only up to it.
                    block = block[:hit + 1]
                stats['produced'] += len(block)
                self.emit1('tok', id=rid, ids=block, t=round(float(metrics.get('block_seconds', 0.0)), 6),
                           p=proposed)
                eos = block[-1] == EOS
                stop, _, _ = self.exchange(rid, stop=hit is not None)
                block = []
                if eos:
                    return 'eos'
                if hit is not None:
                    return 'stop'
                if stop:
                    return 'cancelled'
        finally:
            gen.close()
        return finish

    def _decode_sampled(self, seq, prompt, count, rid, params, stats, started):
        model = self.model
        sampler = HostSampler(params, prompt) if self.rank == HEAD else None
        stop_ids = frozenset(params.stop_token_ids)
        last = prompt[-1]
        neural = bool(model.draft_block) and self.lookahead > 0
        next_draft = 1
        micro = model.micro
        while count > 0:
            begin = time.monotonic()
            start = len(seq.tokens)
            draft = []
            if neural and start >= next_draft and self.lookahead < min(count, micro):
                draft = model.draft_proposal(start, last, self.lookahead)
                if EOS in draft:
                    # As graph_greedy: never embed EOS; step singly through its predicted position.
                    next_draft = start + draft.index(EOS) + 1
                    draft = []
            chunk = [last, *draft]
            model.reserve([seq])
            keep, outs, lps, stop = 0, [], None, False
            self.resident.wrote(start, len(chunk))
            try:
                logits = model.run([seq], [chunk], True, full=True)
                if self.rank == HEAD:
                    outs, lps = sampler.speculate(np.asarray(logits), draft)
                    hit = next((i for i, t in enumerate(outs) if t in stop_ids), None)
                    if hit is not None:
                        outs = outs[:hit + 1]
                        if lps is not None:
                            lps = lps[:hit + 1]
                    stop, keep, outs = self.exchange(rid, len(outs), outs, stop=hit is not None)
                    stop = stop or hit is not None
                else:
                    stop, keep, outs = self.exchange(rid)
                if keep != len(outs) or not 1 <= keep <= len(chunk):
                    raise RuntimeError('invalid sampled block decision')
            finally:
                del seq.tokens[start + keep:]
            if stats['ttft'] is None:
                stats['ttft'] = time.monotonic() - started
            count -= keep
            last = outs[-1]
            stats['produced'] += keep
            stats['blocks'] += 1
            if draft:
                stats['proposed'] += len(draft)
                stats['accepted'] += min(keep - 1, len(draft))
            finished = (last == EOS and not params.ignore_eos)
            if (not stop and not finished and count and neural and len(seq.tokens) >= next_draft
                    and self.lookahead < min(count, micro)):
                model.draft_ahead(len(seq.tokens), seq.tokens[HISTORY] + [last])
            if self.rank == HEAD:
                fields = dict(id=rid, ids=outs, t=round(time.monotonic() - begin, 6), p=len(draft))
                if lps is not None:
                    fields['lp'] = [[t, round(lp, 6), [[i, round(v, 6)] for i, v in top]] for t, lp, top in lps]
                self.emit('tok', **fields)
            if outs[-1] in stop_ids:
                return 'stop'
            if finished:
                return 'eos'
            if stop:
                return 'cancelled'
        return 'length'
