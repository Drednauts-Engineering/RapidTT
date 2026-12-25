"""A small Prometheus text-format registry (no client library in the RapidTT runtime)."""
from __future__ import annotations

import bisect
import math
import threading


def _labels(names, values):
    if not names:
        return ''
    body = ','.join(f'{n}="{_escape(str(v))}"' for n, v in zip(names, values))
    return '{' + body + '}'


def _escape(s):
    return s.replace('\\', '\\\\').replace('\n', '\\n').replace('"', '\\"')


def _fmt(v):
    if v == math.inf:
        return '+Inf'
    if isinstance(v, float) and v.is_integer() and abs(v) < 1e15:
        return repr(v)
    return repr(v)


class _Metric:
    kind = 'untyped'

    def __init__(self, name, help, labels=()):
        self.name, self.help, self.label_names = name, help, tuple(labels)
        self.lock = threading.Lock()
        self.values = {}

    def header(self):
        return [f'# HELP {self.name} {self.help}', f'# TYPE {self.name} {self.kind}']


class Counter(_Metric):
    kind = 'counter'

    def inc(self, amount=1.0, *labels):
        if amount < 0:
            raise ValueError('counters only increase')
        with self.lock:
            self.values[labels] = self.values.get(labels, 0.0) + amount

    def get(self, *labels):
        return self.values.get(labels, 0.0)

    def render(self):
        lines = self.header()
        with self.lock:
            items = sorted(self.values.items()) or ([((), 0.0)] if not self.label_names else [])
        for labels, v in items:
            lines.append(f'{self.name}{_labels(self.label_names, labels)} {_fmt(float(v))}')
        return lines


class Gauge(_Metric):
    kind = 'gauge'

    def set(self, value, *labels):
        with self.lock:
            self.values[labels] = float(value)

    def render(self):
        lines = self.header()
        with self.lock:
            items = sorted(self.values.items()) or ([((), 0.0)] if not self.label_names else [])
        for labels, v in items:
            lines.append(f'{self.name}{_labels(self.label_names, labels)} {_fmt(float(v))}')
        return lines


class Histogram(_Metric):
    kind = 'histogram'

    def __init__(self, name, help, buckets, labels=()):
        super().__init__(name, help, labels)
        self.buckets = tuple(sorted(buckets)) + (math.inf,)

    def observe(self, value, *labels):
        with self.lock:
            counts, total = self.values.get(labels, ([0] * len(self.buckets), [0.0, 0]))
            counts = list(counts)
            counts[bisect.bisect_left(self.buckets, value)] += 1
            self.values[labels] = (counts, [total[0] + value, total[1] + 1])

    def render(self):
        lines = self.header()
        with self.lock:
            items = sorted(self.values.items())
            if not items and not self.label_names:
                items = [((), ([0] * len(self.buckets), [0.0, 0]))]
        for labels, (counts, (total, n)) in items:
            acc = 0
            for b, c in zip(self.buckets, counts):
                acc += c
                le = '+Inf' if b == math.inf else repr(float(b))
                lines.append(f'{self.name}_bucket{_labels(self.label_names + ("le",), labels + (le,))} {acc}')
            lines.append(f'{self.name}_sum{_labels(self.label_names, labels)} {repr(float(total))}')
            lines.append(f'{self.name}_count{_labels(self.label_names, labels)} {n}')
        return lines


LATENCY = (0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0, 20.0,
           40.0, 80.0, 160.0, 320.0, 640.0, 1280.0, 2560.0)
TPOT = (0.001, 0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3,
        0.4, 0.5, 0.75, 1.0, 2.5)
TOKENS = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000, 500000,
          1000000)


class Metrics:
    P = 'rapidtt:'

    def __init__(self):
        p = self.P
        self.running = Gauge(p + 'num_requests_running', 'Requests on the engine (0 or 1: one 1M sequence).')
        self.waiting = Gauge(p + 'num_requests_waiting', 'Requests queued for the engine.')
        self.ready = Gauge(p + 'engine_ready', '1 once both ranks are warm and accepting requests.')
        self.healthy = Gauge(p + 'engine_healthy', '0 after an engine rank exited or failed.')
        self.resident = Gauge(p + 'kv_resident_tokens', 'Tokens whose KV stays on the cards for prefix reuse.')
        self.prompt_tokens = Counter(p + 'prompt_tokens_total', 'Prompt tokens of finished requests.')
        self.generation_tokens = Counter(p + 'generation_tokens_total', 'Generated tokens of finished requests.')
        self.cache_queries = Counter(p + 'prefix_cache_queries_total', 'Prompt tokens looked up in the prefix cache.')
        self.cache_hits = Counter(p + 'prefix_cache_hit_tokens_total', 'Prompt tokens served from the resident KV.')
        self.cache_requests = Counter(p + 'prefix_cache_requests_total', 'Prefix decisions per request.',
                                      ('result',))
        self.ttft = Histogram(p + 'time_to_first_token_seconds', 'Time from arrival to the first token.', LATENCY)
        self.tpot = Histogram(p + 'time_per_output_token_seconds', 'Mean inter-token time of a request.', TPOT)
        self.e2e = Histogram(p + 'e2e_request_latency_seconds', 'Arrival to completion.', LATENCY)
        self.queue_time = Histogram(p + 'request_queue_time_seconds', 'Arrival to engine start.', LATENCY)
        self.prefill_time = Histogram(p + 'request_prefill_time_seconds', 'Engine prefill time.', LATENCY)
        self.req_prompt = Histogram(p + 'request_prompt_tokens', 'Prompt length per request.', TOKENS)
        self.req_gen = Histogram(p + 'request_generation_tokens', 'Generated tokens per request.', TOKENS)
        self.success = Counter(p + 'request_success_total', 'Finished requests by reason.', ('finished_reason',))
        self.failures = Counter(p + 'request_failure_total', 'Failed or rejected requests by reason.', ('reason',))
        self.proposed = Counter(p + 'spec_draft_proposed_tokens_total', 'DSpark draft tokens verified.')
        self.accepted = Counter(p + 'spec_draft_accepted_tokens_total', 'DSpark draft tokens accepted.')
        self.accept_rate = Gauge(p + 'spec_draft_accept_rate', 'Accepted / proposed DSpark tokens (cumulative).')
        self.tokens_per_block = Gauge(p + 'spec_tokens_per_verify_step', 'Committed tokens per verifier step '
                                      '(cumulative mean).')
        self.blocks = Counter(p + 'spec_verify_steps_total', 'Verifier steps (blocks) executed.')
        self.http = Counter(p + 'http_requests_total', 'HTTP requests by route and status.', ('route', 'status'))
        self.probes = Counter(p + 'engine_probes_total', 'Idle engine probes (rank-to-rank round trips) by result.',
                              ('result',))
        self.probe_seconds = Gauge(p + 'engine_probe_seconds', 'Duration of the last successful idle engine probe.')
        self.guard = Counter(p + 'thinking_guard_total', 'Thinking guards that fired, by reason (budget, loop, '
                             'loop_content).', ('reason',))
        self.connections = Gauge(p + 'http_open_connections', 'Open client connections.')
        self.all = [self.running, self.waiting, self.ready, self.healthy, self.resident, self.prompt_tokens,
                    self.generation_tokens, self.cache_queries, self.cache_hits, self.cache_requests, self.ttft,
                    self.tpot, self.e2e, self.queue_time, self.prefill_time, self.req_prompt, self.req_gen,
                    self.success, self.failures, self.proposed, self.accepted, self.accept_rate,
                    self.tokens_per_block, self.blocks, self.http, self.probes, self.probe_seconds,
                    self.guard, self.connections]

    def spec(self, proposed, accepted, produced=0, blocks=0):
        if proposed:
            self.proposed.inc(proposed)
            self.accepted.inc(accepted)
        if blocks:
            self.blocks.inc(blocks)
        total = self.proposed.get()
        if total:
            self.accept_rate.set(self.accepted.get() / total)
        if blocks:
            self.generation_blocks_tokens = getattr(self, 'generation_blocks_tokens', 0) + produced
            self.tokens_per_block.set(self.generation_blocks_tokens / max(1.0, self.blocks.get()))

    def render(self) -> str:
        lines = []
        for m in self.all:
            lines.extend(m.render())
        return '\n'.join(lines) + '\n'
