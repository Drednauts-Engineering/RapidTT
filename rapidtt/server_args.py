"""Command-line options of the HTTP frontend."""
import argparse
import os

from .nets import GRAPHS
from .paged_kv import positions
from .spec import MODEL


def kv_slots(text):
    n = int(text)
    if MODEL.name not in GRAPHS and not 1 <= n <= 8:
        raise argparse.ArgumentTypeError(f'{n} is not in 1..8: the page table of the chunked prefill and its kernels '
                                         'v41_chunk_records_compact and records_stream have 8 slots')
    if not 1 <= n <= 32:
        raise argparse.ArgumentTypeError(f'{n} is not in 1..32')
    return n


def add_paged_args(p):
    p.add_argument('--kv-pool', help='shared paged KV token budget, e.g. 256k, 512k, 1m or 2m')
    p.add_argument('--kv-slots', type=kv_slots, help='ring slots, at most 8 for DeepSeek V4.1')


def add_server_args(p):
    add_paged_args(p)
    p.add_argument('--host', default='0.0.0.0', help='comma-separated bind addresses (:: for IPv6)')
    p.add_argument('--port', type=int, default=8001)
    p.add_argument('--api-key', default=os.environ.get('RAPIDTT_API_KEY'), help='require Bearer/x-api-key')
    p.add_argument('--served-model-name', action='append', help='model id(s) to report (first is primary)')
    p.add_argument('--strict-model-name', action='store_true', help='404 for unknown model names')
    p.add_argument('--model-dir', help='official release with the tokenizer (default: the one of the machine profile)')
    p.add_argument('--max-queue-size', type=int, default=64)
    p.add_argument('--request-timeout', type=float, default=None, help='seconds per request (queue + run)')
    p.add_argument('--max-body-bytes', type=int, default=256 << 20)
    p.add_argument('--allowed-origins', default='*', help="CORS Allow-Origin ('' disables CORS headers)")
    p.add_argument('--default-temperature', type=float,
                   help='temperature when a request sets none (default: what the model card recommends; 0 selects greedy)')
    p.add_argument('--default-thinking-mode', choices=('thinking', 'chat'), default='thinking')
    p.add_argument('--default-max-tokens', type=int, default=None)
    p.add_argument('--reasoning-field', choices=('reasoning_content', 'reasoning', 'both'),
                   default='reasoning_content')
    p.add_argument('--heartbeat', type=float, default=15.0, help='SSE keep-alive comment interval (0=off)')
    p.add_argument('--restore-reasoning', action='store_true',
                   help='re-insert reasoning this server generated when a client echoes an assistant turn without '
                        'reasoning_content (official V4.1 tool-use format; keeps agent turns prefix-cache appends)')
    p.add_argument('--idle-probe', type=float, default=60.0,
                   help='seconds of idleness before a rank-to-rank engine probe over TT-Fabric (0 = off); a failed '
                        'probe marks the engine unhealthy')
    p.add_argument('--max-batch', type=int, default=1,
                   help='requests the engine runs concurrently (continuous batching; needs a multi-slot '
                        'engine started with serve_worker --batch N, the 1M single-slot engine serves 1)')
    p.add_argument('--kv-offload-gb', type=float, default=0.0,
                   help='optional per-host RAM KV offload pool in GiB (0 = off, zero RAM/overhead)')
    p.add_argument('--kv-offload-min-tokens', type=int, default=512,
                   help='minimum committed tokens to offload a finished slot to host RAM (default 512)')
    # ---- limits and guards: off, or without a limit, by default ----
    p.add_argument('--max-model-len', type=positions, default=None,
                   help="positions one request may use (prompt + max_tokens); default: the engine's per-sequence "
                        'bound (the 1M graph, or the slot context of a --batch layout)')
    p.add_argument('--force-include-usage', action='store_true',
                   help='always end a stream with the usage chunk (as if stream_options.include_usage were set)')
    p.add_argument('--thinking-budget', default=None,
                   help="reasoning-token cap per effort: one number for all, or 'low=N,high=N,max=N,default=N' "
                        '(low: minimal/low, high: medium/high/xhigh, max: max, default: no effort given -> else high). '
                        'When reached, </think> is appended and the answer continues. Default: off')
    p.add_argument('--loop-guard', choices=('off', 'think', 'all'), default='off',
                   help='repetition-loop detector over the reasoning (think) or reasoning and answer (all): a '
                        'looping reasoning is closed with </think>, a looping answer ends with finish_reason length')
    p.add_argument('--loop-window', type=int, default=512, help='loop guard: tokens examined')
    p.add_argument('--loop-ngram', type=int, default=16, help='loop guard: n-gram length')
    p.add_argument('--loop-threshold', type=float, default=0.5,
                   help='loop guard: fires when more than this fraction of the n-grams repeat inside the window')
    p.add_argument('--loop-every', type=int, default=16, help='loop guard: check interval in tokens')
    p.add_argument('--keep-alive-timeout', type=float, default=300.0,
                   help='close idle keep-alive connections after this many seconds (0 = never)')
    p.add_argument('--read-timeout', type=float, default=120.0,
                   help='a started request must deliver headers and body within this many seconds (408; 0 = no limit)')
    p.add_argument('--write-timeout', type=float, default=300.0,
                   help='drop a client that does not read its response for this many seconds; its engine request is '
                        'cancelled like on a disconnect (0 = no limit)')
    p.add_argument('--max-connections', type=int, default=1024,
                   help='open client connections above this get 503 + Retry-After (0 = unlimited)')
    p.add_argument('--log-file')
    return p
