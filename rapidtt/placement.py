"""What the expert planner (expert_homes.py) is given: the use of the experts in a recorded workload, and the free host RAM."""
import os
from pathlib import Path

import numpy as np

from .spec import MACHINE, MODEL


def check_routes(routes):
    """Keep complete global rows, never reconstruct co-activations from counts."""
    moe = MODEL.moe
    if (not isinstance(routes, np.ndarray) or routes.ndim != 3 or routes.shape[1:] != (MODEL.depth, moe.top_k) or
            routes.dtype.kind not in 'iu' or np.any(routes < 0) or np.any(routes >= moe.experts) or
            np.any(np.diff(np.sort(routes, axis=2), axis=2) == 0)):
        raise ValueError(f'expected {moe.top_k} distinct expert IDs per sample and layer')
    return routes


def load_calibration(path):
    """Uses [layer, expert], and the experts of every recorded row [row, layer, use]: a file of --save-routes. Without one
    all experts count as unused."""
    shape = MODEL.depth, MODEL.moe.experts
    if path is None:
        return np.zeros(shape, np.int64), np.empty((0, MODEL.depth, MODEL.moe.top_k), np.uint16)
    with np.load(path, allow_pickle=False) as data:
        if sorted(data.files) != ['counts', 'routes']:
            raise ValueError(f'{path}: expected counts and routes')
        counts, routes = data['counts'], check_routes(data['routes'])
    if counts.shape != shape or counts.dtype != np.int64 or np.any(counts < 0):
        raise ValueError(f'{path}: invalid counts of the experts')
    return counts, routes


OWN = 9 << 30           # what a process of DeepSeek V4.1 takes of the RAM of its host beside the experts: up to 8.6 GiB, the second of two ranks


def for_experts(available):
    """Of the free bytes of a host, those for experts. The rest is for the process itself, KV that leaves the cards, and mapped pages."""
    return max(0, available - max(OWN, available//8))


def for_kv(asked, snapshots, available):
    """Of the free GiB of a host that has loaded its experts, those for KV that leaves the cards, beside its snapshots. 4 stay free for the
    executor and for compilers. A single host with one or two cards has little left: it holds nearly all experts."""
    return max(0., min(asked, available-snapshots-4))


def host_budget():
    """Bytes of host RAM for the experts of this process: a part of what was free before it started, and of no more than the description of the machine says it
    has. for_experts() leaves all that a process takes beside them. By now it has some of that, 5 GiB, which must not be taken off twice. If two processes of
    an engine share the host, each asks before the other has loaded any."""
    before = host_free()//MACHINE.processes+int(host_taken()['own']*(1 << 30))
    return for_experts(min(before, MACHINE.ram))


def host_taken():
    """GiB of host RAM that this process has now: pages of its own, and of files, which the host takes back when it needs them. most: of both at once, so far."""
    rows = dict(line.split(':', 1) for line in Path('/proc/self/status').read_text().splitlines())
    return {name: round(sum(int(rows[k].split()[0]) for k in kinds if k in rows)/(1 << 20), 1) for name, kinds in dict(
        own=('RssAnon', 'RssShmem', 'HugetlbPages'), files=('RssFile',), most=('VmHWM',)).items()}


def host_free():
    """Bytes that a host can give to this process."""
    available = os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
    try:
        for line in Path('/proc/meminfo').read_text().splitlines():
            if line.startswith('MemAvailable:'):
                available = int(line.split()[1]) * 1024
                break
        group = Path('/sys/fs/cgroup')
        limit = (group/'memory.max').read_text().strip()
        if limit != 'max':
            available = min(available, int(limit) - int((group/'memory.current').read_text()))
    except OSError:
        pass
    return available
