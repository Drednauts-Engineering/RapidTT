"""Keeps CPython's full (generation 2) garbage collections out of the steps.

An engine keeps recorded plans of steps. Each holds many tracked Python objects (lists of programs, arguments, tensor
wrappers; about 0.3 M for a step of six rows), and an automatic full collection goes through all of them in the middle of
whatever step it lands in: about 0.4 s with five plans. Plans live long and are released explicitly (Step.close clears
every reference), so:

* captured(): after a plan's capture, freeze everything tracked into the permanent generation (O(1)); later
  automatic collections traverse only objects created since;
* retired(): when a request retires (after its last block, outside every timed block), unfreeze, collect once
  (evicted plans, the request's cyclic garbage) and freeze the survivors again.

No device state, numerics or ordering is involved. stats() reports the automatic full collections and their pauses
(for the run's graph stats line) and the explicit collections at retirement.
"""
import gc
import time

_state = {'auto': [], 'retire': [], 'start': None, 'explicit': False}


def _watch(phase, info):
    if info.get('generation') != 2 or _state['explicit']:
        return
    if phase == 'start':
        _state['start'] = time.perf_counter()
    elif _state['start'] is not None:
        _state['auto'].append((time.perf_counter() - _state['start'])*1e3)
        _state['start'] = None


def install():
    if _watch not in gc.callbacks:
        gc.callbacks.append(_watch)


def captured():
    gc.freeze()


def retired():
    start = time.perf_counter()
    _state['explicit'] = True
    try:
        gc.unfreeze()
        gc.collect()
        gc.freeze()
    finally:
        _state['explicit'] = False
    _state['retire'].append((time.perf_counter() - start)*1e3)


def stats():
    auto, retire = _state['auto'], _state['retire']
    return dict(auto_full=len(auto), auto_max_ms=round(max(auto, default=0.), 1),
                auto_over_20ms=sum(ms > 20 for ms in auto), retired=len(retire),
                retire_max_ms=round(max(retire, default=0.), 1), frozen=gc.get_freeze_count())


def close():
    if _watch in gc.callbacks:
        gc.callbacks.remove(_watch)
    gc.unfreeze()
