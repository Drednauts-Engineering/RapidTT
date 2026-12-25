"""How long a program takes on the cards: tests.nn_time.us(cards, run)"""
import os
import time


def us(cards, run, times=50, again=3):
    """Microseconds for one call of run(), which runs programs. It is recorded `times` times, and the best of `again` replays counts:
    what is measured is the work of the cards and of their dispatcher, not that of the host."""
    tt, mesh = cards.tt, cards.mesh
    run()                                               # a recording cannot compile
    if 'TT_METAL_MOCK_CLUSTER_DESC_PATH' in os.environ:
        return 0.                                       # tools/sim 0 has nothing to record on
    trace = tt.begin_trace_capture(mesh, cq_id=0)
    for _ in range(times):
        run()
    tt.end_trace_capture(mesh, trace, cq_id=0)
    took = []
    for _ in range(again):
        tt.synchronize_device(mesh)
        start = time.perf_counter()
        tt.execute_trace(mesh, trace, cq_id=0, blocking=True)
        took.append(time.perf_counter()-start)
    tt.release_trace(mesh, trace)
    return 1e6*min(took)/times
