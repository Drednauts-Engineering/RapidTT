"""N-gram table rows of whole chunks, read on a thread of their own. No device calls here."""
import os
import time
from concurrent.futures import ThreadPoolExecutor, wait
import numpy as np
from .. import images
from ..spec import MODEL
from .engram import _Codes, direct, table_rows


LAYERS = MODEL.ngram_layers
WIDTH = MODEL.ngram.width
HASHED = slice(-MODEL.ngram.order, None)  # the tokens of a history that its row looks up


def _behind_the_steps():
    """The threads of the native reader inherit it: the one that submits the steps of others goes first."""
    os.setpriority(os.PRIO_PROCESS, 0, max(10, os.getpriority(os.PRIO_PROCESS, 0)))     # 0: this thread. Nobody may go up


class Tables:
    """One rank-zero store owns the thread until teardown. It reads the tables one after the other, those first that are needed first, and
    each with all that the drive gives (ngram.cpp)."""
    def __init__(self, store):
        self.codes = _Codes(store.ngram)
        self.rows = store.engram['rows']
        self.fd = direct(store)
        self.thread = ThreadPoolExecutor(1, initializer=_behind_the_steps, thread_name_prefix='chunked-table')

    def table(self, rows, layer, stop):
        start = time.perf_counter()
        words = np.empty((len(rows), WIDTH), np.uint16)
        reads = table_rows(self.fd, self.codes(layer, rows), self.rows, stop, words)
        if reads is None:
            return None
        words[[i for i, r in enumerate(rows) if r[-1] >= images.FIRST]] = 0        # an image gets nothing from the table
        done = time.perf_counter()
        return words, dict(reads=reads, table_ms=1e3*(done-start)), done

    def close(self):
        self.thread.shutdown(wait=True, cancel_futures=True)
        os.close(self.fd)


def close_tables(store):
    service = getattr(store, '_chunk_tables', None)
    if service is not None:
        service.close()
        store._chunk_tables = None


class Prefetch:
    """Only a pair of cancellable futures per chunk. No TT calls here."""
    def __init__(self, store, histories):
        if not 1 <= len(histories) <= 4096:
            raise ValueError('wrong superchunk')
        service = getattr(store, '_chunk_tables', None)
        if service is None:
            store._chunk_tables = service = Tables(store)
        rows = tuple(tuple(r[HASHED]) for r in histories)
        self.t0 = time.perf_counter()
        self.stop = np.zeros(1, np.int32)
        self.work = {l: service.thread.submit(service.table, rows, l, self.stop) for l in LAYERS}

    def wait(self, l, seconds):
        """Whether the table of this layer is there, now or within this time."""
        return not wait([self.work[l]], seconds).not_done

    def get(self, l):
        asked = time.perf_counter()
        words, stats, done = self.work.pop(l).result()
        return words, dict(stats, ready_ms=1e3*(done-self.t0), wait_ms=1e3*(time.perf_counter()-asked))

    def cancel(self):
        self.stop[0] = 1
        for f in self.work.values():
            f.cancel()

    def close(self):
        self.cancel()
        for f in self.work.values():
            if not f.cancelled():
                f.result()
        self.work.clear()
