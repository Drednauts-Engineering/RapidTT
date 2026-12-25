"""The recorded programs of a step."""


class Commands:
    """Compile in dependency order, capture independent traces per submesh."""
    def __init__(self, queues, order):
        self.queues, self.order = queues,order
        self.segments = []

    def submit(self):
        if not self.segments:
            for g,i in self.order:
                fn, a, b = g.ops[i]
                if fn is None:
                    a(*b)
                else:
                    fn(a,b)
            return True
        for q, trace, call in self.segments:
            if call is None:
                q.tt.execute_trace(q.device,trace,blocking=False)
            else:
                fn,args = call
                fn(*args)
        return False

    def capture(self):
        try:
            self._capture()
        except BaseException:
            self.close()
            raise

    def _capture(self):
        for q in self.queues:
            q.tt.synchronize_device(q.device)
        # The secondary card can run until it reaches the first input edge.
        # Submit its full trace before any blocking route reads on card zero.
        for q in reversed(self.queues):
            block = []
            for g,i in self.order:
                if g.card != q.card:
                    continue
                op = g.ops[i]
                if op[0] is None:
                    if block:
                        self.segments.append((q,q.record(block),None))
                        block.clear()
                    self.segments.append((q,None,op[1:]))
                else:
                    block.append(op)
            if block:
                self.segments.append((q,q.record(block),None))
        # Without such reads the hub goes first: the others wait for what it does at the start of a step, and the host takes 5 us for each card.
        if all(call is None for _,_,call in self.segments):
            self.segments.reverse()

    def close(self):
        for q, trace, call in self.segments:
            if call is None:
                q.tt.release_trace(q.device,trace)
        self.segments.clear()
