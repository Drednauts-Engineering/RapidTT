"""Every program as a trace of its own.

A program is measured alone, but behind the ones that come before it in its step: it reads what they have left. So whatever a test records is
cut behind each operation, and who replays it replays the pieces one after the other. `look` is called before the first one, with None, and then
behind each with it.
An operation of TT-NN that sends several programs at once stays one piece. One that runs without having been recorded is a piece without a trace.
"""


class Piece:
    def __init__(self, trace, numbers):
        self.trace, self.numbers = trace, numbers           # numbers: of its programs, see calls.py


class Pieces:
    """Takes the place of the functions of TT-NN that record and replay."""
    def __init__(self, tt, calls):
        self.begin, self.end, self.execute, self.release = tt.begin_trace_capture, tt.end_trace_capture, tt.execute_trace, tt.release_trace
        self.sync, self.calls, self.of, self.open, self.look, calls.sent = tt.synchronize_device, calls, {}, None, None, self.sent
        tt.begin_trace_capture, tt.end_trace_capture, tt.execute_trace, tt.release_trace = self.start, self.stop, self.replay, self.forget

    def start(self, mesh, cq_id=None):
        trace = self.begin(mesh, cq_id=cq_id)
        self.of[int(trace)] = pieces = []
        self.open = mesh, cq_id, trace, pieces
        return trace

    def sent(self, numbers):
        """An operation has returned that has sent these programs, or recorded them."""
        if not self.open:
            if self.look:
                self.look(Piece(None, numbers))
        else:
            mesh, cq_id, trace, pieces = self.open
            self.end(mesh, trace, cq_id=cq_id)
            pieces.append(Piece(trace, numbers))
            self.open = mesh, cq_id, self.begin(mesh, cq_id=cq_id), pieces

    def stop(self, mesh, trace, cq_id=None):
        _, _, rest, _ = self.open
        self.open = None
        self.end(mesh, rest, cq_id=cq_id)
        if int(rest) != int(trace):                         # nothing is in it, and the trace itself is the first piece
            self.release(mesh, rest)

    def replay(self, mesh, trace, cq_id=None, blocking=True):
        heard, look = self.calls.on, self.look or (lambda piece: None)
        self.calls.listen(False)                            # nothing of this sends an operation, and what looks has a lot to read
        try:
            look(None)
            for piece in self.of[int(trace)]:
                self.execute(mesh, piece.trace, cq_id=cq_id, blocking=False)
                look(piece)
            if blocking:
                self.sync(mesh)
        finally:
            self.calls.listen(heard)

    def forget(self, mesh, trace):
        for piece in self.of.pop(int(trace)):
            self.release(mesh, piece.trace)
