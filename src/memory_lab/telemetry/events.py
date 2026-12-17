"""Synchronous event stream for isolated experiment runs."""
import json
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from hashlib import sha256
from time import perf_counter_ns
from uuid import uuid4

_current = ContextVar("recorder", default=None)
_context = ContextVar("trace_context", default={})


def recording():
    return _current.get() is not None


def protected(value):
    raw = value.encode("utf8")
    recorder = _current.get()
    return dict(bytes=len(raw), sha256=sha256(raw).hexdigest(),
                text=value if recorder and recorder.capture else None)


def emit(operation, **data):
    recorder = _current.get()
    if recorder:
        recorder.write(operation, **data)


class Recorder:
    def __init__(self, out, *, capture=False, trace_id=None):
        self.out = out
        self.capture = capture
        self.trace_id = trace_id or uuid4().hex
        self.seq = 0

    def write(self, operation, *, status="ok", duration_ns=None, **data):
        self.seq += 1
        event = dict(schema=1, run_id=self.out.name, trace_id=self.trace_id,
                     event_id=f"{self.out.name}:{self.seq}", seq=self.seq,
                     timestamp=datetime.now(timezone.utc).isoformat(),
                     component=operation.split(".")[0], operation=operation,
                     status=status, duration_ns=duration_ns, **_context.get(), data=data)
        print(json.dumps(event, ensure_ascii=False), file=self.stream, flush=True)

    def __enter__(self):
        self.stream = (self.out/"events.jsonl").open("x", encoding="utf8")
        self.token = _current.set(self)
        self.base = _context.set(dict(span_id=uuid4().hex, parent_span_id=None, task_id=None))
        self.start = perf_counter_ns()
        emit("run.start", capture_synthetic=self.capture)
        return self

    def __exit__(self, kind, exc, tb):
        try:
            emit("run.end", duration_ns=perf_counter_ns()-self.start,
                 status="error" if kind else "ok", error=kind.__name__ if kind else None)
        finally:
            _context.reset(self.base)
            _current.reset(self.token)
            self.stream.close()


@contextmanager
def span(operation, *, task_id=None, **data):
    if not _current.get():
        yield
        return
    parent = _context.get()
    token = _context.set(dict(span_id=uuid4().hex, parent_span_id=parent["span_id"],
                              task_id=task_id or parent["task_id"]))
    start = perf_counter_ns()
    try:
        emit(operation+".start", **data)
        yield
    except BaseException as error:
        emit(operation+".end", duration_ns=perf_counter_ns()-start,
             status="error", error=type(error).__name__)
        raise
    else:
        emit(operation+".end", duration_ns=perf_counter_ns()-start)
    finally:
        _context.reset(token)
