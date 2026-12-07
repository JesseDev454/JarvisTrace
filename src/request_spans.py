"""Optional request-local spans shared by API and PostgreSQL operations."""
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter


active_spans = ContextVar('active_request_spans', default=None)


@contextmanager
def span(key):
    spans = active_spans.get()
    if spans is None:
        yield
        return
    started = perf_counter()
    try:
        yield
    finally:
        spans[key] = spans.get(key, 0.) + perf_counter()-started
