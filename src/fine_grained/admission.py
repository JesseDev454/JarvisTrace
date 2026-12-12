"""Single workstation admission shared across native and container consumers."""
from contextlib import contextmanager
from functools import wraps
import os
import time


class Busy(RuntimeError):
    pass


@contextmanager
def admission(timeout=0.0):
    # The key belongs to this database. Closing the session also releases it on crash.
    if os.getenv("JARVISTRACE_FG_BACKEND") != "postgres":
        yield
        return
    from src.pg_config import open_database
    deadline = time.monotonic() + timeout
    with open_database() as conn:
        conn.commit()
        conn.autocommit = True
        # Waiting interactive calls advertise demand via a second shared key.
        # A polling worker yields before claiming, even between two pending requests.
        if timeout > 0:
            if not conn.execute("SELECT pg_try_advisory_lock_shared(807134, 2) AS ok").fetchone()["ok"]:
                raise Busy("Background admission in progress")
        elif not conn.execute("SELECT pg_try_advisory_lock(807134, 2) AS ok").fetchone()["ok"]:
            raise Busy("Interactive work pending")
        else:
            conn.execute("SELECT pg_advisory_unlock(807134, 2)")
        while not conn.execute("SELECT pg_try_advisory_lock(807134, 1) AS ok").fetchone()["ok"]:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise Busy("Inference capacity unavailable")
            time.sleep(min(.08, remaining))
        yield


def before_claim(fn):
    @wraps(fn)
    def guarded(*args, **kwargs):
        with admission_or_idle() as acquired:
            return fn(*args, **kwargs) if acquired else None
    return guarded


@contextmanager
def admission_or_idle():
    from contextlib import ExitStack
    with ExitStack() as stack:
        try:
            stack.enter_context(admission())
        except Busy:
            yield False
        else:
            yield True
