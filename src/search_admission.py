"""A single active search with a bounded FIFO queue on the API event loop."""
import asyncio
from collections import deque
from contextlib import suppress


class SearchAdmission:
    def __init__(self, waiters, timeout):
        if not 0 <= waiters <= 8 or not 0 < timeout <= 3:
            raise ValueError('Search admission expects up to eight waiters and a deadline up to three seconds')
        self.capacity = waiters
        self.timeout = timeout
        self.active = False
        self.waiting = deque()

    async def acquire(self, disconnected):
        if not self.active and not self.waiting:
            self.active = True
            return 'immediate'
        if self.capacity <= len(self.waiting):
            return 'queue_full'
        loop = asyncio.get_running_loop()
        expires = loop.time() + self.timeout
        position = loop.create_future()
        self.waiting.append(position)
        claimed = False
        try:
            while True:
                if await disconnected():
                    return 'disconnected'
                remaining = expires - loop.time()
                if remaining <= 0:
                    return 'deadline'
                if not self.active and self.waiting[0] is position:
                    self.active = claimed = True
                    self.waiting.popleft()
                    return 'queued'
                with suppress(TimeoutError):
                    await asyncio.wait_for(asyncio.shield(position), min(.05, remaining))
        finally:
            if not claimed:
                self.waiting.remove(position)
                self._notify_head()

    def _notify_head(self):
        if not self.active and self.waiting and not self.waiting[0].done():
            self.waiting[0].set_result(None)

    def release(self):
        self.active = False
        self._notify_head()
