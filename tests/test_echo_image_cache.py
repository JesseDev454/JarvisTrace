from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
import pytest

from src.protected_derivatives import ImageCache, MAX_IMAGE_BYTES
from src.timeline_preview import PreviewBusy


def test_slow_thumbnail_cannot_block_cache_hits_or_unrelated_evidence():
    cache = ImageCache()
    assert cache.get('warm', lambda: b'warm') == b'warm'
    started, release = Event(), Event()

    def slow():
        started.set()
        assert release.wait(5)
        return b'slow'

    with ThreadPoolExecutor(3) as pool:
        blocked = pool.submit(cache.get, 'slow', slow)
        try:
            assert started.wait(3)
            assert cache.get('warm', lambda: pytest.fail('cache miss')) == b'warm'
            assert pool.submit(cache.get, 'other', lambda: b'other').result(2) == b'other'
        finally:
            release.set()
        assert blocked.result() == b'slow'


def test_same_key_coalesces_and_failure_is_retryable():
    cache = ImageCache()
    calls = []
    ready = Barrier(8)

    def fetch():
        ready.wait(5)
        return cache.get('one', lambda: calls.append(1) or b'ok')

    with ThreadPoolExecutor(8) as pool:
        assert list(pool.map(lambda _: fetch(), range(8))) == [b'ok'] * 8
    assert calls == [1]
    with pytest.raises(ValueError):
        cache.get('bad', lambda: int('bad'))
    assert cache.get('bad', lambda: b'recovered') == b'recovered'


def test_saturated_cache_bounds_wait_and_releases_slots():
    cache = ImageCache(workers=1, wait_seconds=.05)
    started, release = Event(), Event()

    def slow():
        started.set()
        release.wait(5)
        return b'first'

    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(cache.get, 'first', slow)
        try:
            assert started.wait(3)
            for key in ('first', 'second'):
                with pytest.raises(PreviewBusy):
                    cache.get(key, lambda: pytest.fail('unexpected concurrent render'))
        finally:
            release.set()
        assert first.result() == b'first'
    assert cache.get('second', lambda: b'ok') == b'ok'


def test_image_cache_remains_bounded():
    cache = ImageCache()
    for key in range(97):
        cache.get(key, lambda: b'x')
    assert cache.get(0, lambda: b'evicted') == b'evicted'
    large = bytes(MAX_IMAGE_BYTES)
    for key in range(33):
        cache.get(('image', key), lambda: large)
    assert cache.get(('image', 0), lambda: b'gone') == b'gone'
    cache.get('oversize', lambda: large + b'x')
    assert cache.get('oversize', lambda: b'not cached') == b'not cached'
