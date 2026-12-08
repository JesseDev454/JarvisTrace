"""Regression coverage for bursty protected-media catalogue refreshes."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Lock
from time import sleep

import pytest

from src.stage12 import PlaybackCatalog


def test_simultaneous_due_lookups_share_one_refresh(monkeypatch):
    catalogue=PlaybackCatalog([],[])
    catalogue._last_refresh=0
    simultaneous=Barrier(6)
    guard=Lock()
    calls=[]
    def database_rows():
        with guard:
            calls.append(True)
        # Stand in for a real PostgreSQL fetch while peers reach the route.
        sleep(.05)
        return []
    monkeypatch.setattr(catalogue,'database_rows',database_rows)
    def reader(_):
        simultaneous.wait(timeout=3)
        catalogue.refresh_if_due()
    with ThreadPoolExecutor(max_workers=6) as threads:
        list(threads.map(reader,range(6)))
    assert len(calls)==1
    catalogue.refresh_if_due(force=True)
    assert len(calls)==2


def test_failed_refresh_does_not_mark_catalogue_fresh(monkeypatch):
    catalogue=PlaybackCatalog([],[])
    catalogue._last_refresh=0
    def unavailable():
        raise RuntimeError('temporary database outage')
    monkeypatch.setattr(catalogue,'database_rows', unavailable)
    with pytest.raises(RuntimeError,match='temporary'):
        catalogue.refresh_if_due()
    assert catalogue._last_refresh==0
    monkeypatch.setattr(catalogue,'database_rows',lambda:[])
    catalogue.refresh_if_due()
    assert catalogue._last_refresh>0
