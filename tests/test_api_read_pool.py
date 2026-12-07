"""Real PostgreSQL checkout invariants for the optional API pool."""
import os

import pytest


pytestmark = pytest.mark.skipif(
    os.getenv('GROUP8_TEST_POSTGRES') != '1', reason='requires the PostgreSQL test database',
)


def test_api_pool_leases_reset_and_reuse_readonly_connections():
    from psycopg.errors import ReadOnlySqlTransaction
    pool_module = pytest.importorskip('psycopg_pool')
    from src.pg_config import active_read_pool, create_read_pool, open_database

    pool = create_read_pool(max_size=1, wait_seconds=.15)
    pool.open(wait=True, timeout=5)
    token = active_read_pool.set(pool)
    try:
        with open_database(readonly=True) as conn:
            first = conn.info.backend_pid
            assert conn.execute('SHOW transaction_read_only').fetchone()['transaction_read_only'] == 'on'
            assert conn.execute('SHOW search_path').fetchone()['search_path'] == 'public'
            conn.execute("SELECT set_config('application_name', 'jarvistrace-pool-lease-test', false)")
            with pytest.raises(pool_module.PoolTimeout):
                with open_database(readonly=True):
                    pytest.fail('Exceeded the connection bound')
        with pytest.raises(ReadOnlySqlTransaction):
            with open_database(readonly=True) as conn:
                conn.execute('CREATE TEMP TABLE jarvistrace_pool_write_probe (n int)')
        with open_database(readonly=True) as conn:
            assert conn.info.backend_pid == first
            assert conn.execute('SHOW application_name').fetchone()['application_name'] != 'jarvistrace-pool-lease-test'
            assert conn.execute("SELECT '[1,2]'::vector AS v").fetchone()['v'].to_list() == [1,2]
        with open_database() as write:
            assert write.info.backend_pid != first
        with open_database(schema='pg_catalog', readonly=True) as other:
            assert other.info.backend_pid != first
    finally:
        active_read_pool.reset(token)
        pool.close()
    with pytest.raises(pool_module.PoolClosed):
        with pool.connection():
            pytest.fail('Closed pool accepted a checkout')


def test_asgi_lifespan_closes_its_read_pool(monkeypatch):
    from fastapi.testclient import TestClient
    pytest.importorskip('psycopg_pool')
    from src import pg_config
    from src.stage12 import PlaybackCatalog, create_app

    monkeypatch.setenv('JARVISTRACE_API_READ_POOL', '1')
    monkeypatch.setenv('JARVISTRACE_SEARCH_PREWARM', '0')
    pool = pg_config.create_read_pool()
    monkeypatch.setattr(pg_config, 'create_read_pool', lambda: pool)
    app = create_app(catalog=PlaybackCatalog([], []))
    assert pool.closed
    with TestClient(app, base_url='http://127.0.0.1', client=('127.0.0.1', 45670)) as client:
        assert client.get('/api/session').status_code == 200
        assert not pool.closed
        assert pool.get_stats().get('requests_num', 0) >= 1
    assert pool.closed
