"""Local PostgreSQL configuration independent of API and model imports."""
from __future__ import annotations

import os
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from pathlib import Path
import re

import psycopg
from psycopg import sql
from psycopg.rows import dict_row
from dotenv import dotenv_values
from pgvector.psycopg import register_vector
from src.request_spans import active_spans, span

ROOT = Path(__file__).resolve().parents[1]
active_read_pool = ContextVar('active_api_read_pool', default=None)


def connection_parameters():
    local = dotenv_values(ROOT/'scene-search-prototype/.env')
    def value(name, default=None):
        return os.environ.get(name, local.get(name, default))
    password = value('DB_PASSWORD')
    if not password:
        raise RuntimeError('DB_PASSWORD missing from local environment configuration')
    return dict(host=value('DB_HOST','127.0.0.1'),port=int(value('DB_PORT','15432')),
                dbname=value('DB_NAME','group8_fyp'),user=value('DB_USER','fyp_user'),
                password=password,connect_timeout=5)


class ProfiledConnection(psycopg.Connection):
    def execute(self, *args, **kwargs):
        with span('database_query'):
            return super().execute(*args, **kwargs)


def create_read_pool(*, max_size=4, wait_seconds=.75):
    """The API candidate pools only public-schema read transactions."""
    from psycopg_pool import ConnectionPool

    def configure(conn):
        conn.autocommit = True
        register_vector(conn)
        conn.autocommit = False
        conn.read_only = True

    def reset(conn):
        conn.autocommit = True
        conn.execute('DISCARD ALL')
        conn.autocommit = False
        conn.read_only = True
        conn.isolation_level = None
        conn.deferrable = None
        conn.row_factory = dict_row

    return ConnectionPool(
        kwargs={**connection_parameters(), 'row_factory': dict_row, 'prepare_threshold': None},
        connection_class=ProfiledConnection, min_size=min(2, max_size), max_size=max_size,
        max_waiting=8, timeout=wait_seconds, configure=configure, reset=reset,
        check=ConnectionPool.check_connection, reconnect_timeout=5, open=False,
        name='jarvistrace-api-read',
    )


@contextmanager
def _pooled_database(pool):
    with ExitStack() as cleanup:
        with span('database_pool_checkout'):
            conn = cleanup.enter_context(pool.connection())
        with span('database_session_setup'):
            conn.execute('SET LOCAL search_path TO public')
        yield conn


def open_database(*, schema='public', readonly=False):
    pool = active_read_pool.get()
    if pool is not None and readonly and schema == 'public':
        return _pooled_database(pool)
    connect = ProfiledConnection.connect if active_spans.get() is not None else psycopg.connect
    with span('database_connection'):
        conn = connect(**connection_parameters(), row_factory=dict_row)
    try:
        conn.read_only = readonly
        with span('database_session_setup'):
            conn.execute(sql.SQL('SET search_path TO {}, public').format(sql.Identifier(schema)))
            register_vector(conn)
        return conn
    except Exception:
        conn.close()
        raise


def migrate(*, schema='public'):
    from alembic.config import Config
    from alembic import command
    if not re.fullmatch('[a-zA-Z_][a-zA-Z0-9_]*',schema):
        raise ValueError('Invalid migration schema')
    config = Config(str(ROOT/'alembic.ini'))
    config.set_main_option('script_location',str(ROOT/'migrations'))
    config.attributes['schema'] = schema
    command.upgrade(config,'head')
