"""Disposable PostgreSQL and real session/route checks for private clip references."""
import hashlib
import os
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from psycopg import sql

from src.pg_config import open_database, migrate
from src.stage12 import PlaybackCatalog, create_app
from src.stage12_workspace import PostgresWorkspaceStore

pytestmark = pytest.mark.skipif(os.getenv("GROUP8_TEST_POSTGRES") != "1", reason="needs PostgreSQL")
ROOT = "/api/collections"


@pytest.fixture
def workspace(tmp_path):
    schema = "echo_test_" + uuid4().hex
    with open_database() as c:
        c.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    try:
        def connect(**kwargs):
            return open_database(schema=schema, **kwargs)

        with connect() as c:
            c.execute("""
                CREATE TABLE video_recordings(video_id text primary key, local_video_path text,
                    camera_id text, fps float, duration_seconds float, created_at timestamptz default now());
                CREATE TABLE scenes(id bigserial primary key, video_id text, camera_id text,
                    start_seconds numeric, end_seconds numeric, description text, embedding_model text, embedding vector(384));
                CREATE TABLE frame_candidates(id bigserial primary key,video_id text,timestamp_seconds numeric,frame_path text);
                CREATE TABLE temporal_window_index(video_id text,scene_id bigint);
            """)
        migrate(schema=schema)
        store = PostgresWorkspaceStore(connect)
        store.create_camera("A", "Office", "upload")
        path = tmp_path / "source.mp4"
        path.write_bytes(b"fixture")
        with connect() as c:
            c.execute("INSERT INTO video_recordings VALUES ('v',%s,'A',25,10)", (str(path),))
        catalog = PlaybackCatalog([dict(video_id="v", camera_id="A", duration_seconds=10,
            source_video_path=str(path), source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())], [tmp_path])
        app = create_app(catalog=catalog, store=store, roots=[tmp_path])
        def client(name):
            email = name + "@example.com"
            password = uuid4().hex
            u = store.create_user(name, email, password, "investigator", ["A"])
            browser = TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 1234))
            assert browser.post("/api/login", json=dict(email=email,password=password)).status_code == 200
            return browser, u["id"]

        a, owner = client("Alice")
        b, _ = client("Bob")
        yield a, b, owner, connect, path, next(iter(catalog.items))
        a.close()
        b.close()
    finally:
        with open_database() as c:
            c.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


def folder(client, name="Case"):
    data = dict(name=name, request_id=str(uuid4()))
    result = client.post(ROOT, json=data)
    assert result.status_code == 200, result.text
    assert client.post(ROOT, json=data).json() == result.json()
    return ROOT + "/" + result.json()["id"]


def test_private_clip_lifecycle(workspace):
    a, b, owner, connect, path, media = workspace
    first, other, foreign = folder(a), folder(a, "Next"), folder(b)
    assert a.patch(first, json={"name":"Renamed"}).status_code == 200
    assert b.get(first).status_code == b.delete(first).status_code == 404
    url = first + "/clips"
    data = dict(media_id=media, start_ms=1200,end_ms=10000,note="Blue cap",request_id=str(uuid4()))
    for start, end in [(-1,1),(0,0),(1,0),(0,10001),(0.1,5)]:
        assert a.post(url,json={**data,"start_ms":start,"end_ms":end}).status_code == 422
    assert b.post(url,json=data).status_code == 404
    assert a.post(url,json={**data,"owner":owner}).status_code == 422
    result = a.post(url,json=data)
    assert result.status_code == 200, result.text
    assert a.post(url,json=data).json() == result.json()
    assert a.post(url,json={**data,"end_ms":9000}).status_code == 409
    assert len(a.get(first).json()["clips"]) == 1
    clip = "/clips/" + result.json()["id"]
    assert b.delete(first+clip).status_code == 404
    assert b.patch(first+clip,json={"note":"bad"}).status_code == 404
    assert a.patch(first+clip,json={"collection_id":foreign.split("/")[-1]}).status_code == 404
    assert a.patch(first+clip,json={"collection_id":other.split("/")[-1],"note":"Reviewed"}).status_code == 200
    assert not a.get(first).json()["clips"]
    assert a.get(other).json()["clips"][0]["note"] == "Reviewed"
    assert a.delete(other+clip).status_code == 200
    assert a.delete(other).status_code == 200
    assert path.exists()


def test_expired_and_revoked(workspace):
    a, _, owner, connect, path, media = workspace
    target = folder(a)
    data = dict(media_id=media, start_ms=0,end_ms=5000,note="Private",request_id=str(uuid4()))
    saved = a.post(target+"/clips",json=data).json()
    item = target+"/clips/"+saved["id"]
    path.unlink()
    row = a.get(target).json()["clips"][0]
    assert not row["available"] and not row.get("media_id")
    assert a.post(target+"/clips",json={**data,"request_id":str(uuid4())}).status_code == 404
    with connect() as c:
        c.execute("DELETE FROM app_camera_access WHERE user_id=%s",(owner,))
    assert not a.get(target).json()["clips"]
    assert "Private" not in a.get(ROOT).text
    assert a.delete(item).status_code == a.patch(item,json={"note":"x"}).status_code == 404
    assert a.post(target+"/clips",json=data).status_code == 404
    a.post("/api/logout")
    assert a.get(ROOT).status_code == 401
