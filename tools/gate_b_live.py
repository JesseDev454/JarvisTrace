"""Explicit isolated Windows acceptance. Requires an initialized loopback gateb database."""
import hashlib
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import time
from contextlib import ExitStack

import httpx

from src.pg_config import connection_parameters, open_database
from src.stage12_workspace import PostgresWorkspaceStore


def port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for(fn, seconds=120):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        value = fn()
        if value:
            return value
        time.sleep(.5)
    raise TimeoutError("Gate B service deadline exceeded")


def main(clip, *, rerank=False):
    db = connection_parameters()
    if (db["host"], db["dbname"], db["user"]) != ("127.0.0.1", "gateb", "gateb"):
        raise RuntimeError("Disposable gateb database required")
    key = secrets.token_hex(5)
    base = Path("outputs/gateB").resolve()
    run = base / key
    run.mkdir(parents=True)
    print(run)
    api, rpc, rtsp = port(), port(), port()
    pwd, hook, token = (secrets.token_hex(24) for _ in range(3))
    os.environ.update(JARVISTRACE_STORAGE_ROOT=str(base/"managed"),
        JARVISTRACE_MEDIAMTX_RECORDINGS_ROOT=str(run), JARVISTRACE_MEDIAMTX_TOKEN=hook, JARVISTRACE_MEDIAMTX_HOOK_PORT=str(api),
        JARVISTRACE_FG_ARTIFACTS=str(base/"artifacts"), JARVISTRACE_FG_BACKEND="postgres",
        JARVISTRACE_VISION_WORKER_URL=f"http://127.0.0.1:{rpc}",
        JARVISTRACE_INTERNAL_WORKER_TOKEN=token, JARVISTRACE_ENABLE_FINE_GRAINED_INDEXING="1",
        JARVISTRACE_VISION_JOB_LOOP="1", HF_HUB_OFFLINE="1")
    store = PostgresWorkspaceStore()
    store.create_camera(key, "Loopback test", mtx_path=key)
    login = dict(email=f"{key}@example.org", password=pwd)
    store.create_user("Gate B", login["email"], pwd, "investigator", [key])
    config = run/"mediamtx.yml"
    config.write_text(f"""rtspAddress: 127.0.0.1:{rtsp}
rtspTransports: [tcp]
rtmp: no
hls: no
webrtc: no
srt: no
moq: no
pathDefaults:
  record: yes
  recordPath: {run.as_posix()}/%path/%s-%f
  recordSegmentDuration: 60s
  recordDeleteAfter: 0s
  runOnRecordSegmentComplete: powershell -NoProfile -ExecutionPolicy Bypass -File scripts/mediamtx_segment_hook.ps1
paths:
  {key}: {{}}
""")
    with ExitStack() as stack:
        def launch(name, args, listen):
            log = stack.enter_context((run/(name+".log")).open("wb"))
            proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
            def close():
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(15)
            stack.callback(close)
            def ready():
                if proc.poll() is not None:
                    raise RuntimeError(name+" failed")
                with socket.socket() as s:
                    return s.connect_ex(("127.0.0.1", listen)) == 0
            wait_for(ready)
            return proc
        launch("api",[sys.executable,"-m","src.stage12","--port",str(api)],api)
        mtx = launch("mtx",[os.environ["GROUP8_TEST_MEDIAMTX"],str(config)],rtsp)
        c = stack.enter_context(httpx.Client(base_url=f"http://127.0.0.1:{api}",trust_env=False,timeout=100))
        c.post("/api/login",json=login).raise_for_status()
        subprocess.run(["ffmpeg","-v","error","-re","-i",clip,"-an","-c:v","libx264","-preset","veryfast",
            "-bf","0","-g","24","-f","rtsp","-rtsp_transport","tcp",f"rtsp://127.0.0.1:{rtsp}/{key}"],check=True)
        wait_for(lambda: "recording stopped" in (run/"mtx.log").read_text(errors="ignore").lower(),15)
        time.sleep(2)
        segment, = (run/key).glob("*.mp4")
        def notify():
            r = c.post("/api/mediamtx/segment",json=dict(path=key,segment_path=str(segment)),
                       headers={"Authorization":"Bearer "+hook})
            if r.status_code != 202:
                raise RuntimeError(r.text[:200])
            return r.json()
        def registered():
            with open_database() as conn:
                return conn.execute("SELECT video_id FROM mediamtx_segment_events WHERE camera_id=%s",(key,)).fetchone()
        wait_for(registered, 35)
        info = notify()
        print(info)
        assert notify()["duplicate"]
        vid = info["video_id"]
        def state():
            with open_database() as conn:
                row, = conn.execute("SELECT job_id,status,attempt_count,error_message,result_json FROM fg_inference_jobs WHERE video_id=%s",(vid,)).fetchall()
                return row
        assert state()["status"] == "queued"
        print("Captured with vision offline", state())
        from src.stage12_worker import process_next
        while True:
            if rerank:
                # Model lifetime ends with this consumer, before the GPU worker starts.
                output = subprocess.check_output([sys.executable,"-c",
                    "from src.stage12_worker import process_next; import json; print(json.dumps(process_next()))"],
                    text=True,timeout=180)
                processed = json.loads(output.splitlines()[-1])
            else:
                processed = process_next()
            print("stage12", processed)
            if not processed or processed["video_id"] == vid:
                break
        assert processed and processed["status"] == "ready"
        assert processed["fine_grained_status"] == "queued"
        # A separate claimant exits before publication, simulating an interrupted worker.
        subprocess.run([sys.executable, "-c",
            "from src.fine_grained.pg_store import PostgresObservationStore as S; "
            "assert S().claim_fg_job('departed',lease_seconds=1)['video_id']==" + repr(vid)], check=True)
        assert state()["status"] == "running"
        start = time.monotonic()
        launch("vision",[sys.executable,"-m","uvicorn","src.fine_grained.vision_worker_app:create_vision_worker_app",
            "--factory","--port",str(rpc),"--host","127.0.0.1"],rpc)
        assert c.get(f"http://127.0.0.1:{rpc}/internal/health").status_code == 401
        info["startup"] = c.get(f"http://127.0.0.1:{rpc}/internal/health",
            headers={"Authorization": "Bearer "+token}).raise_for_status().json()["warmup"]
        print("Warmup", info["startup"])
        wait_for(lambda: state()["attempt_count"] == 2,60)
        during = time.monotonic()
        concurrent = c.post("/api/search/fine-grained",json=dict(
            query="backpack",camera_id=key,video_id=vid,use_reranker=False))
        info["overlap_request_ms"] = round((time.monotonic()-during)*1000,2)
        info["overlap_status"] = concurrent.status_code
        print("During recovery", concurrent.status_code,info["overlap_request_ms"])
        wait_for(lambda: state()["status"] in ("ready","failed"),360)
        if concurrent.status_code == 503:
            assert concurrent.headers.get("Retry-After") == "2"
            assert "Inference busy" in concurrent.text
            retry = c.post("/api/search/fine-grained", json=dict(
                query="backpack", camera_id=key, video_id=vid, use_reranker=False))
            retry.raise_for_status()
            assert retry.json()["accepted_count"] > 0
            info["after_ready_retry"] = retry.status_code
        print(state())
        assert state()["status"] == "ready"
        info["cold_worker_to_ready_upper_bound_s"] = time.monotonic()-start
        with open_database() as conn:
            for table in ("fg_frames","fg_observations"):
                amounts = conn.execute(f"SELECT count(*) AS total,count(embedding_512) AS indexed FROM {table} WHERE video_id=%s",(vid,)).fetchone()
                assert amounts["total"] == amounts["indexed"] > 0
                info[table]=amounts["total"]
        query = dict(query="backpack",camera_id=key,video_id=vid,use_reranker=False)
        endpoint = "/api/search/fine-grained"
        assert c.post(endpoint,json={**query,"camera_id":"restricted"}).status_code == 403
        if rerank:
            query["use_reranker"] = True
            start = time.monotonic()
            first = c.post(endpoint,json=query).raise_for_status().json()
            info["first_reranked_ms"] = round((time.monotonic()-start)*1000,2)
            assert first["accepted_count"] > 0
        latencies = []
        for _ in range(4):
            start = time.monotonic()
            response = c.post(endpoint,json=query)
            response.raise_for_status()
            latencies.append(round(1000*(time.monotonic()-start),2))
        if rerank:
            info["memory"] = c.get(f"http://127.0.0.1:{rpc}/internal/health",
                headers={"Authorization": "Bearer "+token}).raise_for_status().json()["gpu_manager"]
            assert any(m["model_id"].startswith("reranker:") and m["actual_vram_delta_mb"]>0
                       and m["use_count"]>=5 for m in info["memory"]["loaded_models"])
        data = response.json()
        (run/"search.json").write_text(json.dumps(data,indent=2))
        print("search ms",latencies,data["accepted_count"])
        rec, = c.get("/api/recordings").raise_for_status().json()["recordings"]
        print(rec)
        video = c.get(rec["playback_url"]).raise_for_status().content
        assert hashlib.sha256(video).digest() == hashlib.sha256(segment.read_bytes()).digest()
        (run/"playback.mp4").write_bytes(video)
        hit = next(x for x in data["accepted_results"] if x["best_timestamp_s"] > 0)
        assert hit["video_id"] == vid and "crop_path" not in hit
        ts = hit["best_timestamp_s"]
        subprocess.run(["ffmpeg","-v","error","-i",str(run/"playback.mp4"),"-ss",str(ts),"-frames:v","1",str(run/"frame.png")],check=True)
        with open_database() as conn:
            conn.execute("DELETE FROM app_camera_access WHERE camera_id=%s",(key,))
        assert c.post(endpoint,json={"query":"backpack"}).status_code == 403
        assert c.get(rec["playback_url"]).status_code == 403
        info.update(stage12=processed,search_ms=latencies, timestamp=ts, binding=state(), sha256=hashlib.sha256(video).hexdigest())
        (run/"evidence.json").write_text(json.dumps(info,indent=2,default=str))
        assert concurrent.status_code == 200 or info.get("after_ready_retry") == 200
        print("PASS",info)


if __name__ == "__main__":
    main(sys.argv[1],rerank="--rerank" in sys.argv[2:])
