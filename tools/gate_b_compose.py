"""Run only against a new disposable Compose project, with prebuilt Gate B images."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import time

import httpx


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def until(probe, timeout=420):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        result = probe()
        if result:
            return result
        time.sleep(3)
    raise TimeoutError(probe.__name__)


def exercise(compose, url, clip, log):
    def sql(query):
        return compose("exec", "-T", "postgres", "psql", "-U", "gateb", "-d", "gateb",
                       "-v", "ON_ERROR_STOP=1", "-Atc", query)

    def api():
        return httpx.Client(base_url=url, timeout=120, trust_env=False)

    def vision():
        compose("up", "-d", "--no-build", "--wait", "--wait-timeout", "240", "vision-worker")
        status = admin.get("/api/system/health").raise_for_status().json()
        require(status.get("execution_mode") == "remote_vision_worker", "authenticated RPC")
        code = compose("exec", "-T", "backend", "python", "-c",
                       "import http.client as h;c=h.HTTPConnection('vision-worker',8780,timeout=10);"
                       "c.request('GET','/internal/health');print(c.getresponse().status)")
        require(code == "401", "unauthorized RPC")
        device = compose("exec", "-T", "vision-worker", "python3", "-c",
                         "import torch;print(torch.cuda.get_device_name(0))")
        require("4060" in device, "expected RTX 4060")
        log("authenticated_worker", gpu=device)

    compose("up", "-d", "--no-build", "--wait", "--wait-timeout", "240",
            "proxy", "mediamtx", "finalizations", "legacy-indexer", "backend")
    require(sql("select version_num from alembic_version") == "0012_fg_runtime", "migration")
    require(sql("select extversion from pg_extension where extname='vector'"), "pgvector")
    log("migration")
    key = "test" + secrets.token_hex(4)
    login = dict(email="review@example.org", password=secrets.token_hex(20)+"xA8!")
    with api() as admin, api() as client:
        admin.post("/api/setup/admin", json=dict(display_name="Local reviewer",
                   email="admin@example.org", password=secrets.token_hex(20)+"xA8!")).raise_for_status()
        admin.post("/api/cameras", json=dict(camera_id=key, name="Review", mtx_path=key)).raise_for_status()
        admin.post("/api/users", json=dict(**login, display_name="Review", role="investigator",
                                           cameras=[key])).raise_for_status()
        client.post("/api/login", json=login).raise_for_status()
        compose("cp", str(clip.resolve()), "backend:/tmp/test.mp4")
        compose("exec", "-T", "backend", "ffmpeg", "-v", "error", "-re", "-i", "/tmp/test.mp4",
                "-an", "-c:v", "libx264", "-preset", "veryfast", "-bf", "0", "-g", "24",
                "-f", "rtsp", "-rtsp_transport", "tcp", "rtsp://127.0.0.1:8554/"+key)
        log("published", camera=key)

        def job():
            state = sql("select status from fg_inference_jobs")
            require(state in ("", "queued", "running", "ready"), "failed or duplicate jobs")
            return state

        require(until(job) == "queued", "queue while vision offline")
        log("queued")
        vision()
        until(lambda: job() == "ready")
        counts = {}
        for table in ("fg_frames", "fg_observations"):
            total, indexed = map(int, sql(f"select count(*),count(embedding_512) from {table}").split("|"))
            require(total == indexed > 0, table)
            counts[table] = total
        log("indexed", **counts)
        rec, = client.get("/api/recordings").raise_for_status().json()["recordings"]
        vid = rec["video_id"]
        require(rec["camera_id"] == key and vid == sql("select video_id from fg_inference_jobs"), "scope")
        endpoint = "/api/search/fine-grained"
        body = dict(query="backpack", camera_id=key, video_id=vid, use_reranker=False)
        require(client.post(endpoint, json=dict(body, camera_id="restricted")).status_code == 403, "scope denial")
        for iteration in range(3):
            if iteration == 2:
                compose("stop", "-t", "30", "vision-worker")
                require(compose("ps", "-a", "--format", "{{.ExitCode}}", "vision-worker") in ("0","143"),
                        "worker shutdown")
                vision()
                require(job() == "ready", "restart")
            start = time.monotonic()
            hits = client.post(endpoint, json=body).raise_for_status().json()["accepted_results"]
            elapsed = round(1000*(time.monotonic()-start), 2)
            require(hits and all(h["video_id"] == vid and "crop_path" not in h for h in hits), "hits")
            ts = hits[0]["best_timestamp_s"]
            require(0 <= ts < rec["duration_seconds"], "seek bounds")
            log(("first", "warm", "restart")[iteration], ms=elapsed, timestamp=ts, video=vid)
        video = client.get(rec["playback_url"]).raise_for_status().content
        digest = hashlib.sha256(video).hexdigest()
        require(digest == sql("select source_sha256 from fg_inference_jobs"), "playback hash")
        require(sql("delete from app_camera_access where camera_id='"+key+"'") == "DELETE 1", "revoke")
        require(client.post(endpoint, json=body).status_code == 403, "revoked search")
        require(client.get(rec["playback_url"]).status_code == 403, "revoked playback")
        log("playback_and_revocation", sha256=digest)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("clip", type=Path)
    parser.add_argument("--config-only", action="store_true")
    args = parser.parse_args()
    require(args.clip.is_file(), "missing review clip")
    hub = Path.home()/".cache/huggingface/hub"
    require(hub.is_dir(), "missing cache")
    project = "jtverify" + secrets.token_hex(8)
    dest = Path("outputs/gateB")/project
    dest.mkdir(parents=True)
    print(dest, flush=True)

    def log(event, **fields):
        with (dest/"events.jsonl").open("a") as out:
            print(json.dumps(dict(event=event, time=time.time(), **fields)), file=out)
        print(event, flush=True)

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = dict(os.environ, DB_USER="gateb", DB_NAME="gateb", DB_PASSWORD=secrets.token_hex(32),
               JARVISTRACE_HTTP_PORT=str(port), JARVISTRACE_HF_HUB=str(hub),
               JARVISTRACE_INTERNAL_WORKER_TOKEN=secrets.token_hex(32),
               JARVISTRACE_MEDIAMTX_TOKEN=secrets.token_hex(32))
    override = dest/"images.json"
    services = {name: dict(image="jtgateb384-"+image) for name, image in (
        ("backend","backend"), ("finalizations","backend"), ("legacy-indexer","backend"),
        ("vision-worker","vision-worker"), ("mediamtx","mediamtx"))}
    override.write_text(json.dumps({"services":services}))

    def compose(*cmd):
        result = subprocess.run(["docker", "compose", "-p", project, "-f", "deploy/docker-compose.yml",
                                 "-f", str(override), *cmd], env=env, capture_output=True,
                                text=True, timeout=600)
        if result.returncode:
            log("command_failed", command=cmd[0], code=result.returncode)
            raise RuntimeError("Compose "+cmd[0]+" failed")
        return result.stdout.strip()

    compose("config", "--quiet")
    log("config")
    if args.config_only:
        return
    require(not compose("ps","-aq"), "project collision")
    try:
        exercise(compose, f"http://127.0.0.1:{port}", args.clip, log)
    finally:
        compose("down", "--volumes", "--timeout", "30")
        log("cleaned")
    log("pass")


if __name__ == "__main__":
    main()
