"""Assemble and verify consolidated Gate D.2 review archive (JarvisTrace-Gate-D2-Review.zip).

Preserves Gate B, Gate D, and Gate D.1 review archives untouched; omits raw video clips,
model binaries, and private credentials; writes SHA256SUMS.txt and validates CRC + digests.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import shutil
import subprocess
import zipfile

OUT_ROOT = Path("outputs/GateD2")
REV_DIR = OUT_ROOT / "review"
DOCS_DIR = Path("docs/rd")


def package_gate_d2_zip() -> Path:
    if REV_DIR.exists():
        shutil.rmtree(REV_DIR)
    REV_DIR.mkdir(parents=True, exist_ok=True)
    raw_dir = REV_DIR / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    media_dir = REV_DIR / "media"
    media_dir.mkdir(parents=True, exist_ok=True)

    # Copy Gate D.2 reports & updated architecture/model-selection/freeze docs
    for md in [
        "GATE_D2_HANDOVER.md",
        "GATE_D2_INTEGRATION_REPORT.md",
        "GATE_D2_RUNTIME_BENCHMARKS.md",
        "FINE_GRAINED_RETRIEVAL_ARCHITECTURE.md",
        "FINAL_MODEL_SELECTION.md",
        "PHYSICAL_EVALUATION_FREEZE.json",
        "INDEPENDENT_VERIFICATION_REPORT.md",
        "GATE_D1_REPORT.md",
    ]:
        src = DOCS_DIR / md
        if src.is_file():
            shutil.copyfile(src, REV_DIR / md)

    # Copy Gate D.2 application services, migration, deployment updates, tools, and tests
    for rel in [
        Path("src/fine_grained/d2_models.py"),
        Path("src/fine_grained/d2_indexing_service.py"),
        Path("src/fine_grained/d2_search_service.py"),
        Path("src/fine_grained/evidence_association.py"),
        Path("src/fine_grained/pg_store.py"),
        Path("src/fine_grained/observation_store.py"),
        Path("src/fine_grained/worker_integration.py"),
        Path("src/fine_grained/vision_worker_app.py"),
        Path("src/fine_grained/vision_rpc.py"),
        Path("src/fine_grained/api_router.py"),
        Path("migrations/versions/0013_d2_siglip768_and_association.py"),
        Path("deploy/docker-compose.yml"),
        Path("deploy/windows/start_jarvistrace.ps1"),
        Path("tools/gate_d2_runtime_benchmark.py"),
        Path("tools/gate_d2_live_windows.py"),
        Path("tools/gate_d2_live_docker.py"),
        Path("tools/gate_d2_physical_freeze.py"),
        Path("tools/gate_d2_package.py"),
        Path("tests/test_gate_d2.py"),
    ]:
        if rel.is_file():
            dst = REV_DIR / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(rel, dst)

    # Copy sanitized machine-readable benchmark & E2E evidence JSONs + logs
    for src, rel_dst in [
        (OUT_ROOT / "runtime_benchmarks.json", raw_dir / "runtime_benchmarks.json"),
        (OUT_ROOT / "native_windows_e2e" / "evidence.json", raw_dir / "native_windows_evidence.json"),
        (OUT_ROOT / "docker_compose_e2e" / "evidence.json", raw_dir / "docker_compose_evidence.json"),
        (OUT_ROOT / "docker_compose_e2e" / "events.jsonl", raw_dir / "docker_compose_events.jsonl"),
        (OUT_ROOT / "postgres_regression.log", raw_dir / "postgres_regression.log"),
        (OUT_ROOT / "freeze_check.json", raw_dir / "freeze_check.json"),
    ]:
        if src.is_file():
            shutil.copyfile(src, rel_dst)

    # Copy verified playback hit PNG frames from Native Windows & Docker E2E runs
    for src, dst_name in [
        (OUT_ROOT / "native_windows_e2e" / "verified_hit_frame.png", "native_windows_verified_hit.png"),
        (OUT_ROOT / "docker_compose_e2e" / "verified_docker_hit.png", "docker_compose_verified_hit.png"),
    ]:
        if src.is_file():
            shutil.copyfile(src, media_dir / dst_name)

    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    (REV_DIR / "checkpoint.txt").write_text(sha + "\n", encoding="utf-8")

    files = sorted(p for p in REV_DIR.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt" and "__pycache__" not in p.parts)
    sums = REV_DIR / "SHA256SUMS.txt"
    sums.write_text(
        "".join(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(REV_DIR).as_posix()}\n" for f in files),
        encoding="utf-8",
    )

    dest = OUT_ROOT / "JarvisTrace-Gate-D2-Review.zip"
    if dest.exists():
        dest.unlink()
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in files + [sums]:
            zf.write(f, f.relative_to(REV_DIR).as_posix())

    with zipfile.ZipFile(dest) as zf:
        if zf.testzip() is not None:
            raise ValueError("ZIP CRC verification failed")
        for line in zf.read("SHA256SUMS.txt").decode("utf-8").splitlines():
            digest, relname = line.split("  ", 1)
            if hashlib.sha256(zf.read(relname)).hexdigest() != digest:
                raise ValueError(f"ZIP digest mismatch: {relname}")
        print(
            f"Verified {dest} ({len(zf.namelist())} entries, {dest.stat().st_size} bytes, "
            f"sha256={hashlib.sha256(dest.read_bytes()).hexdigest()})"
        )
    return dest


if __name__ == "__main__":
    package_gate_d2_zip()
