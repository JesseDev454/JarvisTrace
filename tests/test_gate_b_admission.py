import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.fine_grained.admission import admission
from src.recording_retention import remove_fg_files


@pytest.mark.skipif(os.getenv("GROUP8_TEST_POSTGRES") != "1", reason="PostgreSQL required")
def test_process_contention_and_release(monkeypatch):
    monkeypatch.setenv("JARVISTRACE_FG_BACKEND", "postgres")
    check = """from src.fine_grained.admission import admission_or_idle
with admission_or_idle() as acquired:
    print(int(acquired))
"""
    def acquired():
        return subprocess.check_output([sys.executable,"-c",check],text=True,timeout=30).strip()
    with admission():
        assert acquired() == "0"
        from src.stage12_worker import process_next
        assert process_next(object()) is None  # no call to claim_job
    assert acquired() == "1"
    from src.pg_config import open_database
    from src.fine_grained.admission import admission_or_idle
    with open_database() as demand:
        demand.execute("SELECT pg_advisory_lock_shared(807134, 2)")
        with admission_or_idle() as allowed:
            assert not allowed
        with admission(.5):
            pass


def test_artifact_boundary(tmp_path, monkeypatch):
    monkeypatch.setenv("JARVISTRACE_FG_ARTIFACTS",str(tmp_path))
    vid = "mtx_"+"a"*32
    directory = tmp_path/"crops_and_frames"/vid
    directory.mkdir(parents=True)
    (directory/"frame.jpg").write_bytes(b"example")
    sibling = directory.parent/"keep"
    sibling.touch()
    assert not remove_fg_files("../"+vid)
    assert remove_fg_files(vid) and remove_fg_files(vid)
    assert not directory.exists() and sibling.exists()


def test_notification_retained_until_accepted(tmp_path, monkeypatch):
    from deploy import segment_hook
    class Denied:
        status = 401
        def __init__(self,*args,**kwargs): pass
        def request(self,method,url,data,headers):
            assert method=="POST" and headers["Authorization"]=="Bearer test-only"
        def getresponse(self): return self
        def close(self): pass
    monkeypatch.setattr(segment_hook.http.client, "HTTPConnection", Denied)
    with pytest.raises(RuntimeError):
        segment_hook.notify(tmp_path,"test-only","cam","/recordings/cam/x.mp4")
    pending, = (tmp_path/".notifications").glob("*.pending.json")
    assert "test-only" not in pending.read_text()


def test_sealing_fails_closed(tmp_path):
    from tools.gate_b_seal import init, seal, validate, LABELS
    root = tmp_path/"review"
    init(root)
    with pytest.raises(ValueError, match="Missing sealed"):
        seal(root)
    row = dict.fromkeys(LABELS, "")
    row.update(description="test", reviewer="A", second_reviewer="a", full_review="yes", state="absent")
    with pytest.raises(ValueError):
        validate(row,{})
    row.update(second_reviewer="B")
    validate(row,{})
    row.update(frame_s="4")
    with pytest.raises(ValueError):
        validate(row,{})


def test_inventory_blocks_setup_leakage(tmp_path,monkeypatch):
    from tools import gate_b_seal as s
    root = tmp_path/"review"
    s.init(root)
    monkeypatch.setattr(s,"inspect",lambda path:dict(sha256=path.name))
    with (root/"clips.csv").open("a") as f:
        for i,split in enumerate(("sealed","calibration")):
            (root/str(i)).touch()
            f.write(f"{i},S01,session{i},room,{split},standard,main,Africa/Lagos\n")
    with pytest.raises(ValueError,match="leakage"):
        s.inventory(root)


def test_prompt_switch_uses_public_names_only():
    from types import SimpleNamespace
    import numpy as np
    from src.eval_lab.adapters.detectors import UltralyticsDetectorAdapter
    calls=[]
    detector=UltralyticsDetectorAdapter("world","unused.pt",open_vocab=True,device="cpu")
    detector._model=SimpleNamespace(
        set_classes=lambda names:calls.append(names),
        get_text_pe=lambda names:pytest.fail("Delegated method is not a wrapper capability"),
        predict=lambda *a,**kw:[SimpleNamespace(names={},boxes=None,masks=None)])
    for noun in ("book","book","wallet","book"):
        assert detector.detect(np.zeros((4,4,3),dtype=np.uint8),prompts=[noun])==[]
    assert calls==[["book"],["wallet"],["book"]]
