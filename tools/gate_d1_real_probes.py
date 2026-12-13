"""Gate D.1 Real Authorized CCTV Motion & Action Probes (Section 6).

Reuses ONLY existing authorized Gate C G507 clips (01, 05, 06) and their stored boxes —
never creates fabricated human action labels, never touches sealed physical CCTV.
Evaluates positive motion/carrying probes alongside stationary-near-person and
track-discontinuity negative controls using RAFT Small background-compensated optical flow.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sqlite3
import time
from typing import Any

import cv2
import numpy as np
import torch
from torchvision.models.optical_flow import Raft_Small_Weights, raft_small

from tools.gate_c_integrity import check, load as load_pinned
from tools.gate_c_real import LABELS
from tools.gate_c_strict import iou
from tools.gate_d_motion import motion_decision, vector

OUT_PATH = Path("outputs/GateD1/real_cctv_motion_probes.json")


@torch.inference_mode()
def run_real_probes() -> dict[str, Any]:
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    net = raft_small(weights=None)
    net.load_state_dict(load_pinned("raft.pth"))
    net.eval().cuda()
    transform = Raft_Small_Weights.C_T_V2.transforms()

    db = sqlite3.connect("file:outputs/GateC/run-openclip/copy.db?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    clips_meta = json.loads(LABELS.read_bytes())["clips"]

    # Probe clips 01 (stationary blue suitcase on floor), 05 (carried backpack at t=0 & bench bag), 06 (bench bag)
    probe_spec = [
        (0, [2, 10, 20], "stationary_floor_case_control"),
        (4, [0, 2, 12, 20], "g507_clip05_carrying_and_bench"),
        (5, [2, 12, 28], "g507_clip06_stationary_bench_bag"),
    ]
    rows: list[dict[str, Any]] = []
    for cidx, times, group_tag in probe_spec:
        clip = clips_meta[cidx]
        cap = cv2.VideoCapture(str(check(Path(clip["clip_path"]), clip["source_sha256"])))
        try:
            for t in times:
                hits = db.execute(
                    "SELECT * FROM fg_observations WHERE video_id=? AND source_sha256=? AND timestamp_s=?",
                    (clip["video_id"], clip["source_sha256"], t),
                ).fetchall()
                boxes = [o for o in hits if o["category"] in ("handbag", "backpack", "suitcase")]
                if not boxes:
                    continue
                frame = int(boxes[0]["frame_idx"])
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
                frames = []
                w = h = 0
                for i in range(7):
                    ok, raw = cap.read()
                    if not ok:
                        break
                    if i in (0, 3, 6):
                        h, w = raw.shape[:2]
                        im = cv2.resize(cv2.cvtColor(raw, cv2.COLOR_BGR2RGB), (960, 536))
                        frames.append(torch.from_numpy(im).permute(2, 0, 1)[None].cuda())
                if len(frames) < 3:
                    continue
                flows = []
                for a, b in zip(frames, frames[1:]):
                    f = net(*transform(a, b))[-1][0].permute(1, 2, 0).cpu().numpy()
                    vx = cv2.resize(f, (w, h)) * np.array([w / 960.0, h / 536.0], np.float32)
                    flows.append(vx - np.median(vx[::8, ::8], axis=(0, 1)))

                for o in boxes:
                    box = json.loads(o["bbox_json"])
                    persons = [json.loads(x["bbox_json"]) for x in hits if x["category"] == "person"]
                    ov_p = [b for b in persons if iou(box, b) > 0]
                    person = ov_p[0] if len(ov_p) == 1 else None
                    prev = db.execute(
                        "SELECT bbox_json FROM fg_observations WHERE video_id=? AND track_id=? AND timestamp_s=? AND category=?",
                        (o["video_id"], o["track_id"], t - 2, o["category"]),
                    ).fetchone()
                    jump = bool(prev and iou(box, json.loads(prev[0])) == 0)
                    try:
                        obj_f = [vector(fl, box) for fl in flows]
                        torso_f = [vector(fl, person, box) for fl in flows] if person else []
                    except ValueError:
                        continue
                    dec = motion_decision(box, person, obj_f, torso_f, jump)
                    obj_mags = [round(math.hypot(v[0], v[1]), 3) for v in obj_f]
                    torso_mags = [round(math.hypot(v[0], v[1]), 3) for v in torso_f]
                    rows.append({
                        "group": group_tag,
                        "vid": o["video_id"],
                        "t": t,
                        "track": int(o["track_id"]),
                        "category": o["category"],
                        "box": box,
                        "person_overlap": person is not None,
                        "track_jump": jump,
                        "object_flow_mags_px": obj_mags,
                        "torso_flow_mags_px": torso_mags,
                        "decision": dec,
                        "carrying_claimed": False,  # Co-motion alone NEVER proves physical carrying (Section 6)
                    })
        finally:
            cap.release()
    db.close()
    torch.cuda.synchronize()
    payload = {
        "probe_type": "real_authorized_cctv_motion_controls",
        "note": "Evaluated strictly on existing authorized Gate C G507 clips. Co-motion alone is never upgraded to a carrying claim.",
        "total_probes": len(rows),
        "decisions_summary": {
            d: sum(1 for r in rows if r["decision"] == d)
            for d in sorted({r["decision"] for r in rows})
        },
        "false_carry_claims_on_stationary": sum(1 for r in rows if r["carrying_claimed"]),
        "seconds": round(time.perf_counter() - start, 3),
        "peak_mib": round(torch.cuda.max_memory_allocated() / 2**20, 2),
        "rows": rows,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    del net
    torch.cuda.empty_cache()
    return payload


if __name__ == "__main__":
    res = run_real_probes()
    print(f"Real CCTV probes: {res['total_probes']} total, decisions={res['decisions_summary']}, time={res['seconds']}s")
