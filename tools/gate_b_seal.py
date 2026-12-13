"""Offline double-review collection. No inference, retrieval, or evaluation imports."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

CLIPS = "file protocol session setup split lighting take timezone".split()
LABELS = "sha256 description feature state start_s end_s frame_s x y width height feature_width_px distance_m ruler_30cm_px reviewer second_reviewer full_review".split()


def init(root):
    root.mkdir(parents=True, exist_ok=False)
    for name, fields in (("clips", CLIPS), ("labels", LABELS)):
        with (root / (name+".csv")).open("x", newline="") as stream:
            csv.writer(stream).writerow(fields)


def records(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != fields:
            raise ValueError(path)
        for row in reader:
            yield {key:value.strip() for key,value in row.items()}


def inspect(path):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream,"sha256").hexdigest()
    data = json.loads(subprocess.check_output(["ffprobe","-v","error","-show_streams",
        "-show_format","-of","json",str(path)]))
    video, = [s for s in data["streams"] if s["codec_type"]=="video"]
    duration = float(data["format"]["duration"])
    if not (60 <= duration < 86400) or any(s["codec_type"]=="audio" for s in data["streams"]):
        raise ValueError("Need a silent take of at least 60 seconds")
    from fractions import Fraction
    rate = Fraction(video["avg_frame_rate"])
    if (video["codec_name"]!="h264" or video["width"]!=1920 or video["height"]!=1080
            or not (15 <= rate <= 30)):
        raise ValueError("Use original H.264 1080p at constant 15-30 fps (Tapo C200 native 15/20/25/30 fps)")
    # Check actual decoded PTS: allow <= 20ms Wi-Fi RTSP 90 kHz container jitter while rejecting dropped frames or VFR drift.
    tick = Fraction(video["time_base"])
    pts_tol = max(tick, Fraction(1, 50))
    interval = 1 / rate
    frames = json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0",
        "-show_entries","frame=best_effort_timestamp","-of","json",str(path)]))["frames"]
    if not frames or len(frames)*interval < 60:
        raise ValueError("Insufficient decoded frames")
    first = int(frames[0]["best_effort_timestamp"])
    for i, frame in enumerate(frames):
        if abs((int(frame["best_effort_timestamp"])-first)*tick - i*interval) > pts_tol:
            raise ValueError("Non-uniform presentation times")
    bit_rate_bps = int(data["format"].get("bit_rate") or video.get("bit_rate") or 0)
    return dict(sha256=digest, duration=duration, width=video["width"], height=video["height"],
                codec=video["codec_name"], rate=video["avg_frame_rate"],
                bitrate_kbps=round(bit_rate_bps / 1000.0, 1) if bit_rate_bps > 0 else None)


def inventory(root):
    clips = {}
    assignments = {}
    protocols = {}
    for row in records(root/"clips.csv", CLIPS):
        path = (root/row["file"]).resolve(strict=True)
        if not path.is_relative_to(root.resolve()) or not all(row.values()):
            raise ValueError("Incomplete or unsafe source")
        split = row["split"]
        if split not in ("calibration","sealed"):
            raise ValueError(split)
        for key in ("session","setup"):
            if assignments.setdefault((key,row[key].casefold()),split)!=split:
                raise ValueError("Partition leakage")
        if protocols.setdefault(row["session"].casefold(),row["protocol"]) != row["protocol"]:
            raise ValueError("Separate physical sessions required for each protocol")
        meta = inspect(path)
        if meta["sha256"] in clips:
            raise ValueError("Duplicate footage")
        clips[meta["sha256"]] = dict(**row, **meta)
    return clips


def validate(row, clip):
    if not all(row[k] for k in ["description","reviewer","second_reviewer"]) or (
            row["reviewer"].casefold()==row["second_reviewer"].casefold() or row["full_review"]!="yes"):
        raise ValueError("Two reviewers and full review required")
    if row["state"]=="absent":
        if any(row[k] for k in LABELS[4:14]):
            raise ValueError("No evidence coordinates for absence")
        return
    if row["state"] not in ("visible","obscured","unreadable","uncertain"):
        raise ValueError("Unknown state")
    a,b,t,x,y,w,h,f,d,r = (float(row[k]) for k in LABELS[4:14])
    if not (0 <= a <= t < b <= clip["duration"] and 0 <= x < x+w <= clip["width"]
            and 0 <= y < y+h <= clip["height"] and 0 <= f <= w and 0 < d < 100
            and 0 < r <= clip["width"] and row["feature"]):
        raise ValueError("Invalid interval, dimensions or calibration")


def seal(root):
    clips = inventory(root)
    needed = {(f"S{i:02}",light,take) for i in range(1,7)
              for light in ("standard","dim","backlit")
              for take in (("case","bag") if i==6 else ("main",))}
    actual = {(c["protocol"],c["lighting"],c["take"]) for c in clips.values() if c["split"]=="sealed"}
    if not needed <= actual:
        raise ValueError("Missing sealed takes: "+str(sorted(needed-actual)))
    labels = list(records(root/"labels.csv",LABELS))
    states = {}
    for row in labels:
        validate(row, clips[row["sha256"]])
        key = (row["sha256"],row["description"].casefold(),row["feature"].casefold())
        if states.setdefault(key,row["state"]=="absent") != (row["state"]=="absent"):
            raise ValueError("Conflicting absence")
    if {r["sha256"] for r in labels} != set(clips):
        raise ValueError("Unreviewed sources")
    payload = json.dumps(dict(version=1,clips=clips,labels=labels),sort_keys=True,indent=2).encode()
    digest = hashlib.sha256(payload).hexdigest()
    with (root/"manifest.json").open("xb") as f:
        f.write(payload)
    print("Store this digest separately under independent custody",digest)


if __name__=="__main__":
    command, directory = sys.argv[1:]
    root = Path(directory)
    if command=="init":
        init(root)
    elif command=="inventory":
        print(json.dumps(inventory(root),indent=2))
    elif command=="seal":
        seal(root)
    else:
        raise SystemExit("Use init, inventory or seal and a private directory")
