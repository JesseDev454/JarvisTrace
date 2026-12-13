"""Generate a disjoint controlled generalization suite for Gate D.1 (Section 8).

Uses completely new physical item appearances, colors, stickers, OCR strings, positions,
lighting, spatial perspective-ambiguity traps, and temporal transitions (moved, placed,
picked_up, stationary-near-moving-person) so Gate D.1 recovery logic can be evaluated for
generalization strictly separately from the Gate D development fixtures and NEVER touching
the sealed physical CCTV evaluation set.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "datasets_rd" / "gate_d1_generalization"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _bg(w: int = 1280, h: int = 720, warm: bool = True) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    wall = np.array([196, 200, 194] if warm else [176, 184, 196], dtype=np.float32)
    img[: int(h * 0.44), :] = wall.astype(np.uint8)
    desk = np.array([138, 122, 106] if warm else [118, 126, 134], dtype=np.uint8)
    img[int(h * 0.44) :, :] = desk.astype(np.uint8)
    cv2.line(img, (0, int(h * 0.44)), (w, int(h * 0.44)), (72, 66, 60), 3)
    return img


def _draw_chair(img: np.ndarray, x: int, y: int, w: int, h: int) -> list[int]:
    cv2.rectangle(img, (x + 12, y), (x + w - 12, y + int(h * 0.48)), (96, 84, 74), -1)
    cv2.rectangle(img, (x + 12, y), (x + w - 12, y + int(h * 0.48)), (40, 34, 30), 2)
    cv2.rectangle(img, (x, y + int(h * 0.46)), (x + w, y + int(h * 0.65)), (80, 70, 62), -1)
    cv2.rectangle(img, (x, y + int(h * 0.46)), (x + w, y + int(h * 0.65)), (34, 30, 26), 2)
    cv2.rectangle(img, (x + 16, y + int(h * 0.65)), (x + 28, y + h), (48, 44, 42), -1)
    cv2.rectangle(img, (x + w - 28, y + int(h * 0.65)), (x + w - 16, y + h), (48, 44, 42), -1)
    return [x, y, x + w, y + h]


def _draw_laptop(img: np.ndarray, x: int, y: int, w: int, h: int, *, color: tuple[int, int, int], sticker: str | None = None) -> list[int]:
    cv2.rectangle(img, (x, y), (x + w, y + h), color, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), (60, 64, 70), 2)
    cv2.rectangle(img, (x + int(w * 0.14), y + h - 8), (x + int(w * 0.86), y + h - 2), (76, 80, 86), -1)
    if sticker == "green_triangle":
        cx, cy = x + int(w * 0.70), y + int(h * 0.42)
        r = max(14, int(min(w, h) * 0.18))
        pts = np.array([[cx, cy - r], [cx - r, cy + r], [cx + r, cy + r]], np.int32)
        cv2.fillPoly(img, [pts], (32, 188, 62))
        cv2.polylines(img, [pts], True, (240, 250, 240), 2)
    elif sticker == "mit":
        sx1, sy1 = x + int(w * 0.18), y + int(h * 0.26)
        sx2, sy2 = x + int(w * 0.56), y + int(h * 0.62)
        cv2.rectangle(img, (sx1, sy1), (sx2, sy2), (245, 245, 245), -1)
        cv2.rectangle(img, (sx1, sy1), (sx2, sy2), (165, 28, 32), 3)
        cv2.putText(img, "MIT", (sx1 + 14, sy1 + int((sy2 - sy1) * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, 1.05, (165, 28, 32), 3, cv2.LINE_AA)
    return [x, y, x + w, y + h]


def _draw_bottle(img: np.ndarray, x: int, y: int, w: int, h: int, *, body: tuple[int, int, int], cap: tuple[int, int, int], text: str = "AQUA") -> list[int]:
    cap_h = max(12, int(h * 0.17))
    neck_h = max(8, int(h * 0.10))
    cv2.rectangle(img, (x + int(w * 0.24), y), (x + int(w * 0.76), y + cap_h), cap, -1)
    cv2.rectangle(img, (x + int(w * 0.24), y), (x + int(w * 0.76), y + cap_h), (24, 24, 24), 1)
    cv2.rectangle(img, (x + int(w * 0.28), y + cap_h), (x + int(w * 0.72), y + cap_h + neck_h), (218, 224, 230), -1)
    by1 = y + cap_h + neck_h
    cv2.rectangle(img, (x, by1), (x + w, y + h), body, -1)
    cv2.rectangle(img, (x, by1), (x + w, y + h), (35, 35, 40), 2)
    if text:
        ly1 = by1 + int((y + h - by1) * 0.26)
        ly2 = by1 + int((y + h - by1) * 0.62)
        cv2.rectangle(img, (x + 2, ly1), (x + w - 2, ly2), (246, 246, 248), -1)
        cv2.putText(img, text, (x + 6, ly2 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (22, 24, 30), 1, cv2.LINE_AA)
    return [x, y, x + w, y + h]


def _draw_notebook(img: np.ndarray, x: int, y: int, w: int, h: int, *, color: tuple[int, int, int], text: str) -> list[int]:
    cv2.rectangle(img, (x, y), (x + w, y + h), color, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), (28, 28, 32), 2)
    for sy in range(y + 12, y + h - 8, max(12, h // 12)):
        cv2.circle(img, (x + 5, sy), 4, (224, 226, 232), 2)
    lx1, ly1 = x + int(w * 0.16), y + int(h * 0.22)
    lx2, ly2 = x + int(w * 0.88), y + int(h * 0.50)
    cv2.rectangle(img, (lx1, ly1), (lx2, ly2), (246, 246, 242), -1)
    cv2.rectangle(img, (lx1, ly1), (lx2, ly2), (38, 38, 38), 1)
    cv2.putText(img, text, (lx1 + 10, ly1 + int((ly2 - ly1) * 0.68)), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (18, 22, 28), 2, cv2.LINE_AA)
    return [x, y, x + w, y + h]


def _draw_textbook(img: np.ndarray, x: int, y: int, w: int, h: int, *, color: tuple[int, int, int], lines: list[str], illustration: bool) -> list[int]:
    cv2.rectangle(img, (x, y), (x + w, y + h), color, -1)
    cv2.rectangle(img, (x, y), (x + 14, y + h), tuple(max(0, c - 30) for c in color), -1)
    cv2.rectangle(img, (x + w - 6, y + 4), (x + w, y + h - 4), (240, 236, 224), -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), (20, 24, 42), 2)
    ty = y + int(h * 0.20)
    for ln in lines:
        cv2.putText(img, ln, (x + 22, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (248, 248, 248), 2, cv2.LINE_AA)
        ty += 34
    if illustration:
        cx, cy = x + int(w * 0.54), y + int(h * 0.72)
        r = max(16, int(min(w, h) * 0.16))
        cv2.circle(img, (cx, cy), r, (248, 248, 248), 2)
        cv2.rectangle(img, (cx - r, cy - r), (cx + r, cy + r), (248, 248, 248), 2)
    return [x, y, x + w, y + h]


def _draw_backpack(img: np.ndarray, x: int, y: int, w: int, h: int, *, body: tuple[int, int, int], yellow_stripes: bool, red_zipper: bool) -> list[int]:
    cv2.ellipse(img, (x + w // 2, y + 12), (w // 5, 12), 0, 180, 360, (44, 48, 56), 5)
    cv2.rectangle(img, (x + 6, y + 14), (x + w - 6, y + h), body, -1)
    cv2.rectangle(img, (x + 6, y + 14), (x + w - 6, y + h), (18, 20, 28), 2)
    px1, py1 = x + int(w * 0.16), y + int(h * 0.48)
    px2, py2 = x + int(w * 0.84), y + h - 10
    cv2.rectangle(img, (px1, py1), (px2, py2), tuple(min(255, c + 14) for c in body), -1)
    cv2.rectangle(img, (px1, py1), (px2, py2), (20, 22, 30), 2)
    if yellow_stripes:
        cv2.rectangle(img, (x + int(w * 0.22), y + 20), (x + int(w * 0.30), y + int(h * 0.44)), (242, 214, 42), -1)
        cv2.rectangle(img, (x + int(w * 0.70), y + 20), (x + int(w * 0.78), y + int(h * 0.44)), (242, 214, 42), -1)
    if red_zipper:
        cv2.line(img, (px1 + 4, py1 + 6), (px2 - 4, py1 + 6), (225, 28, 36), 5)
        cv2.rectangle(img, (px2 - 18, py1 + 2), (px2 - 6, py1 + 16), (235, 36, 42), -1)
    else:
        cv2.line(img, (px1 + 4, py1 + 6), (px2 - 4, py1 + 6), (92, 96, 104), 3)
    return [x, y, x + w, y + h]


def _draw_person_silhouette(img: np.ndarray, cx: int, y_top: int) -> list[int]:
    # Head + torso + legs walking past background (distinct from stationary objects)
    cv2.circle(img, (cx, y_top + 28), 24, (195, 165, 140), -1)
    cv2.rectangle(img, (cx - 38, y_top + 54), (cx + 38, y_top + 185), (58, 108, 164), -1)
    cv2.rectangle(img, (cx - 30, y_top + 185), (cx - 6, y_top + 295), (42, 46, 54), -1)
    cv2.rectangle(img, (cx + 6, y_top + 185), (cx + 30, y_top + 295), (42, 46, 54), -1)
    return [cx - 38, y_top + 4, cx + 38, y_top + 295]


def _write_mp4(path: Path, frames_rgb: list[np.ndarray], fps: float = 4.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames_rgb[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    try:
        for fr in frames_rgb:
            writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()


def generate_generalization_suite() -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    clips_dir = OUT_DIR / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    fps = 4.0
    n_frames = 48  # 12.0s @ 4 fps, matching Gate D sampling cadence (0, 16, 32 -> 0s, 4s, 8s)

    clips_meta: list[dict[str, Any]] = []

    # ---- Clip G01: New desk (silver/dark laptops with green triangle & MIT sticker, red bottle moving, CSC 301 notebook) ----
    frames1: list[np.ndarray] = []
    gt1: list[dict[str, Any]] = []
    for f in range(n_frames):
        t = f / fps
        im = _bg(warm=True)
        # Red bottle with yellow cap starts beside MIT laptop (x=485) for t<4.0s, moves during t=4.0..7.0s to x=1120!
        if t < 4.0:
            bx = 485
        elif t <= 7.0:
            alpha = (t - 4.0) / 3.0
            bx = int(round(485 + alpha * (1120 - 485)))
        else:
            bx = 1120
        b_lap_mit = _draw_laptop(im, 160, 360, 280, 185, color=(32, 36, 44), sticker="mit")
        b_bot_red = _draw_bottle(im, bx, 355, 68, 180, body=(188, 36, 40), cap=(242, 212, 32), text="AQUA")
        b_lap_tri = _draw_laptop(im, 600, 360, 280, 185, color=(34, 38, 44), sticker="green_triangle")
        b_nb_csc = _draw_notebook(im, 910, 365, 190, 215, color=(122, 82, 48), text="CSC 301")
        frames1.append(im)
        gt1.append({
            "frame_idx": f,
            "timestamp_s": round(t, 3),
            "objects": [
                {"track_id": 1, "object_id": "gen_laptop_mit", "label": "laptop", "aliases": ["black laptop"], "bbox_xyxy": b_lap_mit, "attributes": {"color": "black", "marking": "MIT sticker"}, "ocr_text": "MIT"},
                {"track_id": 2, "object_id": "gen_bottle_red_ycap", "label": "bottle", "aliases": ["water bottle"], "bbox_xyxy": b_bot_red, "attributes": {"color": "red", "component": "yellow cap"}, "ocr_text": "AQUA"},
                {"track_id": 3, "object_id": "gen_laptop_green_tri", "label": "laptop", "aliases": ["black laptop"], "bbox_xyxy": b_lap_tri, "attributes": {"color": "black", "marking": "green triangle sticker"}, "ocr_text": ""},
                {"track_id": 4, "object_id": "gen_notebook_csc301", "label": "notebook", "aliases": ["book", "spiral notebook"], "bbox_xyxy": b_nb_csc, "attributes": {"color": "brown", "binding": "spiral"}, "ocr_text": "CSC 301"},
            ],
        })
    p1 = clips_dir / "gen_01_office_stickers_motion.mp4"
    _write_mp4(p1, frames1, fps)
    clips_meta.append({
        "video_id": "gen_01_office_stickers_motion",
        "clip_path": str(p1),
        "source_sha256": sha256_file(p1),
        "camera_id": "GEN-CAM-01",
        "fps": fps,
        "duration_seconds": 12.0,
        "condition": "clean_generalization",
        "movement_events": [{"object_id": "gen_bottle_red_ycap", "event": "moved", "start_seconds": 4.0, "end_seconds": 7.0}],
        "frames_gt": gt1,
    })

    # ---- Clip G02: Lounge placement (blue backpack w/ yellow stripes + red zipper placed on chair at t=4s) + Deep Learning vs Compiler Design + wall-perspective trap ----
    frames2: list[np.ndarray] = []
    gt2: list[dict[str, Any]] = []
    for f in range(n_frames):
        t = f / fps
        im = _bg(warm=False)
        b_chair = _draw_chair(im, 880, 270, 250, 390)
        b_dl = _draw_textbook(im, 120, 355, 220, 265, color=(32, 74, 168), lines=["Deep", "Learning"], illustration=True)
        b_cd = _draw_textbook(im, 390, 355, 220, 265, color=(32, 74, 168), lines=["Compiler", "Design"], illustration=False)
        # Wall-mounted high bottle/cylinder at y=35..145 horizontally close to textbook x=650 (perspective-ambiguous!)
        b_wall_item = _draw_bottle(im, 645, 35, 58, 120, body=(44, 150, 78), cap=(28, 28, 32), text="")
        objs = [
            {"track_id": 1, "object_id": "gen_chair_lounge", "label": "chair", "aliases": ["seat"], "bbox_xyxy": b_chair, "attributes": {"color": "brown"}, "ocr_text": ""},
            {"track_id": 2, "object_id": "gen_textbook_dl", "label": "textbook", "aliases": ["book"], "bbox_xyxy": b_dl, "attributes": {"color": "blue", "marking": "white cover illustration"}, "ocr_text": "Deep Learning"},
            {"track_id": 3, "object_id": "gen_textbook_cd", "label": "textbook", "aliases": ["book"], "bbox_xyxy": b_cd, "attributes": {"color": "blue"}, "ocr_text": "Compiler Design"},
            {"track_id": 4, "object_id": "gen_wall_bottle_high", "label": "bottle", "aliases": ["water bottle"], "bbox_xyxy": b_wall_item, "attributes": {"color": "green", "component": "black cap"}, "ocr_text": ""},
        ]
        if t >= 3.5:
            b_bp = _draw_backpack(im, 918, 305, 174, 205, body=(28, 42, 78), yellow_stripes=True, red_zipper=True)
            objs.append({
                "track_id": 5, "object_id": "gen_backpack_navy_redzip", "label": "backpack", "aliases": ["bag"],
                "bbox_xyxy": b_bp, "attributes": {"color": "blue", "marking": "yellow stripes and red zipper"}, "ocr_text": "",
            })
        frames2.append(im)
        gt2.append({"frame_idx": f, "timestamp_s": round(t, 3), "objects": objs})
    p2 = clips_dir / "gen_02_lounge_placement_books.mp4"
    _write_mp4(p2, frames2, fps)
    clips_meta.append({
        "video_id": "gen_02_lounge_placement_books",
        "clip_path": str(p2),
        "source_sha256": sha256_file(p2),
        "camera_id": "GEN-CAM-02",
        "fps": fps,
        "duration_seconds": 12.0,
        "condition": "clean_generalization",
        "movement_events": [{"object_id": "gen_backpack_navy_redzip", "event": "placed", "start_seconds": 3.5, "end_seconds": 4.5}],
        "frames_gt": gt2,
    })

    # ---- Clip G03: Pick-up event (green bottle removed at t=4s) + stationary plain backpack on chair + person walking past stationary plain laptop ----
    frames3: list[np.ndarray] = []
    gt3: list[dict[str, Any]] = []
    for f in range(n_frames):
        t = f / fps
        im = _bg(warm=True)
        # Moving person walking left-to-right across background behind stationary plain laptop
        px = int(round(120 + (t / 12.0) * 650))
        b_person = _draw_person_silhouette(im, px, 110)
        b_chair3 = _draw_chair(im, 920, 270, 250, 390)
        b_plain_bp = _draw_backpack(im, 958, 305, 174, 205, body=(32, 40, 62), yellow_stripes=False, red_zipper=False)
        b_plain_lap = _draw_laptop(im, 260, 380, 260, 175, color=(34, 36, 40), sticker=None)
        objs = [
            {"track_id": 1, "object_id": "gen_person_walker", "label": "person", "aliases": [], "bbox_xyxy": b_person, "attributes": {}, "ocr_text": ""},
            {"track_id": 2, "object_id": "gen_chair_neg", "label": "chair", "aliases": ["seat"], "bbox_xyxy": b_chair3, "attributes": {"color": "brown"}, "ocr_text": ""},
            {"track_id": 3, "object_id": "gen_plain_backpack", "label": "backpack", "aliases": ["bag"], "bbox_xyxy": b_plain_bp, "attributes": {"color": "blue"}, "ocr_text": ""},
            {"track_id": 4, "object_id": "gen_plain_black_laptop", "label": "laptop", "aliases": ["black laptop"], "bbox_xyxy": b_plain_lap, "attributes": {"color": "black"}, "ocr_text": ""},
        ]
        # Bottle sits on desk for t < 4.5s, picked up and absent for t >= 4.5s (so present at f=0,16; absent at f=32!)
        if t < 4.5:
            b_pick_bot = _draw_bottle(im, 640, 355, 68, 178, body=(42, 148, 72), cap=(240, 240, 240), text="PURE")
            objs.append({
                "track_id": 5, "object_id": "gen_bottle_picked_up", "label": "bottle", "aliases": ["water bottle"],
                "bbox_xyxy": b_pick_bot, "attributes": {"color": "green", "component": "white cap"}, "ocr_text": "PURE",
            })
        frames3.append(im)
        gt3.append({"frame_idx": f, "timestamp_s": round(t, 3), "objects": objs})
    p3 = clips_dir / "gen_03_pickup_and_negatives.mp4"
    _write_mp4(p3, frames3, fps)
    clips_meta.append({
        "video_id": "gen_03_pickup_and_negatives",
        "clip_path": str(p3),
        "source_sha256": sha256_file(p3),
        "camera_id": "GEN-CAM-03",
        "fps": fps,
        "duration_seconds": 12.0,
        "condition": "clean_generalization",
        "movement_events": [{"object_id": "gen_bottle_picked_up", "event": "picked_up", "start_seconds": 3.5, "end_seconds": 5.5}],
        "frames_gt": gt3,
    })

    queries = [
        # 12 positive generalization queries across all capabilities
        {"query_id": "gq01", "query": "Find a laptop with a MIT sticker", "capability": "ocr", "present": True, "target_videos": ["gen_01_office_stickers_motion"], "target_object_ids": ["gen_laptop_mit"]},
        {"query_id": "gq02", "query": "Find a black laptop with a green sticker", "capability": "distinctive_feature", "present": True, "target_videos": ["gen_01_office_stickers_motion"], "target_object_ids": ["gen_laptop_green_tri"]},
        {"query_id": "gq03", "query": "Find a red bottle with a yellow cap", "capability": "attribute", "present": True, "target_videos": ["gen_01_office_stickers_motion"], "target_object_ids": ["gen_bottle_red_ycap"]},
        {"query_id": "gq04", "query": "Find a notebook labeled CSC 301", "capability": "ocr", "present": True, "target_videos": ["gen_01_office_stickers_motion"], "target_object_ids": ["gen_notebook_csc301"]},
        {"query_id": "gq05", "query": "Find a textbook titled Deep Learning", "capability": "ocr", "present": True, "target_videos": ["gen_02_lounge_placement_books"], "target_object_ids": ["gen_textbook_dl"]},
        {"query_id": "gq06", "query": "Find a blue textbook with a white cover illustration", "capability": "distinctive_feature", "present": True, "target_videos": ["gen_02_lounge_placement_books"], "target_object_ids": ["gen_textbook_dl"]},
        {"query_id": "gq07", "query": "Find a backpack with a red zipper", "capability": "distinctive_feature", "present": True, "target_videos": ["gen_02_lounge_placement_books"], "target_object_ids": ["gen_backpack_navy_redzip"]},
        {"query_id": "gq08", "query": "Find a bottle beside a laptop", "capability": "spatial", "present": True, "target_videos": ["gen_01_office_stickers_motion"], "target_object_ids": ["gen_bottle_red_ycap"], "relevant_intervals": [{"video_id": "gen_01_office_stickers_motion", "start_seconds": 0.0, "end_seconds": 4.25}]},
        {"query_id": "gq09", "query": "Find a backpack on a chair", "capability": "spatial", "present": True, "target_videos": ["gen_02_lounge_placement_books", "gen_03_pickup_and_negatives"], "target_object_ids": ["gen_backpack_navy_redzip", "gen_plain_backpack"]},
        {"query_id": "gq10", "query": "Find when a bottle was moved", "capability": "temporal", "present": True, "target_videos": ["gen_01_office_stickers_motion"], "target_object_ids": ["gen_bottle_red_ycap"], "relevant_intervals": [{"video_id": "gen_01_office_stickers_motion", "start_seconds": 3.5, "end_seconds": 7.5}]},
        {"query_id": "gq11", "query": "Find when a backpack was placed on a chair", "capability": "temporal", "present": True, "target_videos": ["gen_02_lounge_placement_books"], "target_object_ids": ["gen_backpack_navy_redzip"], "relevant_intervals": [{"video_id": "gen_02_lounge_placement_books", "start_seconds": 3.0, "end_seconds": 5.0}]},
        {"query_id": "gq12", "query": "Find when a bottle was picked up", "capability": "temporal", "present": True, "target_videos": ["gen_03_pickup_and_negatives"], "target_object_ids": ["gen_bottle_picked_up"], "relevant_intervals": [{"video_id": "gen_03_pickup_and_negatives", "start_seconds": 3.5, "end_seconds": 5.5}]},
        # 6 hard negative & perspective-abstention queries
        {"query_id": "gn01", "query": "Find an umbrella", "capability": "negative_absent_category", "present": False, "target_videos": [], "target_object_ids": []},
        {"query_id": "gn02", "query": "Find a notebook labeled BIO 999", "capability": "negative_wrong_ocr", "present": False, "target_videos": [], "target_object_ids": []},
        {"query_id": "gn03", "query": "Find a backpack with a red zipper", "capability": "negative_scoped_distractor", "present": False, "scope_videos": ["gen_03_pickup_and_negatives"], "target_videos": [], "target_object_ids": []},
        {"query_id": "gn04", "query": "Find a black laptop with a green sticker", "capability": "negative_scoped_distractor", "present": False, "scope_videos": ["gen_03_pickup_and_negatives"], "target_videos": [], "target_object_ids": []},
        {"query_id": "gn05", "query": "Find when a backpack was placed on a chair", "capability": "negative_stationary_not_placed", "present": False, "scope_videos": ["gen_03_pickup_and_negatives"], "target_videos": [], "target_object_ids": []},
        {"query_id": "gn06", "query": "Find a bottle beside a textbook", "capability": "negative_perspective_ambiguous", "present": False, "scope_videos": ["gen_02_lounge_placement_books"], "target_videos": [], "target_object_ids": []},
    ]

    manifest = {
        "schema_version": "jarvistrace-gate-d1-generalization-v1",
        "dataset_type": "controlled_synthetic_generalization_fixture",
        "disclaimer": "Disjoint synthetic generalization fixtures with new item appearances, colors, labels, spatial perspective traps, and temporal events. Reported strictly separately from Gate D dev and NEVER replacing sealed physical CCTV.",
        "clips": clips_meta,
        "queries": queries,
    }
    mpath = OUT_DIR / "generalization_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    m = generate_generalization_suite()
    print(f"Generated {len(m['clips'])} generalization clips and {len(m['queries'])} queries at {OUT_DIR}")
