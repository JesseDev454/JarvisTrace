"""Generate controlled fine-grained portable-object engineering fixtures (Milestone R2).

IMPORTANT PROVENANCE NOTICE:
These clips and stills are explicitly tagged as ``controlled_synthetic_engineering_fixture``.
They are NEVER represented as real CCTV recordings or human-confirmed operational footage.
They complement the real authorized CCTV datasets (MEVID G507, JT-V01..03, CAP, CAVIAR)
by supplying exact ground truth for stickers, book titles, course labels, spatial geometry,
movement boundaries, reference photos, and hard same-category distractors.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "datasets_rd" / "controlled_fine_grained"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _draw_room_bg(w: int = 1280, h: int = 720, dark: bool = False) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # Wall gradient
    wall_top = np.array([185, 192, 200], dtype=np.float32) if not dark else np.array([58, 62, 68], dtype=np.float32)
    wall_bot = np.array([155, 162, 170], dtype=np.float32) if not dark else np.array([42, 46, 52], dtype=np.float32)
    for y in range(int(h * 0.42)):
        t = y / max(1, int(h * 0.42))
        img[y, :] = (wall_top * (1 - t) + wall_bot * t).astype(np.uint8)
    # Wooden desk surface
    desk_c = np.array([172, 140, 108], dtype=np.float32) if not dark else np.array([64, 52, 40], dtype=np.float32)
    img[int(h * 0.42) :, :] = desk_c.astype(np.uint8)
    # Subtle wood grain lines for realistic texture (also tests feature matchers)
    rng = np.random.default_rng(101)
    for y in range(int(h * 0.42), h, 6):
        delta = int(rng.integers(-6, 7))
        c = np.clip(desk_c + delta, 0, 255).astype(np.uint8)
        cv2.line(img, (0, y), (w, y), tuple(int(v) for v in c), 1)
    # Desk front bevel
    cv2.line(img, (0, int(h * 0.42)), (w, int(h * 0.42)), (95, 75, 55) if not dark else (30, 24, 18), 3)
    return img


def _draw_chair(img: np.ndarray, x: int, y: int, w: int, h: int, dark: bool = False) -> tuple[int, int, int, int]:
    col = (70, 76, 86) if not dark else (32, 36, 42)
    seat_col = (55, 62, 72) if not dark else (26, 30, 36)
    # Backrest
    cv2.rectangle(img, (x + 10, y), (x + w - 10, y + int(h * 0.48)), col, -1)
    cv2.rectangle(img, (x + 10, y), (x + w - 10, y + int(h * 0.48)), (30, 34, 40), 2)
    # Seat
    cv2.rectangle(img, (x, y + int(h * 0.46)), (x + w, y + int(h * 0.64)), seat_col, -1)
    cv2.rectangle(img, (x, y + int(h * 0.46)), (x + w, y + int(h * 0.64)), (25, 28, 34), 2)
    # Legs
    cv2.rectangle(img, (x + 14, y + int(h * 0.64)), (x + 26, y + h), (45, 48, 52), -1)
    cv2.rectangle(img, (x + w - 26, y + int(h * 0.64)), (x + w - 14, y + h), (45, 48, 52), -1)
    return (x, y, x + w, y + h)


def _draw_laptop(
    img: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    *,
    body_color: tuple[int, int, int] = (28, 30, 34),
    sticker: str | None = None,
    open_screen: bool = False,
) -> tuple[int, int, int, int]:
    # Closed lid / open laptop
    lid_h = int(h * 0.72) if open_screen else h
    cv2.rectangle(img, (x, y), (x + w, y + lid_h), body_color, -1)
    cv2.rectangle(img, (x, y), (x + w, y + lid_h), (85, 88, 94), 2)
    # Subtle bevel and keyboard hinge
    cv2.rectangle(img, (x + 4, y + 4), (x + w - 4, y + lid_h - 4), (42, 45, 50), 1)
    if open_screen:
        # Screen panel
        cv2.rectangle(img, (x + 10, y + 10), (x + w - 10, y + lid_h - 10), (195, 210, 228), -1)
        # Base keyboard deck
        pts = np.array([[x, y + lid_h], [x + w, y + lid_h], [x + w + 14, y + h], [x - 14, y + h]], np.int32)
        cv2.fillPoly(img, [pts], (45, 48, 54))
        cv2.polylines(img, [pts], True, (80, 84, 90), 2)
    else:
        # Hinge bar
        cv2.rectangle(img, (x + int(w * 0.12), y + h - 8), (x + int(w * 0.88), y + h - 2), (65, 68, 72), -1)

    if sticker == "red_circle":
        cx, cy = x + int(w * 0.72), y + int(lid_h * 0.36)
        r = max(8, int(min(w, lid_h) * 0.16))
        cv2.circle(img, (cx, cy), r, (220, 32, 36), -1)
        cv2.circle(img, (cx, cy), r, (250, 210, 210), 2)
        cv2.circle(img, (cx, cy), max(3, r // 3), (245, 245, 245), -1)
    elif sticker == "nasa":
        sx1, sy1 = x + int(w * 0.18), y + int(lid_h * 0.25)
        sx2, sy2 = x + int(w * 0.56), y + int(lid_h * 0.60)
        cv2.rectangle(img, (sx1, sy1), (sx2, sy2), (240, 244, 248), -1)
        cv2.rectangle(img, (sx1, sy1), (sx2, sy2), (25, 65, 165), 3)
        font_scale = max(0.45, (sx2 - sx1) / 105.0)
        cv2.putText(
            img, "NASA", (sx1 + 8, sy1 + int((sy2 - sy1) * 0.70)),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (22, 58, 162), max(2, int(font_scale * 2.5)), cv2.LINE_AA
        )
    elif sticker == "blue_star":
        cx, cy = x + int(w * 0.5), y + int(lid_h * 0.5)
        r = max(8, int(min(w, lid_h) * 0.18))
        cv2.drawMarker(img, (cx, cy), (40, 145, 245), cv2.MARKER_STAR, r * 2, 3)

    return (x, y, x + w, y + h)


def _draw_bottle(
    img: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    *,
    body_color: tuple[int, int, int] = (55, 125, 205),
    cap_color: tuple[int, int, int] = (242, 212, 32),
    label_text: str | None = "HYDRO",
) -> tuple[int, int, int, int]:
    cap_h = max(10, int(h * 0.16))
    neck_h = max(8, int(h * 0.10))
    # Cap
    cv2.rectangle(img, (x + int(w * 0.24), y), (x + int(w * 0.76), y + cap_h), cap_color, -1)
    cv2.rectangle(img, (x + int(w * 0.24), y), (x + int(w * 0.76), y + cap_h), (40, 40, 40), 1)
    # Neck
    cv2.rectangle(img, (x + int(w * 0.28), y + cap_h), (x + int(w * 0.72), y + cap_h + neck_h), (210, 222, 232), -1)
    # Body
    by1 = y + cap_h + neck_h
    cv2.rectangle(img, (x, by1), (x + w, y + h), body_color, -1)
    cv2.rectangle(img, (x, by1), (x + w, y + h), (35, 50, 70), 2)
    # Specular highlight
    cv2.rectangle(img, (x + int(w * 0.12), by1 + 6), (x + int(w * 0.24), y + h - 8), (165, 210, 245), -1)
    # Band label
    if label_text:
        ly1 = by1 + int((y + h - by1) * 0.28)
        ly2 = by1 + int((y + h - by1) * 0.62)
        cv2.rectangle(img, (x + 2, ly1), (x + w - 2, ly2), (242, 245, 248), -1)
        fs = max(0.32, w / 160.0)
        cv2.putText(img, label_text, (x + 5, ly2 - 6), cv2.FONT_HERSHEY_SIMPLEX, fs, (25, 35, 55), 1, cv2.LINE_AA)
    return (x, y, x + w, y + h)


def _draw_notebook(
    img: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    *,
    cover_color: tuple[int, int, int] = (38, 86, 188),
    spiral: bool = True,
    label_text: str | None = "SEN 403",
    torn_corner: bool = False,
) -> tuple[int, int, int, int]:
    cv2.rectangle(img, (x, y), (x + w, y + h), cover_color, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), (22, 34, 64), 2)
    if spiral:
        for sy in range(y + 12, y + h - 8, max(10, h // 14)):
            cv2.circle(img, (x + 5, sy), 4, (220, 224, 230), 2)
            cv2.line(img, (x - 4, sy), (x + 8, sy), (180, 184, 190), 2)
    if label_text:
        lx1, ly1 = x + int(w * 0.18), y + int(h * 0.22)
        lx2, ly2 = x + int(w * 0.88), y + int(h * 0.50)
        cv2.rectangle(img, (lx1, ly1), (lx2, ly2), (246, 246, 242), -1)
        cv2.rectangle(img, (lx1, ly1), (lx2, ly2), (40, 40, 40), 1)
        fs = max(0.42, (lx2 - lx1) / 145.0)
        cv2.putText(
            img, label_text, (lx1 + 8, ly1 + int((ly2 - ly1) * 0.68)),
            cv2.FONT_HERSHEY_SIMPLEX, fs, (18, 22, 28), max(1, int(fs * 2.4)), cv2.LINE_AA
        )
    if torn_corner:
        pts = np.array([[x + w - 26, y + h], [x + w, y + h - 26], [x + w, y + h]], np.int32)
        cv2.fillPoly(img, [pts], (238, 234, 220))
        cv2.line(img, (x + w - 26, y + h), (x + w, y + h - 26), (90, 82, 70), 2)
    return (x, y, x + w, y + h)


def _draw_textbook(
    img: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    *,
    cover_color: tuple[int, int, int] = (182, 32, 36),
    title_lines: list[str],
    white_illustration: bool = True,
) -> tuple[int, int, int, int]:
    # Hardcover spine + cover + page edge
    cv2.rectangle(img, (x, y), (x + w, y + h), cover_color, -1)
    cv2.rectangle(img, (x, y), (x + 14, y + h), tuple(max(0, c - 35) for c in cover_color), -1)
    cv2.rectangle(img, (x + w - 6, y + 4), (x + w, y + h - 4), (242, 238, 226), -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), (45, 18, 18), 2)
    fs = max(0.40, w / 340.0)
    ty = y + int(h * 0.18)
    for line in title_lines:
        cv2.putText(img, line, (x + 20, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, (248, 248, 248), max(1, int(fs * 2.5)), cv2.LINE_AA)
        ty += int(24 * max(0.8, fs / 0.5))
    if white_illustration:
        cx, cy = x + int(w * 0.54), y + int(h * 0.72)
        r = max(14, int(min(w, h) * 0.17))
        cv2.circle(img, (cx, cy), r, (248, 248, 248), 2)
        cv2.line(img, (cx - r, cy), (cx + r, cy), (248, 248, 248), 2)
        cv2.line(img, (cx, cy - r), (cx, cy + r), (248, 248, 248), 2)
        pts = np.array([[cx, cy - r], [cx + r, cy], [cx, cy + r], [cx - r, cy]], np.int32)
        cv2.polylines(img, [pts], True, (248, 248, 248), 2)
    return (x, y, x + w, y + h)


def _draw_backpack(
    img: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    *,
    body_color: tuple[int, int, int] = (34, 36, 42),
    white_stripes: bool = True,
    red_zipper: bool = True,
) -> tuple[int, int, int, int]:
    # Top handle
    cv2.ellipse(img, (x + w // 2, y + 12), (w // 5, 12), 0, 180, 360, (50, 52, 58), 5)
    # Main rounded body
    cv2.rectangle(img, (x + 6, y + 14), (x + w - 6, y + h), body_color, -1)
    cv2.rectangle(img, (x + 6, y + 14), (x + w - 6, y + h), (18, 20, 24), 2)
    # Front pocket
    px1, py1 = x + int(w * 0.16), y + int(h * 0.48)
    px2, py2 = x + int(w * 0.84), y + h - 10
    cv2.rectangle(img, (px1, py1), (px2, py2), tuple(min(255, c + 12) for c in body_color), -1)
    cv2.rectangle(img, (px1, py1), (px2, py2), (20, 22, 26), 2)
    if white_stripes:
        cv2.rectangle(img, (x + int(w * 0.22), y + 20), (x + int(w * 0.30), y + int(h * 0.44)), (242, 244, 246), -1)
        cv2.rectangle(img, (x + int(w * 0.70), y + 20), (x + int(w * 0.78), y + int(h * 0.44)), (242, 244, 246), -1)
    if red_zipper:
        cv2.line(img, (px1 + 4, py1 + 6), (px2 - 4, py1 + 6), (225, 28, 36), 5)
        cv2.rectangle(img, (px2 - 18, py1 + 2), (px2 - 6, py1 + 16), (235, 36, 42), -1)
    else:
        cv2.line(img, (px1 + 4, py1 + 6), (px2 - 4, py1 + 6), (95, 98, 104), 3)
    return (x, y, x + w, y + h)


def _draw_phone(
    img: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    *,
    transparent_case: bool = True,
) -> tuple[int, int, int, int]:
    if transparent_case:
        cv2.rectangle(img, (x - 4, y - 4), (x + w + 4, y + h + 4), (215, 224, 232), 3)
    cv2.rectangle(img, (x, y), (x + w, y + h), (26, 30, 36), -1)
    cv2.rectangle(img, (x + 5, y + 8), (x + w - 5, y + h - 8), (44, 62, 84), -1)
    # Camera bump / subtle glare
    cv2.line(img, (x + 8, y + 14), (x + w - 12, y + 36), (110, 140, 170), 2)
    return (x - 4, y - 4, x + w + 4, y + h + 4) if transparent_case else (x, y, x + w, y + h)


def _draw_small_accessory(
    img: np.ndarray,
    kind: str,
    x: int,
    y: int,
    w: int,
    h: int,
) -> tuple[int, int, int, int]:
    if kind == "earbud_case":
        cv2.rectangle(img, (x, y), (x + w, y + h), (244, 245, 247), -1)
        cv2.rectangle(img, (x, y), (x + w, y + h), (140, 144, 150), 2)
        cv2.line(img, (x + 2, y + int(h * 0.36)), (x + w - 2, y + int(h * 0.36)), (175, 178, 184), 2)
        cv2.circle(img, (x + w // 2, y + int(h * 0.54)), 3, (50, 210, 80), -1)
    elif kind == "power_bank":
        cv2.rectangle(img, (x, y), (x + w, y + h), (36, 38, 44), -1)
        cv2.rectangle(img, (x, y), (x + w, y + h), (90, 95, 105), 2)
        for i in range(4):
            cv2.circle(img, (x + 14 + i * 10, y + 14), 3, (80, 180, 255), -1)
        cv2.putText(img, "20000mAh", (x + 8, y + h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (215, 220, 228), 1, cv2.LINE_AA)
    elif kind == "wallet":
        cv2.rectangle(img, (x, y), (x + w, y + h), (118, 72, 42), -1)
        cv2.rectangle(img, (x, y), (x + w, y + h), (62, 36, 18), 2)
        cv2.rectangle(img, (x + 5, y + 5), (x + w - 5, y + h - 5), (150, 100, 62), 1)
    elif kind == "charger":
        cv2.rectangle(img, (x, y), (x + int(w * 0.55), y + h), (242, 242, 244), -1)
        cv2.rectangle(img, (x, y), (x + int(w * 0.55), y + h), (130, 132, 138), 2)
        # Cable loop
        cv2.ellipse(img, (x + int(w * 0.78), y + h // 2), (int(w * 0.22), int(h * 0.38)), 0, 0, 360, (230, 232, 236), 3)
    elif kind == "mug":
        cv2.rectangle(img, (x, y), (x + int(w * 0.78), y + h), (48, 138, 76), -1)
        cv2.ellipse(img, (x + int(w * 0.78), y + h // 2), (int(w * 0.20), int(h * 0.30)), 0, -90, 90, (48, 138, 76), 5)
    elif kind == "cardboard_box":
        cv2.rectangle(img, (x, y), (x + w, y + h), (168, 132, 88), -1)
        cv2.rectangle(img, (x, y), (x + w, y + h), (98, 72, 42), 2)
        cv2.line(img, (x, y + h // 2), (x + w, y + h // 2), (128, 96, 58), 3)
    return (x, y, x + w, y + h)


def _write_mp4(path: Path, frames_rgb: list[np.ndarray], fps: float = 4.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames_rgb[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {path}")
    try:
        for fr in frames_rgb:
            writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()


def _degrade_cctv(img_rgb: np.ndarray, *, blur_ksize: int = 0, jpeg_quality: int = 92, gamma: float = 1.0) -> np.ndarray:
    out = img_rgb.copy()
    if gamma != 1.0:
        lut = np.array([min(255, int(((i / 255.0) ** gamma) * 255)) for i in range(256)], dtype=np.uint8)
        out = cv2.LUT(out, lut)
    if blur_ksize >= 3:
        out = cv2.GaussianBlur(out, (blur_ksize, blur_ksize), 0)
    if jpeg_quality < 95:
        ok, enc = cv2.imencode(".jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
        if ok:
            out = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return out


def generate_dataset() -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    clips_dir = OUT_DIR / "clips"
    stills_dir = OUT_DIR / "stills"
    refs_dir = OUT_DIR / "reference_photos"
    for d in (clips_dir, stills_dir, refs_dir):
        d.mkdir(parents=True, exist_ok=True)

    fps = 4.0
    duration_s = 12.0
    n_frames = int(fps * duration_s)

    clips_meta: list[dict[str, Any]] = []
    stills_meta: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Clip 1: Clean desk with two paired laptops (red circular sticker vs NASA),
    # moving yellow-cap bottle beside laptop A, blue spiral SEN 403 notebook, phone
    # ------------------------------------------------------------------
    c1_frames: list[np.ndarray] = []
    c1_gt_frames: list[dict[str, Any]] = []
    for fi in range(n_frames):
        t = fi / fps
        fr = _draw_room_bg(1280, 720, dark=False)
        objs: list[dict[str, Any]] = []

        b_lap_a = _draw_laptop(fr, 110, 340, 270, 185, sticker="red_circle")
        objs.append({"track_id": 1, "object_id": "laptop_red_sticker", "label": "laptop",
                     "aliases": ["black laptop", "notebook computer"], "bbox_xyxy": list(b_lap_a),
                     "attributes": {"color": "black", "marking": "red circular sticker"}, "ocr_text": ""})

        b_lap_b = _draw_laptop(fr, 470, 340, 270, 185, sticker="nasa")
        objs.append({"track_id": 2, "object_id": "laptop_nasa_sticker", "label": "laptop",
                     "aliases": ["black laptop", "notebook computer"], "bbox_xyxy": list(b_lap_b),
                     "attributes": {"color": "black", "marking": "NASA sticker"}, "ocr_text": "NASA"})

        # Bottle moves between t=4.0s and t=7.0s from beside Laptop A (x=395) to far right (x=1140)
        if t < 4.0:
            bx = 395
            by = 345
        elif t <= 7.0:
            alpha = (t - 4.0) / 3.0
            bx = int(395 + alpha * (1140 - 395))
            by = int(345 - 35 * math.sin(alpha * math.pi))
        else:
            bx = 1140
            by = 345
        b_bot = _draw_bottle(fr, bx, by, 68, 175, body_color=(52, 124, 206), cap_color=(244, 212, 28), label_text="HYDRO")
        objs.append({"track_id": 3, "object_id": "bottle_yellow_cap", "label": "bottle",
                     "aliases": ["water bottle"], "bbox_xyxy": list(b_bot),
                     "attributes": {"color": "blue", "component": "yellow cap"}, "ocr_text": "HYDRO"})

        b_nb = _draw_notebook(fr, 800, 355, 195, 225, cover_color=(36, 86, 192), spiral=True, label_text="SEN 403", torn_corner=True)
        objs.append({"track_id": 4, "object_id": "notebook_sen403", "label": "notebook",
                     "aliases": ["book", "spiral notebook"], "bbox_xyxy": list(b_nb),
                     "attributes": {"color": "blue", "binding": "spiral", "marking": "torn corner"}, "ocr_text": "SEN 403"})

        b_ph = _draw_phone(fr, 1020, 420, 74, 138, transparent_case=True)
        objs.append({"track_id": 5, "object_id": "phone_transparent", "label": "phone",
                     "aliases": ["cell phone", "smartphone", "mobile phone"], "bbox_xyxy": list(b_ph),
                     "attributes": {"color": "black", "component": "transparent case"}, "ocr_text": ""})

        c1_frames.append(fr)
        c1_gt_frames.append({"frame_idx": fi, "timestamp_s": round(t, 3), "objects": objs})

    c1_path = clips_dir / "ctrl_01_desk_laptops_clean.mp4"
    _write_mp4(c1_path, c1_frames, fps=fps)
    cv2.imwrite(str(stills_dir / "ctrl_01_frame0.png"), cv2.cvtColor(c1_frames[0], cv2.COLOR_RGB2BGR))
    clips_meta.append({
        "video_id": "ctrl_01_desk_laptops_clean",
        "clip_path": str(c1_path),
        "still_path": str(stills_dir / "ctrl_01_frame0.png"),
        "source_sha256": sha256_file(c1_path),
        "camera_id": "CTRL-CAM-01",
        "fps": fps,
        "duration_seconds": duration_s,
        "condition": "clean_1080p_equiv",
        "movement_events": [
            {"object_id": "bottle_yellow_cap", "event": "moved", "start_seconds": 4.0, "end_seconds": 7.0}
        ],
        "spatial_relations_frame0": [
            {"subject": "bottle_yellow_cap", "relation": "beside", "object": "laptop_red_sticker"},
            {"subject": "phone_transparent", "relation": "next_to", "object": "notebook_sen403"},
        ],
        "frames_gt": c1_gt_frames,
    })

    # ------------------------------------------------------------------
    # Clip 2: Study table with paired red textbooks ("Introduction to Algorithms" vs "Operating Systems"),
    # backpack with white stripes & red zipper placed on chair at t=3.0s, earbud case, power bank, charger, wallet
    # ------------------------------------------------------------------
    c2_frames: list[np.ndarray] = []
    c2_gt_frames: list[dict[str, Any]] = []
    for fi in range(n_frames):
        t = fi / fps
        fr = _draw_room_bg(1280, 720, dark=False)
        objs = []

        b_chair = _draw_chair(fr, 920, 260, 250, 390)
        objs.append({"track_id": 10, "object_id": "office_chair", "label": "chair",
                     "aliases": ["seat"], "bbox_xyxy": list(b_chair),
                     "attributes": {"color": "gray"}, "ocr_text": ""})

        # Backpack placed onto chair at t=3.0s
        if t >= 3.0:
            b_bp = _draw_backpack(fr, 955, 295, 175, 205, white_stripes=True, red_zipper=True)
            objs.append({"track_id": 11, "object_id": "backpack_stripes_redzip", "label": "backpack",
                         "aliases": ["bag"], "bbox_xyxy": list(b_bp),
                         "attributes": {"color": "black", "pattern": "white stripes", "component": "red zipper"}, "ocr_text": ""})

        b_tb_a = _draw_textbook(fr, 80, 330, 215, 260, cover_color=(184, 30, 34),
                                title_lines=["Introduction", "to", "Algorithms"], white_illustration=True)
        objs.append({"track_id": 12, "object_id": "textbook_algorithms", "label": "textbook",
                     "aliases": ["book"], "bbox_xyxy": list(b_tb_a),
                     "attributes": {"color": "red", "pattern": "white cover illustration"}, "ocr_text": "Introduction to Algorithms"})

        b_tb_b = _draw_textbook(fr, 325, 330, 215, 260, cover_color=(184, 30, 34),
                                title_lines=["Operating", "Systems"], white_illustration=False)
        objs.append({"track_id": 13, "object_id": "textbook_os", "label": "textbook",
                     "aliases": ["book"], "bbox_xyxy": list(b_tb_b),
                     "attributes": {"color": "red", "pattern": "solid"}, "ocr_text": "Operating Systems"})

        b_eb = _draw_small_accessory(fr, "earbud_case", 580, 480, 62, 54)
        objs.append({"track_id": 14, "object_id": "earbud_case_white", "label": "earbud case",
                     "aliases": ["airpods case", "earbuds"], "bbox_xyxy": list(b_eb),
                     "attributes": {"color": "white"}, "ocr_text": ""})

        b_pb = _draw_small_accessory(fr, "power_bank", 675, 455, 110, 74)
        objs.append({"track_id": 15, "object_id": "power_bank_black", "label": "power bank",
                     "aliases": ["portable charger", "battery pack"], "bbox_xyxy": list(b_pb),
                     "attributes": {"color": "black"}, "ocr_text": "20000mAh"})

        b_ch = _draw_small_accessory(fr, "charger", 585, 365, 92, 64)
        objs.append({"track_id": 16, "object_id": "charger_white", "label": "charger",
                     "aliases": ["power adapter", "usb charger"], "bbox_xyxy": list(b_ch),
                     "attributes": {"color": "white"}, "ocr_text": ""})

        b_wl = _draw_small_accessory(fr, "wallet", 725, 365, 118, 72)
        objs.append({"track_id": 17, "object_id": "wallet_brown", "label": "wallet",
                     "aliases": ["leather wallet"], "bbox_xyxy": list(b_wl),
                     "attributes": {"color": "brown", "material": "leather"}, "ocr_text": ""})

        c2_frames.append(fr)
        c2_gt_frames.append({"frame_idx": fi, "timestamp_s": round(t, 3), "objects": objs})

    c2_path = clips_dir / "ctrl_02_study_books_distractors.mp4"
    _write_mp4(c2_path, c2_frames, fps=fps)
    cv2.imwrite(str(stills_dir / "ctrl_02_frame16.png"), cv2.cvtColor(c2_frames[16], cv2.COLOR_RGB2BGR))
    clips_meta.append({
        "video_id": "ctrl_02_study_books_distractors",
        "clip_path": str(c2_path),
        "still_path": str(stills_dir / "ctrl_02_frame16.png"),
        "source_sha256": sha256_file(c2_path),
        "camera_id": "CTRL-CAM-02",
        "fps": fps,
        "duration_seconds": duration_s,
        "condition": "clean_multi_object_distractors",
        "movement_events": [
            {"object_id": "backpack_stripes_redzip", "event": "placed_on_chair", "start_seconds": 3.0, "end_seconds": 3.5}
        ],
        "spatial_relations_frame16": [
            {"subject": "backpack_stripes_redzip", "relation": "on", "object": "office_chair"},
        ],
        "frames_gt": c2_gt_frames,
    })

    # ------------------------------------------------------------------
    # Clip 3: Low-light + distant small-object + blur + heavy JPEG/H.264 compression
    # ------------------------------------------------------------------
    c3_frames: list[np.ndarray] = []
    c3_gt_frames: list[dict[str, Any]] = []
    for fi in range(n_frames):
        t = fi / fps
        fr = _draw_room_bg(1280, 720, dark=True)
        objs = []
        # Small distant objects (~42-95 px)
        b_lap = _draw_laptop(fr, 220, 410, 96, 66, sticker="red_circle")
        objs.append({"track_id": 21, "object_id": "distant_laptop_red_sticker", "label": "laptop",
                     "aliases": ["black laptop"], "bbox_xyxy": list(b_lap),
                     "attributes": {"color": "black", "marking": "red circular sticker"}, "ocr_text": ""})
        b_bot = _draw_bottle(fr, 340, 395, 28, 72, cap_color=(244, 212, 28), label_text=None)
        objs.append({"track_id": 22, "object_id": "distant_bottle_yellow_cap", "label": "bottle",
                     "aliases": ["water bottle"], "bbox_xyxy": list(b_bot),
                     "attributes": {"color": "blue", "component": "yellow cap"}, "ocr_text": ""})
        b_nb = _draw_notebook(fr, 620, 420, 72, 84, cover_color=(36, 86, 192), spiral=True, label_text="SEN 403")
        objs.append({"track_id": 23, "object_id": "distant_notebook_sen403", "label": "notebook",
                     "aliases": ["book"], "bbox_xyxy": list(b_nb),
                     "attributes": {"color": "blue", "binding": "spiral"}, "ocr_text": "SEN 403"})
        b_eb = _draw_small_accessory(fr, "earbud_case", 780, 455, 30, 26)
        objs.append({"track_id": 24, "object_id": "tiny_earbud_case", "label": "earbud case",
                     "aliases": ["earbuds"], "bbox_xyxy": list(b_eb),
                     "attributes": {"color": "white"}, "ocr_text": ""})
        fr = _degrade_cctv(fr, blur_ksize=5, jpeg_quality=42, gamma=1.45)
        c3_frames.append(fr)
        c3_gt_frames.append({"frame_idx": fi, "timestamp_s": round(t, 3), "objects": objs})

    c3_path = clips_dir / "ctrl_03_lowlight_distant_blur.mp4"
    _write_mp4(c3_path, c3_frames, fps=fps)
    cv2.imwrite(str(stills_dir / "ctrl_03_frame0.png"), cv2.cvtColor(c3_frames[0], cv2.COLOR_RGB2BGR))
    clips_meta.append({
        "video_id": "ctrl_03_lowlight_distant_blur",
        "clip_path": str(c3_path),
        "still_path": str(stills_dir / "ctrl_03_frame0.png"),
        "source_sha256": sha256_file(c3_path),
        "camera_id": "CTRL-CAM-03",
        "fps": fps,
        "duration_seconds": duration_s,
        "condition": "low_light_distant_blur_compressed",
        "movement_events": [],
        "frames_gt": c3_gt_frames,
    })

    # ------------------------------------------------------------------
    # Clip 4: Negative / Hard Distractor Room (no stickers, no SEN 403, no red zipper, no yellow cap)
    # ------------------------------------------------------------------
    c4_frames: list[np.ndarray] = []
    c4_gt_frames: list[dict[str, Any]] = []
    for fi in range(n_frames):
        t = fi / fps
        fr = _draw_room_bg(1280, 720, dark=False)
        objs = []
        b_chair = _draw_chair(fr, 920, 260, 250, 390)
        objs.append({"track_id": 30, "object_id": "neg_chair", "label": "chair", "aliases": [], "bbox_xyxy": list(b_chair), "attributes": {"color": "gray"}, "ocr_text": ""})
        b_bp = _draw_backpack(fr, 955, 295, 175, 205, white_stripes=False, red_zipper=False)
        objs.append({"track_id": 31, "object_id": "plain_black_backpack", "label": "backpack", "aliases": ["bag"], "bbox_xyxy": list(b_bp), "attributes": {"color": "black"}, "ocr_text": ""})
        b_lap = _draw_laptop(fr, 140, 345, 260, 180, body_color=(160, 165, 172), sticker=None)
        objs.append({"track_id": 32, "object_id": "plain_silver_laptop", "label": "laptop", "aliases": [], "bbox_xyxy": list(b_lap), "attributes": {"color": "silver"}, "ocr_text": ""})
        b_nb = _draw_notebook(fr, 470, 360, 185, 215, cover_color=(42, 138, 72), spiral=False, label_text="BIO 101")
        objs.append({"track_id": 33, "object_id": "green_notebook_bio101", "label": "notebook", "aliases": ["book"], "bbox_xyxy": list(b_nb), "attributes": {"color": "green"}, "ocr_text": "BIO 101"})
        b_mug = _draw_small_accessory(fr, "mug", 710, 440, 76, 86)
        objs.append({"track_id": 34, "object_id": "green_mug", "label": "cup", "aliases": ["mug"], "bbox_xyxy": list(b_mug), "attributes": {"color": "green"}, "ocr_text": ""})
        b_box = _draw_small_accessory(fr, "cardboard_box", 700, 330, 150, 95)
        objs.append({"track_id": 35, "object_id": "cardboard_box", "label": "box", "aliases": ["cardboard box"], "bbox_xyxy": list(b_box), "attributes": {"color": "brown"}, "ocr_text": ""})
        c4_frames.append(fr)
        c4_gt_frames.append({"frame_idx": fi, "timestamp_s": round(t, 3), "objects": objs})

    c4_path = clips_dir / "ctrl_04_negative_distractors.mp4"
    _write_mp4(c4_path, c4_frames, fps=fps)
    cv2.imwrite(str(stills_dir / "ctrl_04_frame0.png"), cv2.cvtColor(c4_frames[0], cv2.COLOR_RGB2BGR))
    clips_meta.append({
        "video_id": "ctrl_04_negative_distractors",
        "clip_path": str(c4_path),
        "still_path": str(stills_dir / "ctrl_04_frame0.png"),
        "source_sha256": sha256_file(c4_path),
        "camera_id": "CTRL-CAM-04",
        "fps": fps,
        "duration_seconds": duration_s,
        "condition": "clean_negative_distractors",
        "movement_events": [],
        "frames_gt": c4_gt_frames,
    })

    # ------------------------------------------------------------------
    # Reference photographs (slightly rotated/re-lit crops simulating user-uploaded phone photos)
    # ------------------------------------------------------------------
    def _save_ref(name: str, draw_fn, w: int, h: int) -> str:
        canvas = np.full((h + 60, w + 60, 3), (225, 222, 216), dtype=np.uint8)
        draw_fn(canvas, 30, 30, w, h)
        # Mild perspective / rotation + brightness shift so matching is non-trivial
        M = cv2.getRotationMatrix2D(((w + 60) / 2.0, (h + 60) / 2.0), 4.5, 0.96)
        warped = cv2.warpAffine(canvas, M, (w + 60, h + 60), borderValue=(225, 222, 216))
        warped = _degrade_cctv(warped, blur_ksize=0, jpeg_quality=88, gamma=0.92)
        p = refs_dir / f"{name}.png"
        cv2.imwrite(str(p), cv2.cvtColor(warped, cv2.COLOR_RGB2BGR))
        return str(p)

    refs = {
        "laptop_red_sticker": _save_ref("ref_laptop_red_sticker", lambda im, x, y, w, h: _draw_laptop(im, x, y, w, h, sticker="red_circle"), 270, 185),
        "laptop_nasa_sticker": _save_ref("ref_laptop_nasa_sticker", lambda im, x, y, w, h: _draw_laptop(im, x, y, w, h, sticker="nasa"), 270, 185),
        "textbook_algorithms": _save_ref("ref_textbook_algorithms", lambda im, x, y, w, h: _draw_textbook(im, x, y, w, h, title_lines=["Introduction", "to", "Algorithms"], white_illustration=True), 215, 260),
        "textbook_os": _save_ref("ref_textbook_os", lambda im, x, y, w, h: _draw_textbook(im, x, y, w, h, title_lines=["Operating", "Systems"], white_illustration=False), 215, 260),
        "backpack_stripes_redzip": _save_ref("ref_backpack_stripes_redzip", lambda im, x, y, w, h: _draw_backpack(im, x, y, w, h, white_stripes=True, red_zipper=True), 175, 205),
        "notebook_sen403": _save_ref("ref_notebook_sen403", lambda im, x, y, w, h: _draw_notebook(im, x, y, w, h, cover_color=(36, 86, 192), spiral=True, label_text="SEN 403", torn_corner=True), 195, 225),
        "bottle_yellow_cap": _save_ref("ref_bottle_yellow_cap", lambda im, x, y, w, h: _draw_bottle(im, x, y, w, h, cap_color=(244, 212, 28), label_text="HYDRO"), 68, 175),
    }

    # Comprehensive query benchmark covering Sections 4.1 - 4.8
    queries = [
        # 4.1 Category
        {"query_id": "cq01", "query": "Find a laptop", "capability": "category", "present": True, "target_videos": ["ctrl_01_desk_laptops_clean", "ctrl_03_lowlight_distant_blur", "ctrl_04_negative_distractors"], "target_object_ids": ["laptop_red_sticker", "laptop_nasa_sticker", "distant_laptop_red_sticker", "plain_silver_laptop"]},
        {"query_id": "cq02", "query": "Find a water bottle", "capability": "category", "present": True, "target_videos": ["ctrl_01_desk_laptops_clean", "ctrl_03_lowlight_distant_blur"], "target_object_ids": ["bottle_yellow_cap", "distant_bottle_yellow_cap"]},
        {"query_id": "cq03", "query": "Find a backpack", "capability": "category", "present": True, "target_videos": ["ctrl_02_study_books_distractors", "ctrl_04_negative_distractors"], "target_object_ids": ["backpack_stripes_redzip", "plain_black_backpack"]},
        {"query_id": "cq04", "query": "Find a power bank", "capability": "category_open_vocab", "present": True, "target_videos": ["ctrl_02_study_books_distractors"], "target_object_ids": ["power_bank_black"]},
        {"query_id": "cq05", "query": "Find an earbud case", "capability": "category_open_vocab", "present": True, "target_videos": ["ctrl_02_study_books_distractors", "ctrl_03_lowlight_distant_blur"], "target_object_ids": ["earbud_case_white", "tiny_earbud_case"]},
        # 4.2 Fine-grained attributes
        {"query_id": "cq06", "query": "Find a blue spiral notebook", "capability": "attribute", "present": True, "target_videos": ["ctrl_01_desk_laptops_clean", "ctrl_03_lowlight_distant_blur"], "target_object_ids": ["notebook_sen403", "distant_notebook_sen403"]},
        {"query_id": "cq07", "query": "Find a bottle with a yellow cap", "capability": "attribute", "present": True, "target_videos": ["ctrl_01_desk_laptops_clean", "ctrl_03_lowlight_distant_blur"], "target_object_ids": ["bottle_yellow_cap", "distant_bottle_yellow_cap"]},
        {"query_id": "cq08", "query": "Find a backpack with white stripes and a red zipper", "capability": "distinctive_feature", "present": True, "target_videos": ["ctrl_02_study_books_distractors"], "target_object_ids": ["backpack_stripes_redzip"]},
        {"query_id": "cq09", "query": "Find a red textbook with a white cover illustration", "capability": "distinctive_feature", "present": True, "target_videos": ["ctrl_02_study_books_distractors"], "target_object_ids": ["textbook_algorithms"]},
        # 4.3 Distinctive visual feature
        {"query_id": "cq10", "query": "Find a black laptop with a red circular sticker", "capability": "distinctive_feature", "present": True, "target_videos": ["ctrl_01_desk_laptops_clean"], "target_object_ids": ["laptop_red_sticker"]},
        {"query_id": "cq11", "query": "Find a phone with a transparent case", "capability": "distinctive_feature", "present": True, "target_videos": ["ctrl_01_desk_laptops_clean"], "target_object_ids": ["phone_transparent"]},
        # 4.4 OCR-assisted
        {"query_id": "cq12", "query": "Find a textbook titled Introduction to Algorithms", "capability": "ocr", "present": True, "target_videos": ["ctrl_02_study_books_distractors"], "target_object_ids": ["textbook_algorithms"]},
        {"query_id": "cq13", "query": "Find a notebook labeled SEN 403", "capability": "ocr", "present": True, "target_videos": ["ctrl_01_desk_laptops_clean"], "target_object_ids": ["notebook_sen403"]},
        {"query_id": "cq14", "query": "Find a laptop with a NASA sticker", "capability": "ocr", "present": True, "target_videos": ["ctrl_01_desk_laptops_clean"], "target_object_ids": ["laptop_nasa_sticker"]},
        # 4.6 Spatial
        {"query_id": "cq15", "query": "Find a bottle beside a laptop", "capability": "spatial", "present": True, "target_videos": ["ctrl_01_desk_laptops_clean"], "target_object_ids": ["bottle_yellow_cap"], "relevant_intervals": [{"video_id": "ctrl_01_desk_laptops_clean", "start_seconds": 0.0, "end_seconds": 4.25}]},
        {"query_id": "cq16", "query": "Find a backpack on a chair", "capability": "spatial", "present": True, "target_videos": ["ctrl_02_study_books_distractors", "ctrl_04_negative_distractors"], "target_object_ids": ["backpack_stripes_redzip", "plain_black_backpack"]},
        {"query_id": "cq17", "query": "Find a phone next to a notebook", "capability": "spatial", "present": True, "target_videos": ["ctrl_01_desk_laptops_clean"], "target_object_ids": ["phone_transparent"]},
        # 4.7 Temporal / movement
        {"query_id": "cq18", "query": "Find when a bottle was moved", "capability": "temporal", "present": True, "target_videos": ["ctrl_01_desk_laptops_clean"], "target_object_ids": ["bottle_yellow_cap"], "relevant_intervals": [{"video_id": "ctrl_01_desk_laptops_clean", "start_seconds": 3.5, "end_seconds": 7.5}]},
        {"query_id": "cq19", "query": "Find when a backpack was placed on a chair", "capability": "temporal", "present": True, "target_videos": ["ctrl_02_study_books_distractors"], "target_object_ids": ["backpack_stripes_redzip"], "relevant_intervals": [{"video_id": "ctrl_02_study_books_distractors", "start_seconds": 2.5, "end_seconds": 4.5}]},
        # 4.8 Negative & attribute-mismatch queries
        {"query_id": "cn01", "query": "Find an umbrella", "capability": "negative_absent_category", "present": False, "target_videos": [], "target_object_ids": []},
        {"query_id": "cn02", "query": "Find a red wheeled suitcase", "capability": "negative_absent_category", "present": False, "target_videos": [], "target_object_ids": []},
        {"query_id": "cn03", "query": "Find a yellow laptop", "capability": "negative_wrong_color", "present": False, "target_videos": [], "target_object_ids": []},
        {"query_id": "cn04", "query": "Find a notebook labeled CSC 999", "capability": "negative_wrong_ocr", "present": False, "target_videos": [], "target_object_ids": []},
        {"query_id": "cn05", "query": "Find a black laptop with a red circular sticker", "capability": "negative_scoped_distractor", "scope_videos": ["ctrl_04_negative_distractors"], "present": False, "target_videos": [], "target_object_ids": []},
        {"query_id": "cn06", "query": "Find a backpack with a red zipper", "capability": "negative_scoped_distractor", "scope_videos": ["ctrl_04_negative_distractors"], "present": False, "target_videos": [], "target_object_ids": []},
    ]

    manifest = {
        "schema_version": "jarvistrace-controlled-fixture-v1",
        "dataset_type": "controlled_synthetic_engineering_fixture",
        "disclaimer": "Synthetic controlled fixtures for deterministic unit/component/ablation benchmarking. Reported strictly separately from real authorized CCTV footage.",
        "clips": clips_meta,
        "reference_photos": refs,
        "queries": queries,
    }
    manifest_path = OUT_DIR / "controlled_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Generated {len(clips_meta)} controlled clips, {len(refs)} reference photos, {len(queries)} queries -> {manifest_path}")
    return manifest


if __name__ == "__main__":
    generate_dataset()
