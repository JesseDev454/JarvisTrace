# JARVIS Trace — Camera Capability, Placement & Image Quality Guide (Section 13)

Every threshold and operational recommendation below is derived directly from measured experiments in [`r3_detectors.json`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/outputs/rd_benchmarks/r3_detectors.json), [`r5_attributes_ocr.json`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/outputs/rd_benchmarks/r5_attributes_ocr.json), [`r6_instance_matching.json`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/outputs/rd_benchmarks/r6_instance_matching.json), and [`r7_tracking_seg.json`](file:///C:/Users/hp/Documents/ChatGPT/jarvistrace-rd/outputs/rd_benchmarks/r7_tracking_seg.json). No speculative pixel thresholds are assumed.

## 1. Evidence-Based Capability Matrix by Object Pixel Size & Resolution

| Capability | Minimum Reliable Object Size (Measured) | Minimum Camera Stream | Measured Evidence | System Behavior Below Threshold |
| --- | --- | --- | --- | --- |
| **Category Detection & Tracking** (backpacks, bags, laptops, bottles) | **`>= 48 px` min dimension** (`>= 64 px` recommended) | **`720p` (1280×720) minimum**, `1080p` recommended (`>= 10–15 FPS`) | `YOLO11s-960` + `BoT-SORT`/`ByteTrack` achieved **`100%` (`90/90` frame) continuity** on 720p `JT-V03` and high-angle `CAP-03` (including `moved` event at `39.8 px` displacement), whereas legacy **384×288 CAVIAR (`LeftBag.mpg`)** (~22 px bag) returned **`0` tracks** even at `imgsz=960, conf=0.12`. | Falls back to frame/tile semantic channel (`OpenCLIP 2×2` tiles); reports lower confidence and refuses fabricated track history. |
| **Small-Object Detection** (phones, earbud cases, chargers) | **`32–64 px`** with selective **SAHI 512×512** tiling | **`1080p` (1920×1080) minimum** | In 1080p waiting room `g507_clip_c_16s`, `YOLO11s+SAHI_512` recovered `cell phone` (`39` proposals vs `14` full-frame `YOLO11s-960`). On controlled distant low-light scenes, `SAHI_512` lifted recall from `0.00 -> 0.50`. | Objects `< 24 px` are flagged `quality_tier="low"` (`tiny_earbud_case`); system flags `insufficient_visual_detail`. |
| **Primary Color & Large Pattern Recognition** (stripes, yellow cap, red zipper) | **`>= 64 px`** crop width/height, mean luma **`>= 45/255`** | `720p`–`1080p` well-lit (`>= 150 lux`) | `OpenCV HSV/Geometry` achieved **`94.12%` (`16/17`)** primary color accuracy on clean 1080p-equivalent crops and **`100%` (`4/4`)** low-quality uncertainty flagging on dim/blurred distant crops (`distant_laptop_red_sticker` -> `primary_color="unknown"`). | Sets `primary_color="unknown"` and adds `"primary_color"` to `unknown_fields` rather than guessing dark vs blue/black under low exposure. |
| **Distinctive Stickers, Logos & Surface Markings** | **`>= 120 px` object crop** (`>= 24 px` sticker diameter), Laplacian sharpness `>= 40` | **`1080p`–`4MP` (2560×1440)** at 2–6 m distance | `LightGlue + ALIKED` achieved **`100%` (`7/7`)** hard-distractor discrimination (`laptop_red_sticker`: `54` vs `5` inliers; `textbook_algorithms`: `183` vs `18` inliers) on crisp crops. Transparent specular cases (`phone_transparent`) could not be confirmed reliably (`insufficient_visual_detail`). | Refuses to fabricate unseen stickers; returns `partial_match` or `insufficient_visual_detail`. |
| **OCR Retrieval** (book titles, course codes like `SEN 403`, sticker text like `NASA`) | **`>= 16–22 px` character height** (typically `>= 150 px` object crop), low motion blur | **`1080p`–`4MP`** close/medium Chokepoint (`<= 4 m`) | `Qwen3-VL-2B` OCR achieved **`0.000` CER (`7/7` exact)** and `RapidOCR PP-OCRv4` raw achieved **`0.0612` CER (`5/7` exact, `0%` non-text hallucination)** on clean crops. Unconditional CLAHE **degraded** clean OCR to `0.3265` CER by turning spiral notebook bindings into `000000000000`. | **Strict non-generative policy:** No super-resolution or generative text hallucination. CLAHE is applied **only** when exposure `< 70/255` or dynamic range `< 45`. Unreadable text stays empty (`""`). |

## 2. Observation Quality Gate (`src/eval_lab/quality.py`)

Every cropped observation stores auditable quality metrics alongside its bounding box:
- **Pixel Dimensions:** `width_px`, `height_px`, `min_dim_px`, `area_px`.
- **Sharpness / Blur:** Laplacian variance (`blur_score` normalized to `[0, 1]`).
- **Exposure & Dynamic Range:** Mean luma (`0–255`), dynamic range (`p95 - p05`), clipped black/white pixel ratios (detects heavy backlighting and night-mode crush).
- **Compression Blockiness:** 8×8 JPEG/H.264 macroblock boundary discontinuity score (catches heavily over-compressed substreams).
- **Quality Tier:** `high`, `medium`, or `low` — propagated directly into attribute extraction (`unknown_fields`), search ranking, and UI outcome badges (`Insufficient visual detail`).

## 3. Recommended CCTV Camera Placement & Configuration Rules

1. **Always Index the Main Stream (`1080p` or `4MP`), Never a `360p/288p` Substream:** Substreams destroy sticker, zipper, and text detail before inference begins. Preserve original-resolution H.264/H.265 recordings untouched.
2. **Mounting Height & Angle:**
   - **Optimal:** `2.4–3.2 m` height, `20°–35°` downward pitch covering desks, benches, study tables, and reception counters.
   - **Avoid:** Pure top-down (`> 65°`) ceilings for book-cover/backpack-zipper retrieval (hides vertical faces and side zippers); extreme wide-angle fisheyes without dewarping.
3. **Distance Budgets (Standard 2.8–4.0 mm 1080p Lens, ~90° HFOV):**
   - **0–4 m:** Full capability — category, color, stickers, zippers, logos, and large printed OCR (`SEN 403`, textbook titles).
   - **4–8 m:** Category, primary color, large patterns (stripes), spatial placement, and movement tracking. Small stickers/text degrade to `insufficient_visual_detail` unless using a `4MP` or `6 mm` varifocal lens.
   - **> 10 m:** Category presence and broad movement only; do not promise fine-grained marking or OCR retrieval at >10 m on 1080p wide-angle cameras.
4. **Encoder Settings (Crucial for Fine-Grained Retrieval):**
   - **Codec:** H.264 Main/High Profile (or H.265 where NVR-native), CBR/VBR **`3–6 Mbps`** for 1080p (`6–8 Mbps` for 4MP).
   - **Frame Rate:** `10–15 FPS` native recording (supports clean movement boundaries without bloated storage; AI samples at `0.33–0.5 FPS` routinely).
   - **Shutter / WDR:** Enable True WDR (`>= 120 dB`) near glass lobbies/windows to counter backlighting; cap max shutter exposure at `1/60 s` (prefer `1/120 s` in walkways) to prevent motion blur on carried bags.
   - **Color Night Vision / Illumination:** Maintain `>= 150 lux` white lighting in monitored study/lost-property areas; IR monochrome night mode disables all color-attribute retrieval (system must automatically fall back to shape/marking/OCR/semantic channels).
