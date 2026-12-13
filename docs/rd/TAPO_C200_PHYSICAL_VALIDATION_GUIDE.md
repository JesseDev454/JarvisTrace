# JARVIS Trace — TP-Link Tapo C200 Physical Validation Guide (Camera Setup, Recording & Independent Annotation)

**Target Camera:** TP-Link Tapo C200 (Hardware Revisions `v1`–`v5`)  
**Frozen Evaluation Stack:** `gate-d2-v1` (checkpoint `360d5d4`, freeze lock [`PHYSICAL_EVALUATION_FREEZE.json`](PHYSICAL_EVALUATION_FREEZE.json) v2)  
**Required Deliverable:** `21` original silent `1920×1080` H.264 recordings across `6` physical sessions (`S01`–`S06`), `2` reference photographs per target object, and independently dual-reviewed, reconciled, sealed ground-truth annotations.

> **Governance & Privacy Rule:** Record **ONLY** in spaces with explicit written facility authorization and signed consent from every participant in frame. Exclude unauthorized passersby, disable audio completely, and keep all 21 sealed recordings strictly separated from development/calibration sessions. **No threshold tuning or model changes are permitted after the sealed evaluation dataset is opened.**

---

## 1. Verified TP-Link Tapo C200 Hardware Specs & Preflight Protocol Alignment

Before data collection, the physical recording protocol and intake validators (`tools/gate_b_seal.py`, `tools/gate_d_intake.py`, `PHYSICAL_EVALUATION_FREEZE.json`) were audited against official TP-Link Tapo C200 specifications (`v1`–`v5`), uncovering **five hardware constraints** that would have caused valid Tapo C200 footage to fail the earlier generic protocol:

| Parameter | Earlier Generic Protocol | Verified Official Tapo C200 Spec | Updated Preflight Rule (Enforced in Intake) |
| --- | --- | --- | --- |
| **Frame Rate (FPS)** | `25` or `30` fps only | **Default `15 fps`** (`v1` locked to `15 fps`; `v2–v5` default `15 fps`, max `30 fps` depending on firmware/revision) | **Accepts constant `15, 20, 24, 25, or 30 fps`** (`tools/gate_b_seal.py` & `tools/gate_d_intake.py`). Use one consistent native rate across all 21 takes (never interpolate/re-encode 15 fps to 30 fps). |
| **Bitrate** | `>= 4 Mbps` required | Native VBR **`~0.8–2.5 Mbps`** on `stream1` (no manual bitrate slider; dips to ~0.5–1.0 Mbps on static indoor scenes) | **Untouched native `stream1` VBR** (warn only if `< 0.5 Mbps`). Never transcode upward to fake 4 Mbps. |
| **Audio Track** | "Disable audio in camera" | Tapo `stream1` **always emits G.711 µ-law (PCMU, 8 kHz)** audio over RTSP (no toggle to omit track in Tapo App) | Capture over TCP RTSP with **lossless video copy & audio stripped** (`-map 0:v:0 -c:v copy -an`) — preserves 100% original H.264 NAL bytes while removing audio. |
| **Wi-Fi RTSP Timestamp Jitter** | `<= 1 timebase tick` (`11 µs` on 90 kHz clock!) | **2.4 GHz Wi-Fi only (no Ethernet port)**; TCP RTSP 90 kHz muxing exhibits `1–10 ms` container tick jitter | Allows **`<= 20 ms` (`0.02 s`)** uniform PTS jitter (`< 0.3` frame @ 15 fps) while still rejecting dropped frames, VFR drift, or spliced video. |
| **IR Night Vision & Pan/Tilt** | Generic "dim lighting" | Auto Day/Night flips to **850 nm monochrome IR** in dim rooms (destroying all color!); Auto-Tracking rotates pan/tilt motor | **Force Day Mode (Color ON, IR OFF)** for `dim` (`30–80 lux`) takes; **disable Auto-Tracking, Patrol, and OSD Timestamp/Logo** before recording. |

---

## 2. Tapo C200 Optical Resolution Budget (`4.0 mm`, `75.2° HFOV`, `1920×1080`)

With horizontal FOV `75.2°` (`width = 2 * d * tan(37.6°) ≈ 1.540 * d`), expected native pixel scales on `1920×1080` `stream1` are:

| Distance from Lens | Horizontal Scene Width | Scale (`px/cm`) | 35 cm Laptop (`px`) | 40 cm Backpack (`px`) | 15 cm Book / Phone (`px`) | 4 cm Sticker (`px`) | Expected Visual Resolubility |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **2.5 m (Near)** | `3.85 m` | `4.99 px/cm` | `~175 px` | `~200 px` | `~75 px` | `~20 px` | Category, color, bold OCR (`NASA`, `SEN 403`, titles), zippers, stripes, stickers |
| **5.0 m (Mid)** | `7.70 m` | `2.49 px/cm` | `~87 px` | `~100 px` | `~37 px` | `~10 px` | Category, primary color, stripes, placement/motion; small stickers & fine OCR degrade |
| **8.0 m (Far)** | `12.32 m` | `1.56 px/cm` | `~55 px` | `~62 px` | `~23 px` | `~6 px` | Large-object category & motion only; small items & markings expected `unreadable`/`uncertain` |

*Do NOT fabricate readability at 5–8 m: reviewers must mark genuinely unreadable markings/text as `unreadable` or `uncertain` so the scorer reports unobservable strata separately.*

---

## 3. Step-by-Step TP-Link Tapo C200 Setup (Before Any Recording)

1. **Check Hardware Version:** Read the sticker on the base of each camera (`Ver: 1.0` vs `Ver: 2.0–5.0`) and log it in `notes.csv`.
2. **Stable 2.4 GHz Wi-Fi & Static IP:** Connect the Tapo C200 to a dedicated, uncongested `2.4 GHz` Wi-Fi access point in the same room (strong RSSI `>= -60 dBm`) and assign a fixed DHCP IP reservation (e.g., `192.168.1.50`).
3. **Create Local RTSP Camera Account (Tapo App):**
   - Open **Tapo App → Select Camera → Gear Icon (Settings) → Advanced Settings → Camera Account**.
   - Create a dedicated local username & password (separate from your TP-Link cloud login). **Never commit these credentials to Git or logs.**
4. **Lock Video & Optics Settings (Tapo App):**
   - **Video & Display → Video Quality:** `1080p (Full HD)` (`1920×1080`).
   - **Video & Display → Frame Rate** *(if exposed on v2–v5)*: Choose `15 fps` (universal across v1–v5) or `25`/`30 fps` if stable on your unit — keep the **same frame rate** across all 21 clips.
   - **Video & Display → On-Screen Display (OSD):** Turn **OFF** `Display Timestamp`, `Display Text`, and `Display Logo` so white overlay characters never obstruct objects or trigger false OCR!
   - **Night Mode Settings:** Set to **Day Mode (Always Color / IR LEDs OFF)** for ALL `standard`, `dim`, and `backlit` takes so `30–80 lux` scenes stay in color rather than flipping to monochrome IR.
   - **Pan & Tilt / Detection:** Turn **OFF** `Auto Tracking`, `Motion Tracking`, `Patrol`, and `Privacy Mode` so the camera remains 100% rigid once aimed.
5. **Physical Mounting & Zone Marking:**
   - Mount rigidly on a wall bracket or weighted tripod at **`2.2–3.0 m` height**, tilted **`25°–40°` downward** covering the target desk/chair/floor area.
   - Measure straight-line distances from the lens with a tape measure and place floor/table tape markers at **`2.5 m`**, **`5.0 m`**, and **`8.0 m`** (where room depth allows; record actual distances in `notes.csv`).
6. **Pre-Shoot Stream Probe (Mandatory):**
   Run the compatibility probe before filming to verify `1920×1080`, H.264, stable FPS, and GOP structure (credentials are auto-redacted):
   ```powershell
   $py = (Resolve-Path .\.venv-vision\Scripts\python.exe).Path
   & $py tools/camera_compatibility_probe.py --probe "rtsp://<cam_user>:<cam_pass>@<cam_ip>:554/stream1"
   ```

---

## 4. Lossless Recording Procedure (Untouched H.264 Video, Zero Audio)

Capture each 75-second take directly from Tapo C200 `stream1` over **TCP RTSP** using lossless stream copy (`-c:v copy`) and audio removal (`-an`) — **ZERO video transcoding, ZERO messaging-app compression, ZERO post-editing**:

```powershell
# Run from an authorized workstation on the same LAN as the Tapo C200.
# Replace <cam_user>, <cam_pass>, <cam_ip>, and <out_file> (e.g., S01\S01_standard_main.mp4).
ffmpeg -rtsp_transport tcp -i "rtsp://<cam_user>:<cam_pass>@<cam_ip>:554/stream1" `
  -map 0:v:0 -c:v copy -an -t 78 -movflags +faststart `
  "S01\S01_standard_main.mp4"

# Immediately record the original SHA-256 digest and verify codec/FPS/silent audio:
Get-FileHash -Algorithm SHA256 "S01\S01_standard_main.mp4"
ffprobe -v error -show_streams -show_format "S01\S01_standard_main.mp4"
```

*Confirm in `ffprobe`: exactly **1 stream** (`codec_type=video`, `codec_name=h264`, `width=1920`, `height=1080`, `avg_frame_rate` = `15/1`, `20/1`, `25/1`, or `30/1`, `duration >= 60.0 s`, and **zero audio streams**).*

### Every Take Structure (`~75 seconds` uninterrupted)
1. **`0–9 s` — Ruler Calibration:** Hold a `30 cm` ruler / high-contrast 30 cm card flat facing the camera for `3 s` at `2.5 m`, `3 s` at `5.0 m`, and `3 s` at `8.0 m`. Keep the ruler in the final uncut file!
2. **`9–69 s` — 60-Second Action Sequence:** Execute the session script below cleanly (show markings/labels facing the camera AND briefly turned away for realistic occlusion/visibility tests).
3. **`69–75 s` — Tail Buffer:** Keep scene steady for 5–6 seconds before capture finishes (`-t 78` ensures `>= 60 s` decoded frames even after RTSP initial keyframe alignment).

---

## 5. Complete 21-Recording Inventory & Reference Photographs

Film every row under **3 lighting conditions**: `standard` (300–500 lux indoor), `dim` (30–80 lux indoor, Day Mode color ON), and `backlit` (window daylight behind scene).

| Session | Takes (`3` lights each) | Target Objects (Positives) | Paired Hard Distractors | Action Sequence (after `0–9 s` ruler) |
| --- | --- | --- | --- | --- |
| **S01** | `S01_{standard,dim,backlit}_main.mp4` | Black laptop A (`4 cm` round red sticker), Black laptop B (`NASA` sticker), Water bottle | Plain identical black laptop C (no sticker), Silver laptop D | `0–20 s`: show all laptops; `20–30 s`: lift red-sticker laptop; `30–50 s`: move bottle beside NASA laptop; `50–60 s`: remove items. |
| **S02** | `S02_{standard,dim,backlit}_main.mp4` | Red textbook (*Introduction to Algorithms*), Blue spiral notebook (`SEN 403` printed + handwritten) | Different red textbook, Plain blue notebook, `BIO 101` notebook | `0–20 s`: show covers at 2.5 m; `20–40 s`: show at 5 m turning covers away & back; `40–60 s`: stack one underneath another, partially hide corner, uncover. |
| **S03** | `S03_{standard,dim,backlit}_main.mp4` | Black backpack (`white stripes + red zipper`), Handbag/tote | Plain black backpack (no stripes, black zipper), Blue wheeled suitcase (NOT red) | `0–15 s`: show bags separately; `15–35 s`: place striped backpack on chair; `35–50 s`: carry behind obstruction & set down; `50–60 s`: pick up & exit. |
| **S04** | `S04_{standard,dim,backlit}_main.mp4` | Yellow-cap bottle, Transparent-case phone, White earbud case, Black power bank, USB-C charger, Brown wallet, Laptop, Notebook | Black-cap bottle, Solid-black-case phone, Green mug, Cardboard box | `0–15 s`: objects separate on desk; `15–30 s`: yellow-cap bottle beside laptop & clear-case phone next to notebook; `30–45 s`: pick up phone, move bottle to 2nd desk; `45–60 s`: show small electronics near then far. |
| **S05** | `S05_{standard,dim,backlit}_main.mp4` | **Negative Control:** Desk, chair, cup, box, jacket, plain notebook | **PROHIBITED:** Zero laptops, red-zipper backpacks, umbrellas, suitcases, or `SEN 403` labels | `0–60 s`: natural walkthrough, move cup & jacket. Check mirrors/reflections; record any accidental appearance honestly. |
| **S06 / case** | `S06_{standard,dim,backlit}_case.mp4` | Rigid handled case (new location, participant & items) | Similar-colored soft bag kept stationary beside bench | `0–20 s`: walk past & sit near case; `20–35 s`: rest hand on handle without lifting; `35–50 s`: lift & carry case; `50–60 s`: set down & exit. |
| **S06 / bag** | `S06_{standard,dim,backlit}_bag.mp4` | Same soft bag & setup | Rigid case kept completely stationary throughout | `0–20 s`: walk past & sit near bag; `20–35 s`: touch without moving; `35–50 s`: lift & carry ONLY soft bag; `50–60 s`: set down & exit. |

**Reference Photographs (Required for Section 4.5 Reference-Image Retrieval):**  
For every target object in `S01`–`S04` and `S06`, capture **2 clean smartphone photos** on a neutral desk/floor (`top-down` and `30° oblique`) saved as `reference_photos/<object_id>_ref1.jpg` and `reference_photos/<object_id>_ref2.jpg` with SHA-256 hashes recorded at offload.

---

## 6. Independent Dual-Reviewer Annotation & Sealing Procedure

### 6.1 Initialize the Private Custody Bundle (Outside Git!)
```powershell
$bundle = "$HOME\Documents\JT-Sealed-Physical-Eval"
$py = (Resolve-Path .\.venv-vision\Scripts\python.exe).Path
$env:PYTHONPATH = "$PWD/outputs/GateC/deps;$PWD;$PWD/scene-search-prototype;$PWD/outputs/gateB/deps"

# 1. Create sealed workspace skeleton (clips.csv, queries.jsonl, review-a/b/reconciled.jsonl, schema.json)
& $py -m tools.gate_d_intake init $bundle

# 2. Place the 21 untouched Tapo C200 MP4 files inside $bundle\S01..S06\, fill clips.csv (use timezone Africa/Lagos),
#    then verify all 21 clips pass SHA-256, resolution, codec, silent audio, Tapo FPS, and PTS uniformity checks:
& $py -m tools.gate_d_intake inventory $bundle
```

### 6.2 Strict Independence & Exact-Grid Annotation Rules
1. **Two Independent Human Reviewers (`revA` and `revB`):** Give Reviewer A and Reviewer B identical copies of the 21 clips and `queries.jsonl`, working completely independently. **Model outputs, detector boxes, retrieval ranks, and scripted prompt times are STRICTLY PROHIBITED during annotation.**
2. **Exact 2.0-Second Sampling Grid (CRITICAL FOR EXACT-FRAME SCORING):**
   - Because the frozen Gate D.2 engine indexes sealed clips at `sample_every_seconds = 2.0` (`frame = k * round(fps * 2.0)`), reviewers **MUST** annotate bounding boxes on the exact even-second integer frames inside each visible `[start_s, end_s)` interval:
     - At **`15 fps`:** `frame ∈ {0, 30, 60, 90, 120, 150, ...}` (`t = 0.0, 2.0, 4.0, 6.0, 8.0, 10.0, ... s`)
     - At **`20 fps`:** `frame ∈ {0, 40, 80, 120, 160, ...}`
     - At **`25 fps`:** `frame ∈ {0, 50, 100, 150, 200, ...}`
     - At **`30 fps`:** `frame ∈ {0, 60, 120, 180, 240, ...}`
   - Use CVAT, LabelImg, or FFmpeg frame export (`ffmpeg -i clip.mp4 -vf "select=not(mod(n\,30))" -vsync 0 frames/f_%04d.png` for 15 fps) so pixel boxes (`[x1, y1, x2, y2]` in `1920×1080` original pixels) are measured directly on the exact grid frames!
3. **Honest Visibility States (All 19 Required Fields):**
   - `visible`: Object and all `required_attributes` (and `required_action` if requested) are genuinely visible in the original 1080p frame. Fill `object_id`, `category`, `frame`, `start_s`, `end_s`, `box` (`[x1,y1,x2,y2]`), `attributes` (dict of visible key/value strings), `action` + `movement_start_s`/`movement_end_s` (or `null` if no action), `feature_px` (`> 0` when attributes non-empty), `distance_m`, `ruler_px` (measured pixel width of the 30 cm ruler at the same distance plane), `reviewer`, and `full_review: true`.
   - `absent`: Reviewer watched the **entire** clip from `0 s` to end and verified the target is completely absent. All evidence fields (`object_id` through `ruler_px`) MUST be `null`.
   - `uncertain` / `unreadable` / `obscured`: Object is present or possibly present, but the requested fine feature/text is too small, blurred, occluded, backlit, or desaturated (e.g., IR monochrome) to verify visually. Set evidence fields to `null`; these queries are scored in a separate `unresolved` bucket rather than biasing positive recall or negative FAR.
4. **Reconciliation & Dual Sign-Off:**
   - Save original unedited reviewer sheets as `review-a.jsonl` and `review-b.jsonl`.
   - Reconcile any disagreements jointly into `reconciled.jsonl` (with `reviewer: "reconciled"`).
   - Compute SHA-256 of `reconciled.jsonl` and create `approval-1.json` and `approval-2.json`:
     ```json
     {
       "reviewer": "<exact reviewer string from review-a.jsonl / review-b.jsonl>",
       "approved_sha256": "<sha256 of reconciled.jsonl>",
       "independently_reviewed": true,
       "disagreements_resolved": true
     }
     ```

### 6.3 Seal Once & Run the Frozen One-Shot Physical Evaluation
```powershell
# 1. Seal the physical evaluation bundle (creates immutable object-seal.json; record printed SHA-256!)
& $py -m tools.gate_d_intake seal $bundle

# 2. Verify the Gate D.2 physical freeze lock (must return FROZEN_VERIFIED across all 76 checks!)
& $py -m tools.gate_d2_physical_freeze

# 3. ONLY AFTER explicit human authorization: execute one-shot sealed evaluation via GateD2RuntimeEngine!
& $py -m tools.gate_d_physical $bundle --out "$HOME\Documents\JT-Sealed-Physical-Eval-Report.json"
```

> **Reminder:** Once Step 3 runs, **no threshold, prompt, or model adjustment is permitted against the sealed bundle.** Report the exact stratified results honestly (including any failed acceptance target or unobservable stratum).
