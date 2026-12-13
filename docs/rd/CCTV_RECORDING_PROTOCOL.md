# JARVIS Trace — Physical CCTV Recording Protocol (Milestone R2)

This protocol specifies how the project team must record authorized real-world CCTV footage to fill the fine-grained evaluation gaps that public datasets (MEVID, MEVA, Charades, CAVIAR, CAP) cannot cover: **stickers, textbook titles, handwritten/printed course codes (`SEN 403`), zippers, stripes, small electronics (chargers, power banks, earbud cases), and identical-category distractor objects**.

> **Authorization Requirement:** Record ONLY in spaces where explicit written facility authorization and participant consent have been obtained. Do not capture unauthorized individuals, biometric enrollment views, or operational security feeds without approval.

## 1. Camera Setup & Technical Requirements *(Updated 2026-12-13 for TP-Link Tapo C200 Verification)*
- **Resolution & Frame Rate:** `1920 × 1080` (1080p) at constant native **15, 20, 24, 25, or 30 FPS** (TP-Link Tapo C200 `stream1` defaults to **15 FPS** on v1–v5; v1 is locked to 15 FPS, v2–v5 support up to 30 FPS depending on firmware). Preserve untouched native H.264 VBR (~0.8–2.5 Mbps on Tapo C200; warn if < 0.5 Mbps — never transcode upward to fake 4 Mbps). Strip Tapo's native G.711 PCMU audio track losslessly at capture (`-map 0:v:0 -c:v copy -an`). Full Tapo C200 setup, optical px/cm table, Day Mode / IR warning, and exact 2.0 s annotation grid rules are in [`TAPO_C200_PHYSICAL_VALIDATION_GUIDE.md`](TAPO_C200_PHYSICAL_VALIDATION_GUIDE.md).
- **Mounting:** Fixed overhead/wall-mounted CCTV vantage at 2.2 m – 3.0 m height, 25°–40° downward tilt (no handheld camera motion).
- **Camera Distances:** Mark three floor/table zones at **2.5 m (near)**, **5.0 m (mid)**, and **8.0 m (far)** from the lens. Record a calibration ruler / 30 cm reference card in each zone for 3 seconds at session start so pixel-per-centimeter scale is objectively documented.
- **Lighting Variations:** Capture each session under (a) standard indoor fluorescent/LED lighting (~300–500 lux), (b) dim lighting (~30–80 lux), and (c) backlit window glare where safe.

## 2. Required Object Inventory & Paired Distractors

| Session | Target Objects (Positives) | Paired Hard Distractors | Required Actions / Events |
| --- | --- | --- | --- |
| **S01 — Laptops & Stickers** | Black laptop A with **red circular sticker** (~4 cm diameter); Black laptop B with **"NASA" sticker** | Plain identical black laptop C (no sticker); Silver laptop D | Place A, B, C on desk (0–20s); pick up A (20–30s); move water bottle beside B (30–50s); remove all (50–60s). |
| **S02 — Books, Notebooks & OCR** | Red textbook titled **"Introduction to Algorithms"**; Blue spiral notebook labeled **"SEN 403"** (printed + handwritten test) | Different red textbook (similar cover, different title); Plain blue spiral notebook (no label); Notebook labeled **"BIO 101"** | Display covers facing camera at 2.5 m and 5.0 m; stack one book underneath another for spatial evaluation; partially occlude a torn corner. |
| **S03 — Bags, Zippers & Stripes** | Black backpack with **white stripes & red zipper**; Handbag/tote | Plain black backpack (no stripes, black zipper); Wheeled suitcase (known color, e.g., blue — NOT red) | Place striped backpack **on a chair** (t=15s); carry through occlusion behind person/chair (t=35s); pick up and exit (t=50s). |
| **S04 — Bottles, Phones & Small Electronics** | Water bottle with **yellow cap**; Phone with **transparent case**; White earbud case; Black power bank; USB-C charger; Brown leather wallet | Water bottle with black cap; Phone with solid black case; Green coffee mug; Cardboard box | Place bottle beside laptop; move bottle to another desk; place phone next to notebook; pick up phone mid-clip. |
| **S05 — Negative Control Room** | Empty desk/chair + unrelated everyday distractors (coffee cup, cardboard box, jacket, plain notebook) | Zero laptops, zero backpacks with red zipper, zero umbrellas, zero suitcases, zero "SEN 403" labels | Walk through scene normally for 60 seconds; a negative control, insufficient by itself to certify a 5% rate. |
| **S06 — Carrying versus proximity** | One rigid handled case and a soft bag of similar colour. Use a different location, actor and physical items from development. | Put the case on the floor beside a bench. Walk past it, sit near it, then rest a hand on the handle without lifting it. | Record 0–20 s stationary with passerby, 20–35 s contact without displacement, 35–50 s lift and carry, 50–60 s set down and exit. Repeat with the soft bag while leaving the case stationary. |

## 3. Reference Photographs (for Section 4.5 Reference-Image Retrieval)
For every target object in S01–S04 and S06, capture **2 smartphone reference photographs** from different angles (top-down and 30° oblique) against a neutral background, before placing them in the CCTV scene. Store reference photos separately under `reference_photos/<object_id>_ref[1|2].jpg` with SHA-256 hashes.

## 4. Data Splits & Anti-Leakage Rules
- Keep **Calibration/Tuning sessions** and **Held-Out Evaluation sessions** completely disjoint by **physical recording session AND room/camera setup** (never split adjacent frames from the same recording across tuning and evaluation).
- Preserve untouched original files with SHA-256 digests recorded immediately upon offload.


## 5. Six-session delivery checklist for the human team

- Capture S01 through S06 as independent original camera exports. For each, keep at least one uninterrupted 60-second take per lighting condition. S06 needs both actions in separate takes. Keep audio off. Use consenting participants and record camera settings, time zone and lighting in the manifest.
- For investigation of fine detail, turn labels and markings toward and away from the camera. Preserve the view where a feature becomes unreadable. Record specific differences of each target and distractor in the inventory.
- Deliver session folders containing original media, separate reference photos, SHA-256 inventory, and a log of actual events. The scripted seconds above are prompts only. Record actual visible intervals as clip-relative [start, end), with occlusion gaps and uncertainty marked separately.
- A reviewer must watch the entire clip for each absence decision. A second reviewer resolves ambiguous category, text, contact, or carrying labels. Do not use detector predictions, retrieval ranks or scripted times as verified truth.
- Before any model run, assign calibration and sealed evaluation sessions by camera setup and original session. For a category needed in both, repeat the corresponding protocol in a different room/session with new instances. Never split near-duplicate takes across partitions. Keep the evaluation labels sealed until explicitly authorized.

## Gate B collection kit · 12 December 2026

Use a private directory outside source control. Run from the isolated checkout with the vision environment.

```powershell
$kit = "$HOME/Documents/JT-independent-review"
& ./.venv-vision/Scripts/python.exe tools/gate_b_seal.py init $kit
# Add original silent recordings and fill clips.csv before inventory.
& ./.venv-vision/Scripts/python.exe tools/gate_b_seal.py inventory $kit
# Only after independent review and reconciliation of actual clips
& ./.venv-vision/Scripts/python.exe tools/gate_b_seal.py seal $kit
```

- Enter file relative to the kit, protocol S01–S06, unique physical session code, stable setup code, split sealed or calibration, lighting standard/dim/backlit, take main (S06 case and bag), and IANA timezone. Minimum sealed set is 21 exports, six distinct sessions, 21 minutes. Allow a few extra seconds per take. Keep calibration sessions separate. Inventory rejects duplicate bytes, cross-partition session/setup reuse, audio, wrong resolution/codec/rate and irregular presentation timestamps. Check actual bitrate, consent, ruler placement, lighting, framing, photo provenance and near-duplicates by hand.
- Give reviewers separate copies of the empty labels sheet and the same inventory. Review independently without suggestions. Record one interval per row using SHA-256, description and feature. Use visible, obscured, unreadable or uncertain, clip seconds [start_s,end_s), and a measured frame_s in that interval. Record object x,y,width,height in original pixels from upper left, feature width in pixels (zero only when unmeasurable), measured lens distance in metres and the ruler width in pixels at the same plane. Separate gaps. Exclude unreadable and uncertain claims from positive ground truth. Never interpolate.
- For absent, leave all measurement fields blank. Require complete playback. Reconcile differences with the reviewers before filling the final labels.csv, retain both original sheets, enter distinct pseudonymous reviewer codes and full_review=yes. Verify every intended target and distractor has a decision. The tool checks declarations, not independence or completeness of human judgement.
- Seal once. Keep the printed digest separately, restrict the manifest and original exports to the independent custodian. Hash binding alone does not provide encryption. A changed file requires fresh inventory and review. No evaluation or model selection may access the sealed partition without release approval.
