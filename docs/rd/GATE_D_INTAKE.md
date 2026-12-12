# Gate D physical recording and independent annotation kit

Status is awaiting collection. The template contains 21 take slots, no model suggestions, no observations and no permissions. Use the [shoot sheet](CCTV_SHOOT_SHEET.md) for the exact script and [protocol](CCTV_RECORDING_PROTOCOL.md) for equipment and permission checks. Use this object-level form instead of the old Gate B labels.csv for Gate D. Use only authorized, unedited, silent physical CCTV exports.

## Collection

Film S01 laptops and stickers, S02 books and printed labels, S03 bags and suitcase, S04 small electronics and bottles, S05 negative controls, and S06 paired rigid case and soft bag movement. S01–05 each require one take per light. S06 requires two matched takes per light, moving just one item each time. Use standard light, dim light and backlight. Six physical sessions, 21 recordings, about 75 seconds each, 26 min 15 s total. Fixed 1080p H.264 MP4/MKV, CFR 25 or 30 fps, at least 4 Mbps. Allow room for the ruler at 2.5, 5 and 8 m before the actions. Take two separate reference photos per target per shoot sheet. Record facility permission, consent, dimensions, reference provenance and actual lighting privately. No biometric labels or ownership claims.

Copy recording-kit into a new empty private directory, preserving the blank sheets. Alternatively initialize a fresh directory from the checkout. Commands assume the Windows vision environment and FFprobe on PATH.

    $py = ".\.venv-vision\Scripts\python.exe"
    $kit = "$HOME/Documents/JT-Gate-D-private"
    & $py -m tools.gate_d_intake init $kit

Use one directory per session. In clips.csv fill file relative to the kit, stable physical session code, stable camera/room setup and IANA timezone such as Africa/Lagos. Do not change the prefilled protocol/light/take combination. Mark all 21 sealed. Keep calibration outside the sealed kit, or append only explicitly marked calibration rows with different sessions, setups and physical items. Assign globally consistent non-person item codes. Review near-duplicates manually. Keep hashes separately from source media.

    & $py -m tools.gate_d_intake inventory $kit

Inventory builds on Gate B. It checks source paths, duplicate file hashes, audio, H.264 resolution, minimum 60 seconds, decoded presentation timing, rate, split isolation and take completeness. Check actual bitrate, consent, source history, stable mount, ruler, photo digests and item reuse independently. An inventory is not approval.

## Review without suggestions

A custodian registers the tasks before inference in queries.jsonl, one UTF-8 JSON object per line. Each line contains sha256 from inventory, query_id, description, required_attributes (list of requested keys only) and required_action (null or the exact action name). Cover all intended targets, distractors, false colors, swapped markings and no-action controls. Include S06 pass-by, hand contact, lift, carry and set-down decisions. Declare absences only after complete review. Use null for unsupported data, never guesses.

Give each reviewer only the originals, independent blank sheets, query register and inventory. Reviewers must work separately without retrieval results. Keep original sheets unchanged as review-a.jsonl and review-b.jsonl. Reconcile into reconciled.jsonl using schema.json. Each sheet must cover every registered recording/query. Use one stable pseudonymous reviewer code per sheet. For every positive, include the requested object and at least one exact visible frame. Cover event boundaries, changes of direction and visibility gaps. Annotate distractors under their own registered queries. Supply extra frames densely around movement. Every visible row has the following fields.

- sha256, query_id, description, state (visible), object_id (physical item code, never a tracker ID), category, reviewer and full_review (true).
- frame is a zero-based integer. box is [left,top,right,bottom] in original source pixels at that frame. start_s and end_s use recording-relative seconds, exclusive end, including the calibration period. Never interpolate a box or bridge an occlusion.
- attributes is the dictionary of visible properties only. Use consistent exact values for color, sticker, logo, printed text or visible components. Store the same full factual annotation for a repeated item/frame. feature_px is visible feature width in pixels, distance_m the measured lens distance and ruler_px the 30 cm scale width in that plane. A claimed feature needs positive measured width.
- action is null for ordinary appearance queries. Movement events require an action, movement_start_s and exclusive movement_end_s contained in the visible interval, with an annotated sample inside the action. Record separate uninterrupted episodes. No assignment of personal identity.
- For absent, unreadable, obscured or uncertain decisions keep metadata, reviewer and full_review, and set every field from object_id to ruler_px inclusive to null. Use separate query IDs for ambiguous intervals that must be retained separately. Unresolved rows never authorize a negative. A row with a false category or unsupported detail is not a partial success.

Review discrepancies jointly. Each reviewer writes a private approval-1.json or approval-2.json with their reviewer code in reviewer, the lowercase SHA-256 of the exact reconciled file in approved_sha256, independently_reviewed true and disagreements_resolved true. These attestations check declared signoff, not actual independence or cryptographic identity.

    (Get-FileHash -Algorithm SHA256 "$kit/reconciled.jsonl").Hash.ToLowerInvariant()
    & $py -m tools.gate_d_intake seal $kit

The seal creates object-seal.json exclusively. Keep its printed digest with an independent custodian. Hashes do not encrypt data. No inference runs during inventory or sealing. Before an authorized one-time evaluation, freeze code, settings and candidates, verify digests again, and keep predictions separate from reviewer materials. Never train or select thresholds on these takes.

The offline scorer tools.gate_d_physical.evaluate accepts a verified clip, reconciled rows, ranked predictions and a registered query for one recording. A prediction contains sha256, query_id, frame, category, box, attributes and action. It resolves the physical ID by matching reviewed geometry at the exact frame. It never trusts a predicted physical ID. A missing annotation at the returned frame cannot earn localization credit. Distinguish insufficient annotation coverage from a proven wrong box in the report. Only an explicitly absent task earns negative rejection credit. Multi-recording aggregation and matching actual exports still require the authorized collection.
