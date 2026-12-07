# Stage 8.3 protected media lifecycle

Stage 8.2 checkpoint `f1a407a` remains the comparison baseline. The approved controls, recording-relative investigation, tracker inputs, and production retrieval configuration carry forward.

## Request paths

| Path | Verified generated data | Fallback |
| --- | --- | --- |
| `/evidence/{asset_id}` | No persistent copy. An opaque result reference identifies an existing hash-bound indexed image. | Transcode the verified indexed image to WebP. A byte-bounded process cache reuses the transform. Index timestamps, where provided by the original retrieval profile, retain their original meaning. |
| `/media/{media_id}/poster` | Verified first frame. WebP and actual `X-Presentation-Seconds`. | Hash-verified existing indexed image resized to JPEG, with a bounded transform cache. Legacy poster timestamps have no verified presentation-time claim. |
| `/media/{media_id}/timeline-preview?at_ms=N` | Nearest persisted frame up to 0.5 seconds from the server's 500 ms bucket. Actual `X-Presentation-Seconds` describes the returned image, including when it differs from the requested time. `X-Preview-Cache: generated` identifies this path. | Stage 7.2 bounded JPEG cache and keyframe-side decode, with actual presentation time and hit/miss marker. |
| `/api/recording-history/{media_id}/thumbnail/{track_id}` | WebP when the stored representative frame, PTS, and box all match the requested track. | Independently decode the original display ordinal and verify its PTS within 1 ms before cropping. Reuse the bounded process cache for the same source, track and geometry. Timing conflicts or absent images return existing unavailable states. |
| `/media/{media_id}` | Original full-resolution authorized footage. | The established verified snapshot, Range behavior and ETag are retained. |

Each image route checks current session expiry, user state, camera grants and camera enabled status before delivering data. PostgreSQL derivative requests use a read-only authorization statement and repeat it immediately before the response. Legacy administrator access to recordings without a configured camera remains available. Protected responses use private no-store semantics. Images already visible in a browser cannot be retroactively removed from a screenshot. The timeline preview object URL expires after eight seconds and is released immediately when the pointer, focus or route leaves the preview.

## Generation and evidence

The opt-in finalized-segment worker selects the first decoded presentation in each two-second bucket, up to 60 previews, and up to 32 recording-local representative track crops. It obtains the exact ordinal from the input decoded clock and the exact timestamp from the selected output clock in one FFmpeg pass. Duplicate or non-monotonic PTS cause the generation pass to fail closed. A representative crop stays unavailable when the decoded ordinal and timestamp disagree or its stored rectangle exceeds the source. A safe in-frame crop keeps rounded-out pixel bounds. Original small crops are kept at native pixel dimensions. WebP quality is 82 for timeline, 84 for posters and 88 for crops and search evidence. Maximum sides are 320, 480 and 640 pixels respectively.

The preview and crop bounds trade approximately 30 previews per minute against arbitrary-frame access. Uncovered times and recordings receive the existing demand path. The worker retains its independent observation verification, and search thumbnails reuse the original indexed image. The system generates no derivative at startup and does no automatic backfill. Legacy search images are indexed evidence with existing temporal metadata, with verified PTS reserved for independently decoded derivatives.

Selected PNGs stream to a temporary OS-managed handle. The parser processes one image at a time and caps a single PNG at 10 MiB. The worker's existing bounds are 120 seconds and 1080p-equivalent pixel count. Generated WebP payloads are capped at 256 KiB per image and 4 MiB per recording. Database pages and WAL use additional disk. The legacy image transform cache is capped at 96 entries and 8 MiB. The timeline fallback retains its existing two-source 1 GiB snapshot allowance and 96 preview entries. Database rows bind recording and camera IDs, source SHA-256, actual PTS, kind, slot, revision, relevant observation geometry and image SHA-256. The API checks the source digest and returned bytes for persisted derivatives.

## Publication and retention

```mermaid
flowchart LR
  A[Finalized source and valid lease] --> B[Select and verify frames]
  B --> C[Encode bounded WebP bytes and close scratch handles]
  C --> D[Build index and insert private derivatives in one transaction]
  D --> E[Verify worker lease at commit]
  E --> F[Ready index and image rows]
  E --> G[Rollback on failure or expiry]
```

Migration `0010_protected_derivatives` adds a private PostgreSQL table with one row per recording, kind and slot. Reading a derivative checks source and image identity. Transactional replacement and the existing deferred lease constraint fence publication, so interrupted or expired jobs cannot advertise new uncommitted bytes. A planned retry generates fresh data without growing the row count. The table cascades recording deletion and retention removes the derivative rows in the same transaction as vector deletion. A held recording preserves both. The filesystem unlink is still outside the PostgreSQL transaction. A retry handles a missing original, and the API rejects an unavailable source immediately. Database vacuum controls physical space reclamation. A normal API restart drops process caches and keeps committed rows available.

The narrow overlap chooser appears only for intersecting verified boxes. Its explicit controls select recording-local samples by pointer or keyboard and use the existing selection and evidence readout path. When the presented frame becomes unverified, the existing overlay hide rule suppresses the chooser as well.
