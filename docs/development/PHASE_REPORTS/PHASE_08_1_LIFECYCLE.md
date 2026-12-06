# Stage 8.1 lifecycle and operating contract

## Eligibility and scheduling

Use the existing recorder target of 60 seconds. A completed MediaMTX hook produces a notification only after the recorder finalizes a segment. It may persist a small local receipt when `JARVISTRACE_SEGMENT_SPOOL` is set in the recorder environment. The receipt is written atomically before transport. The worker tries a bounded group each cycle, acknowledges after HTTP 202, retains transient failures, and quarantines malformed payloads. No directory scan attempts to infer whether an MP4 still being written is complete.

The existing authenticated localhost endpoint validates the configured root, registered camera, H.264 MP4 metadata, CFR and source digest before copying into managed storage and enqueuing. One durable event, one immutable recording and one job are keyed by camera, path and source digest. A repeated receipt returns the existing job. The receipt directory is private to the application and must share a path with the controlled worker. Use the same loopback port and token for the recorder, worker and API.

`python -m src.stage12_worker --continuous-segments --weights <local-yolo11n.pt>` opts in. Apply the additive workspace migration first. Ordinary API and demo launcher startup do not activate it. The command processes only records with a finalization event while the workstation process lock serializes CLI workers. A single eligible job is claimed at a time in creation order. Default source cap is 120 seconds and 2,073,600 source pixels. Keep at least 10 GiB on worker output and managed storage volumes before claiming. Backpressure leaves completed recordings and queued jobs intact. The system cannot guarantee recording if physical disk space is exhausted. Operator retention and alerts remain operational requirements.

CUDA is explicit by default for this worker. An admission check uses currently free memory and the worker limits PyTorch allocation to at most 6.5 GiB. That setting does not cap other GPU processes, driver memory or memory outside the PyTorch allocator. Monitor total VRAM separately. The worker processes the existing 5 fps, 640 px detector/tracker profile, then the existing 1-second visual frame index. Crop processing uses the existing opt-in profile and encoder identity. The service starts a fresh tracker namespace for each recording and never joins tracks across segments. Lightweight completed JSON reports and counters distinguish queue delay, tracking, verification, model initialization and embedding time.

## Durable states

| State | Recording and investigation behavior |
| --- | --- |
| Capturing | MediaMTX owns the open segment. There is no eligible processing job. |
| Queued | Finalized video is registered and may be played. The controlled pipeline has published no index or observations. |
| Processing | A worker holds a renewable 15-minute lease. The controlled pipeline's embeddings and observations remain unpublished even if a batch was written in the transaction. |
| Ready | The processing lease, full required sampling, source binding and observation presentation timestamps passed. Index rows, protected recording-local observations and ready coverage commit together. Empty verified observations are valid when the detector finds no tracks. |
| Partial | Legacy bounded indexing completed only its sampled prefix. The existing UI labels it **Partially indexed** and displays the committed extent. Stage 8.1 rolls back when required segment sampling is incomplete. |
| Failed | The last error is summarized without local secrets. Integrity, missing files, capped jobs or decoder failures do not publish partial Stage 8.1 rows. Explicit administrator retry returns the job to Queued. |

Expired leases are reclaimable up to three claims. A stale lease cannot commit results. A database interruption rolls back uncommitted metadata; the worker keeps polling after a lost connection and expired jobs recover on the next eligible claim. Manual retry uses the same job and media IDs. Unique sample keys prevent duplicate committed rows. Authorized playback does not depend on the worker. Authorization on video, history, thumbnails, previews, search and job operations follows the existing endpoints.

Closeout after a managed shutdown can leave a still-processing lease until its normal expiry. A hard outage between recorder finalization and receipt creation can still require operator reconciliation. Recording retention is separate from processing. Private scratch tracking crops are omitted for the controlled path and temporary analysis is released. Content-addressed image files created before a rollback may remain on disk and are not attached to searchable rows. Automatic cleanup of those artifacts remains a follow-up.
