# Stage 8.4 benchmark protocol

Stage 8.3 is accepted as a conditional functional pass at `43fba5f`. It left the 300 ms protected derivative latency target open. Stage 8.4 keeps the 60-second recorder target, one opted-in GPU worker, OpenCLIP and detector settings, recording-local observations, and normal startup without continuous processing.

## Playback preflight

The historical timeline selects an absolute timestamp at millisecond precision. The viewer converts it to a recording-relative request using the active authorized recording interval and bounds it using finalized catalogue duration. The browser can initially expose a shorter duration for a fragmented MP4. Track the requested time, native set, seeking and seeked events, currentTime, duration changes, and callback metadata separately. A native clamp outside the presentation tolerance keeps verified evidence hidden and shows a retry message. If Firefox learns enough duration for the pending target, retry it on the duration change. The player only displays boxes for matching verified samples. Original Range bytes, playback controls, and the approved workspace design remain available.

Reproduce with both the actual protected recording and the two-browser fixture regressions. Compare browser canvas captures around the requested and presented timestamps to an independent FFprobe time map and FFmpeg decode. If several adjacent frames have indistinguishable pixels, report that ambiguity. Paused and playing checks exercise different browser buffering behavior.

## Physical setup and sources

Use dedicated PostgreSQL on loopback port 16484, isolated storage and one MediaMTX stack. Keep all other sessions running. Use two authorized, distinct source samples. The study-room source is 640 × 360 at 24 fps. The MEVID G507 source is 1920 × 1072 at 30 fps. For equivalent ingestion settings, normalize both to 1920 × 1080 display size at 24 fps with aspect preserved and letterbox padding as needed. The studies test the encoded camera workload. Upscaling does not create additional source detail. Encode 60-second H.264 yuv420p renditions with fixed 24-frame GOPs, CRF 23 and the ultrafast preset. Publishers stream-copy at nominal playback rate for 1210 seconds. FFmpeg progress must demonstrate monotonic media timestamps and both publishers must exceed 1200 source seconds. Finalized recorder segments use fMP4 and the existing completion hook.

`scripts/stage84_sustained.py` assumes a dedicated initialized database on port 16484, registered baseline pgvector tables, Alembic head `0010_protected_derivatives`, and the migration-seeded workspace search setting. Its expected database is `stage84run` for the ambient variant and `stage84low` for a second low-contention trial. The FFmpeg sources must exist under the private lab directory. Provide the package's already installed MediaMTX binary, verified YOLO11n weights, Python dependencies and Chromium. Store secrets in the lab environment or private credentials file. Reserve the specified listener ports without stopping anything that already owns them.

```powershell
# Run from the repository root after preparing the isolated configuration.
& $phasePython -m scripts.stage84_sustained --lab $stage84Lab --weights $authorizedWeights --variant ambient
```

A run starts separate API and worker model initialization. Two authorized 12-second primer recordings provide a known ready scope before the timer starts. Primers are marked separately from native MediaMTX segment-completion samples. The warm workload alternates four queries and both cameras, with recording restriction on every third search. It queues about one search per eight seconds, plus independent checks for each newly ready recording. A production browser checks HLS, authenticated history, preview, seek, optical analysis and appearance chips. The API workload independently exercises Range, thumbnails, posters, timelines, history and crops throughout the window. Each failed attempt remains in the trace. After publishers exit, monitor post-capture queue drain separately.

## Per-workload attribution

- Use sampled differences in Windows CPU time divided by elapsed time and logical processor count. Working sets and I/O counters are attributed by PID and launcher lineage. Working-set sums can include shared pages. I/O counters can include communication and logical I/O. Host physical disk deltas are reported separately.
- Observe JarvisTrace API, worker, browser, decode children, publishers, MediaMTX, Blender, Blender MCP, StudioMCP, Codex or agent-host processes, other FFmpeg, native PostgreSQL, shared Docker or WSL, and other processes. Record executable categories and PIDs. Store no command lines or unrelated project paths.
- Use Docker's per-container CPU, RSS estimate, and block I/O for dedicated PostgreSQL. Shared Docker and WSL telemetry cannot assign the underlying hypervisor working set cleanly to this container. Report both views without summing them.
- Sample process GPU engine and dedicated or shared allocation counters using Windows GPU Process Memory and GPU Engine. Samples join by PID with nearest contemporaneous process census. Engine sums can exceed 100% across engines and include adapters other than NVIDIA. NVIDIA board utilization, board usage, temperature, power and thermal indication are measured separately with `nvidia-smi`. Worker PyTorch allocated and reserved memory come from committed-job logs.
- Process presence, sleeping background sessions, and GPU memory allocations do not establish active rendering. Describe observed CPU or GPU activity and the limits of attributing an activity to a specific project. Report ambient workload conditions whether they are active or idle. Describe a separate measured low-contention trial using its observed background activity. A fully isolated baseline cannot be inferred from aggregate totals while unrelated sessions remain in use.
- Benchmark harness failures and controlled faults stay separate from uninterrupted ingestion. No hardware recommendation follows solely from system-wide percentages.

## Acceptance calculations

Use nearest-rank p95 and median, record sample counts, and keep maxima, errors, incomplete samples and rejected trials. Completed-segment search availability is the first external scoped search that returns the recording after the authenticated completion receipt. Retain the timestamp distinction between recorder closure, notification, receipt, commit and polling resolution. Verify raw output files by hash and reconstruct expected opaque IDs from the public pipeline algorithm. Reconcile every unmatched job, missing file, duplicate, failed job and unexpected adjacent capture gap. Report frame-cadence and recorder-clock effects explicitly. Derivative latency is assessed by route. A fast route does not mask a slower route. Browser preview timing ends when Chromium or Firefox decodes the image in the rendered workspace. Record physical display, thermal and other device limits.

Controlled recovery checks are separate, using disposable files and the dedicated lab database. Only the named benchmark resources may be restarted, paused, disabled, or removed. Stage 8.5 and default continuous startup remain gated.
