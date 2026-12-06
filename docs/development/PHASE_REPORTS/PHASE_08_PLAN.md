# Phase 8 implementation and acceptance plan

Phase 7 closed after the user accepted Stage 7.3 as a bounded functional pass at `24a8b49`. The approved interface, recording and presentation-time contracts, and existing retrieval defaults remain the baseline. Each stage stops for separate review.

| Stage | Work | Independent gate |
| --- | --- | --- |
| 8.1 Continuous processing | Recorder completion receipts, bounded opt-in worker, atomic observations and embeddings, recovery and status. | Isolated single-camera target-length recording and short two-camera test. Real production API, playback and observation check. Regression suites and failure evidence. |
| 8.2 Model initialization and scheduling | Measure and then improve OpenCLIP prewarming, guarded MiniLM loading, detector reuse and resource scheduling. | Record cold and warm latencies and VRAM/RAM with equivalent model weights, sampling and ranking configuration. |
| 8.3 Protected media and previews | Optimize authorized generated thumbnails, timeline preview latency, representative crops, catalogue polling and large appearance histories. | Independent pixels, current authorization after revocation, per-request overhead, bounded cache use and exact seek. |
| 8.4 Sustained multi-camera workload | Two concurrent 1080p publishers for at least 20 minutes with concurrent search/playback, controlled disconnect, restart, and clock-drift experiments. | Complete segment inventory, queue trend, faults, resource peaks and cleanup. Every missed or failed segment is counted. |
| 8.5 Integrated operational verification | Repeat on release candidate, validate startup/shutdown instructions and retention guarantees, review browser stability and fullscreen limitations. | Only recommend continuous default startup when the user approves sustained evidence. Keep physical camera commissioning tracked separately. |

Provisional sustained targets are warm search p95 ≤2 s, completed-segment indexing delay p95 ≤90 s, seek error ≤0.5 s, at most 6.5 GiB total GPU use, zero silent recording loss and zero duplicate outputs. A temporary backlog may grow during interruption, but should drain after recovery. Shutdown must release file handles, process slots and usable GPU memory. Preserve all outliers and failures.

Additional items include live-stream startup variability, recorder clock-drift resets, protected rendition generation, catalogue polling overhead, large history responses, persistent fullscreen across recording transitions, and intermittent browser-test infrastructure. Stage 8.1 does not establish sustained performance or change production relevance settings.
