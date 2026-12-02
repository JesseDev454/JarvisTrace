# Segment continuity

Phase 3 processed two consecutive closed 1080p MediaMTX segments and emitted one independent namespace per segment. The tracker artifacts have no independently verified cross-boundary identity labels. Repeated local ID numbers provide no continuity evidence.

Keep fragments separate across every segment boundary for now. A future same-camera experiment should first verify source clock alignment, contiguous end/start times and compatible model/configuration. Expire state after gaps or worker restarts. De-duplicate by immutable segment identity before updating any state. Record a new episode when continuity is ambiguous. Cross-camera identifiers remain independent.
