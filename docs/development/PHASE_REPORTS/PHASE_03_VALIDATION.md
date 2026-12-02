# Phase 3.1 validation — CONDITIONAL PASS

The offline pipeline has a reproducible manually labeled diagnostic and remains usable for bounded processing. The existing PostgreSQL stack was restored and all opt-in regression cases ran. Representative accuracy, SQL-backed tracking persistence and sustained mixed-workload validation remain open. Keep continuous tracking disabled and defer Phase 4.

- [Detection results and missing footage](../phase3-validation/detection-evaluation.md)
- [Tracking evaluation](../phase3-validation/tracking-evaluation.md)
- [Tracker comparison](../phase3-validation/tracker-comparison.md)
- [Segment continuity](../phase3-validation/segment-continuity-report.md)
- [PostgreSQL checks](../phase3-validation/postgresql-integration-report.md)
- [Combined workload](../phase3-validation/combined-workload-report.md)
- [Phase 4 integration contract](../phase3-validation/phase4-integration-contract.md)
- [Manual labels](../phase3-validation/control-labels.json) and [raw results](../phase3-validation/control-results.json)

From the project root, use the existing virtual environment to run:

```powershell
python tools/phase3_evaluate.py docs/development/phase3-validation/control-labels.json outputs/phase3/test01-cuda/analysis.json --confidence .25
```

The scorer verifies the recorded source checksum. The existing shared demo services were restarted with tracking disabled. No shared service settings or recording data were changed.
