# Tapo C210 research replay

[Local Windows recording](../TAPO_LOCAL_RECORDING.md) and the offline ranking experiments have separate entry points. Normal recording does not run the experimental selectors. [Frozen model hashes and prompts](TAPO_06_FREEZE.json) identify the local research snapshot. [Fresh recording checklist](TAPO_FRESH_CHALLENGE_01.md) describes the next independent check.

## Evidence and limits

The nine development demonstration files retained the seven previously checked object events. On another 331 recordings from the same two cameras, eight prompts per recording yielded 2,648 query and recording pairs. The final selection left 138 visually supported and three unresolved primary returns, 43 review-only candidates and 2,464 empty pairs. The last known incorrect primary match moved to review. The three unresolved results are one chair and two backpacks. These counts reflect development review on reused scenes. They do not measure recall on independently labelled video or establish general performance. Review is a benchmark disposition, not a new production UI.

## Reproduction boundaries

Use the offline environment described in [the lightweight benchmark](TAPO_LIGHT_AGREEMENT.md). The tools named tapo_sequence, tapo_batch and tapo_probe are historical research drivers with local manifests, not general camera import commands. They use private inputs under outputs/tapo_sequence01 through outputs/tapo_sequence06 and must run in a separate workspace with authorized data. The original label mapping is tied to one exact development panel. Do not apply those grades to fresh footage. Do not commit recordings, manifests, logs, model weights, private ZIPs or camera profiles.

The frozen replay recomputes the decisions from cached evidence. Run the replay function in tools.tapo_freeze06 in the original R&D environment with its pinned files. The published helper module tools.tapo_rules separates pure selection functions from private data imports. Its replay was checked against the frozen decisions. GitHub main includes subsequent model runtime changes, so the original offline snapshot remains the comparison baseline.

For portable unit tests run python -m pytest -q tests/test_tapo_light_agreement.py tests/test_tapo_sequence_compare.py tests/test_tapo_recovery04.py tests/test_tapo_gate05.py tests/test_tapo_bottle06.py. The separate tests/test_tapo_live.py exercises the Windows launcher helper and indexer. Set GROUP8_TEST_POSTGRES=1 with a configured test database to include the RTSP scope test.
