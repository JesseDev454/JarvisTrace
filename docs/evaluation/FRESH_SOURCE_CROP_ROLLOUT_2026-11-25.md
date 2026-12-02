# Fresh G507 crop search validation

Goodluck Kassa confirmed the general shoulder bag intervals in A and B and
the orange shirt with a shoulder bag in C at 14–20 seconds. He confirmed
neither A nor B contains that combination and neither negative target is
visible in A, B or C. The three original hashes are distinct and disjoint
from all ten originals used for calibration and the prior fixed comparison.

At the frozen cutoff 0.23201112556391246, both positive queries ranked first.
Full-frame search had found the general shoulder bag in its top five and
missed the orange shirt query. The cutoff rejected all seven crop windows
for each verified negative. The detector produced no target-class proposal
in the general shoulder bag interval in Clip B. The retrieval gate measures
query performance across the collection, so the coverage gap remains.

See `FRESH_SOURCE_CUTOFF_VALIDATION_RUN1.json` for the verified annotation
hash, model and detector settings, timings and per-query results.

## Loopback MediaMTX production acceptance

The normalized Clip C traveled through MediaMTX, its segment hook, the
indexing worker and the production FastAPI web app. Both 39.97-second
segments reached Ready with crop revision `g507-yolo11n-openclip-v1`.
The scoped investigator's top crop result was 12–16 seconds against the
reviewed 14–20 seconds, which meets the 0.5 overlap rule. Browser playback
opened and advanced. Restricted search, restricted playback and changing
the administrator-only setting returned HTTP 403.

- Scoped recording job `608d0c2d39e71c72b4585763beeaaca5` took 64.81 seconds
  from hook receipt to Ready.
- Restricted recording job `467028345d1300e826bf2fd737900e05` took 48.73 seconds
  from hook receipt to Ready.
- The browser smoke test did not complete its negative assertion before
  timing out. A direct rerun using the same production index and frozen search
  settings reproduced a false candidate at 16–20 seconds for each negative.
  The red wheeled suitcase scored 0.23879 and the laptop on a bench scored
  0.26643, both above the cutoff.
  The only crop in that window was at 16 seconds and carried detector class
  67 (cell phone) in both indexes. The detector proposed the same classes
  and timestamps in the offline clip and MediaMTX clip, with small changes
  in crop bounds. The production false candidates came from similarity
  scoring of that proposal.

Evidence: `outputs/demo_windows/run-20261125-183330-d395ad` contains recorder,
API and browser logs, job IDs, `timing.json`, and
`real_segment_query_diagnostics.json`. `crop_proposal_comparison.json`
records the proposal classes, positions and timestamps.

## Class filter follow-up

Explicit suitcase and laptop queries now require detector class 28 and 63,
respectively, before the candidate limit and the unchanged similarity
cutoff. The verified G507 rerun preserved both rank-one positives and
returned zero windows for both negatives. See
`FRESH_SOURCE_CLASS_FILTER_RUN1.json`.

The repeat MediaMTX run produced two complete 39.97-second recordings.
Jobs `d40622f9860868f08032a5ac1d8ea448` and
`c266030f372a075f6bff080d8fc40e39` reached Ready 48.70 and 28.76
seconds after hook receipt. The production browser opened and sought to
the 12–16 second positive result for the reviewed 14–20 second interval.
Both negative queries showed **No strong match found** with zero
candidates, and the scoped access checks passed. Logs are under
`outputs/demo_windows/run-20261125-184927-b43660`.

The local workspace setting was enabled after both checks passed. New
workspaces still start with the administrator opt-in off.

## Separate laptop positive and phone negative

MediaMTX recorded Charades C1DK7 and G507 Clip C on separate scoped cameras.
Both recordings reached Ready. The laptop query ranked the 4–8 second window
first against the 0–7 second opening interval. Chrome opened the video at
4.16 seconds and playback advanced. On the other recording, which contained
detector class 67 evidence, the same laptop query and the wheeled suitcase
query each showed **No strong match found** with zero candidates.

The laptop job `583fe0c1c88e98862de8f71f51d46e27` took 45.60 seconds from
hook receipt to Ready. The phone job `59764e86da641ae375c3c4bf7616d59a` took
16.29 seconds. See `outputs/demo_windows/run-20261125-190107-14116b` for
browser and job logs. A real suitcase positive remains to be tested.
