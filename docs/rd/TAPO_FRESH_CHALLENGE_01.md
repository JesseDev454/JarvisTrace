# Tapo fresh challenge 01 | 6 minutes per camera

Run once on Camera 01 and repeat on Camera 02. Different rooms can be recorded one after the other. Both can run together if both see the same setup clearly. Do not count the latter as independent sessions. This is a focused development benchmark, separate from the six-session R2 study.

Use a capped clear water bottle, shiny satin bonnet or scarf, phone (tablet if available), laptop, backpack and black plastic chair. Prefer different examples from last time. Keep other target objects, red wheeled suitcases and acoustic guitars out of the whole view. Use authorized participants only. Turn room lights on, keep cameras fixed, use a table, keep the entire object in frame and leave space around it. Keep screens blank. Use another timer or a clock. Note local start times and deviations. Keep audio disabled.

| Elapsed | Action |
|---|---|
| 0:00–0:30 | Clear scene. No test objects. |
| 0:30–1:00 | Hold a phone or tablet sideways. Tilt it slowly. No laptop. |
| 1:00–1:30 | Shiny cloth only. Bunch it up and turn it under the light. No bottle. |
| 1:30–2:00 | Show cloth and phone side by side. No other targets. |
| 2:00–2:30 | Remove both. Hold the capped bottle upright for 10 seconds, then leave it standing for 20. |
| 2:30–3:00 | Put the shiny cloth beside the bottle, separated by a hand width. Swap sides halfway. |
| 3:00–3:30 | Clear the table. Show the closed laptop for 15 seconds, then open it for 15 with keyboard and hinge visible. |
| 3:30–4:00 | Put the phone or tablet beside the open laptop. Keep both fully visible. |
| 4:00–4:30 | Clear the devices. Show the backpack front for 15 seconds, then straps for 15. |
| 4:30–5:00 | Remove the bag. Place the empty chair fully in view, including seat and back. |
| 5:00–5:30 | Sit on it for 15 seconds. Stand beside it for 15. |
| 5:30–6:00 | Put the backpack on the chair. Step away. |

Keep recording for at least 60 seconds after the last run to allow the segment to close. Confirm recording and finalization in JarvisTrace before powering down. Do not cut, edit or delete the originals.

## Evaluation agreement

Freeze source identities, all intersecting segment times and camera scope before analysis. Exclude earlier recording hashes and prevent reuse of cached predictions across sources. Review full footage before results. Record actual intervals and visible boxes without looking at model scores. Script times are instructions only. Label deviations and uncertain color or visibility. A negative requires complete review of the evaluated scope. The opening two minutes allow a full minute-long decoy-only segment even if segment boundaries are offset. Do not score a mixed segment as absent.

Run the exact eight frozen queries on each in-scope finalized recording. Count bottle wordings separately in query tables but only once per event. Phone/tablet and cloth are distractors. Report generic chairs separately from black plastic chairs. Use the saved baseline and challenger unchanged. Evaluate primary and review separately. Require the right object in the right interval and IoU at least 0.5 against an independently reviewed visible box for a joint hit. Report missing frames, abstentions, unsupported localization, false primary returns and lost positives by camera. No tuning or cherry-picking on this run. No claim of general accuracy.
