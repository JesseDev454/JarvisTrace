# Detection evaluation

Manual visible boxes for three frames of the previously used controlled test01 clip appear in control-labels.json. Boxes were drawn from decoded image frames before matching against the saved Phase 3 output. This is a fixed diagnostic pilot from exposed footage. No thresholds or resolutions were selected for rollout.

At confidence 0.25 and IoU 0.50, person was 3 TP, 0 FP, 0 FN, with precision, recall, F1 and AP50 all 1.00. Backpack and bottle each reached 2 TP, 0 FP and 1 FN, with precision 1.00, recall 0.67, F1 0.80 and AP50 0.663. AP is computed only over saved candidates, which were truncated at confidence 0.10. These scores apply to the three reviewed frames and classes. The small sample does not support reliable size or occlusion subgroup estimates.

G507 has previously reviewed retrieval intervals and offers crowded, partially occluded pedestrians and luggage. Those interval labels lack boxes and local identities. Preserve those sources as development material. For a held-out accuracy set, record independent sequences containing a stationary and carried laptop and phone, near and distant bottles, two similar backpacks or handbags crossing, and a rolling suitcase entering and exiting. Include a low-light take and an occlusion followed by reappearance. Record at least one continuous take with a target visible around second 60. Keep the capture sources separate from any tuning set.

Changing the scoring threshold from 0.25 to 0.10 did not change TP, FP or FN for the three reviewed classes on this pilot. This provides no case for a threshold change. See control-threshold-010.json.

For collection, take two independent 15–25 second clips for each missing scenario so one source can stay untouched until evaluation. For the segment test, record one continuous 75–90 second take with the same object clearly visible from at least 55 through 65 seconds, plus a separate interrupted take. Label every sampled frame at the evaluated rate, including empty frames where the target has left. The current pilot also needs independent person, backpack and bottle sources before those classes have held-out estimates.
