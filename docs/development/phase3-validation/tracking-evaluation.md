# Tracking evaluation

The same manually labeled detections were matched to each tracker at the fixed diagnostic frames. Each tracker assigned all three matched person observations, both matched backpack observations and one of two matched bottle observations. Neither changed its assigned ID at those sampled observations. The unassigned bottle and gaps between sampled timestamps prevent any claim of frame-by-frame continuity or recovered identity. IDF1, standard ID switches, fragmentation, occlusion recovery and false association rates require dense unambiguous local-ID ground truth.

Use the saved common detector output for each rate. For full evaluation, annotate visibility, occlusion and identity on every evaluated sample, and keep IDs scoped to one continuous source. Review exits and ambiguous reappearances explicitly.
