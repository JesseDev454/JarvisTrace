# JarvisTrace temporal model

Stage 7.1 establishes the clocks used by the existing workspace. Retrieval ranks, embedding cadence, detection algorithms and tracking IDs retain their existing contracts.

| Value | Authority | Meaning |
| --- | --- | --- |
| Absolute capture time | Offset-bearing API capture start and calculated capture end | Capture interval on the camera clock. The MediaMTX hook parses the UTC segment name. An upload has a capture time only when the operator supplies it. |
| Recording-relative position | Browser media duration and currentTime | A position inside this specific source recording. The initial catalogue duration is metadata. The browser duration takes precedence for playable controls after metadata loads. |
| Requested seek | Player action or a selected search or observation timestamp | A bounded target. The player invalidates earlier overlay work when the target changes. |
| Presented frame | Browser video-frame callback mediaTime and decoded dimensions | The frame submitted for presentation. Playback with a browser that cannot report presentation time can still expose the ordinary playhead. |
| Stored observation | Source-bound recording-local history entry | A stored decoded frame ordinal, time and image box. Stage 7.1 verifies the time against the source presentation clock before returning an optical history. |
| Indexed coverage | Scoped recording metadata from the indexing path | Recording-relative extent available to search. Indexed coverage and capture extent have separate calculations. |
| Search interval | Start and exclusive end in a ranked result | Local window within a single recording. The preview bounds it against loaded media, while surrounding footage uses the full recording. |

## Boundaries and gaps

Absolute capture intervals are half-open and scoped by camera. Known consecutive endpoints meet without creating a gap. Overlapping intervals contribute their union to coverage and remain distinct recordings in the library. Unavailable recordings and recordings with unknown capture start or end supply no known interval. Index intervals are projected onto known capture extents from valid local bounds. Missing index metadata contributes no indexed interval.

The existing library disclosure summarizes recorded gaps and search summarizes indexed gaps. Each existing display shows breaks greater than five seconds between known intervals. The interval helper can expose smaller known breaks to a later timeline. No displayed interval certifies uninterrupted capture inside a file. No known gap establishes that an object was absent.

## Presentation proof

The history endpoint checks authenticated camera scope, report recording ID, camera ID, source digest and allowed source path. FFmpeg decodes the verified bytes in display order. For each observation ordinal the decoded integer presentation timestamp on the decoder time base must agree with stored seconds within one millisecond. FFmpeg normalizes the source clock for playback. The proof rejects inconsistent times for a frame, missing frames, ambiguous or nonmonotonic presentation clocks and bounded decode failures. Stored seconds remain the report's recorded observation value. The API reports the verified presentation seconds separately for precise optical navigation.

The representative crop decodes the exact stored ordinal and obtains its presentation timestamp in the same FFmpeg filter chain as the image output. The bounding box is validated against that decoded image before cropping. Rejection leaves timestamp-only history when other evidence remains valid. Regular VFR uploads and MediaMTX imports remain unsupported. A protected legacy crop is available only when its recorded ordinal and precise timestamp agree. Legacy nominal-FPS observations that disagree are rejected. Nothing is inferred between observations.

The optical viewer correlates requested seek, currentTime, and browser frame callback metadata. For a verified stored observation the requested presentation time must agree to one millisecond. General playback correlation allows 50 milliseconds of callback and playhead separation. An optical box is still looked up only at the verified source presentation timestamp. During seeks, when correlation fails, and when callbacks are unsupported, overlays remain hidden. Clip seek accuracy and overlay correspondence are verified separately.

## Operational limits

This stage keeps the current range control and manual recording selector. Cross-recording playback, thumbnail timelines and automated boundary navigation belong to later stages. On-demand proof may decode a prefix of the authorized source under a 20-second timeout. Source hashing, temporary copies, decoding overhead and history response size remain Phase 8 measurement and scaling work. The tested clock mapping does not establish universal support for complex edit lists, older codecs, multi-video layouts or arbitrary VFR camera inputs.
