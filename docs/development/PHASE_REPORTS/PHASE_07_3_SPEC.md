# Stage 7.3 cross-recording playback contract

The existing camera workspace owns the timeline bounds, active recording choice, navigation request and evidence-lane disclosure. The recording player owns the decoder, pending seek, accepted presentation, optical selection and recording-local appearance history. Crossing into another recording replaces the decoder and clears the outgoing optical state. The timeline viewport and playback speed remain camera-scoped.

## Selection and continuation

| Situation | Result |
| --- | --- |
| Camera timestamp inside the open recording | Seek to the recording-relative offset. Preserve the open recording when other recordings overlap. |
| Timestamp with two or more playable recordings | Prefer the open recording if it covers the instant. Otherwise choose the most recent capture start, then the stable recording ID. The recording selector can explicitly open any authorized recording. |
| Media ends and an authorized playable interval contains its exact capture end | Open that interval at the equivalent recording-relative offset and resume playback. This rule also handles an overlapping interval that extends beyond the active recording. |
| Media duration differs from the catalogued boundary by more than 50 ms | Stop and show that the boundary could not be verified. |
| Known gap, unavailable recording, or unknown coverage | Keep the open recording and explain the selected state. At a boundary this stops playback. If a later playable recording exists, offer an explicit jump. That jump opens paused. |
| Unknown capture timestamp | Keep recording-relative seeking available. Do not place this recording on the camera clock. |
| Missing presentation-frame support | Keep ordinary playback available. Suppress absolute presented-time indicators and optical boxes. |
| Missing or revoked authorization | The existing media, history and preview endpoints deny access. The catalogue refresh removes revoked camera data from the workspace. |

Timestamp membership is half-open. Represent requested and presented instants in UTC epoch milliseconds. Derive the playback offset from the selected recording's capture start. Format clock, axes, cursor and preview in the user's display timezone, labeled in the timeline header. Optical observation jumps use independently verified sample times and keep the existing exact-frame gate. Use the verified sample key after that gate when browser seek rounding differs. The actual frame callback remains the source of the absolute playhead.

## Search context and accessibility

An investigation can cross into a different recording while the open search window remains tied to its original recording. Back to results restores the query, filters, selected result, result scroll and original recording position. A different recording cannot send updates to the original position. Select another overlapping asset directly through the recording selector.

The playback toolbar and compact recording-relative seek sit above the camera timeline. Recorded coverage and gaps remain visible. Indexed coverage, the chosen match and observation samples are optional evidence lanes. Keyboard navigation shares the pointer selection logic. An explicit source change from the chart restores focus to that chart. Automated continuation does not move keyboard focus. The existing Balanced transitions and reduced-motion preferences apply to the workspace.

## Preview lifecycle and limits

The Stage 7.2 route and server-side cache still authorize every request. Recording or camera transitions abort outgoing browser preview work and revoke temporary image URLs. Video teardown cancels presentation callbacks and detaches the outgoing source. The server can finish already-started FFmpeg work within its existing deadline. Fullscreen belongs to the active video element and can exit when that element is replaced. Long files, concurrent investigators and sustained throughput remain Phase 8 verification items.
