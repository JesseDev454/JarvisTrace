# Stage 6.5.5 preflight and feature parity inventory

Baseline `ff49c49`. This inventory describes the contracts before changes. Production keeps the approved JarvisTrace composition and Balanced timings.

| Surface | Existing support | Integration boundary |
| --- | --- | --- |
| Camera sources | `GET/POST /api/cameras`, `PATCH /api/cameras/{id}`, authorized HLS, location and groups | Register upload, simulated and RTSP-backed sources by private MediaMTX path alias. Edit name, location, group and enabled state. Source type, recorder segmentation, retention, upstream URL and credentials stay in local operations configuration. Camera deletion and discovery have no public contract. |
| Recordings | Scoped `GET /api/recordings`, protected media, capture timestamps, duration, availability and indexed extent | Add date and camera filters and exact recording navigation. Keep capture extent, indexing extent and availability separate. Retention and holds are operations tools. |
| Upload | Admin multipart `POST /api/recordings/upload`, H.264 MP4 validation and 1 GiB limit, camera and optional capture time and timezone, queue receipt | Use real byte progress and a separate server validation state before the 202 receipt. |
| Processing | Admin `GET /api/jobs` and manual failed-job retry | Report stored queue status. Indexing and offline optical analysis are distinct. The one-shot worker and existing offline detection/tracking scripts are operator tools. An independently stored observation report is not a queue step. |
| Users | Admin `GET/POST /api/users`, administrator and investigator, explicit camera access on creation | Select camera scope from real enabled cameras. Existing accounts can be inspected. Editing roles, disabling accounts and deleting users have no administration API. Verify existing access revocation by disabling a scoped camera. |
| Authentication | Session lookup, setup, sign-in and logout, server cookie and expiry, server-owned route checks | Match visual reference and make expired sessions recoverable. Keep account email and role available when returned. |
| Settings | Admin opt-in crop retrieval setting. Device-local capture-time display. | Expose a browser-local display-time-zone preference without affecting stored timestamps. Keep fixture-only playback quality selectors and server recording preferences out of production. |

Acceptance covers real administrator and scoped investigator access, exact playback, actual upload and offline results, reproducible data states, five matched browser viewports without horizontal overflow, zero scoped axe violations and a clean regression comparison. The lab must remain isolated from the shared demo.
