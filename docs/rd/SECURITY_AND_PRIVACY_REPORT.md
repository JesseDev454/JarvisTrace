# JARVIS Trace — Security, Privacy & Data-Protection Report (Section 15)

## 1. Implemented Technical Security Controls (Verified in Code & Automated Tests)

| Control | Implementation | Verification Status |
| --- | --- | --- |
| **Role-Based Access Control (RBAC)** | Strict `administrator` vs `investigator` roles enforced server-side in `src/stage12.py` and `src/fine_grained/api_router.py` | **Verified** (`test_fine_grained_search_rbac_and_audit`, existing 271+ pytest suite) |
| **Camera-Scoped Permissions** | Investigators restricted exclusively to assigned `camera_id` grants across search, fine-grained search, reference-image search, recordings, live HLS, playback, thumbnails, and timeline previews (403 on unauthorized camera) | **Verified** (backend + Playwright E2E) |
| **Session & Cookie Security** | Cryptographically random session tokens stored only as SHA-256 hashes in PostgreSQL; `HttpOnly`, `SameSite=Strict`, 12-hour TTL; bcrypt password hashing | **Verified** in `src/stage12_workspace.py` |
| **Localhost / Same-Origin & Security Headers** | `TrustedHostMiddleware`, loopback check (`127.0.0.1`/`::1`), `Origin` / `Sec-Fetch-Site` CSRF guard, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, `Cache-Control: no-store`, strict CSP (`frame-ancestors 'none'`) | **Verified** in `src/stage12.py` |
| **RTSP Credential Isolation & Redaction** | App DB stores MediaMTX aliases only — never raw RTSP credentials; `redact_rtsp_url()` strips embedded `user:pass@` before logging or CLI output | **Verified** (`test_metrics_and_rtsp_redaction`, R13 fault injection) |
| **Authenticated Forensic Media Verification** | Every playback stream, crop, poster, and timeline preview verifies session + camera scope + SHA-256 content integrity against allowed storage roots before bytes leave the server | **Verified** in `src/stage12.py` |
| **Input & Upload Validation** | Strict Pydantic `extra="forbid"` schemas; bounded 1 GB video upload middleware (`413`); bounded 10 MB reference-photo validation with `PIL.Image.verify()` and minimum 24×24 pixel check (`422`) | **Verified** (`test_reference_image_upload_validation_and_search`) |
| **Rate Limiting** | Sliding-window per-actor rate limiter (`SlidingWindowRateLimiter`, default 30 req/min) protecting GPU-backed search routes (`429`) | **Implemented** in `src/fine_grained/api_router.py` |
| **Structured Audit Logging** | Append-only JSONL audit log (`security_audit.jsonl` + PostgreSQL migration `0011` `fg_security_audit_logs`) recording actor, role, action, camera scope, outcome, and latency — omitting query secrets/credentials/footage; admin-only inspection (`/api/fine-grained/audit-logs`, 403 for non-admins) | **Verified** (`test_fine_grained_search_rbac_and_audit`) |
| **Local-First / Zero Cloud Telemetry** | `HF_HUB_OFFLINE=1` & `TRANSFORMERS_OFFLINE=1` enforced in deployment units; zero customer footage transmitted to external AI APIs | **Verified** across R3–R10 offline runs |

## 2. Ethical & Scope Boundaries (Strictly Enforced)
- **Zero Biometrics / Zero Facial Recognition:** No face detection, face embedding, biometric enrollment, or person identity matching exists anywhere in JARVIS Trace.
- **No Automated Suspicion Scoring or Disciplinary Decisions:** Search results are explicitly framed as **investigative leads / visual similarity hypotheses** with calibrated uncertainty states (`strong_match`, `possible_match`, `partial_match`, `insufficient_visual_detail`, `no_reliable_match`). Human review of original footage is mandatory.
- **No Covert Monitoring:** Only explicitly authorized, visibly disclosed CCTV feeds may be connected.

## 3. Privacy & Data-Protection Considerations for Commercial Deployment in Nigeria (NDPA 2023)

> **IMPORTANT LEGAL NOTICE:** The following items summarize operational data-protection considerations under the **Nigeria Data Protection Act (NDPA) 2023** and Nigeria Data Protection Commission (NDPC) guidance. **Every deploying organization MUST have its designated Data Protection Officer (DPO) and legal counsel confirm applicability and sign off before processing live CCTV footage containing identifiable individuals.**

1. **Lawful Basis & Legitimate Interest / Security Purpose (*Requires Organizational Confirmation*):** Document the specific lawful basis (e.g., legitimate interest in physical security and lost-property recovery, or statutory institutional duty) prior to commissioning cameras.
2. **CCTV Signage & Transparency Notice (*Requires Facility Action*):** Post prominent physical CCTV notices at all monitored entrances/rooms stating data controller identity, purpose (security & lost-property assistance), retention duration, and contact details for data-subject inquiries.
3. **Data Minimization & Purpose Limitation:** Limit indexing strictly to portable physical objects in authorized spaces; disable/mask private areas (restrooms, private offices); enforce configurable short retention windows (e.g., 14–30 days unless explicitly placed under documented investigative `--hold`).
4. **Data Protection Impact Assessment (DPIA) (*Requires DPO Sign-Off*):** Because systematic monitoring of publicly accessible areas/campuses involves CCTV footage, organizations deploying commercially in Nigeria should complete a formal DPIA under NDPA 2023 Section 28 before transitioning from controlled testing to live operations.
5. **Cross-Border Data Transfer Avoidance:** JARVIS Trace's fully local on-premises inference eliminates third-party cloud transfer of CCTV recordings, substantially simplifying NDPA 2023 cross-border compliance.
6. **Data Subject Rights & Breach Notification:** Maintain the admin audit log (`fg_security_audit_logs`), controlled deletion (`recording_retention.py`), and an incident response playbook capable of notifying NDPC within 72 hours of any confirmed personal-data breach.
7. **Academic vs Commercial IP Boundary (*Requires Institutional Clarification*):** Do not deploy JARVIS Trace to Nile University or any external organization without explicit written authorization, network/camera access permissions, and formal clarification of intellectual property ownership.
