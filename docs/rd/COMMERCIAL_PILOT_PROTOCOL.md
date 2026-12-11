# JARVIS Trace — Controlled Commercial Pilot Protocol (Section 23)

> **Strict Separation & Authorization Gate:** This commercial pilot protocol is strictly separate from the approved Group 8 academic FYP scope. **Do NOT deploy to Nile University or any other organization, and do NOT connect to live organizational cameras or customer footage without signed written authorization, network/security sign-off, DPIA completion, and clear IP ownership agreement.**

## 1. Pilot Objective & Scope
Evaluate whether JARVIS Trace measurably improves **authorized lost-property investigations and portable-object retrieval** alongside an organization's existing CCTV infrastructure over a bounded **14-to-30-day controlled pilot** covering **2 to 4 authorized indoor cameras** (e.g., library reading room, study lounge, reception desk, lost-and-found corridor).

## 2. Pre-Pilot Entry Gates (All Mandatory Before Day 1)
1. Written host-organization authorization, camera access list, and IP ownership agreement signed.
2. Organizational DPO/legal confirmation of NDPA 2023 compliance, CCTV signage, and retention policy (e.g., 14-day auto-expiry).
3. Hardware compatibility verified via `tools/camera_compatibility_probe.py` on every pilot camera (H.264, ≥ 1080p preferred, TCP RTSP).
4. Dedicated on-premises Linux GPU server (see `HARDWARE_CAPACITY_REPORT.md`) installed on isolated CCTV VLAN; offline operation verified (`HF_HUB_OFFLINE=1`).
5. Baseline 7-day sustained soak test completed on the pilot hardware before granting investigator accounts.

## 3. Pilot Evaluation Metrics & Comparison Against Manual Review
Each participating security / lost-property investigator logs both **manual NVR review** and **JARVIS Trace assisted review** on a randomized or matched set of realistic lost-property test tickets (seeded staged lost items + authorized real lost-property reports):

| Pilot KPI | Measurement Method | Pilot Success Criterion |
| --- | --- | --- |
| **Investigation Time Savings** | Stopwatch from ticket receipt to locating original timestamped clip (Manual NVR vs JARVIS Trace) | ≥ 60% reduction in median investigation time |
| **Top-5 Retrieval Recall (Visible Items)** | Fraction of verifiable lost-property tickets whose true clip appears in Top-5 accepted matches | ≥ 85% across fine-grained queries; ≥ 95% clear category queries |
| **False Match / Negative-Query Rate** | Fraction of absent-item control queries returning accepted false leads | ≤ 5% false acceptance rate |
| **Operational Uptime & Recording Integrity** | Continuous uptime %, zero missed recording segments caused by AI worker faults | ≥ 99.5% recording continuity; 0 AI-induced recording drops |
| **Operator Usability (SUS / Feedback)** | Structured post-pilot questionnaire & workflow timing with investigators | System Usability Scale ≥ 75; investigators confirm clear understanding of uncertainty badges |
| **Security & Audit Compliance** | Zero unauthorized camera access events; 100% search actions logged in `fg_security_audit_logs` | Zero security findings |

## 4. Pilot Governance & Go/No-Go Review
- Weekly checkpoint reviewing failure cases, false positives, queue backlog, VRAM/disk telemetry, and camera placement limitations (`CAMERA_CAPABILITY_GUIDE.md`).
- At pilot close, compile an evidence-based Commercial Readiness Decision Report recommending either: (a) paid commercial rollout with finalized hardware tiering, (b) targeted corrective iteration, or (c) no-go.
