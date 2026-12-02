# JarvisTrace engineering instructions

## Product

JarvisTrace is an independent, Verkada-inspired surveillance and investigation platform. Use [the completed Verkada research and visual evidence](research/verkada-command/phase-2/README.md) as the primary reference for relevant workflows, capabilities and visual quality. Keep JarvisTrace's own design and distinguish verified vendor behavior from inference and independent proposals.

The academic contribution is text-guided retrieval of portable objects, including backpacks, handbags, laptops, phones, bottles and suitcases. The supporting platform covers camera management, uploaded and live footage, recording and historical playback, person and object detection, anonymous tracking, continuous indexing, ranked timestamped search, movement history, investigation timelines, overlays and an integrated dashboard. Do not change the approved academic scope silently.

## Engineering rules

- Inspect existing code first. Preserve working behavior, validated experiments and uncommitted user changes. Prefer incremental improvements over rewrites.
- Use REA and Watch when additional investigation is needed. Keep verified research, inference and proposed design distinct.
- Complete each feature across the backend, frontend, persistence and tests where applicable. Avoid placeholder behavior, fabricated success and hardcoded demo data in production features.
- Report actual implementation status, research findings and measurements. Use authorized footage and anonymous tracking IDs. Exclude facial recognition and biometric identification. Proximity and tracking IDs do not establish ownership or identity.
- Target one Windows workstation with an RTX 4060 Laptop GPU and 8 GB VRAM. Verify dependency availability before proposing migrations or installations. Require measurements before introducing enterprise infrastructure.

## Phase workflow

1. Before each phase, read this file, relevant Verkada research and all previous phase reports. Inspect actual code and Git status, protect existing changes, establish the baseline and define measurable acceptance criteria.
2. Make incremental, testable changes. Add migrations and automated tests as needed, run regressions, and record architectural decisions and trade-offs.
3. At phase close, report changed files, implemented behavior, exact test commands and results, measured performance where applicable, and unresolved limits. Update continuity documents, save a phase completion report and recommend the next phase.
4. Wait for user direction before starting another phase. Inspect and preserve existing instructions before editing any AGENTS.md.

## Continuity

Maintain PROJECT_STATUS.md, FEATURE_PARITY.md, ARCHITECTURE_DECISIONS.md, TEST_RESULTS.md, KNOWN_ISSUES.md and PHASE_REPORTS/ under docs/development/, adapting existing equivalents where appropriate. Keep planned work separate from verified implementation. Existing starting references include [operations](docs/JARVISTRACE_FRONTEND_AND_OPERATIONS.md), [verified crop rollout evidence](docs/evaluation/FRESH_SOURCE_CROP_ROLLOUT_2026-11-25.md) and the [research parity matrix](research/verkada-command/phase-2/feature-parity-matrix.md).
