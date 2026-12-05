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

## Frontend design and visual fidelity

The [complete approved JarvisTrace review archive](references/jarvistrace-approved/JarvisTrace-Complete-Interface-Review.zip) is the canonical visual authority for production integration. Its [manifest](references/jarvistrace-approved/manifest.json) records the archive version and file hashes. Inspect the connected prototype, its design system and structural specification, and its responsive screenshots. When the specification differs from the approved visible result, follow the visible result and record the discrepancy. The Verkada research remains the primary reference for surveillance functionality and operating workflows. The [approved Balanced motion specification](references/jarvistrace-approved/BALANCED_MOTION.md) is the canonical interaction reference.

Apply this workflow to each new screen or visual revision. Review each browser-rendered screen independently within the connected standalone prototype. Preserve the existing application, approved shared components and prior studies during review. The complete reference design is approved. Each production integration stage requires the user's review before the next stage begins. Phase 7 remains suspended pending explicit user direction.

### Skill order

Verify the named skill is installed and read its actual instructions before relying on it. Record unavailable skills or capabilities and complete their applicable work directly where possible. Do not substitute a similarly named image-generation skill for UI measurement.

1. Watch and REA collect or assess legitimate reference evidence. Use public or explicitly authorized sources. Retain original captures, URLs, timestamps, dimensions and states. Apply REA only where shipped artifacts or observable runtime evidence warrant it.
2. Style Decoder extracts geometry, typography, color roles, spacing, component proportions and visual states. Label measured, inferred and unknown properties.
3. Design to Code produces the structural specification and standalone implementation.
4. Reference Fidelity Enforcer compares matched browser and reference states, normalized geometry, enlarged regions and overlays. Evaluate geometry independently of footage and image content.
5. Impeccable critiques hierarchy, usability, typography, density, consistency and clutter.
6. Hallmark identifies generic generated design patterns where applicable.
7. Web Design Guidelines checks keyboard access, visible focus, labels, contrast and responsive behavior.
8. Vercel React Best Practices and Composition Patterns apply during approved production integration.

### Design precedence

Within applicable engineering and tool constraints, use this order for conflicts.

1. The user's explicit requirements and visual feedback.
2. The canonical approved JarvisTrace prototype and visible reference screenshots.
3. Previously approved JarvisTrace screens and shared design system. Use the Verkada evidence for operating workflows.
4. Reference Fidelity Enforcer findings.
5. Impeccable and other aesthetic recommendations.
6. General frontend conventions.

General design advice must defer to the reference and user feedback. Use an independent JarvisTrace presentation and distinguish observed vendor behavior from proposed design.

### Refinement and handoff

Inspect the reference, measure the layout, implement standalone, render in Chromium, compare, correct concrete deviations and render again. Repeat while material discrepancies remain. Capture 1920 × 1080, 1440 × 900 and 1280 × 720 and verify representative 768 px and 390 px layouts. Bundle the licensed Manrope and IBM Plex Mono fonts and verify the actual rendering. Browser functionality and visual fidelity are separate review criteria. Only the user can approve the visual result.

Avoid generic SaaS layouts, excessive rounded cards, decorative gradients, unnecessary shadows or motion, oversized headings or padding, arbitrary badges, inconsistent icons, large unused areas and controls without investigator value. Preserve components genuinely required by the reference or user-approved design.

Each review package includes an interactive prototype, structural specification, original reference screenshots, browser captures, enlarged component comparisons, geometry overlays, measured differences, an Impeccable critique and resulting corrections, limitations and a visual approval checklist. Label simulated data and interactions. Stop at the agreed screen.
