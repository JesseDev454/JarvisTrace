# ECHO V2 default interface

Base 8d6858c. The Vite and Playwright configurations share frontend/echo-mode.ts. A fresh build selects ECHO. Explicit 1 selects the same interface, 0 restores legacy, and invalid values stop the build. The Docker build argument defaults to 1. See [rollback](../ECHO_V2_CONTRACTS.md#build-and-rollback). Server authorization, database schema, models and interface layouts are unchanged.

## Verification

- Frontend npm ci found zero known vulnerabilities. Initial type checking caught TS2769 on the Vite proxy union. Typing the config return as UserConfig resolved it. The unset npm run build succeeded.
- From frontend, node --test tests/echo-mode.test.mjs passed. Development transforms were also checked with unset, 1 and 0. The local outputs matched the reviewed ECHO and legacy SHA-256 manifests. The existing review server matched the default assets byte for byte and the HTML after UTF-8 decoding and newline normalization.
- Both backend Docker image builds passed with the default and with --build-arg VITE_ECHO_V2=0. Container entrypoint asset checks succeeded. These are image checks, not sustained camera workloads.
- With PostgreSQL and MediaMTX enabled, python -m pytest --import-mode=importlib -q -ra --ignore=outputs initially passed 430 with a 30-second child-process timeout in test_process_contention_and_release. The unchanged full repeat passed 431 tests and 93 subtests in 161.84 seconds. The timeout cause is unconfirmed.
- Remaining warnings include the large media chunk and future Vite native config-loader import support. Logs are local under outputs/default. The existing review service on 8786 was left running. No release to GitHub or visual sign-off is implied.
- npm run verify in frontend with VITE_ECHO_V2=0 passed 64 browser tests. With the variable removed it passed 88. Both type checks and production builds succeeded. Each run skipped two Chromium-only mobile and accessibility capture checks in Firefox. No browser retries.
- Changed files cover frontend/echo-mode.ts, frontend/tests/echo-mode.test.mjs, Vite and Playwright configuration, deploy/Dockerfile.backend, README.md, the ECHO build contract, this report and development continuity notes. No changes to the presentation components.
- npx playwright test --config playwright.production.config.ts against the isolated FastAPI lab passed 2/2 in each mode. Chromium and Firefox exercised two recorded paths, playback and restricted access. ECHO also required the automatic object preview.
