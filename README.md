# JarvisTrace

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Search surveillance footage in ordinary language and check each match against the original recording.**

An investigator looking for a *black backpack with white stripes* can narrow the search to authorized cameras and times, open a ranked moment, then inspect the object in the displayed frame. Where observations exist, the investigator can jump between recorded appearances and see where the evidence stops.

[Run locally](#run-locally) · [Architecture](#architecture) · [Verification](#verification) · [Object-level evaluation](#object-level-evaluation) · [Documentation](#documentation) · [License](#license)

## From a description to footage

| Step | What to do | What to check |
| --- | --- | --- |
| 1. Search footage | Enter a description and choose a camera, recording or time range. | Check which recordings have searchable coverage. |
| 2. Review results | Compare ranked previews and open a timestamp. | Look for the requested item in the original scene. Similar backgrounds can produce misleading matches. |
| 3. Analyze footage | Pause on a frame and select an available observation. | Check that the highlighted object has the features you described. Overlays are suppressed when frame timing cannot be verified. |
| 4. View appearances | Jump between stored samples in the recording. | Gaps between observations leave visibility uncertain. Tracking identifiers are local to one recording. |

JarvisTrace focuses on **backpacks, handbags, laptops, phones, bottles and suitcases**. Other descriptions can be searched, but reliability varies. A weak match, an unindexed interval and missing footage have different meanings. None establishes that an object was absent.

Administrators register cameras, manage recordings and assign camera access. Investigators work within those assignments. The server checks access to footage, search results and protected evidence. JarvisTrace makes no claim about a person's identity or ownership of an object.

## Run locally

### Start a configured Windows checkout

From PowerShell at the repository root, with PostgreSQL running and the frontend built, start the API, indexing worker and MediaMTX together.

~~~powershell
.\scripts\jarvistrace_demo.ps1 start
~~~

Open [JarvisTrace on localhost](http://127.0.0.1:8770). If MediaMTX is outside your PATH, append `-MediaMTX 'C:\tools\mediamtx.exe'` using its actual location. To end the demo, run this in a second PowerShell window at the repository root.

~~~powershell
.\scripts\jarvistrace_demo.ps1 stop
~~~

### Set up a checkout for the first time

1. **Prepare the runtime.** Use a root `.venv` with the dependencies in [requirements.txt](requirements.txt) and [requirements-stage10.txt](requirements-stage10.txt). Check the pinned CUDA wheels against your PyTorch installation and driver first. Cache the required model weights separately. Install Node.js 20.19+ or 22.12+, FFmpeg, FFprobe and MediaMTX (tested with 1.21.3).
2. **Prepare PostgreSQL with pgvector.** The [environment template](scene-search-prototype/.env.example) targets `group8_fyp` on `127.0.0.1:15432` with role `fyp_user`. For a new, empty database only, run [bootstrap.sql](deploy/bootstrap.sql) once in that database to create the baseline. For an existing installation, verify the target and take a backup before migrating.
3. **Configure local secrets.** If `scene-search-prototype/.env` is missing, copy the template there. Set the database credentials and generate the shared MediaMTX hook token using the [operations guide](docs/JARVISTRACE_FRONTEND_AND_OPERATIONS.md). Keep credentials and private recordings out of Git.
4. **Build and migrate.** Run each command below in order. Stop if any step fails.

ECHO V2 is the default for development, production builds and Docker. Existing deployments need a rebuild. For the legacy interface, set `$env:VITE_ECHO_V2 = '0'` before building or pass `--build-arg VITE_ECHO_V2=0` to Docker. See [build and rollback](docs/development/ECHO_V2_CONTRACTS.md#build-and-rollback).

~~~powershell
Push-Location frontend
npm ci
npm run build
Pop-Location
.\.venv\Scripts\python.exe -m src.stage10 migrate
~~~

Start the configured checkout above. On first launch, create the administrator account, register a camera and import an authorized H.264 constant-frame-rate MP4. Wait for processing to reach **Ready**. Grant an investigator access to the camera before testing search with that account.

### Simulate a camera

Register the MediaMTX path `CAM-TEST` in Cameras, stop the current launcher and restart with an authorized local clip. Replace the example path with your file.

~~~powershell
.\scripts\jarvistrace_demo.ps1 start -CameraPath CAM-TEST -VideoPath 'C:\footage\sample.mp4'
~~~

Allow a segment to close and the worker to finish indexing. A live preview can be available before that segment is searchable. Keep the demo on loopback.

## Architecture

~~~mermaid
flowchart LR
    Camera[RTSP source] --> MTX[MediaMTX]
    MTX -->|Completed segment| API[FastAPI]
    UI[React investigator workspace] -->|Upload or search| API
    API --> Media[Protected recording storage]
    API <--> DB[(PostgreSQL + pgvector)]
    DB -->|Durable job| Worker[Indexing worker]
    Media -->|Source frames| Worker
    Worker -->|Embeddings and coverage| DB
    API -->|Authorized results and playback| UI
~~~

The [API](src/stage12.py) registers recordings and queues work. The [worker](src/stage12_worker.py) indexes footage separately so recording can continue while inference is busy. The [frontend](frontend/src) uses recording-relative playback positions and camera capture times where available. Missing capture times limit what can be shown on an absolute timeline.

The research pipeline has additional detectors, encoders and verification steps. Benchmarking a model does not enable it in the ordinary search workflow.

## Verification

Run integration tests against a **disposable** project database with the baseline schema and migrations applied. Confirm the test environment points to it first. The MediaMTX switch takes the path to the executable.

~~~powershell
$env:PYTHONPATH = "$PWD;$PWD\scene-search-prototype"
$env:GROUP8_TEST_POSTGRES = '1'
$env:GROUP8_TEST_MEDIAMTX = (Get-Command mediamtx.exe -ErrorAction Stop).Source
.\.venv\Scripts\python.exe -m pytest tests --import-mode=importlib -q -rs
~~~

For Chromium and Firefox checks, run the following after installing the frontend dependencies.

~~~powershell
Push-Location frontend
npx playwright install chromium firefox
npm run build
npm test
Pop-Location
~~~

Review skipped tests alongside passes. To check the complete workflow, publish an authorized clip, search for a known event and compare the displayed frame with the source. Check that an investigator without camera access cannot open its footage or previews.

## Object-level evaluation

**Can the system find the right object at the right time?** Gate D scores a result jointly across the recording, time, object location and any requested attributes, relations or actions. In one frozen run, SigLIP 2 Base 384 found the correct moment first for six queries but localized the wrong object each time. All six failed the joint check.

The experimental expanded pipeline produced the following results on **four synthetic development videos**. Each row uses the same 19 positive and six negative descriptions.

| Encoder with verification | Complete first matches | Positives with no accepted result | Negatives rejected |
| --- | ---: | ---: | ---: |
| OpenCLIP ViT-B/32 | 6/19 | 13/19 | 6/6 |
| SigLIP 2 Base 384 | 7/19 | 12/19 | 6/6 |
| SigLIP 2 Base 512 | 7/19 | 12/19 | 6/6 |

The verifier declined most positives. No action or spatial-relation query met the full evidence requirement. The one-query improvement puts the 384 model on the shortlist for physical testing. Production defaults remain unchanged.

Physical validation still requires **21 CCTV recordings across six sessions**, independent object-level review and a sealed evaluation. See the [recording checklist](docs/rd/CCTV_SHOOT_SHEET.md), [intake protocol](docs/rd/GATE_D_INTAKE.md) and [full benchmark](docs/rd/GATE_D_RESULTS.md).

## Documentation

| Area | Guides and evidence |
| --- | --- |
| Local operation | [Setup and troubleshooting](docs/JARVISTRACE_FRONTEND_AND_OPERATIONS.md) · [Windows launcher](scripts/jarvistrace_demo.ps1) · [MediaMTX configuration](config/mediamtx/mediamtx.yml) |
| Investigation | [Connected historical playback](docs/development/PHASE_REPORTS/PHASE_07_3.md) |
| Research deployment | [Windows environment](docs/rd/DEPLOYMENT_GUIDE_WINDOWS.md) · [Docker Compose](deploy/docker-compose.yml) · [Runtime verification](docs/rd/GATE_B_B7.md) |
| Model comparison | [Gate C tournament](docs/rd/GATE_C_REPORT.md) · [Candidate inventory](docs/rd/GATE_C_MODELS.md) · [Model registry](docs/rd/MODEL_REGISTRY.json) |
| Object-level accuracy | [Gate D findings](docs/rd/GATE_D_REPORT.md) · [Independent checks](docs/rd/GATE_D_VERIFICATION.md) |
| Project history | [Earlier SQLite and ChromaDB experiments](https://github.com/JesseDev454/JarvisTrace/blob/50256fece45e1156e5bdf37c9ab2caeb1b94966f/README.md) |

**Group 8 final-year project** · Design and Implementation of a Text-Guided Surveillance Video Retrieval System for Portable Objects.

## License

JarvisTrace's original software and associated documentation are released under the [MIT License](LICENSE), copyright 2026 JarvisTrace Group 8 contributors.

Third-party dependencies, model weights, datasets, footage, fonts, and reference assets remain subject to their respective owners' licences and terms. The MIT licence does not grant rights to third-party material. Use only footage and cameras that you are authorized to access.
