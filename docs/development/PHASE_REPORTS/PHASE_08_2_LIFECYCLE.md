# Stage 8.2 model and publication lifecycles

The production search model identities, RRF settings, thresholds, evidence windows, detector classes, 640 px inference size and 5 fps sampling remain fixed. The worker still runs at most one job at a time. The API and worker have separate process caches and CUDA contexts.

## Stage 8.1

```mermaid
flowchart LR
    A[Search request] --> B[Lazy OpenCLIP per API process]
    B --> C[Lazy MiniLM per API process on first text-enabled request]
    C --> D[Find and qualify text windows]
    D --> E[Rank the available channels]
    F[One segment lease] --> G[Load YOLO for every segment]
    G --> H[Fresh ByteTrack and BoT-SORT]
    H --> I[Verify observations and use cached worker OpenCLIP]
    I --> J[Publish index and history in one transaction]
```

## Stage 8.2

```mermaid
flowchart LR
    S[API starts] --> R{Opt-in visual prewarm}
    R -->|Enabled| W[Background visual initialization and test inference]
    R -->|Disabled| L[Initialize on visual demand]
    S --> M[Recording routes available]
    Q[Authorized search] --> V[Visual channel uses one API cache]
    Q --> X[Qualify scoped and source-bound text windows]
    X -->|Eligible evidence| T[Load MiniLM on demand and score with pgvector]
    X -->|Empty| N[Skip MiniLM]
    V --> U[Existing ranking]
    T --> U
    N --> U
    B[Opted-in worker with resource headroom] --> P[Reuse worker YOLO and OpenCLIP]
    P --> H[Fresh per-recording trackers]
    H --> O[Verify frame timestamps]
    O --> E[Transactional index and observations]
    E --> K[Wall-clock fence at publish and commit]
```

## Readiness and admission

Set `JARVISTRACE_SEARCH_PREWARM=1` in the API process for background visual prewarming. The authenticated `GET /api/search/readiness` exposes `on_demand`, `warming`, `ready` or `unavailable` for the visual channel and `on_demand` for text. It reports process state and never reports corpus or camera availability. Visual and hybrid queries receive a truthful warming response during optional initialization. Text-only search and authorized recording routes remain usable. An initialization failure is surfaced and the service can be restarted after fixing the cache.

The explicit `--continuous-segments` worker can add `--prewarm-models` to load its YOLO weights and OpenCLIP before claiming. Ordinary startup still starts no continuous worker. Retain enough space for the existing disk floor, 2 GiB of available system RAM, 1 GiB of driver-reported free CUDA memory and 1 GiB below the provisional 6.5 GiB board target before claiming GPU work. The driver sample can race with another process and the PyTorch allocator cap applies only to the worker. Sustained resource limits require a separate measured gate. Keep one worker slot and existing batch sizes pending such evidence.

Each duplicate worker claim remains bounded by the established lease policy. A worker prewarm that cannot start is reported through the controlled worker process exit. An actual processing error is a durable failure with no automatic out-of-memory retry loop. On low headroom the worker leaves durable jobs queued.

## Transaction time and timestamps

Migration `0009_model_lifecycle` adds the nullable recorder notification time and a deferred PostgreSQL constraint trigger. Publication verifies lease ownership and uses the database wall clock at the state update. The deferred trigger rejects a Ready or Partial transition if the original lease expired before the transaction could commit. Keep visual writes, coverage and the observation report in that transaction. The worker emits commit acknowledgement only after the connection context acknowledges successful commit.

Recorder notification time is sampled by the completion hook and travels with the replayable receipt. Durable job creation and event receipt timestamps are database transaction timestamps. The claim records a database wall-clock value. The worker logs per-segment decoder, tracker initialization, inference, verification, embedding, database write and transaction timings. Benchmark polling records the first observed Ready and first subsequent successful search separately. Observability polling is an upper-bound measurement of availability. Source modification time is a closure proxy.
