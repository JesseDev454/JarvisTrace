# Gate B Linux Compose acceptance and model recovery

R&D branch only. No retrieval configuration or production startup changes. The ordinary backend image and the shared-runtime backend are separate build paths. The results below apply to the shared-runtime path.

## Reproduction

Run in the isolated checkout with the vision venv, PYTHONPATH including this checkout, scene-search-prototype and outputs/gateB/deps, HF_HUB_OFFLINE=1 and authorized test01.mp4. The procedure uses locally built jtgateb384-vision-worker and jtgateb384-mediamtx images, a read-only model cache and installed NVIDIA container support. Use these commands from the checkout after building those images.

~~~powershell
Push-Location frontend
npm.cmd run build
Pop-Location
docker build --build-context vision=docker-image://jtgateb384-vision-worker:latest --build-context production=frontend/dist --progress plain -t jtgateb384-shared -f deploy/Dockerfile.gateb-shared .
python tools/gate_b_compose.py $clip --shared-runtime
~~~

The separately pinned backend remained in the PyTorch package download step. The first alternate build hit a Docker Hub token timeout for Node. The working alternative imports the locally built production bundle and layers SQLAlchemy 2.1.8, Alembic 1.20.1 and lap 0.5.14 over the Linux worker runtime. This avoids downloading a second GPU stack. The original Compose file and default acceptance command remain unchanged. The shared build uses the vision image's package versions including FastAPI 0.168.0 and torch 2.14.0 (runtime 2.14.0+cu130). It does not install the archival ChromaDB dependency. No compatibility claim for legacy Chroma workflows or optional OCR. The tested path used Linux containers for all eight core services. The API and indexer have no GPU reservation. The dedicated vision worker loaded OpenCLIP with networking disabled on the RTX 4060 Laptop GPU.

## Results

- The first shared run jtverify89d743e4256ab21e passed. A second run jtverify21a18360bd9a1d84 exercised frame checks for all three hits. Logs and local frame evidence are under outputs/gateB/<run>/.
- A new isolated PostgreSQL database migrated to 0012_fg_runtime with pgvector. FFmpeg published the authorized simulated clip over RTSP to Linux MediaMTX. The job was queued with vision offline. The worker authenticated, GPU access was checked, and one job reached ready with 25 frame and 41 observation embeddings. Job 288ea60cae5f0c664ee4dba9babcd662. Recording mtx_ff2c8c2a67a7b8102e1541eb67f7dea2. Queue observation to confirmed index was 37.32 seconds including startup and polling.
- Investigator query backpack, fine-grained endpoint, reranker disabled. First search after indexing 149.14 ms, second 183.95 ms, after worker stop and restart 193.31 ms. Worker was already warm after indexing. Shared GPU activity at launch. These are individual requests, not idle or sustained latency statistics.
- Returned offsets in rank order 0, 8 and 4 seconds. FFmpeg input seeks produced the same PNG bytes as sequential frame-number extraction at the first FFprobe PTS at or after each offset. Presentation times 0, 8.041656 and 4.041656. Largest error 41.656 ms. Inspected backpack on chair at zero, on table at both later hits. This is a media/API test, not browser timing.
- Playback SHA-256 matched the job source. Invalid worker authorization returned 401, restricted search returned 403, and deleting the disposable camera grant resulted in 403 for search and playback. Test project and volumes were cleaned. No changes to the existing demonstration database.

## Offline model checks

Use python -m tools.gate_b_cache_status to compare the eight candidates with their receipts. At this checkpoint four passed including SAM 2.1 Tiny from B6. Use the authorized native 8 s frame as the image argument below.

~~~powershell
python -m tools.gate_b_florence $image
python -m tools.gate_b_detector_smoke omdet-turbo-swin-tiny $image backpack bottle
python -m tools.gate_b_detector_smoke owlv2-base-patch16-ensemble $image backpack bottle
~~~

Florence-2-base's original tokenizer has no image_token attribute. The R&D adapter checks the checkpoint digest, translates tensor names and the projection layout, requires a zero bias and strict parameter loading, and passes the actual 577 visual embeddings to the encoder. Its offline CPU caption mentioned a man, room and desk and missed the backpack. OmDet's legacy config attempted a remote Swin lookup. The smoke test accepts the native offline config only if it matches the pinned backbone name and settings. OmDet and OWLv2 returned finite box and two-class score tensors for 900 and 3600 proposals respectively. These checks do not establish detection quality. No model was promoted or evaluated on sealed footage.

## Original backend acceptance, 12 December 2026

The standard image build has now finished. Run python tools/gate_b_compose.py $clip without the shared runtime switch. Standard build and image identifiers are in outputs/B6/pinned.log and pinned-accept.log. I ended the idle-only launcher after five deferrals and ran functional acceptance directly after ten samples showed 6969 MiB free, 23–50% GPU utilization. Shared GPU latency is descriptive only. No other project was stopped. The worker was authenticated and reported NVIDIA GeForce RTX 4060 Laptop GPU.

Original project jtverify4733519c8dfff448 passed migration, actual MediaMTX recording with vision offline, queue, full embedding counts (25 frames, 41 observations), authenticated camera-scoped search, restart, playback and revocation. Job 498b97b551a26a1861d10cf57cff5c24 on recording mtx_957370aae393eb79e8cfd1fefc3e47a3. Observed queue to confirmed indexed took 42.205 s including startup and polling. First, repeat and post-restart search requests took 155.39, 166.10 and 231.37 ms. All three hit frames matched sequential decodes exactly at the first presentation timestamps on or after the requested time (0 to 41.656 ms error). Inspected the backpack on the chair at 0 and table at 4 and 8 seconds. Playback matched SHA-256 a5531f64af65bc36e818730696e235f8d85ad256578f2c371b1dfbb7bfffacff. Invalid RPC returned 401 and forbidden requests returned 403. The disposable project was removed. Original and alternative runs cover a short loopback simulation with reranking disabled. No sustained workload, physical CCTV, browser interaction or general retrieval quality conclusions.

Local evidence is under outputs/gateB/jtverify4733519c8dfff448. The reproducible event log omits private credentials and footage. Production and the sealed evaluation were untouched.
