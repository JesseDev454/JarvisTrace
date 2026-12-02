# Combined workload

The Phase 2 reference was 14.41 GiB peak host RAM, 7.79–15.78 seconds historical playback, 2.00 seconds p95 registration and seek error within 0.37 seconds. Results from a standalone tracker process use a different scope and cannot be added directly as host-wide measurements.

CUDA tensor allocation and computation succeeded on the RTX 4060 Laptop GPU. MediaMTX validated the existing production YAML. The bounded isolated capture experiment uses the existing authorized, normalized test01 footage with a separate loopback relay and local staging directory. It excludes the shared demo, PostgreSQL, web playback and CLIP search. The 20-minute full mixed-workload gate remains open.

Both isolated 1080p feeds yielded two 59.999989-second segments and one 4.966656-second tail. The two 5 FPS tracking jobs each processed 300 samples while both publishers were active. They took 11.42 and 15.73 seconds, with about 1.46 GiB peak process RSS and 65.5 MiB peak PyTorch GPU allocation each. The output files and logs are under outputs/phase3-validation. Reproduce with python tools/phase31_isolated_run.py NEW_OUTPUT_DIRECTORY. These measurements do not establish sustained queue behavior, combined host/GPU usage, concurrent playback or search latency.
