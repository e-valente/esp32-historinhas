# Board-free deployment verification

This is the historical board-free check. Subsequent connected-board measurements
are recorded separately in [device evaluation](DEVICE_EVALUATION.md); the results
and exclusions below retain their original scope.

The deployment workflow was exercised on a clean source snapshot, not only on
the original training worktree. The snapshot contained versioned base files and
the intended deployment changes, assembled with an alternate Git index so the
user's real staging area was not changed. Documentation and diagram labels were
subsequently aligned without changing model weights or inference code.

## Inputs and exclusions

- Selected INT4 image: `7f03bd53e47db5063cfc7529ca67f30486a6176e723bc101c587d8760d3b03ef`.
- Exact packaged tokenizer and golden fixture; no model conversion or export.
- No `data/`, `runs/`, project `.venv/`, legacy `artifacts/model.bin`, or generated
  headers/build directory in the starting snapshot.
- Both FP32 checkpoint files remained unresolved LFS pointers throughout the
  deployment test. Only the existing INT4 binary was hydrated from the previously
  verified artifact; no weights were generated or trained.
- SDK/tool packages were available in the external PlatformIO cache. Their first
  installation was separately exercised by the initial firmware build.

## Executed commands and results

    python3 scripts/verify_model_storage.py --deployment-only
    bash scripts/deploy_pio.sh --build-only
    pio run -d firmware/historinhas -e n16r8 -t check_upload_tool

All passed:

| Check | Observed result |
| --- | --- |
| Artifact integrity | 29 byte-exact files, one required LFS weight |
| Packed C / PyTorch golden fixture | PASS; printed maximum absolute error 0.00002 |
| INT8 staging and platform hooks | PASS, zero failures |
| UTF-8 tokenizer conformance | PASS, 105 probes |
| ESP32-S3 cross-compilation | SUCCESS |
| Managed esptool preflight | `--help` succeeds; no serial port opened |
| Deployment-focused offline tests | 46 passed |
| Complete test suite in the source snapshot | 123 passed |

The full unit suite used the existing external development interpreter for
research-test dependencies. The deployment commands themselves used lightweight
isolated tooling and did not require PyTorch, CUDA or the training environment.
Unit orchestration fixtures are synthetic tests, not additional model results.

## Toolchain and application budget

- PlatformIO Core 6.2.0; pioarduino platform 55.03.39.
- Arduino-ESP32 3.3.10; ESP-IDF libraries 5.5.4.
- Xtensa toolchain 14.2.0+20260121; esptool 5.3.0.
- Reported application program size: 1,057,030 / 1,572,864 bytes.
- Reported static RAM: 41,716 / 327,680 bytes.

Static RAM above is a linker report, not total application runtime RAM or the
5,416,128-byte explicit model PSRAM allocation. The generic board banner may
retain its base-board description; `platformio.ini` overrides flash size, OPI
PSRAM/memory type and the application partition budget for N16R8.

The model uploader uses the framework-managed Python (`$PYTHONEXE`), not the
PlatformIO Core interpreter, because the latter did not contain the managed
esptool dependencies in the exercised installation. The safe preflight checks
this without flashing.

## Not established

No ESP32 was connected, discovered or flashed. Successful cross-compilation,
model partition fit and host correctness checks do not establish physical boot,
total runtime memory fit, tokens/s, latency, energy or useful narrative quality.
Those remain separate acceptance criteria. External toolchains and libraries
must be downloaded on first use; this is not a fully offline SDK distribution.
