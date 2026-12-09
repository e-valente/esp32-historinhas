# Historinhas firmware

This sketch targets the selected distilled INT4 Historinhas PLE model on an
ESP32-S3 N16R8 (16 MiB flash, 8 MiB OPI PSRAM). The sole deployment bundle is
`artifacts/versions/v1-distilled-int4-lsq4k/`. The model
binary is stored in the `model` partition and the firmware is compiled into the
application partition. Decoder and tokenizer headers are regenerated from the
selected `tokenizer.json` every time the firmware is deployed. Generated headers
are intentionally not committed. All commands below run from the repository
root; follow [flashing](../../docs/FLASHING.md) for prerequisites, cloning and
deployment-only Git LFS hydration. No retraining, dataset, Torch, CUDA,
`uv sync` or re-export is required. Missing model weights require `git lfs pull`.

```bash
python3 scripts/verify_model_storage.py --deployment-only
scripts/deploy_pio.sh --build-only
# Only when ready to flash a connected board:
PORT=/dev/ttyACM0 scripts/deploy_pio.sh
```

`deploy.sh` verifies the C encoder against Hugging Face, runs the host gates,
compiles the firmware, then flashes the model and firmware. `deploy_pio.sh`
offers the same flow through PlatformIO. Prefer its pinned platform/framework
and libraries in `platformio.ini`; initial builds require internet downloads.
`--build-only` performs generation, host gates and compilation without port
discovery, esptool, upload or a board. Outputs include `firmware.bin` and
`firmware.elf` under `firmware/historinhas/.pio/build/n16r8/`.

Firmware upload alone does not install the separate model partition. Use the
complete deployment script for first installation. The OLED is optional: code
probes for the panel and continues without it. Panel-free serial operation was
verified on December 9, 2026; see the [device evaluation](../../docs/DEVICE_EVALUATION.md)
for measured timings, memory diagnostics and remaining limits.

After flashing, check the boot byte count and fingerprint against the deployment
receipt, then use the serial console at 115200 baud. An abbreviated interface is
shown below; the evaluation retains complete captured physical logs:

```text
=== ESP32-S3 PLE Historinhas pt_BR ===
sampling: top-k=20 temperature=0.60 no-repeat=4
READY> send a UTF-8 prompt; up to 200 tokens will be generated
```

A prompt can contain at most 512 UTF-8 bytes and must leave room for 200
generated tokens in the context. Sampling is deterministic top-k with repeated
4-grams blocked. `<|endoftext|>` is reserved.

The boot `DEVICE` JSON records detected hardware and runtime configuration.
Per-request `METRICS` JSON records integer-microsecond timing boundaries,
inter-token intervals, skipped serial-output counters, and heap diagnostics.
The legacy human-readable timing lines remain available. Read the
[benchmark protocol](../../docs/BENCHMARKING.md) before interpreting these fields:
forward-only latency is not the reciprocal of complete-loop throughput.

See [flashing](../../docs/FLASHING.md) and the
[flash layout](../../docs/FLASH_LAYOUT.md) for deployment details.
