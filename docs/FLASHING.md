# Flashing and operation

The sole deployment bundle is `artifacts/versions/v1-distilled-int4-lsq4k/`,
containing the selected distilled INT4 model and its exact tokenizer. No
retraining, dataset, PyTorch, CUDA, `uv sync`, or model re-export is required.
Physical serial execution is documented in the [device evaluation](DEVICE_EVALUATION.md).
Host gates and compilation alone do not establish board behavior; each new board
and firmware configuration still needs connected-device acceptance.

## Clone and retrieve deployment weights

Install Git, Git LFS, Python 3.11 or newer, `uv`, a host C compiler (`cc`),
and PlatformIO Core 6.2.0. With `uv` installed:

```bash
uv tool install --python 3.12 platformio==6.2.0
```

Ensure `pio`, `uv`, `cc`, and `python3` are on `PATH`. Download only deployment
weights, leaving the large training checkpoints as LFS pointers:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/e-valente/esp32-historinhas.git
cd esp32-historinhas
git lfs install --local
git lfs pull --include='artifacts/versions/v1-distilled-int4-lsq4k/model.bin'
python3 scripts/verify_model_storage.py --deployment-only
```

The tokenizer, golden fixtures, reports and source evidence are ordinary Git
files. An unresolved LFS pointer is not a model: use `git lfs pull`, not training,
to retrieve missing weights. Full preservation verification is documented in
[models/README.md](../models/README.md).

## Build without a board

From the repository root:

```bash
scripts/deploy_pio.sh --build-only
pio run -d firmware/historinhas -e n16r8 -t check_upload_tool
```

This regenerates `firmware/historinhas/generated/vocab.h` and
`tokenizer_encoder.h`, runs packed-model golden, INT8-staging and UTF-8 tokenizer
conformance host gates, then compiles firmware. Generated headers are intentionally
not committed: they are reproducible from the preserved tokenizer. Tools use
isolated `uv run --no-project` environments and `tokenizers==0.23.1`, not the
training environment. First-time builds require internet downloads for tools,
the pinned platform/framework, compiler packages and libraries in
`firmware/historinhas/platformio.ini`.

`--build-only` does not discover a serial port, flash, upload, or require a
connected board. The compiler may use esptool to package images, not write them.
The separate `check_upload_tool` target invokes only esptool
`--help` using the framework-managed Python, without opening a serial port.
Outputs include `firmware.bin` and `firmware.elf` under
`firmware/historinhas/.pio/build/n16r8/`. Do not run bare `pio run` before
generating the headers.

## Flash when hardware acceptance is intended

Use an ESP32-S3 N16R8 with 16 MiB flash and 8 MiB OPI PSRAM. An OLED is optional:
firmware probes for the panel and continues without it; panel-free serial
operation was verified in the device evaluation. Connect hardware only when ready to write:

```bash
PORT=/dev/ttyACM0 scripts/deploy_pio.sh
```

Replace the port with your board's serial device. The script repeats generation,
host gates and compilation, flashes the model partition, then uploads firmware.
Firmware and model are separate images: bare PlatformIO `upload` does **not**
write `model.bin` and is not a complete first deployment.

For an already configured Arduino CLI toolchain, use
`scripts/deploy.sh --build-only`, or `PORT=/dev/ttyACM0 scripts/deploy.sh` to
flash. This requires Arduino CLI, the ESP32 Arduino core and Adafruit display
libraries; actual flashing also requires esptool. Prefer pinned PlatformIO for
the clone-to-build path above.

After flashing, open the serial console at 115200 baud. Compare the device's
model byte count and FNV-1a fingerprint with the deployment receipt. Send one
UTF-8 prompt per line. For repeatable timing and memory diagnostics, follow the
[benchmark protocol](BENCHMARKING.md) and compare with the
[measured report](DEVICE_EVALUATION.md). Preserved model-export samples ended at
EOT or an ellipsis; satisfactory story quality is not established by timing runs.
