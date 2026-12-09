# Historinhas on ESP32-S3

<p align="center">
  <img src="docs/assets/historinhas-logo.png" alt="Historinhas: an open storybook microchip" width="240">
</p>

Historinhas is a compact Portuguese PLE language model running on the
**ESP32-S3 N16R8: 16 MB flash and 8 MB PSRAM**. This repository ships the selected
INT4 model, its exact tokenizer, inference firmware, and deployment tools.
**You do not need a dataset, model training, or weight export to deploy it.**

There is one supported deployment model. Earlier experimental variants are not
deployment choices. The best FP32 teacher and the student's training checkpoint
are preserved for research, not required on the microcontroller.

**Measured on hardware:** physical boot and serial generation passed on December
9, 2026: **4.791 generation tokens/s** across three prompts and 15 measured
requests. See the [results below](#measured-esp32-s3-performance) and the
[full device report](docs/DEVICE_EVALUATION.md). This is a measured workload
aggregate, not a guaranteed rate for every prompt.

**Limits:** electrical energy, exact total application RAM peak and narrative
quality have not been validated. Successful generation and low perplexity do not
establish coherent, safe or age-appropriate stories.

## Selected model

| Property | Value |
| --- | --- |
| Canonical bundle | `artifacts/versions/v1-distilled-int4-lsq4k/` |
| Architecture | 28,869,920 unique parameters; 6 layers, 4 heads, width 96; PLE 128 |
| Tokenizer / context | UTF-8 ByteLevel BPE, vocabulary 32,768 / 256 tokens |
| Stored weights | INT4 codes, learned FP16 group scales, FP32 norms |
| Runtime | Dense core/head staged as INT8 in PSRAM; FP32 KV cache |
| Exported INT4 validation PPL | **73.98005136609565** with FP32 activations |
| Selected LSQ update / completed budget | 3,600 / 4,000 |
| Model / partition / headroom | 15,036,876 / 15,073,280 / 36,404 bytes |
| Explicit model PSRAM allocations | 5,416,128 bytes, excluding total firmware overhead |

The same sampled validation protocol gives PPL 55.59469121262315 for the original
FP32 teacher and 70.39536766022404 for the adapted FP32 student master. These are
training states of the same architecture, not alternative deployment releases.
Weights are in **Git LFS**; tokenizer, reports and hashes are ordinary Git files.
See [model storage](models/README.md) and [the manifest](models/manifest.json).
Datasets, intermediate checkpoints and generated build outputs remain ignored.

## Measured ESP32-S3 performance

Evaluation on **December 9, 2026**, using one ESP32-S3 at **240 MHz**, two
inference cores, detected 16 MiB flash / 8 MiB PSRAM, and no detected OLED.
Profiling was enabled. Five USB-reset passes each ran a three-prompt warmup round
and then the same three measured prompts: **15 measured requests**, **15 warmup
requests excluded from statistics**, and **1,890 generated tokens**. All requests
completed, with stable text for each prompt and no reported skipped serial writes.

| Prompt | Input tokens | Generated tokens | Generation tok/s | TTFT median (ms) | Request median (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| P1 | 2 | 83 | 6.093 | 216.480 | 13.847 |
| P2 | 7 | 200 | 4.105 | 745.049 | 49.500 |
| P3 | 18 | 95 | 5.738 | 1921.341 | 18.489 |

- **P1:** `Era uma vez`.
- **P2:** `Na floresta, uma menina encontrou uma chave dourada.`
- **P3:** `João e sua irmã chegaram à praça para brincar. Lá, encontraram um pássaro que não conseguia voar. Eles decidiram`

Token counts are per request. P1 and P3 stopped at EOT; P2 reached the **200-token
generation limit** in all five measurements, so its continuation was truncated.
Generation tok/s uses the complete post-prefill loop; the aggregate rate is
**4.791 tok/s**, or **4.623 tok/s** when tokenization and prefill are included in
the denominator. These are total-token / total-time ratios, not average row rates.

**TTFT** is firmware time from accepting the complete prompt to the first sampled
token ready, before serial output. **Request latency** ends after generation.
Both exclude boot, model staging and host/USB transport. Medians use five requests
per prompt; p95, inter-token distributions and precise boundaries are in the
[measured report](docs/DEVICE_EVALUATION.md) and [protocol](docs/BENCHMARKING.md).

The model's explicit allocation counters reported **5,416,128 bytes of PSRAM**
and **29,320 bytes of managed SRAM**. Free heap at measured request boundaries was
298,840 internal bytes and 2,856,568 PSRAM bytes. These are allocation/heap
diagnostics, **not total application peak RAM**. **Power, energy, mJ/token and
tokens/J are not measured**: no external voltage/current instrument was used.

Evidence: [raw serial receipts and metadata](docs/benchmarks/2026-12-09/evaluation.json),
[per-prompt statistics](docs/benchmarks/2026-12-09/derived.json),
[all requests as CSV](docs/benchmarks/2026-12-09/requests.csv), and
[firmware provenance](docs/benchmarks/2026-12-09/provenance.json).
To repeat this exact prompt suite, use [step 5](#5-reproduce-the-device-benchmark).

## Architecture diagrams

- [Flash layout and deployment flow](docs/diagrams/flash-layout.svg) ([editable draw.io source](docs/diagrams/flash-layout.drawio))
- [UTF-8 ByteLevel BPE tokenizer](docs/diagrams/bpe-tokenizer.svg) ([editable draw.io source](docs/diagrams/bpe-tokenizer.drawio))
- [PLE decoder architecture](docs/diagrams/ple-architecture.svg) ([editable draw.io source](docs/diagrams/ple-architecture.drawio))

See [the diagrams index](docs/diagrams/README.md) for rendered previews and export instructions.

## Requirements

For deployment: Python 3.12+, [uv](https://docs.astral.sh/uv/), Git,
[Git LFS](https://git-lfs.com/), Bash, and a C compiler (`cc`). PlatformIO installs
the ESP32 compiler, framework and flashing tool. First-time setup needs network
access and disk space for these SDK packages. No GPU or dataset is needed.

For flashing: an ESP32-S3 N16R8 and a USB data cable. The optional OLED panel is
not required for serial operation. The no-board build below needs no serial port.

## 1. Clone and download the ready-to-use model

Download only the deployment weight file, not the two large training checkpoints:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/e-valente/esp32-historinhas.git
cd esp32-historinhas
git lfs install --local
git lfs pull --include="artifacts/versions/v1-distilled-int4-lsq4k/model.bin"
python3 scripts/verify_model_storage.py --deployment-only
```

The exact tokenizer, metadata, golden fixture, partition CSV and firmware sources
are already in Git. A small text pointer instead of a model means the LFS download
has not completed. To also retrieve both training checkpoints, run `git lfs pull`
without an include filter and run the verifier without `--deployment-only`.

Install the deployment tool separately from the training environment:

```bash
uv tool install --python 3.12 'platformio==6.2.0'
```

You do not need `uv sync`, PyTorch, CUDA, dataset preparation or an export step.
The scripts use isolated tokenizer tooling through `uv`.

## 2. Verify and compile without a connected board

```bash
bash scripts/deploy_pio.sh --build-only
pio run -d firmware/historinhas -e n16r8 -t check_upload_tool
```

This verifies artifact hashes, generates vocabulary and tokenizer headers from
the supplied tokenizer, runs golden-logit, INT8-staging and UTF-8 conformance
checks, and cross-compiles the firmware. It does not discover a serial port or
upload anything. The first build downloads the pinned ESP32 platform, framework
and display libraries declared in `firmware/historinhas/platformio.ini`.

Build products are in `firmware/historinhas/.pio/build/n16r8/`. Generated headers
are in `firmware/historinhas/generated/`. Their sources and generators are in
Git; recreating them is not model training or weight export.

## 3. Flash when a board is connected

Connect the board and identify its serial port. On Linux it is commonly
`/dev/ttyACM0`; on macOS it is commonly `/dev/cu.usbmodem*`.

The standard deployment command regenerates the vocabulary and tokenizer
headers from the selected artifact, verifies the device tokenizer against Hugging
Face, runs the optional golden-logit gate, verifies int8 staging, compiles the
firmware, flashes `model.bin`, and uploads the firmware.

```bash
PORT=/dev/ttyACM0 bash scripts/deploy_pio.sh
```

The default bundle is the one already included in the repository:

```text
artifacts/versions/v1-distilled-int4-lsq4k/model.bin
artifacts/versions/v1-distilled-int4-lsq4k/tokenizer.json
artifacts/versions/v1-distilled-int4-lsq4k/golden.txt
```

The model and application are flashed separately. Bare `pio run -t upload` does
not install the model partition; use the deployment script for both steps.
The supplied bundle includes its golden fixture. Custom paths remain supported
for development:

```bash
PORT=/dev/ttyACM0 ARTIFACTS=/path/to/bundle bash scripts/deploy_pio.sh
```

### Arduino CLI alternative

```bash
bash scripts/deploy.sh --build-only
PORT=/dev/ttyACM0 bash scripts/deploy.sh
```

Both deployment paths obtain the model offset and capacity from
`firmware/historinhas/partitions.csv`; neither duplicates a flash address in the
command line.

This alternate backend additionally requires Arduino CLI, its ESP32 core, and
the display libraries. See [flashing](docs/FLASHING.md) for prerequisites.

## 4. Use the serial interface

After the board boots, open a serial monitor at 115200 baud:

```bash
pio device monitor --port /dev/ttyACM0 --baud 115200
```

The firmware prints a banner similar to:

```text
=== ESP32-S3 PLE Historinhas pt_BR ===
model: Vin=32768 Vout=32768 D=96 L=6 H=4 F=66 P=128
build: bytes=... fp=...
READY> send a UTF-8 prompt; up to 200 tokens will be generated
```

Compare the reported `bytes` and `fp` values with the deploy receipt. At each
`READY>` prompt, send one UTF-8 story prefix followed by Enter:

```text
READY> Era uma vez, em uma floresta encantada
```

The prompt may contain at most 512 UTF-8 bytes and must leave room in the model
context for up to 200 generated tokens. `<|endoftext|>` is reserved and cannot
be entered literally.

The interface above was also observed in the connected-board evaluation.
Close the serial monitor before flashing or benchmarking. Panel-free serial
operation was verified; a connected OLED was not evaluated.

## 5. Reproduce the device benchmark

The collector saves raw serial output, checks the selected model fingerprint,
and reports prefill, first-token and request latency, generation tokens/s,
inter-token distributions and heap diagnostics. Energy is explicitly not measured
without an external instrument. This lightweight command does not install the
training stack or flash the board:

```bash
uv run --no-project --with 'pyserial==3.5' python scripts/benchmark_device.py \
  --port /dev/ttyACM0 --passes 5 --warmup 1 \
  --prompt 'Era uma vez' \
  --prompt 'Na floresta, uma menina encontrou uma chave dourada.' \
  --prompt 'João e sua irmã chegaram à praça para brincar. Lá, encontraram um pássaro que não conseguia voar. Eles decidiram' \
  --out runs/device-evaluation.json
```

`--warmup 1` means one complete three-prompt warmup round per boot, followed by
three measured requests. The five passes reset the board independently; they
are not power cycles. Close the serial monitor first. Without `--prompt`, the
collector benchmarks only `Era uma vez`, not the full workload above.

Use a new output path for each run. To reject changes in model identity or
generated text against the archived evaluation, add
`--baseline docs/benchmarks/2026-12-09/evaluation.json` to the command above.
Rejected runs also save their available raw output for diagnosis. See the
[full protocol](docs/BENCHMARKING.md) for timeout settings, metric definitions,
small-sample limitations and the external-instrument energy procedure.

## Included deployment inputs

| Component | Location |
| --- | --- |
| Model, tokenizer, metadata and golden fixture | `artifacts/versions/v1-distilled-int4-lsq4k/` |
| Exact artifact hashes and training roles | `models/manifest.json` |
| Inference sketch and serial UI | `firmware/historinhas/` |
| Portable inference and tokenizer kernels | `runtime/llm.h`, `runtime/bpe_tokenizer.h` |
| Header generators and partition reader | `firmware/historinhas/tools/` |
| Board, framework and library configuration | `firmware/historinhas/platformio.ini` |
| Model/application flash map | `firmware/historinhas/partitions.csv` |
| Host validation, compilation and flashing | `scripts/deploy_pio.sh`, `scripts/deploy.sh` |
| Serial benchmark collector | `scripts/benchmark_device.py` |
| Physical-device report and acquisition protocol | `docs/DEVICE_EVALUATION.md`, `docs/BENCHMARKING.md` |
| Raw device receipts, CSV and provenance | `docs/benchmarks/2026-12-09/` |

All project-specific deployment inputs are included. External SDKs are pinned
dependencies downloaded on first use, not vendored copies. No intermediate
training run is required. Storage fit and successful compilation alone do not
prove physical boot or runtime performance; the connected-board evidence above
is separate. It does not establish exact total RAM peak or useful story quality.

## Research and training

Training and evaluation scripts remain under `research/` and are optional for
deploying the supplied model. The corpus is the `texto` field of
[Boakpe/historinhas](https://huggingface.co/datasets/Boakpe/historinhas).
The selected bundle preserves source snapshots and metrics for provenance.
Old experiment outputs are not part of the supported deployment workflow.

## Troubleshooting

| Symptom | Resolution |
| --- | --- |
| Missing model or unresolved LFS pointer | Run the filtered `git lfs pull` above, then the deployment-only verifier. Do not retrain. |
| Tokenizer hash mismatch | Restore the exact tokenizer from the selected bundle; do not train a replacement. |
| `pio: command not found` | Install PlatformIO as above and ensure the uv tool executable directory is on `PATH`. |
| `no /dev/ttyACM* found` | Connect the board, confirm the USB cable carries data, or set `PORT` explicitly. |
| `esptool not found` | Install `esptool` or `esptool.py`, or configure `ARDUINO_DATA_DIR` for an Arduino-managed installation. |
| Only firmware uploaded, model missing | Use `scripts/deploy_pio.sh`; application upload alone does not write the model partition. |
| Build passes but board does not boot | Check N16R8 hardware, partition table, PSRAM configuration and serial logs; host validation is not physical acceptance. |
| Printed `ms/token` is not the reciprocal of tok/s | The legacy console uses forward-only latency but complete-loop throughput. Use structured `METRICS` and the benchmark report for consistent scopes. |
| Benchmark rejected or times out | Close other serial monitors; inspect the saved receipt for model mismatch, incomplete output or skipped serial writes. Do not treat a partial receipt as a successful measurement. |

## Additional documentation

- [Preserved weights and Git LFS](models/README.md)
- [Reproducibility](docs/REPRODUCIBILITY.md)
- [Model artifacts](docs/MODEL_ARTIFACTS.md)
- [Selected model and measured limits](docs/DISTILLED_MODEL.md)
- [Flashing and operation](docs/FLASHING.md)
- [Executed board-free deployment checks](docs/DEPLOYMENT_CHECK.md)
- [Measured ESP32 evaluation](docs/DEVICE_EVALUATION.md)
- [Device benchmarking and energy protocol](docs/BENCHMARKING.md)
- [Flash layout](docs/FLASH_LAYOUT.md)
- [UTF-8 tokenizer contract](docs/TOKENIZER_UTF8.md)
