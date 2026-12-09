# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Physical ESP32-S3 evaluation dated December 9, 2026: five reset passes,
  15 measured requests, 15 separate warmups and 1,890 measured generated tokens.
- Exact serial telemetry for tokenization, prefill, first-token/request latency,
  generation, sampling, inter-token intervals, heap diagnostics and skipped output.
- Repeatable serial benchmark collection with model identity checks, raw failure
  receipts, baseline comparison and explicitly unmeasured electrical quantities.
- Versionable raw receipts, derived statistics, CSV and acquisition provenance
  under `docs/benchmarks/2026-12-09/`, with offline reconstruction tests.

### Changed

- Main README now presents measured performance, memory scope, remaining limits
  and the exact three-prompt reproduction command before research instructions.
- Deployment/model/reproducibility documentation distinguishes current board
  evidence from historical training reports and immutable artifact metadata.
- The selected ready-to-deploy weights and training checkpoints are preserved
  through Git LFS; the initial release's local-generation note below is historical.

### Limitations

- Board power/energy, exact total application peak RAM and narrative quality are
  not established by the device benchmark. No electrical instrument was used.

## [0.0.1] - 2026-10-31

Initial public project release.

### Added

- Reproducible preparation pipeline for the pinned `Boakpe/historinhas` dataset
  revision, including tokenizer training, integrity checks, and deterministic
  token-bin splits.
- PLE language-model training, resume, cohort analysis, local PyTorch sampling,
  quantization evaluation, and ESP32 artifact export workflows.
- UTF-8 ByteLevel BPE tokenizer implementation shared by host verification and
  ESP32 firmware, with BTK1 asset packing and Hugging Face conformance checks.
- ESP32-S3 N16R8 firmware for interactive serial story continuation, including
  Arduino CLI and PlatformIO deployment paths.
- Host verification gates for exported golden logits and int8 staging.
- Operational documentation for preparation, training, local inference, model
  export, flashing, and device inference.
- Editable draw.io diagrams and SVG renders for flash layout, tokenizer flow,
  and PLE architecture.
- Historinhas repository logo.

### Notes

- Datasets, checkpoints, and exported model artifacts are intentionally ignored
  by Git and must be generated or supplied locally.
- `scripts/fetch_model.sh` remains disabled until a published release has
  immutable SHA-256 pins.
