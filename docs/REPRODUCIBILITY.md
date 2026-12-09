# Reproducibility

## Deploy the preserved model without training

The sole deployment bundle is `artifacts/versions/v1-distilled-int4-lsq4k/`.
Follow [flashing](FLASHING.md) to clone with LFS smudging disabled, fetch only
`model.bin`, run `python3 scripts/verify_model_storage.py --deployment-only`,
and run `scripts/deploy_pio.sh --build-only` without a board. The exact tokenizer,
golden fixtures, configuration and reports are preserved with the binary.
Generated headers are rebuilt from that tokenizer. No dataset, `uv sync`, Torch,
CUDA, training or re-export is needed. Missing weights require `git lfs pull`.

For all preserved training states as well, run `git lfs pull` followed by
`python3 scripts/verify_model_storage.py`; see [weight storage](../models/README.md).
Frozen `public_remote_release: false` records packaging-time status, not current
remote availability. Preserve evidence hashes rather than updating that field.

## Reproduce the physical-device evaluation

The selected model subsequently ran on a connected ESP32-S3 on December 9, 2026.
Follow the [benchmark protocol](BENCHMARKING.md) or
[README step 5](../README.md#5-reproduce-the-device-benchmark) for the exact
three-prompt suite, five reset passes and one full warmup suite per boot. The
[measured report](DEVICE_EVALUATION.md) records the observed configuration and
separates 15 measured requests from 15 warmups. No retraining, model export or
electrical-power estimate is involved.

Evidence under [`docs/benchmarks/2026-12-09/`](benchmarks/2026-12-09/evaluation.json)
includes raw output, generated text, the exact integer-microsecond metrics,
derived statistics, CSV and source/binary provenance. Use the same prompts with
`--baseline docs/benchmarks/2026-12-09/evaluation.json` and a new `--out` path to
enforce model/text consistency on a repeat. Timing variation is expected;
matching generated text alone is not a claim of identical latency.

The archived `instrumentation.patch` and source hashes identify acquisition-time
changes relative to the recorded Git base. They are separate from the training
bundle's `source.diff`; do not apply either blindly to an already updated tree.
Offline tests reparse the saved serial output and reconstruct the summaries/CSV
without opening a serial port. Physical timing, however, requires a real board;
electrical energy additionally requires a suitably connected external instrument.

## Research provenance, not a deployment prerequisite

The [selected model record](DISTILLED_MODEL.md) describes the FP32 teacher,
distillation objective, learned-scale adaptation, selection and limitations.
Teacher and adapted master are training states of the same architecture, not
additional deployment releases. No training script is deleted by this workflow.

The canonical bundle preserves `source.tar.gz` (the actual research source),
`source.diff` (its difference from the recorded base revision), `data-manifest.json`,
training/evaluation metrics, runtime settings, telemetry and hashes. The source
archive already contains the captured files; the diff is provenance, not a patch
to apply a second time. The training worktree had uncommitted changes, so the old
base commit alone does not reproduce the experiment. Research reproduction must
use this preserved source and the recorded settings in an isolated environment,
not assume the base revision's exporter implements learned scales.

The corpus uses only the `texto` field of `Boakpe/historinhas`, under Apache-2.0.
Its dataset revision, tokenizer hash, deterministic split rule and corpus counts
are recorded in the manifest. Dataset files are deliberately not needed or
downloaded by the deployment path.

The original teacher completed a 50,000-update FP32 budget and selects update
46,501. The selected student uses 1,000 QAT/distillation updates followed by a
4,000-update learned-scale budget; the selected matching weights/scales are at
LSQ update 3,600. The legacy continuation source lacked Torch RNG state: batch
replay and an explicit Torch seed reset are disclosed, not exact crash recovery.

The packaged student master includes learned scales. Any research re-export
must use the captured learned-scale-aware exporter, the exact packaged tokenizer
and a new output directory. Do not pass an old clipping calibration sidecar,
recalculate the scales or overwrite immutable selected artifacts. Re-exporting
is optional: the ready-to-use `model.bin` is already included.

Host checks and compilation establish neither physical boot nor total runtime
memory fit or throughput on their own. The later device evaluation supplies
separate boot/generation/timing evidence, not a narrative-quality score. Historical
model-export generations ended at EOT or an ellipsis; the current firmware uses
the sampling policy recorded in the device report. Satisfactory story quality
is not established by either perplexity or performance measurements.
