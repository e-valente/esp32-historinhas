# Selected model: distilled INT4, extended LSQ adaptation

## Selected artifact

The sole deployment model is **v1-distilled-int4-lsq4k**. Its canonical bundle is
`artifacts/versions/v1-distilled-int4-lsq4k/`, preserved in Git/Git LFS with the
exact tokenizer, reports and source evidence. Use the [flashing guide](FLASHING.md)
to clone, hydrate only the deployment binary, verify with
`python3 scripts/verify_model_storage.py --deployment-only`, and compile using
`scripts/deploy_pio.sh --build-only`. No retraining, dataset, PyTorch, CUDA,
`uv sync`, or re-export is needed. Missing weights require `git lfs pull`.
The `lsq4k` suffix denotes the **training budget**, not the selected update.

| Property | Verified value |
| --- | --- |
| Model binary SHA-256 | `7f03bd53e47db5063cfc7529ca67f30486a6176e723bc101c587d8760d3b03ef` |
| Model bytes | 15,036,876 |
| Exportable master | `artifacts/versions/v1-distilled-int4-lsq4k/student-master.pt` |
| Master SHA-256 | `8710070f38107e14e3b981681a423ede011e3b4b114e40c6bc7d84e3bdb8984a` |
| Selected quantized validation CE | 4.30379548072815 nats/token |
| Selected quantized validation PPL | 73.98005136609565 |
| Selected cumulative learned-scale update | 3,600 |
| Completed cumulative learned-scale budget | 4,000 |
| New continuation updates completed | 3,000 |
| New continuation updates in selected weights | 2,600 |
| Physical ESP32 verification | Boot and serial generation verified December 9, 2026; [device evaluation](DEVICE_EVALUATION.md) |

The saved validation-selected best at update 3,600 was exported, not the final
update-4,000 state. The binary contains the distilled student's weights and
learned scales; distillation is not an extra on-device component.

## Teacher, objective and lineage

The frozen teacher remains `artifacts/versions/v1/model-fp32.pt`, SHA-256
`331eb6154d78911c58c6c2a255df51268f6d44068d744144425eadf587ebc6f6`.
The teacher and `student-master.pt` are training states, not alternative
deployment releases. Neither is required to compile or run the model on ESP32.
Its validation reference is PPL 55.59469121262315. It came from the documented
50,000-update FP32 experiment, with selected weights at 46,501 updates.

All adaptation phases use:

`loss = 0.5 * next_token_CE + 0.5 * KL(teacher || quantized_student)`

KL is averaged per predicted token at temperature 1. The teacher is frozen and
in evaluation mode. Optimizer gradients use training data only; validation
selects actual matching student/scale states.

The selected lineage is the FP32 teacher, train-only clipping calibration, 1,000
fixed-ratio QAT/distillation updates, 1,000 learned-scale updates, and 2,600
selected updates from the completed 3,000-update continuation. The continuation
restored the old student's FP32 weights, unrounded log scales and both Adam
optimizers rather than recalibrating scales or resetting moments. Weight LR
remained 0.00001, log-scale LR 0.001, batch 8, context 256 and seed 2028.

The old master had no saved RNG. Its training-window generator was reconstructed
by replaying draws, and PyTorch RNG was explicitly reset. This is recorded as
`legacy_batch_replay_torch_seed_reset`, not exact interrupted-run recovery.
The selected new master stores matched CPU/CUDA/batcher RNG, runtime/data
checksums and both optimizer states at update 3,600. It supports the explicit
continuation interface but remains `resumable: false`: do not use the original
trainer's crash-resume path. The bundle's `distillation_report.json` and
`training_metrics.json` preserve the continuation provenance.

Teacher and student have the same architecture and 28,869,920 unique model
weight parameters. This is quantization-aware knowledge transfer, not fewer
layers or a reduced vocabulary. Size reduction comes from weight quantization;
log-scale masters and optimizer state are training-only.

## Format, quality and limits

Weights use symmetric int4 codes in `[-7, 7]` packed as offset nibbles. Scales
are FP16: PLE-table groups 128, tied embedding/head groups 64 and dense core
groups 16. Norms remain FP32. All **297,424 serialized scales** were read back
and exactly matched the selected checkpoint. There is no binary-format change.
Export must use the embedded learned scales; do not pass the old clipping
`--calibration` option or recalculate maximum-based scales.

All selection results use the same tokenizer and 163,840 validation predictions:
seed 1234, context 256, 40 batches of 16. They use int4 reconstructed weights
with FP32 activations, not full-split, independent-test or on-board int8-activation
perplexity.

| Reference / stage | Validation PPL |
| --- | ---: |
| Original FP32 teacher | 55.59469121262315 |
| Selected extended distilled export | 73.98005136609565 |
| Selected student's FP32 master (training diagnostic) | 70.39536766022404 |

The selected INT4 score is not FP32-equivalent. Its own unquantized master
scores 70.39536766022404; that diagnostic must not replace the original teacher
reference of 55.59469121262315.
This is a single-seed validation-selected result, not statistical proof of
narrative improvement. Both new illustrative prompts stopped almost immediately
(one empty continuation and one ellipsis); satisfactory story generation is
**not established** despite lower PPL.

The image fits the 15,073,280-byte model partition with **36,404 bytes** left.
Host accounting requests **5,416,128 bytes** of explicit model PSRAM, excluding
firmware-wide heaps and overhead. Subsequent connected-board execution and
timing are documented in the [device evaluation](DEVICE_EVALUATION.md); exact
total application peak RAM and electrical energy remain unmeasured.
Packed C golden logits passed (printed maximum error 0.00002) and int8 staging
passed with zero failures. On a separate first-32-window sample, Python/C
FP32-activation CE agrees: Python CE 5.0014777183532715 / PPL
148.6326340728072. C int8 activations give printed CE 5.0033 / PPL 148.90.
Those sequential scores are not directly comparable with selection PPL.

## Actual training cost

The complete 3,000-update continuation took **310.1795649440028 seconds**,
including initialization, validation and checkpoint I/O, including the unselected
tail after update 3,600. PyTorch allocator peak was **3,064,171,520 bytes**.
Whole-GPU lifecycle mean utilization was **85.7008%**, mean power **113.6991 W**,
and estimated energy **9.9178 Wh**. The collector completed without errors;
readings include startup and other GPU workloads, not isolated training power.
These are preserved experiment measurements, not a current process-status claim.

## Bundle, integrity and reproduction

The versioned bundle includes the model, exact tokenizer, export metadata,
golden fixtures, selected `student-master.pt`, `distillation_report.json`,
training/evaluation/memory reports, samples, host receipts, source snapshot/diff,
dataset manifest, GPU telemetry/launch receipt, `MODEL_CARD.md`, `release.json`
and `SHA256SUMS`. `models/manifest.json` binds the preserved files to hashes and
sizes. Historical phase reports retain experiment-time selection state; the
canonical bundle's `release.json` records the selected artifact.
Frozen `public_remote_release: false` records packaging-time status, not current
Git/LFS remote availability. Do not rewrite evidence or hashes to update it.

Deployment-only verification needs no training weights. For full preservation
verification, hydrate all three LFS weights before checking the complete bundle:

```bash
git lfs pull
python3 scripts/verify_model_storage.py
(cd artifacts/versions/v1-distilled-int4-lsq4k && sha256sum -c SHA256SUMS)
```

Research-only reproduction requires the preserved source archive and research
environment, not just the older base revision's exporter. See
[reproducibility](REPRODUCIBILITY.md). The captured exporter uses embedded learned
scales; no old clipping sidecar or recalculation should replace them. Output paths
must be new: preserve immutable selected evidence. None of this is needed for
deployment, which uses the supplied binary. Compilation and host gates do not
establish physical boot, runtime fit or throughput; the subsequent
[connected-device evaluation](DEVICE_EVALUATION.md) supplies separate evidence.
