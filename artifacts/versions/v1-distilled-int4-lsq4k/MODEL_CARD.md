# Selected model: V1 distilled int4, extended LSQ adaptation

## Selected artifact

The selected local variant is **v1-distilled-int4-lsq4k**, active at
`artifacts/model.bin`. Its complete bundle is
`artifacts/versions/v1-distilled-int4-lsq4k/`. Initial V1 and the preceding
78.73121325429348-PPL variant remain unchanged in their versioned directories.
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
| Physical ESP32 verification | Not performed |

The final update 4,000 gave PPL 74.04265073968865, so the saved best at 3,600
was exported instead. The binary contains the distilled student's weights and
learned scales; distillation is not an extra on-device component.

## Teacher, objective and lineage

The frozen teacher remains `artifacts/versions/v1/model-fp32.pt`, SHA-256
`331eb6154d78911c58c6c2a255df51268f6d44068d744144425eadf587ebc6f6`.
Its validation reference is PPL 55.59469121262315. It came from the documented
50,000-update FP32 experiment, with selected weights at 46,501 updates.

All adaptation phases use:

`loss = 0.5 * next_token_CE + 0.5 * KL(teacher || quantized_student)`

KL is averaged per predicted token at temperature 1. The teacher is frozen and
in evaluation mode. Optimizer gradients use training data only; validation
selects actual matching student/scale states.

The selected lineage is initial V1, train-only clipping calibration, 1,000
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
trainer's crash-resume path. See `docs/LSQ_CONTINUATION.md`.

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
| Initial V1 int4 | 115.76020994654542 |
| Previous distilled learned-scale export | 78.73121325429348 |
| Selected extended distilled export | 73.98005136609565 |
| Final unselected update 4,000 | 74.04265073968865 |

The selected export improves PPL by **6.0347%** relative to the preceding
variant and **36.0920%** relative to initial V1 int4. It remains **33.0704%**
higher than the original teacher. Its own unquantized FP32 master scores
70.39536766022404; that diagnostic must not replace the teacher reference.
This is a single-seed validation-selected result, not statistical proof of
narrative improvement. Both new illustrative prompts stopped almost immediately
(one empty continuation and one ellipsis); satisfactory story generation is
**not established** despite lower PPL.

The image fits the 15,073,280-byte model partition with **36,404 bytes** left.
Host accounting requests **5,416,128 bytes** of explicit model PSRAM, excluding
firmware-wide heaps and overhead. Physical memory fit and latency are unmeasured.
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
No more training is running.

## Bundle, integrity and reproduction

The versioned bundle includes the model, exact tokenizer, export metadata,
golden fixtures, selected `student-master.pt`, `distillation_report.json`,
training/evaluation/memory reports, samples, host receipts, source snapshot/diff,
dataset manifest, GPU telemetry/launch receipt, `MODEL_CARD.md`, `release.json`
and `SHA256SUMS`. The active root copies have their own release/checksum manifest.
Historical phase reports preserve experiment-time selection state; current
selection is defined by `release.json` and `runs/selected_model.json`.

```bash
(cd artifacts/versions/v1-distilled-int4-lsq4k && sha256sum -c SHA256SUMS)
(cd artifacts && sha256sum -c SHA256SUMS)
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python -m research.export \
  --run artifacts/versions/v1-distilled-int4-lsq4k/student-master.pt \
  --tokenizer artifacts/versions/v1-distilled-int4-lsq4k/tokenizer.json \
  --out runs/distilled-int4-lsq4k-reproduced
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python -m research.evaluate_deployment \
  --run artifacts/versions/v1-distilled-int4-lsq4k/student-master.pt \
  --device cuda --out runs/distilled-int4-lsq4k-reproduced-evaluation.json
```

Output paths must be new. The existing uv/PyTorch CUDA setup is unchanged;
no install, public upload, firmware flashing, board connection, commit or push
was required. Keep the initial and preceding versioned bundles, and never
silently overwrite a selected variant to explore another setting.
