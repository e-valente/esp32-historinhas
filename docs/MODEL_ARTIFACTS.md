# Model artifacts

![PLE decoder architecture](diagrams/ple-architecture.svg)

The editable source is [ple-architecture.drawio](diagrams/ple-architecture.drawio).

The sole deployment bundle is already exported and preserved in Git/Git LFS:

```text
artifacts/versions/v1-distilled-int4-lsq4k/
├── model.bin
├── tokenizer.json
├── metadata.json
├── golden.npz
├── golden.txt
├── release.json
├── SHA256SUMS
├── student-master.pt
└── ... reports, samples, telemetry and source evidence
```

`model.bin` is the memory-mappable inference format. `tokenizer.json` is copied
from the exact tokenizer verified against the checkpoint. `metadata.json` records
the model configuration, source checkpoint provenance, and SHA-256/byte counts
for distributable files. `golden.txt` is an optional exact-logit fixture used by
the host verifier.

The repository explicitly tracks the selected bundle. Its model, selected master
and original teacher use Git LFS; other preserved files use ordinary Git.
`models/manifest.json` binds exact sizes and SHA-256 values. Retrieve missing
weights using `git lfs pull`, not training. The [flashing guide](FLASHING.md)
provides deployment-only hydration and compilation without training checkpoints,
dataset, Torch, CUDA, `uv sync` or re-export.

The [selected distilled INT4 model](DISTILLED_MODEL.md) has validation PPL
73.98005136609565 and a 15,036,876-byte image. It retains 28,869,920 parameters:
distillation is not structural compression. Its adapted FP32 master scores
70.39536766022404, distinct from the original teacher's 55.59469121262315.
The teacher path `artifacts/versions/v1/model-fp32.pt` is provenance, not another
deployment release. Neither FP32 training state is required on ESP32.

Selected weights come from LSQ update 3,600 of a completed 4,000-update budget.
The bundle also preserves evaluation, memory and quantization reports, host
receipts, dataset manifest, raw source snapshot/diff and samples. Historical
evidence is byte-preserved, not a menu of deployment variants.
Frozen `public_remote_release: false` describes packaging-time status, not
current Git/LFS remote availability; do not rewrite evidence or hashes.

See [reproducibility](REPRODUCIBILITY.md) for integrity checks and optional
research-only export reproduction. Deployment regenerates tokenizer/vocabulary
headers rather than committing them. Physical board operation and satisfactory
story generation have not been established.
