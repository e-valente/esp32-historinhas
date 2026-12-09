# Preserved model weights

This repository preserves both the best unquantized checkpoint and the selected
quantized student. Teacher FP32, adapted student masters and exported INT4 are
representations/stages of the documented workflow, not three competing deployment
releases. All use the same 28,869,920-parameter architecture.

| Role | Path | Validation PPL | Weight bytes |
| --- | --- | --- | --- |
| Best unquantized teacher | `artifacts/versions/v1/model-fp32.pt` | 55.59469121262315 | 346,547,539 |
| Student training checkpoint | `artifacts/versions/v1-distilled-int4-lsq4k/student-master.pt` | 70.39536766022404 in FP32 | 350,756,657 |
| Selected deployment weights | `artifacts/versions/v1-distilled-int4-lsq4k/model.bin` | 73.98005136609565 | 15,036,876 |

The student checkpoint was selected by its exported INT4 validation score at LSQ
update 3,600 of a completed 4,000-update budget, not by its unquantized score.
`student-master.pt` contains FP32 master weights, learned scales and training state;
it is not the best unquantized teacher. The INT4 evaluation reconstructs the stored
weights and uses FP32 activations. These are sampled validation results, not an
independent test set, a narrative-quality benchmark or physical board validation.

Subsequent physical boot, serial generation, timing and heap diagnostics for the
selected INT4 model are documented in the [device evaluation](../docs/DEVICE_EVALUATION.md).
Its raw receipts live separately under `docs/benchmarks/2026-12-09/`; they do not
modify the immutable weight bundle, sampled validation scores or hash manifest.
Electrical energy and exact total application peak RAM remain unmeasured.

## Retrieve and verify

For deployment only, install Git LFS on the client and retrieve just the selected
INT4 weight object (the tokenizer and evidence are ordinary Git files):

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/e-valente/esp32-historinhas.git
cd esp32-historinhas
git lfs install --local
git lfs pull --include='artifacts/versions/v1-distilled-int4-lsq4k/model.bin'
python3 scripts/verify_model_storage.py --deployment-only
```

This mode deliberately does not require the teacher or student training weights.
Follow [flashing](../docs/FLASHING.md) for tool prerequisites and
`scripts/deploy_pio.sh --build-only` to generate exact headers, run host gates and
compile without port discovery, flash commands, upload or a board. No retraining,
dataset, `uv sync`, PyTorch, CUDA or re-export is needed. Actual flashing writes
separate model and firmware partitions; bare firmware upload is insufficient.

For all preserved training weights and full integrity verification, use:

    git lfs install
    git clone https://github.com/e-valente/esp32-historinhas.git
    cd esp32-historinhas
    git lfs pull
    python3 scripts/verify_model_storage.py

For an existing clone, run `git lfs install`, `git pull`, `git lfs pull`, and the
verification command. Without Git LFS hydration, weight files may be small text
pointers rather than usable checkpoints. The verifier rejects unresolved pointers
and verifies SHA-256, sizes, teacher/student lineage and evaluation consistency.
It requires Python 3.11 or newer but no PyTorch, dataset or GPU.

`models/manifest.json` binds all 31 preserved artifact files to exact hashes and
sizes. Only the three weight files use LFS. The selected bundle also contains the
exact tokenizer, reports, golden fixtures, training metrics, telemetry, raw source
snapshot and release/hash manifests. The original FP32 evaluation is retained
beside the teacher checkpoint. Source evidence is byte-preserved, including its
original line endings, rather than reformatted to satisfy whitespace checks.

The snapshot `source.tar.gz` plus `source.diff` records the selected student's
training source, including changes that were not yet committed when training ran.
Preserving these artifacts does not assert that the repository's earlier base
commit alone reproduces the experiment.

## Scope and publication

Unselected historical artifacts, intermediate `runs/`, datasets,
virtual environments and generated firmware/build files remain ignored. Do not
rewrite immutable selected bundles or broadly add ignored training outputs.
`.gitattributes` tracks exactly the three selected weight paths with LFS.

Git stores LFS pointers; actual weight bytes are retrieved separately from the
LFS remote into `.git/lfs/objects/`. The selected bundle and its three preserved
weight objects have been pushed to the repository. Frozen release metadata's
`public_remote_release: false` records packaging-time status, not current remote
availability. Preserve that evidence and its hashes rather than rewriting it.

Future uploads and downloads count against GitHub LFS storage/bandwidth limits.
Each different weight version creates a complete new LFS object, not a small
binary delta. No history migration is needed: these artifacts were previously
ignored rather than committed as large Git blobs.
