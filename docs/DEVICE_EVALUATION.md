# ESP32-S3 device evaluation — December 9, 2026

## Result and scope

The deployed selected model booted and completed serial generation on a physical
ESP32-S3. The main evaluation contains **15 measured requests**, **15 separately
recorded warmup requests**, and **5 independent USB-reset boots**. All measured
requests completed; there were no rejected requests, observed boot failures, or
reported skipped serial token writes in this acquisition. All 30 generated
answers were identical for their respective prompt under the deterministic
prompt-seeded sampler.

Across the measured workload: **1,890 generated tokens**, **4.791 generation tokens/s**,
and **4.623 request-normalized tokens/s**. These are weighted workload aggregates,
not a claim that every prompt runs at that rate. Power and energy are **not
measured**: the user confirmed no external voltage/current instrument is available.
Exact total application RAM peak and narrative quality are also not established.

Acquisition: **2026-12-09 10:16:46–10:31:08 UTC−03:00**
(13:16:46–13:31:08 UTC). Wall time was 862.410 s,
including warmups, USB resets, staging, host bookkeeping and serial reporting.
That wall time is not the denominator of the measured inference throughput.

See [metric definitions and energy procedure](BENCHMARKING.md). Timings below
are firmware-side wall-clock observations, not a host simulation or USB
end-to-end user latency.

## Hardware, model and runtime

| Item | Observed / recorded configuration |
| --- | --- |
| Physical target | ESP32-S3 QFN56 revision v0.2, identified during upload |
| CPU / inference workers | 240 MHz / 2 cores |
| Detected flash / PSRAM | 16,777,216 / 8,388,608 bytes (16 / 8 MiB) |
| Display | Compiled in; no panel detected (`display_present=false`) |
| Connection | USB Serial/JTAG, `/dev/ttyACM0`, configured 115200 baud |
| Model image | 15,036,876 bytes, selected `v1-distilled-int4-lsq4k` |
| Model FNV-1a32 reported by device | `0816e63c` |
| Local selected-model SHA-256 | `7f03bd53e47db5063cfc7529ca67f30486a6176e723bc101c587d8760d3b03ef` |
| Weight/runtime arrangement | INT4 mapped flash; dense core/head staged INT8 in PSRAM; INT8 activations; FP32 KV |
| Sampling | top-k 20; temperature 0.60; no-repeat 4-gram; EOT suppressed for first 24 generated tokens |
| Context / maximum generation | 256 / 200 tokens |
| Runtime SDK | v5.5.4 |
| Build | PlatformIO 6.2.0; pioarduino 55.03.39; Arduino-ESP32 3.3.10; `-O3` |
| Profiling | Enabled (`LLM_PROFILE=1`); timing results include its overhead |
| Host collector | Python 3.12.3; pyserial 3.5; stdlib statistics |

The device fingerprint and image byte count agreed with the local selected
model before each boot's generation. FNV is not a cryptographic flash proof;
SHA-256 above identifies the local artifact. No model weights were regenerated,
retrained, exported or reflashed for this evaluation.

Firmware telemetry was added, compiled and uploaded using the standard
PlatformIO `upload` target. Esptool verified the written application, bootloader
and partition-image hashes; the model partition was not written. A real
post-upload boot and control request were then read back. Source and compiled
image hashes, linker budgets, and the exact acquisition source patch are in
[provenance.json](benchmarks/2026-12-09/provenance.json) and
[instrumentation.patch](benchmarks/2026-12-09/instrumentation.patch).
The local binary/source hashes are provenance, not an application-reported
cryptographic firmware attestation.

## Workload and repetition

- **P1:** `Era uma vez`
- **P2:** `Na floresta, uma menina encontrou uma chave dourada.`
- **P3:** `João e sua irmã chegaram à praça para brincar. Lá, encontraram um pássaro que não conseguia voar. Eles decidiram`

Each of five passes reset the board, ran one full three-prompt warmup round,
then measured the same three prompts in the same order. This gives five measured
observations per prompt. Warmup receipts are preserved but excluded from every
performance number below. USB resets are not physical power cycles. These are
warmed requests on one board, not measured cold-boot latency.

| Prompt | Input tokens / request | Generated tokens / request | Stop reason | Generation tok/s | Request tok/s |
| --- | ---: | ---: | --- | ---: | ---: |
| P1 | 2 | 83 | eot | 6.093 | 6.000 |
| P2 | 7 | 200 | max_tokens | 4.105 | 4.044 |
| P3 | 18 | 95 | eot | 5.738 | 5.144 |

Generation tok/s divides output tokens by the complete post-prefill loop time;
request tok/s additionally includes tokenization, prefill and other request work.
The output limit was reached on all five P2 requests; those continuations are
budget-truncated, not naturally completed stories. P1 and P3 stopped at EOT.
Input and generated counts are BPE token IDs, not words or characters.

## First-token and request latency

TTFT means first generated non-EOT token **ready before serial output**. Request
latency ends after the complete generation loop, before the timing/metrics report.
Both start inside firmware after the submitted prompt line is received. Boot,
model staging, USB transport and host input time are excluded.

| Prompt | TTFT mean ms | TTFT median ms | TTFT p95 ms | Request mean s | Request median s | Request p95 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| P1 | 216.177 | 216.480 | 216.500 | 13.832 | 13.847 | 13.848 |
| P2 | 744.057 | 745.049 | 745.150 | 49.462 | 49.500 | 49.502 |
| P3 | 1918.617 | 1921.341 | 1921.923 | 18.470 | 18.489 | 18.491 |

P95 uses linear interpolation at sorted index `(n-1)*0.95`. With only five
requests per prompt, it is a descriptive sample statistic, not an SLO or a
confidence interval. See [derived.json](benchmarks/2026-12-09/derived.json) for
full precision, min/max and all aggregate fields.

## Inter-token timing and prefill

ITL is consecutive sampled-token-ready timestamp separation. It includes
intervening output, forward compute, sampling and task scheduling; it is not
forward-only compute time. It excludes the first token; an N-token answer has
N−1 intervals. The final forward pass retained by the runtime is included in
request/loop latency even when there is no next output token.

| Prompt | ITL observations | ITL median ms | ITL p95 ms | ITL max ms | Prefill median ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| P1 | 410 | 163.165 | 213.110 | 218.496 | 210.004 |
| P2 | 995 | 243.881 | 367.600 | 381.254 | 736.345 |
| P3 | 470 | 173.156 | 230.835 | 236.618 | 1904.857 |

The pooled 1,875 measured intervals have median **193.258 ms** and p95
**356.943 ms**; longer P2 answers contribute more intervals. Aggregate prefill
throughput was **9.483 input tokens/s**. Prompt-length, answer-length and sampler
history differ across the three workloads, so their throughput differences must
not be interpreted as an isolated prompt-length scaling experiment.

## Where generation time went

Measured phase totals across the 15 requests:

| Decode-loop component | Total seconds | Mean ms / generated token | Share of complete decode loop |
| --- | ---: | ---: | ---: |
| Generated-token forward calls | 217.402633 | 115.028 | 55.106% |
| Sampling, including terminating EOT calls | 176.846269 | 93.569 | 44.826% |
| Token output and LED update | 0.257257 | 0.136 | 0.065% |

The remainder is unclassified loop/timing/yield bookkeeping. These are
non-overlapping instrumented wall-clock scopes, not hardware CPU-cycle accounting.
A top-k sampler with repetition checks is therefore a substantial measured cost
in this workload, not negligible overhead. No sampler optimization was made.

The console's rounded per-forward profile gives a token-weighted head estimate
of **79.323 ms/token**, attention **18.900 ms/token**,
FFN **7.200 ms/token**, PLE **7.180 ms/token**, and input
**2.400 ms/token**. Those profile values are rounded at acquisition and are
not substitutes for the exact phase totals above.

The old human-readable `ms/token` reports forward-only time, while its tok/s
uses complete-loop time. Their non-reciprocity is not a unit-conversion error.
The updated collector uses exact complete-loop microseconds for its
`ms_per_token` summary and retains the raw legacy line for audit.

## Memory observations

| Metric | Bytes | Scope |
| --- | ---: | --- |
| Managed model SRAM hot set | 29,320 | 21,128 dynamic + 8,192 static activation buffers; not total firmware RAM |
| Managed model PSRAM | 5,416,128 | Explicit model allocations, including staging/KV/logits |
| Internal 8-bit heap free at boot | 300,324 | Runtime heap diagnostic |
| Internal 8-bit heap free before/after every measured request | 298,840 | Stable at sampled request boundaries |
| Internal 8-bit heap low-watermark aggregate during measured requests | 298,564 | Since boot, per-region minima aggregate |
| PSRAM free at boot | 2,856,628 | Runtime heap diagnostic |
| PSRAM free before/after every measured request | 2,856,568 | Stable at sampled request boundaries |
| PSRAM low-watermark aggregate during measured requests | 2,856,568 | Since boot |
| Linker static RAM | 41,732 | Build accounting; not application runtime peak |
| Application program / partition | 1,059,370 / 1,572,864 | Build program size; not model image size |

Allocations succeeded on this physical board and the recorded workload completed.
Stable boundary samples do not establish unbounded leak-free operation. The heap
minimum API sums region-specific low watermarks, potentially reached at different
times; it is **not an exact simultaneous total-application peak**. Task stack
high-water marks, fragmentation/largest free block and total application peak
remain unmeasured. See the protocol's memory caveats.

## Control and validity checks

- The [initial legacy receipt](benchmarks/2026-12-09/initial-legacy.json) captured
  the already-deployed firmware: 83 tokens in 14.46 s for P1. That receipt has
  normalized text and rounded timing, not a raw full transcript or TTFT.
- The [instrumented control](benchmarks/2026-12-09/instrumented-control.json)
  passed the collector's comparison against that initial answer, with the same
  model and 83 generated tokens. Its generated text was unchanged.
- The main receipt was accepted, all 15 measured and 15 warmup requests were
  independently revalidated, and all requested counts were checked in code.
- Model configuration and fingerprint were identical across all five boots.
  Current acquisition sources matched the receipt's SHA-256 records.
- Every main-run answer, including warmups, matched its corresponding prompt's
  other answers. All 30 requests reported zero skipped serial tokens/bytes.
- The complete aggregate summary was reconstructed from raw exact telemetry
  and matched every stored summary field. Per-prompt statistics were derived
  without warmup rows.

The initial and instrumented timings are **not a demonstrated speedup**: those
single control observations have different initialization/cache conditions and
there was no controlled optimization experiment. Instrumentation/profiler
overhead itself was not separately calibrated.

## Energy, quality and remaining limits

| Quantity | Status |
| --- | --- |
| Board power, energy, mJ/token, tokens/J | **Not measured**; no external instrument |
| Boot/cold-start latency or energy | Not measured |
| Host-visible USB first-byte/request latency | Not measured |
| Exact total application RAM peak / task stack headroom | Not measured |
| On-device perplexity or task accuracy | Not measured by this protocol |
| Narrative quality / safety | No scored or blinded evaluation |
| Sustained thermal behavior / long-duration reliability | Not evaluated |
| Connected display / Wi-Fi / alternate firmware configuration | Not evaluated |

The preserved generated text has observable narrative/grammar inconsistencies,
and P2 reaches the budget with a truncated continuation. This is an illustrative
inspection of these fixed outputs, not a human-quality study or a quality score.
Existing host validation perplexity remains a separate experiment.

The [energy procedure](BENCHMARKING.md#energy-currently-not-measured) specifies
whole-board versus rail scope, external voltage/current acquisition, synchronized
windows, trapezoidal energy integration and separately labeled idle subtraction.
The JSON receipt explicitly stores `not_measured` and null electrical quantities;
no datasheet current or computer/GPU power reading was substituted.

## Evidence and reproduction

- [Complete acquisition receipt, raw banners, answers, warmups, metrics](benchmarks/2026-12-09/evaluation.json)
- [Derived per-prompt statistics, phase totals, counts and checks](benchmarks/2026-12-09/derived.json)
- [All 30 requests as CSV, with explicit phase labels](benchmarks/2026-12-09/requests.csv)
- [Firmware/source/toolchain provenance](benchmarks/2026-12-09/provenance.json)
- [Acquisition instrumentation patch](benchmarks/2026-12-09/instrumentation.patch)
- [Initial already-deployed firmware receipt](benchmarks/2026-12-09/initial-legacy.json)
- [Post-instrumentation baseline control](benchmarks/2026-12-09/instrumented-control.json)

Executed acquisition command, using the existing Python environment:

```bash
.venv/bin/python -u scripts/benchmark_device.py \
  --port /dev/ttyACM0 --passes 5 --warmup 1 \
  --prompt 'Era uma vez' \
  --prompt 'Na floresta, uma menina encontrou uma chave dourada.' \
  --prompt 'João e sua irmã chegaram à praça para brincar. Lá, encontraram um pássaro que não conseguia voar. Eles decidiram' \
  --out runs/device-evaluation-2026-12-09.json
```

Use a new `--out` path on repetition. Add
`--baseline docs/benchmarks/2026-12-09/evaluation.json` with the same three prompts
to enforce model/text consistency. See [the protocol](BENCHMARKING.md) for a
lightweight `uv` invocation when no development environment exists.

Host golden logits, INT8 staging, 105 UTF-8 conformance probes and the pinned
firmware build passed before acquisition. Timing-boundary/output-drop tests use
mocked host clocks to validate implementation semantics; the measurements in
this report come exclusively from the physical device's receipts.

Final verification: **155 tests passed** with
`.venv/bin/python -m unittest discover -s tests -q`, including reconstruction of
the archived raw receipts, per-prompt summaries and 30-row CSV. The build-only
pipeline passed again, all local documentation links resolved, and
`git diff --check` was clean. No commit or push was performed.
