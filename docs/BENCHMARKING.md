# Connected-device evaluation

This protocol evaluates the deployed ESP32 firmware, not PyTorch/host inference.
See [the measured device report](DEVICE_EVALUATION.md) for results and raw receipts.
Training energy and validation perplexity are different experiments and must not
be substituted for device energy or narrative-quality measurements.

## Reproduce a run

Close other serial monitors. The collector resets the board for each pass;
this interrupts any ongoing story. It does not flash firmware or model weights.
Use firmware containing the `DEVICE` and `METRICS` records for the full protocol.
Old firmware remains readable but cannot provide prefill, TTFT or ITL metrics.

The only extra Python package needed is `pyserial`. A lightweight environment
avoids installing the training stack:

```bash
uv run --no-project --with 'pyserial==3.5' python scripts/benchmark_device.py \
  --port /dev/ttyACM0 --passes 5 --warmup 1 \
  --prompt 'Era uma vez' \
  --prompt 'Na floresta, uma menina encontrou uma chave dourada.' \
  --prompt 'João e sua irmã chegaram à praça para brincar. Lá, encontraram um pássaro que não conseguia voar. Eles decidiram' \
  --out runs/device-evaluation.json
```

With the existing project environment, `.venv/bin/python` can replace the
`uv run --no-project --with 'pyserial==3.5' python` prefix. The optional project
extra is also available through `uv sync --extra device`, but that sync includes
the project's training dependencies and is unnecessary for device evaluation.

Use `--baseline runs/device-evaluation.json` on a repeat of the same prompt set
to reject changed generated text. Automatic port selection must be unambiguous;
pass `--port` if there is more than one candidate. `--timeout` bounds each serial
response. Keep raw receipts even for rejected attempts; do not relabel incomplete
runs as successes or silently omit slow runs.

Each pass starts with a USB reset, firmware initialization, and a model banner.
Warmup requests are recorded separately and excluded from measured statistics.
The measured requests are therefore warmed, not cold boot measurements. Prompt
order is fixed. These repeated observations of one board are not independent
samples of board manufacturing variability, different RNG seeds or story quality.

## Metric definitions

The sketch uses `esp_timer_get_time()` differences in integer microseconds.
Structured JSON is authoritative; the legacy console rounds seconds and tok/s.
All firmware metrics start after the complete prompt line is received. They
exclude host input time, USB request transport, boot/model staging, and the
post-generation metrics report. They are not end-to-end user-perceived USB
latencies. Wall-clock timings include task scheduling, timer instrumentation,
profiling and enabled UI work within their stated boundaries.

| Field / derived metric | Boundary / calculation |
| --- | --- |
| `prompt_tokens` | Actual UTF-8 BPE IDs used for prefill; not characters or words |
| `generated_tokens` | Non-EOT generated IDs; excludes the supplied prefix and does not alone prove serial delivery |
| `serial_dropped_tokens`, `serial_dropped_bytes` | Token writes skipped because the nonblocking serial TX buffer lacked space; nonzero values reject the benchmark |
| `tokenize_us` | Only `bpe_encode_utf8()` |
| `prefill_us` | Sequential prompt `llm_forward()` calls, including scheduled yields |
| `ttft_us` | Entry to `generate()` through first sampled non-EOT token ready, immediately before `emit()` |
| `decode_loop_us` | Entire sampling/output/forward loop after prefill, including final EOT sampling when present |
| `request_us` | Entry to `generate()` through completion of that loop |
| `forward_us` | Sum of generated-token `llm_forward()` wall times; excludes sampling and token output |
| `sampling_us` | Sum of top-k sampling calls, including the terminating EOT call |
| `output_us` | Token `emit()` plus per-token LED update |
| `itl_us` | Consecutive non-EOT token-ready timestamp differences; N generated tokens yield N-1 intervals |
| Generation tokens/s | `1e6 * sum(generated_tokens) / sum(decode_loop_us)` |
| Request tokens/s | `1e6 * sum(generated_tokens) / sum(request_us)` |
| Prefill tokens/s | `1e6 * sum(prompt_tokens) / sum(prefill_us)` |
| Mean forward ms/token | `sum(forward_us) / sum(generated_tokens) / 1000` |

Do not call `forward_us / N` the interactive inter-token latency. Sampling,
output and scheduling also consume time. The old human-readable `ms/token`
uses forward-only time, whereas its displayed tok/s uses the complete decode
loop: they deliberately have different scopes and are not reciprocals.

The generation algorithm is unchanged: it performs a forward pass after every
emitted token, including the final one, even if no additional token is needed.
That final pass is included in request/decode timings but has no following ITL
sample. EOT sampling is included in loop time but EOT is not emitted or counted.
`stop_reason` distinguishes `eot`, `max_tokens`, `context`, and `sampling_error`.
A zero-token result has `ttft_us: null`, not zero latency.

For descriptive distributions, use mean, median/p50, min, max and p95. Percentiles
use linear interpolation at index `(n-1)*q` in sorted observations. Pool ITL
samples only when explicitly labeled: longer answers then contribute more
intervals. Report request-level statistics separately by prompt; a short-prompt
median and a long-prompt median are not interchangeable. P95 from only five
requests per prompt is descriptive and is not a confidence interval or a
production latency SLO. Warmups and measured observations must not be pooled.

## Provenance and validity

Receipts preserve serial text, prompts, generated answers, timestamps, model
identity, timing records and source hashes. The board's FNV-1a32 fingerprint
must agree with the local selected model. Local SHA-256 identifies that file;
FNV agreement is a useful runtime mismatch check, not a cryptographic proof of
flash contents. Repeated answers must match under the prompt-seeded sampler.
A baseline also guards against treating changed output as a pure speedup.

Record actual CPU frequency, detected flash/PSRAM, worker cores, display status,
SDK and profiling status from `DEVICE`. The PlatformIO board preset's generic
N8/no-PSRAM description is not the board's detected memory. `USE_DISPLAY=1`
means code is compiled in; `display_present=false` means no panel responded.
Keep compiler optimization, framework, USB connection and attached peripherals
fixed for comparisons. A USB reset is not a power cycle, and cold boot latency
is not measured by this protocol.

## Memory: what is and is not measured

`managed_sram_bytes` counts the model's explicit hot-set allocations and its two
static activation buffers. `managed_psram_bytes` counts explicit model PSRAM
allocations. Neither is total application RAM, firmware image size or heap peak.

Request records contain current free internal 8-bit heap and PSRAM before/after,
plus their boot-lifetime low-watermark aggregates. Internal heap uses
`MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT`; PSRAM uses `MALLOC_CAP_SPIRAM`.
`heap_caps_get_minimum_free_size()` sums region-specific minima that may have
occurred at different times. Do not present `capacity - minimum_free` as an exact,
simultaneous peak for the entire application. These counters do not establish
individual task stack high-water marks, fragmentation/largest allocatable block,
or leak-free behavior under unbounded use. The benchmark only checks the finite
sequence recorded in its receipts.

## Energy: currently not measured

There is no external power instrument in the present experiment. Report power,
energy, mJ/token and tokens/J as **not measured**, never zero. Do not derive them
from CPU frequency, a datasheet's typical current, the computer's power sensors,
USB power descriptors, or training-GPU telemetry.

A future acquisition should:

1. Define the electrical boundary: whole board at USB/5 V (includes regulator,
   USB bridge, LEDs and attached display), or isolated 3.3 V supply (different
   scope; avoid backfeeding). Measure the actual board supply voltage and
   current with a suitable inline instrument.
2. Ensure every DUT supply path passes through the meter. A second USB cable
   for serial can bypass it; use a suitable data-only/isolated serial arrangement
   or a meter arrangement that preserves USB data. Follow the instrument and
   board wiring instructions; do not connect two active power sources together.
3. Record instrument model, range, calibration/accuracy, sampling rate, timestamps,
   dropouts, wiring and peripherals. An INA219/INA226 setup needs its configured
   shunt and conversion settings; a USB meter needs timestamped sample export,
   not just a rounded display. No particular instrument was tested here.
4. Capture idle before/after, startup separately, and complete inference windows.
   Synchronize each request window with instrument timestamps or GPIO markers.
   Serial `METRICS` is printed after the timing window and is not itself a
   precisely synchronized electrical trigger. Add/validate markers before
   claiming per-stage electrical attribution.
5. Export raw `timestamp_s,voltage_v,current_a` samples. Reject gaps or missing
   window coverage rather than interpolating across unobserved operation.
6. Integrate power using trapezoids:
   `E_J = sum((V_i*I_i + V_(i+1)*I_(i+1))/2 * (t_(i+1)-t_i))`.
   `P_avg_W = E_J / duration_s`, `mJ/token = 1000*E_J / generated_tokens`,
   and `tokens/J = generated_tokens / E_J`. Token normalization excludes the
   input prefix, while whole-request energy includes prefill.
7. Report gross measured energy first. If idle-subtracted energy is useful,
   present it separately as `E_dynamic = E_gross - P_idle*duration`, with the idle
   protocol and uncertainty. Never silently subtract the baseline.

## References

- [Espressif ESP Timer](https://docs.espressif.com/projects/esp-idf/en/latest/esp32s3/api-reference/system/esp_timer.html): timer origin and microsecond resolution.
- [Espressif heap allocation API](https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/api-reference/system/mem_alloc.html): free heap and low-watermark semantics.
- [Nordic PPK2 measurement modes](https://docs.nordicsemi.com/r/bundle/ug_ppk2/page/ug/ppk/ppk_power_supply.html) and [ampere-meter wiring](https://docs.nordicsemi.com/r/bundle/ug_ppk2/page/ug/ppk/measure_current_ampere_meter.html): an example instrument's source/external-supply distinction. Follow the exact instrument's operating limits, not generic wiring assumptions.
