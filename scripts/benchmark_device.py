"""Benchmark the Historinhas firmware through its USB serial console.

Each receipt records generated text, timing, and the flashed model fingerprint.
A baseline comparison fails when a prompt produces different text, preventing a
performance result from silently comparing different behavior.

    uv run python scripts/benchmark_device.py --out runs/before.json
    uv run python scripts/benchmark_device.py --out runs/after.json \
        --baseline runs/before.json

Install the optional serial dependency first: ``uv sync --extra device``.
"""

import argparse
import codecs
import hashlib
import subprocess
from datetime import datetime, timezone
import glob
import json
import math
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "artifacts/versions/v1-distilled-int4-lsq4k/model.bin"
PROMPTS = ["Era uma vez"]
TOTAL = re.compile(r"---\s+(\d+) tokens in ([\d.]+) s\s+---")
TIMING = re.compile(r"throughput: ([\d.]+) tok/s\s+\(([\d.]+) ms/token\)")
PROFILE = re.compile(r"profile ms/token: input ([\d.]+) \| attn ([\d.]+) \| ffn ([\d.]+) \| ple ([\d.]+) \| head ([\d.]+)")
FINGERPRINT = re.compile(r"\bfp=([0-9a-f]{8})(?=\s|$)")


class CollectionError(ValueError):
    """A failed serial read, retaining all decoded bytes for the failure receipt."""

    def __init__(self, message, raw_output=""):
        super().__init__(message)
        self.raw_output = raw_output


def detect_port(port):
    if port:
        return port
    patterns = ("/dev/ttyACM*", "/dev/ttyUSB*", "/dev/cu.usbmodem*",
                "/dev/cu.usbserial*", "/dev/tty.usbmodem*", "/dev/tty.usbserial*")
    # macOS exposes cu/tty aliases; prefer cu without hiding separate boards.
    found = sorted({p for pattern in patterns for p in glob.glob(pattern)})
    found = [p for p in found if not (p.startswith("/dev/tty.")
             and p.replace("/dev/tty.", "/dev/cu.", 1) in found)]
    if not found:
        raise ValueError("no board found; pass --port")
    if len(found) != 1:
        raise ValueError("ambiguous serial ports; pass --port: " + ", ".join(found))
    return found[0]


def open_port(port) -> tuple[Any, str]:
    used = detect_port(port)
    try:
        import serial
    except ImportError as exc:
        raise ValueError("pyserial is required: uv sync --extra device") from exc
    return serial.Serial(used, 115200, timeout=0.1), used


def ready(text):
    return bool(re.search(r"(?:^|[\r\n])READY>(?:[ \t].*)?[\r\n]*$", text))


def read_until(port, timeout):
    """Read a READY line with a monotonic deadline and incremental UTF-8.

    Timeout returns the actual partial text; parse/validate reject its missing
    completion. An I/O exception carries that same text in CollectionError.
    """
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    text, started = "", time.monotonic()
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    while time.monotonic() - started < timeout:
        try:
            chunk = port.read(4096)
        except OSError as exc:
            raise CollectionError(str(exc), text + decoder.decode(b"", final=True)) from exc
        text += decoder.decode(chunk)
        if ready(text):
            return text
        if not chunk:
            time.sleep(0.01)
    return text + decoder.decode(b"", final=True)


def parse(text, prompt):
    total, timing = TOTAL.search(text), TIMING.search(text)
    body = text.split("A: ", 1)[1] if "A: " in text else text
    story = " ".join(line.strip() for line in TOTAL.split(body)[0].splitlines()
                     if line.strip() and line.strip() != "READY>")
    row = {"prompt": prompt, "answer": story,
           "tokens": int(total.group(1)) if total else 0,
           "ms": round(float(total.group(2)) * 1000) if total else 0,
           "complete": bool(re.search(r"(?:^|[\r\n])READY>[ \t\r\n]*$", text))}
    if timing:
        row.update(tok_per_s=float(timing.group(1)), ms_per_token=float(timing.group(2)))
    profile = PROFILE.search(text)
    if profile:
        row["profile"] = dict(zip(("input_ms", "attn_ms", "ffn_ms", "ple_ms", "head_ms"),
                                   map(float, profile.groups())))
    row.update(raw_output=text, metrics=None, telemetry_status="not_available_legacy",
               serial_delivery_status="unverified")
    try:
        data = telemetry(text, "METRICS")
        if data is not None:
            check_metrics(data, row["tokens"])
            row.update(metrics=data, telemetry_status="measured")
            if all(k in data for k in ("serial_dropped_tokens", "serial_dropped_bytes")):
                row["serial_delivery_status"] = "verified_no_drops"
            row.update(ms=data["decode_loop_us"] / 1000,
                       tok_per_s=data["generated_tokens"] * 1e6 / data["decode_loop_us"],
                       ms_per_token=data["decode_loop_us"] / data["generated_tokens"] / 1000)
    except ValueError as exc:
        row.update(telemetry_status="invalid", telemetry_error=str(exc))
    return row


METRIC_INTS = """schema_version prompt_tokens generated_tokens tokenize_us prefill_us
    ttft_us decode_loop_us forward_us sampling_us output_us request_us
    internal_free_before_bytes internal_free_after_bytes internal_min_free_bytes
    psram_free_before_bytes psram_free_after_bytes psram_min_free_bytes""".split()
DEVICE_INTS = """schema_version model_bytes cpu_mhz flash_bytes psram_bytes
    managed_sram_bytes managed_psram_bytes internal_free_bytes internal_min_free_bytes
    psram_free_bytes psram_min_free_bytes worker_cores""".split()


def telemetry(text, kind):
    lines = re.findall(r"^" + kind + r"(?:[ \t]+(.*))?\r?$", text, re.MULTILINE)
    if not lines:
        return None
    if len(lines) != 1:
        raise ValueError(f"duplicate {kind} telemetry")
    try:
        value = json.loads(lines[0])
    except (ValueError, TypeError) as exc:
        raise ValueError(f"invalid {kind} JSON") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{kind} must be an object")
    return value


def check_ints(data, fields):
    for field in fields:
        if type(data.get(field)) is not int or data[field] < 0:
            raise ValueError(f"{field} must be a nonnegative integer")
    if data["schema_version"] != 1:
        raise ValueError("unsupported telemetry schema_version")


def check_metrics(data, tokens):
    check_ints(data, METRIC_INTS)
    for field in ("serial_dropped_tokens", "serial_dropped_bytes"):
        if field in data and (type(data[field]) is not int or data[field] != 0):
            raise ValueError(f"{field} must be zero; serial output was dropped or counter invalid")
    if data["generated_tokens"] != tokens or tokens < 1 or data["prompt_tokens"] < 1:
        raise ValueError("telemetry token count mismatch or empty tokens")
    if not data["decode_loop_us"] or not data["request_us"]:
        raise ValueError("zero request/decode duration")
    intervals = data.get("itl_us")
    if (not isinstance(intervals, list) or len(intervals) != tokens - 1
            or any(type(v) is not int or v < 0 for v in intervals)):
        raise ValueError("invalid ITL array or length")
    if data.get("stop_reason") not in {"eot", "max_tokens", "context"}:
        raise ValueError("invalid or unsuccessful stop_reason")
    request = data["request_us"]
    if (data["tokenize_us"] + data["prefill_us"] + data["decode_loop_us"] > request
            or data["ttft_us"] > request
            or data["ttft_us"] < data["tokenize_us"] + data["prefill_us"]
            or data["ttft_us"] + sum(intervals) > request
            or any(data[k] > data["decode_loop_us"] for k in ("forward_us", "sampling_us", "output_us"))):
        raise ValueError("inconsistent telemetry durations")


def model_fingerprint(value):
    if type(value) is int and 0 <= value <= 0xffffffff:
        return f"{value:08x}"
    if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{8}", value):
        return value
    raise ValueError("model_fnv1a32 must be eight lowercase hex digits or uint32")


def parse_device(text):
    data = telemetry(text, "DEVICE")
    if data is not None:
        check_ints(data, DEVICE_INTS)
        model_fingerprint(data.get("model_fnv1a32"))
        for key in ("display_present", "profile_enabled"):
            if type(data.get(key)) is not bool:
                raise ValueError(f"{key} must be boolean")
        if not isinstance(data.get("sdk_version"), str) or not data["sdk_version"]:
            raise ValueError("missing sdk_version")
        if not all(data[k] > 0 for k in ("model_bytes", "cpu_mhz", "flash_bytes", "worker_cores")):
            raise ValueError("empty device configuration")
    return data


def fingerprint(text):
    try:
        device = parse_device(text)
        if device is not None:
            return model_fingerprint(device["model_fnv1a32"])
    except ValueError:
        return None
    match = FINGERPRINT.search(text)
    return match.group(1) if match else None


def collect(port_name, prompts=None, *, warmup=0, timeout=180, reset_delay=8,
            expected_model=None, pass_receipt=None):
    """One independent boot. Keep the historical (banner, rows, port) return API.

    warmup is the number of full prompt-suite rounds before measured requests.
    pass_receipt is populated incrementally, including failed/partial requests.
    """
    prompts = PROMPTS if prompts is None else prompts
    details = pass_receipt if pass_receipt is not None else {}
    details.update(banner=[], raw_banner="", rows=[], warmup_rows=[], port=port_name)
    port, used = open_port(port_name)
    details["port"] = used
    try:
        port.setDTR(False)
        time.sleep(0.3)
        port.setDTR(True)
        time.sleep(reset_delay)
        try:
            banner = read_until(port, timeout)
        except CollectionError as exc:
            details.update(raw_banner=exc.raw_output, banner=exc.raw_output.splitlines())
            raise
        details.update(raw_banner=banner, banner=banner.splitlines(), fingerprint=fingerprint(banner))
        problems = validate(banner, [])
        if not ready(banner):
            problems.append("boot timed out before READY")
        if expected_model is not None:
            problems.extend(verify_model(banner, expected_model))
        if problems:
            raise ValueError("; ".join(problems))
        details["device"] = parse_device(banner)
        for round_index in range(warmup + 1):
            is_warmup = round_index < warmup
            destination = details["warmup_rows"] if is_warmup else details["rows"]
            for prompt in prompts:
                port.reset_input_buffer()
                port.write((prompt + "\n").encode("utf-8"))
                port.flush()
                try:
                    raw = read_until(port, timeout)
                except CollectionError as exc:
                    row = parse(exc.raw_output, prompt)
                    row.update(phase="warmup" if is_warmup else "measured", round=round_index + 1)
                    destination.append(row)
                    raise
                row = parse(raw, prompt)
                row.update(phase="warmup" if is_warmup else "measured", round=round_index + 1)
                destination.append(row)
                problems = validate(banner, [row])
                if problems:
                    raise ValueError("; ".join(problems))
        return banner, details["rows"], used
    finally:
        port.close()


def validate(banner, rows):
    problems = []
    device = None
    if not fingerprint(banner):
        problems.append("board printed no model fingerprint")
    try:
        device = parse_device(banner)
        legacy_fp = FINGERPRINT.search(banner)
        if device is not None and legacy_fp and legacy_fp.group(1) != fingerprint(banner):
            problems.append("DEVICE and legacy fingerprint disagree")
    except ValueError as exc:
        problems.append(str(exc))
    for row in rows:
        if row.get("telemetry_status") == "invalid":
            problems.append(f"invalid metrics: {row.get('telemetry_error')}")
        if device is not None and row.get("metrics") is None:
            problems.append("new firmware omitted valid METRICS")
        if not row["complete"]:
            problems.append(f"prompt did not complete: {row['prompt']}")
        if not row["tokens"] or not row["ms"] or not row["answer"]:
            problems.append(f"prompt has incomplete receipt: {row['prompt']}")
    return problems


def validate_passes(passes, baseline=None):
    problems = []
    if not passes or any(not item.get("rows") for item in passes):
        return ["no measured rows"]
    fingerprints = {item.get("fingerprint") for item in passes}
    if None in fingerprints or len(fingerprints) != 1:
        problems.append("model fingerprint differs between passes or is missing")
    expected_prompts = [row["prompt"] for row in passes[0]["rows"]]
    answers = {}
    for item in passes:
        if [row["prompt"] for row in item["rows"]] != expected_prompts:
            problems.append("prompt sequence differs between passes")
        for row in item["rows"]:
            prompt, answer = row["prompt"], row["answer"]
            if prompt in answers and answers[prompt] != answer:
                problems.append(f"generated text differs between passes: {prompt}")
            answers[prompt] = answer
    if baseline is not None:
        if baseline.get("model") != "historinhas":
            problems.append("baseline is not a Historinhas receipt")
        baseline_passes = baseline.get("passes", [])
        if not baseline_passes:
            problems.append("baseline contains no passes")
        else:
            problems.extend("baseline: " + p for p in validate_passes(baseline_passes))
            baseline_fp = baseline.get("fingerprint", baseline_passes[0].get("fingerprint"))
            if baseline_fp not in fingerprints or any(p.get("fingerprint") != baseline_fp for p in baseline_passes):
                problems.append("baseline model fingerprint differs")
            baseline_answers = {row["prompt"]: row["answer"] for row in baseline_passes[0]["rows"]}
            if baseline_answers != answers:
                problems.append("generated text differs from baseline")
    return problems


def describe(values):
    """Nonnegative finite observations; p(q) uses index (n-1)*q, linear interpolation."""
    if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in values):
        raise ValueError("statistics require finite nonnegative numbers")
    if not values:
        return None
    values = sorted(values)

    def percentile(q):
        index = (len(values) - 1) * q
        low, high = math.floor(index), math.ceil(index)
        return values[low] + (values[high] - values[low]) * (index - low)

    return dict(count=len(values), mean=statistics.mean(values), median=statistics.median(values),
                min=values[0], max=values[-1], p50=percentile(0.5), p95=percentile(0.95))


def summarize(passes):
    rows = [row for item in passes for row in item["rows"]]
    if not rows:
        raise ValueError("no measured rows")
    for row in rows:
        if (not row.get("complete") or not row.get("answer")
                or type(row.get("tokens")) is not int or row["tokens"] <= 0
                or type(row.get("ms")) not in (int, float)
                or not math.isfinite(row["ms"]) or row["ms"] <= 0
                or row.get("telemetry_status") == "invalid"):
            raise ValueError("cannot summarize invalid row")
        if row.get("metrics") is not None:
            check_metrics(row["metrics"], row["tokens"])
    tokens = sum(row["tokens"] for row in rows)
    elapsed = sum(row["ms"] for row in rows)
    exact = [row["metrics"] for row in rows if row.get("metrics") is not None]
    complete = len(exact) == len(rows)
    result: dict[str, Any] = dict(tokens=tokens, ms=elapsed, ms_per_token=elapsed / tokens,
                  tok_per_s=1000 * tokens / elapsed,
                  median_ms_per_pass=statistics.median(sum(row["ms"] for row in item["rows"]) for item in passes),
                  exact_telemetry_rows=len(exact), legacy_rows=len(rows) - len(exact),
                  timing_source="METRICS" if complete else "legacy_or_mixed",
                  percentile_method="linear interpolation at index (n - 1) * quantile",
                  itl_definition="token ready-to-ready intervals, excluding the first token; not strict decoder-only latency")
    for field in ("decode_loop_us", "request_us", "prompt_tokens", "prefill_us"):
        result[field] = sum(m[field] for m in exact) if complete else None
    if complete:
        result["ms"] = result["decode_loop_us"] / 1000
        result["ms_per_token"] = result["decode_loop_us"] / tokens / 1000
        result["tok_per_s"] = 1e6 * tokens / result["decode_loop_us"]
    result["generation_tok_per_s"] = result["tok_per_s"]
    result["request_tok_per_s"] = 1e6 * tokens / result["request_us"] if complete else None
    result["prefill_tok_per_s"] = (1e6 * result["prompt_tokens"] / result["prefill_us"]
                                     if complete and result["prefill_us"] else None)
    for field in ("ttft_us", "request_us", "decode_us_per_token", "itl_us"):
        if field == "decode_us_per_token":
            values = [m["decode_loop_us"] / m["generated_tokens"] for m in exact]
        elif field == "itl_us":
            values = [v for m in exact for v in m["itl_us"]]
        else:
            values = [m[field] for m in exact]
        # Preserve request_us as a scalar total; its distribution has an explicit suffix.
        key = "request_us_stats" if field == "request_us" else field
        result[key] = describe(values) if complete else None
    return result


def model_info(path):
    """Hash the selected local artifact, streaming SHA256 and FNV-1a32 together."""
    path = Path(path).resolve()
    sha, fnv, size = hashlib.sha256(), 0x811c9dc5, 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
            size += len(block)
            for byte in block:
                fnv = ((fnv ^ byte) * 0x01000193) & 0xffffffff
    return dict(path=str(path), bytes=size, sha256=sha.hexdigest(), fnv1a32=f"{fnv:08x}")


def collect_metadata(model_path):
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, check=True,
                              capture_output=True, text=True).stdout.strip()

    try:
        git_info = dict(head=git("rev-parse", "HEAD"),
                        dirty=bool(git("status", "--porcelain")))
    except (OSError, subprocess.CalledProcessError) as exc:
        git_info = dict(head=None, dirty=None, error=str(exc))
    sources = ("scripts/benchmark_device.py", "firmware/historinhas/historinhas.ino",
               "firmware/historinhas/platformio.ini")
    return dict(recorded_at_utc=datetime.now(timezone.utc).isoformat(), git=git_info,
                source_sha256={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in sources},
                source_hash_scope="local source files, not proof of flashed firmware identity",
                expected_model=model_info(model_path))


def verify_model(banner, expected):
    problems = []
    if fingerprint(banner) != expected["fnv1a32"]:
        problems.append("flashed model fingerprint differs from selected local artifact")
    try:
        device = parse_device(banner)
        legacy = re.search(r"build: bytes=(\d+)", banner)
        actual_bytes = device["model_bytes"] if device is not None else int(legacy.group(1)) if legacy else None
        if actual_bytes is not None and actual_bytes != expected["bytes"]:
            problems.append("flashed model byte count differs from selected local artifact")
    except ValueError as exc:
        problems.append(str(exc))
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", help="serial path; automatic detection must find exactly one board")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL,
                        help="selected local model.bin for pre-generation FNV/size verification")
    parser.add_argument("--prompt", action="append", help="repeat for multiple prompts; default: Era uma vez")
    parser.add_argument("--passes", type=int, default=1, help="independent reset/reconnect passes")
    parser.add_argument("--warmup", type=int, default=0, help="full unmeasured prompt-suite rounds per boot")
    parser.add_argument("--timeout", type=float, default=180, help="monotonic seconds per boot/request")
    parser.add_argument("--reset-delay", type=float, default=8, help="seconds after resetting the board")
    args = parser.parse_args(argv)
    if args.passes < 1:
        parser.error("--passes must be positive")
    if args.warmup < 0:
        parser.error("--warmup must be nonnegative")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")
    if not math.isfinite(args.reset_delay) or args.reset_delay < 0:
        parser.error("--reset-delay must be finite and nonnegative")
    prompts = PROMPTS if args.prompt is None else args.prompt
    if any(not p.strip() or '\n' in p or '\r' in p for p in prompts):
        parser.error("each --prompt must be a nonempty single line")
    if args.baseline and args.out.resolve() == args.baseline.resolve():
        parser.error("--out must not overwrite --baseline")
    receipt: dict[str, Any] = dict(schema_version=1, model="historinhas", status="collecting", passes=[],
                   metadata=dict(recorded_at_utc=datetime.now(timezone.utc).isoformat()),
                   configuration=dict(prompts=prompts, passes=args.passes, warmup=args.warmup,
                                      warmup_unit="full prompt-suite rounds per boot", timeout_s=args.timeout,
                                      reset_delay_s=args.reset_delay, requested_port=args.port),
                   energy=dict(status="not_measured", reason="No external power/energy instrument was used.",
                               energy_joules=None, average_power_watts=None, joules_per_token=None))
    try:
        receipt["metadata"] = collect_metadata(args.model)
        baseline = json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline else None
        for index in range(args.passes):
            item = dict(pass_index=index + 1)
            receipt["passes"].append(item)
            collect(args.port, prompts, warmup=args.warmup, timeout=args.timeout,
                    reset_delay=args.reset_delay, expected_model=receipt["metadata"]["expected_model"],
                    pass_receipt=item)
        problems = validate_passes(receipt["passes"], baseline)
        if problems:
            raise ValueError("; ".join(problems))
        receipt.update(status="accepted", fingerprint=receipt["passes"][0]["fingerprint"],
                       summary=summarize(receipt["passes"]))
    except (ValueError, OSError) as exc:
        receipt.update(status="rejected", problems=[str(exc)])
    receipt["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    if receipt["status"] != "accepted":
        raise SystemExit("benchmark rejected (receipt saved): " + "; ".join(receipt["problems"]))
    print(json.dumps(receipt["summary"], indent=2, allow_nan=False))
    return receipt


if __name__ == "__main__":
    main()
