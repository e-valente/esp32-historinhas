"""Exercise the actual sketch generation path with a deterministic host clock.

This is a host simulation for timing boundaries, not a hardware benchmark.
"""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKETCH = ROOT / "firmware/historinhas/historinhas.ino"

HARNESS = r'''
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cstdarg>

static int64_t clock_us;
static int sample_calls;
static int output_limit = 2;
static int n_prompt_ids = 2;
static bool serial_blocked;
unsigned serial_dropped_tokens, serial_dropped_bytes;
const int VOCAB_N = 2;
const unsigned char VOCAB_BLOB[] = {'x'};
const int VOCAB_OFF[] = {0, 0, 1};
int64_t esp_timer_get_time() { return clock_us; }
struct Console {
  int availableForWrite() { return serial_blocked ? 0 : 100; }
  void write(const unsigned char *bytes, int len) {
    clock_us += 5;
    std::fwrite(bytes, 1, len, stdout);
  }
  void print(const char *s) { std::printf("%s", s); }
  void println(const char *s) { std::printf("%s\n", s); }
  void printf(const char *fmt, ...) {
    va_list ap; va_start(ap, fmt); std::vprintf(fmt, ap); va_end(ap);
  }
} Serial;
#define USE_DISPLAY 0
#define BTK_MAX_INPUT_BYTES 512
#define BTK_ERR_INVALID_UTF8 -2
#define STORY_GENERATE_TOKENS 4
#define STORY_MIN_GENERATE_TOKENS 0
#define STORY_TOP_K 20
#define STORY_TEMPERATURE 0.60f
#define STORY_NO_REPEAT_NGRAM 4
#define VOCAB_EOT 0
#define MALLOC_CAP_INTERNAL 1
#define MALLOC_CAP_8BIT 2
#define MALLOC_CAP_SPIRAM 4
static const char RESERVED_SPECIAL[] = "<|endoftext|>";
struct Config { int seq_len = 256; };
struct Model { Config c; int out_vocab = 10; } model;
struct Profile {
  int calls = 0;
  int64_t input_us = 0, attn_us = 0, ffn_us = 0, ple_us = 0, head_us = 0;
};
struct Scratch { float logits[10]; Profile profile; } s;
static int tokenizer;
int bpe_encode_utf8(int *, const char *, uint16_t *ids, int) {
  clock_us += 20;
  for (int i = 0; i < n_prompt_ids; ++i) ids[i] = 1;
  return n_prompt_ids;
}
uint32_t story_prompt_seed(const char *) { return 1; }
void llm_forward(Model *, int, int, Scratch *scratch) {
  clock_us += 100;
  scratch->profile.calls++;
}
void llm_profile_reset(Scratch *scratch) { scratch->profile = Profile{}; }
int story_sample_top_k(float *, int, int, float, uint32_t *, uint16_t *, int, int, int) {
  clock_us += 10;
  return sample_calls++ < output_limit ? 1 : VOCAB_EOT;
}
void blink(uint8_t) { clock_us += 1; }
void delay(int) { clock_us += 2; }
size_t heap_caps_get_free_size(int caps) { return caps & MALLOC_CAP_SPIRAM ? 2000 : 1000; }
size_t heap_caps_get_minimum_free_size(int caps) { return caps & MALLOC_CAP_SPIRAM ? 1900 : 900; }
'''


class FirmwareMetricsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        sketch = SKETCH.read_text()
        emit = sketch.split("static void emit(int tok) {", 1)[1]
        emit = "static void emit(int tok) {" + emit.split("// A new session", 1)[0]
        generate = sketch.split("static void generate(const char *prompt) {", 1)[1]
        generate = "static void generate(const char *prompt) {" + generate.split("\nvoid setup()", 1)[0]
        source = Path(cls.directory.name) / "metrics.cpp"
        cls.binary = Path(cls.directory.name) / "metrics"
        source.write_text(HARNESS + emit + generate + r'''
int main(int argc, char **argv) {
  if (argc > 1) output_limit = std::atoi(argv[1]);
  if (argc > 2) serial_blocked = std::atoi(argv[2]);
  generate("Era uma vez");
}
''')
        subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                        str(source), "-o", str(cls.binary)], check=True)

    def metrics(self, count, blocked=False):
        output = subprocess.check_output([str(self.binary), str(count), str(int(blocked))], text=True)
        lines = [line.removeprefix("METRICS ") for line in output.splitlines()
                 if line.startswith("METRICS ")]
        self.assertEqual(len(lines), 1, "generation must emit one structured metrics receipt")
        return json.loads(lines[0])

    def test_request_first_token_and_inter_token_boundaries(self):
        row = self.metrics(2)
        self.assertEqual(row["schema_version"], 1)
        self.assertEqual(row["prompt_tokens"], 2)
        self.assertEqual(row["generated_tokens"], 2)
        self.assertEqual(row["tokenize_us"], 20)
        self.assertEqual(row["prefill_us"], 2 * 100)
        self.assertEqual(row["ttft_us"], 20 + 2 * 100 + 10)
        self.assertEqual(row["forward_us"], 2 * 100)
        self.assertEqual(row["sampling_us"], 3 * 10)
        self.assertEqual(row["output_us"], 2 * (5 + 1))
        self.assertEqual(row["decode_loop_us"], 2 * (10 + 5 + 1 + 100) + 2 + 10)
        self.assertEqual(row["request_us"], row["tokenize_us"] + row["prefill_us"] + row["decode_loop_us"])
        self.assertEqual(row["itl_us"], [5 + 1 + 100 + 2 + 10])
        self.assertEqual(row["stop_reason"], "eot")
        self.assertEqual(row["internal_free_before_bytes"], 1000)
        self.assertEqual(row["internal_free_after_bytes"], 1000)
        self.assertEqual(row["internal_min_free_bytes"], 900)
        self.assertEqual(row["psram_min_free_bytes"], 1900)

    def test_no_tokens_has_no_first_token_or_intervals(self):
        row = self.metrics(0)
        self.assertEqual(row["generated_tokens"], 0)
        self.assertIsNone(row["ttft_us"])
        self.assertEqual(row["itl_us"], [])
        self.assertEqual(row["stop_reason"], "eot")

    def test_generation_budget_stop_is_explicit(self):
        row = self.metrics(100)
        self.assertEqual(row["generated_tokens"], 4)
        self.assertEqual(len(row["itl_us"]), 3)
        self.assertEqual(row["stop_reason"], "max_tokens")

    def test_nonblocking_serial_drops_are_reported_not_counted_as_delivery(self):
        row = self.metrics(2, blocked=True)
        self.assertEqual(row["generated_tokens"], 2)
        self.assertEqual(row.get("serial_dropped_tokens"), 2)
        self.assertEqual(row.get("serial_dropped_bytes"), 2)


if __name__ == "__main__":
    unittest.main()
