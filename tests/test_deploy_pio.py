"""Synthetic tool-stub orchestration tests, not scientific/model validation."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class DeployPioTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name) / "repo"
        (self.repo / "scripts").mkdir(parents=True)
        (self.repo / "scripts/deploy_pio.sh").write_bytes((ROOT / "scripts/deploy_pio.sh").read_bytes())
        (self.repo / "scripts/verify_model_storage.py").write_text(
            'import os, sys\nfrom pathlib import Path\n'
            'with Path(os.environ["CALL_LOG"]).open("a") as log: log.write("storage " + " ".join(sys.argv[1:]) + "\\n")\n'
            'sys.exit(int(os.environ.get("STORAGE_STATUS", "0")))\n')
        self.sketch = self.repo / "firmware/historinhas"
        (self.sketch / "tools").mkdir(parents=True)
        (self.repo / "runtime/host_verify").mkdir(parents=True)
        for name in ("verify.c", "staging_verify.c"):
            (self.repo / f"runtime/host_verify/{name}").write_text("int main() {}\n")
        self.bin = Path(self.temp.name) / "bin"
        self.bin.mkdir()
        self.port = Path(self.temp.name) / "port"
        self.port.touch()
        self.log = Path(self.temp.name) / "calls"
        self.stub("pio", 'printf "pio %s | model=%s port=%s\\n" "$*" "${STORY_MODEL:-}" "${STORY_PORT:-}" >> "$CALL_LOG"')
        self.stub("uv", 'printf "uv %s\\n" "$*" >> "$CALL_LOG"')
        self.stub("cc", '''printf "cc %s\\n" "$*" >> "$CALL_LOG"
previous=""; for arg in "$@"; do
  if [ "$previous" = "-o" ]; then
    printf '#!/bin/sh\\necho "host $*" >> "$CALL_LOG"\\nexit "${HOST_STATUS:-0}"\\n' > "$arg"
    chmod +x "$arg"
  fi
  previous="$arg"
done''')
        self.stub("uname", "printf 'Linux\\n'")

    def stub(self, name, body):
        path = self.bin / name
        path.write_text(f"#!/bin/sh\n{body}\n")
        path.chmod(0o755)

    def artifacts(self, golden=False, directory="artifacts"):
        destination = self.repo / directory
        destination.mkdir(parents=True)
        (destination / "model.bin").write_bytes(b"PLE\0")
        (destination / "tokenizer.json").write_text("{}")
        if golden:
            (destination / "golden.txt").write_text("gold")
        return destination

    def run_script(self, *args, **extra):
        env = dict(os.environ, PATH=f"{self.bin}:{os.environ['PATH']}", PORT=str(self.port), CALL_LOG=str(self.log), ARTIFACTS="artifacts")
        env.update(extra)
        return subprocess.run(["bash", "scripts/deploy_pio.sh", *args], cwd=self.repo, env=env, text=True, capture_output=True)

    def calls(self):
        return self.log.read_text().splitlines() if self.log.exists() else []

    def test_missing_model_stops_before_tool_use(self):
        result = self.run_script()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("missing artifact", result.stderr)
        self.assertIn("git lfs pull", result.stderr)
        self.assertEqual(self.calls(), [])

    def test_sequence_uses_the_single_sketch_and_artifact_directory(self):
        self.artifacts(golden=True)
        result = self.run_script()
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.calls()
        self.assertEqual([line.split()[0] for line in calls], ["uv", "uv", "cc", "host", "cc", "host", "uv", "pio", "pio", "pio"])
        self.assertIn("firmware/historinhas -e n16r8", calls[7])
        self.assertIn(f"model={self.repo}/artifacts/model.bin port={self.port}", calls[8])
        self.assertIn("-t upload_model", calls[8])
        self.assertIn("-t upload --upload-port", calls[9])

    def test_build_only_runs_all_gates_without_serial_discovery(self):
        self.artifacts(golden=True)
        self.stub("uname", 'echo forbidden-discovery >&2; exit 98')
        result = self.run_script("--build-only", PORT="")
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.calls()
        self.assertEqual([c.split()[0] for c in calls],
                         ["uv", "uv", "cc", "host", "cc", "host", "uv", "pio"])
        self.assertIn("host artifacts/model.bin artifacts/golden.txt", calls)
        self.assertIn("host artifacts/model.bin", calls)
        self.assertIn("generate_vocab.py", calls[0])
        self.assertIn("generate_tokenizer_header.py", calls[1])
        self.assertIn("verify_tokenizer.py", calls[6])
        self.assertNotIn("-t ", calls[-1])
        self.assertIn("nothing uploaded", result.stdout)
        self.assertFalse((self.sketch / "generated/.deploy-lock").exists())

    def test_build_only_ignores_invalid_explicit_port(self):
        self.artifacts()
        result = self.run_script("--build-only", PORT="/does/not/exist")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(any("upload" in c for c in self.calls()))

    def test_default_is_selected_bundle(self):
        selected = "artifacts/versions/v1-distilled-int4-lsq4k"
        self.artifacts(golden=True, directory=selected)
        result = self.run_script("--build-only", ARTIFACTS="")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"host {selected}/model.bin {selected}/golden.txt", self.calls())
        self.assertEqual(self.calls()[0], "storage --deployment-only")

    def test_canonical_storage_failure_stops_before_generation(self):
        self.artifacts(golden=True, directory="artifacts/versions/v1-distilled-int4-lsq4k")
        result = self.run_script("--build-only", ARTIFACTS="", STORAGE_STATUS="15")
        self.assertEqual(result.returncode, 15, result.stderr)
        self.assertEqual(self.calls(), ["storage --deployment-only"])

    def test_artifact_directory_override(self):
        self.artifacts(directory="custom")
        result = self.run_script("--build-only", ARTIFACTS="custom")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("host custom/model.bin", self.calls())

    def test_individual_overrides_take_precedence(self):
        target = self.artifacts(golden=True, directory="custom")
        result = self.run_script("--build-only", ARTIFACTS="missing",
                                 MODEL=str(target / "model.bin"),
                                 TOKENIZER=str(target / "tokenizer.json"),
                                 GOLDEN=str(target / "golden.txt"))
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = "\n".join(self.calls())
        self.assertIn(f"--tokenizer {target}/tokenizer.json", calls)
        self.assertIn(f"host {target}/model.bin {target}/golden.txt", calls)
        self.assertNotIn("storage ", calls)

    def test_host_failure_prevents_build_and_upload(self):
        self.artifacts(golden=True)
        result = self.run_script("--build-only", HOST_STATUS="13")
        self.assertEqual(result.returncode, 13, result.stderr)
        self.assertFalse(any(c.startswith("pio ") for c in self.calls()))

    def test_compile_failure_propagates_without_upload(self):
        self.artifacts()
        self.stub("pio", 'echo "pio $*" >> "$CALL_LOG"; exit 14')
        result = self.run_script("--build-only")
        self.assertEqual(result.returncode, 14, result.stderr)
        self.assertNotIn("Build-only complete", result.stdout)
        self.assertFalse(any("upload" in c for c in self.calls()))

    def test_bad_arguments_are_rejected_before_tool_use(self):
        for args in [("unexpected",), ("--build-only", "unexpected")]:
            with self.subTest(args=args):
                result = self.run_script(*args)
                self.assertEqual(result.returncode, 2)
                self.assertIn("[--build-only]", result.stderr)
                self.assertEqual(self.calls(), [])

    def test_staging_failure_without_golden_prevents_compile(self):
        self.artifacts()
        result = self.run_script("--build-only", HOST_STATUS="16")
        self.assertEqual(result.returncode, 16, result.stderr)
        self.assertFalse(any(c.startswith("pio ") for c in self.calls()))

    def test_generation_and_tokenizer_failures_prevent_compile_or_upload(self):
        self.artifacts(golden=True)
        for tool in ("generate_vocab.py", "generate_tokenizer_header.py", "verify_tokenizer.py"):
            for args in ((), ("--build-only",)):
                with self.subTest(tool=tool, args=args):
                    self.log.unlink(missing_ok=True)
                    self.stub("uv", f'echo "uv $*" >> "$CALL_LOG"; case "$*" in *{tool}*) exit 17;; esac')
                    result = self.run_script(*args)
                    self.assertEqual(result.returncode, 17, result.stderr)
                    self.assertFalse(any(c.startswith("pio ") for c in self.calls()))


if __name__ == "__main__":
    unittest.main()
