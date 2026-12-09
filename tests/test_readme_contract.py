"""Keep the public quick start focused on the supplied deployment artifact."""
from pathlib import Path
import json
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ReadmeContractTests(unittest.TestCase):
    def setUp(self):
        self.text = (ROOT / 'README.md').read_text()
        self.commands = '\n'.join(re.findall(r'```bash\n(.*?)```', self.text, re.S))

    def test_quick_start_uses_supplied_artifact_without_training(self):
        self.assertIn('GIT_LFS_SKIP_SMUDGE=1 git clone', self.commands)
        self.assertIn('git lfs pull --include="artifacts/versions/v1-distilled-int4-lsq4k/model.bin"', self.commands)
        self.assertIn('python3 scripts/verify_model_storage.py --deployment-only', self.commands)
        self.assertIn('bash scripts/deploy_pio.sh --build-only', self.commands)
        self.assertNotRegex(self.commands, r'research\.(?:prepare|train|export)|uv sync')

    def test_only_selected_deployment_model_is_presented(self):
        for obsolete in ('intel-v2', 'intel-v3', '78.73121325429348', '115.76020994654542',
                         'artifacts/versions/v1-distilled-int4/', 'artifacts/model.bin'):
            self.assertNotIn(obsolete, self.text)
        for value in ('73.98005136609565', '15,036,876', '15,073,280', '36,404'):
            self.assertIn(value, self.text)

    def test_local_links_and_logo_exist(self):
        links = re.findall(r'\]\(([^)]+)\)', self.text)
        links += re.findall(r'<img[^>]+src="([^"]+)"', self.text)
        for link in links:
            if link.startswith(('https://', 'http://', '#')):
                continue
            with self.subTest(link=link):
                self.assertTrue((ROOT / link.split('#', 1)[0]).is_file())

    def test_physical_limits_and_lightweight_dependencies_are_explicit(self):
        self.assertIn('platformio==6.2.0', self.commands)
        self.assertIn('have not been validated', self.text)
        self.assertIn('No GPU or dataset is needed', self.text)
        self.assertIn('first use', self.text)

    def test_readme_highlights_measured_device_results_from_archived_receipt(self):
        evidence = json.loads((ROOT / 'docs/benchmarks/2026-12-09/derived.json').read_text())
        self.assertIn('## Measured ESP32-S3 performance', self.text)
        self.assertLess(self.text.index('## Measured ESP32-S3 performance'),
                        self.text.index('## Requirements'))
        self.assertIn(f"**{evidence['summary']['generation_tok_per_s']:.3f} generation tokens/s**", self.text)
        for entry in evidence['per_prompt']:
            summary = entry['summary']
            row = (f"| {entry['id']} | {entry['prompt_tokens_per_request']} | "
                   f"{entry['generated_tokens_per_request']} | "
                   f"{summary['generation_tok_per_s']:.3f} | "
                   f"{summary['ttft_us']['median'] / 1000:.3f} | "
                   f"{summary['request_us_stats']['median'] / 1e6:.3f} |")
            self.assertIn(row, self.text)
        for target in ('docs/benchmarks/2026-12-09/evaluation.json',
                       'docs/benchmarks/2026-12-09/requests.csv'):
            self.assertIn(target, self.text)

    def test_readme_benchmark_command_reproduces_full_archived_prompt_suite(self):
        evidence = json.loads((ROOT / 'docs/benchmarks/2026-12-09/derived.json').read_text())
        self.assertIn('--passes 5 --warmup 1', self.commands)
        for prompt in evidence['configuration']['prompts']:
            self.assertIn(f"--prompt '{prompt}'", self.commands)
        for term in ('warmup', 'TTFT', '200-token', 'not measured'):
            self.assertIn(term, self.text)

    def test_current_artifact_docs_separate_board_evidence_from_frozen_bundle(self):
        artifacts = (ROOT / 'docs/MODEL_ARTIFACTS.md').read_text()
        reproducibility = (ROOT / 'docs/REPRODUCIBILITY.md').read_text()
        self.assertNotIn('Physical board operation and satisfactory\nstory generation have not been established', artifacts)
        for text in (artifacts, reproducibility):
            self.assertIn('DEVICE_EVALUATION.md', text)
            self.assertIn('benchmarks/2026-12-09/', text)


if __name__ == '__main__':
    unittest.main()
