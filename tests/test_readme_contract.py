"""Keep the public quick start focused on the supplied deployment artifact."""
from pathlib import Path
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


if __name__ == '__main__':
    unittest.main()
