"""Storage-verifier unit tests use tiny fixtures, not trained model weights."""
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('model_storage', ROOT / 'scripts/verify_model_storage.py')
assert SPEC is not None and SPEC.loader is not None
storage = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(storage)


class ModelStorageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.bundle = 'artifacts/versions/v1-distilled-int4-lsq4k'
        self.teacher = 'artifacts/versions/v1/model-fp32.pt'
        self.master = self.bundle + '/student-master.pt'
        self.model = self.bundle + '/model.bin'
        self.tokenizer = self.bundle + '/tokenizer.json'
        self.files = {}
        for name in (self.teacher, self.master, self.model):
            self.store(name, ('unit fixture: ' + name).encode(), 'git-lfs')
        self.store(self.tokenizer, b'{}')
        common = dict(tokenizer_sha256='fixture-tokenizer', validation_sha256='fixture-validation',
                      data_manifest_sha256='fixture-data', evaluation={'seed': 1234})
        teacher_eval = dict(common, checkpoint_sha256=self.files[self.teacher]['sha256'],
                            fp32={'perplexity': 1.0})
        student_eval = dict(common, checkpoint_sha256=self.files[self.master]['sha256'],
                            fp32={'perplexity': 2.0}, int4_dequantized={'perplexity': 3.0})
        self.teacher_eval = 'artifacts/versions/v1/evaluation.json'
        self.student_eval = self.bundle + '/evaluation.json'
        self.store_json(self.teacher_eval, teacher_eval)
        self.store_json(self.student_eval, student_eval)
        release = dict(teacher_sha256=self.files[self.teacher]['sha256'],
                       student_master={'sha256': self.files[self.master]['sha256']},
                       model={'sha256': self.files[self.model]['sha256']},
                       validation={'perplexity': 3.0}, selected_lsq_updates=3,
                       training_budget_lsq_updates=4,
                       files={Path(name).name: {k: info[k] for k in ('bytes', 'sha256')}
                              for name, info in self.files.items() if name.startswith(self.bundle + '/')})
        self.store_json(self.bundle + '/release.json', release)
        manifest = dict(schema_version=1, files=self.files, roles={
            'best_fp32': dict(checkpoint=self.teacher, evaluation=self.teacher_eval, perplexity=1.0),
            'student_master': dict(checkpoint=self.master, evaluation=self.student_eval, perplexity=2.0),
            'selected_int4': dict(checkpoint=self.model, evaluation=self.student_eval, perplexity=3.0,
                                  selected_lsq_updates=3, completed_lsq_budget=4)})
        (self.root / 'models').mkdir()
        (self.root / 'models/manifest.json').write_text(json.dumps(manifest))

    def store(self, name, data, mode='git'):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        self.files[name] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest(), storage=mode)

    def store_json(self, name, value):
        self.store(name, json.dumps(value).encode())

    def verify(self, deployment_only=False):
        with contextlib.redirect_stdout(io.StringIO()):
            storage.verify(self.root, deployment_only=deployment_only)

    def pointer(self, name):
        info = self.files[name]
        (self.root / name).write_text('version https://git-lfs.github.com/spec/v1\n'
                                     f"oid sha256:{info['sha256']}\nsize {info['bytes']}\n")

    def test_full_bundle_passes(self):
        self.verify()

    def test_deployment_does_not_need_fp32_hydration(self):
        self.pointer(self.teacher)
        self.pointer(self.master)
        self.verify(deployment_only=True)
        with self.assertRaisesRegex(ValueError, 'git lfs pull'):
            self.verify()

    def test_deployment_does_not_need_fp32_files(self):
        (self.root / self.teacher).unlink()
        (self.root / self.master).unlink()
        self.verify(deployment_only=True)

    def test_deployment_rejects_selected_weight_pointer(self):
        self.pointer(self.model)
        with self.assertRaisesRegex(ValueError, 'git lfs pull'):
            self.verify(deployment_only=True)

    def test_deployment_rejects_tampered_weights(self):
        (self.root / self.model).write_bytes(b'tampered')
        with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
            self.verify(deployment_only=True)

    def test_deployment_requires_tokenizer(self):
        (self.root / self.tokenizer).unlink()
        with self.assertRaises(FileNotFoundError):
            self.verify(deployment_only=True)

    def test_deployment_rejects_tampered_tokenizer(self):
        (self.root / self.tokenizer).write_bytes(b'tampered')
        with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
            self.verify(deployment_only=True)


if __name__ == '__main__':
    unittest.main()
