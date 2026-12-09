"""Offline upload-adapter tests; subprocesses and serial access are mocked."""
import os
from pathlib import Path
import runpy
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]


class ModelTargetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.tool_dir = self.root / 'tool-esptoolpy'
        self.targets = {}
        self.package_dir = str(self.tool_dir)
        owner = self

        class Environment:
            def subst(self, expression):
                return {'$PROJECT_DIR': str(owner.root), '$PYTHONEXE': '/managed/framework/python'}[expression]

            def PioPlatform(self):
                return SimpleNamespace(get_package_dir=lambda name: owner.package_dir)

            def AddCustomTarget(self, name, dependency, action, **kwargs):
                owner.targets[name] = action

        self.env = Environment()
        partition_module = SimpleNamespace(partition=lambda name: (0x190000, 0xE60000))
        with mock.patch.dict(sys.modules, {'partition_layout': partition_module}), \
                mock.patch.object(sys, 'path', list(sys.path)):
            self.module = runpy.run_path(str(ROOT / 'firmware/historinhas/pio_upload_model.py'),
                                        init_globals={'env': self.env, 'Import': lambda name: None})
        self.model = self.root / 'model.bin'
        self.model.write_bytes(b'unit-test model fixture')
        self.environment = {'STORY_MODEL': str(self.model), 'STORY_PORT': 'unit-test-port'}

    def test_upload_uses_managed_python_and_csv_offset(self):
        with mock.patch.dict(os.environ, self.environment), mock.patch('subprocess.run') as run:
            self.targets['upload_model']([], [], self.env)
        command = run.call_args.args[0]
        self.assertEqual(command[:2], ['/managed/framework/python', str(self.tool_dir / 'esptool.py')])
        self.assertEqual(command[-2:], ['0x190000', str(self.model)])
        self.assertIn('unit-test-port', command)
        self.assertTrue(run.call_args.kwargs['check'])

    def test_safe_preflight_only_requests_help(self):
        with mock.patch('subprocess.run') as run:
            self.targets['check_upload_tool']([], [], self.env)
        self.assertEqual(run.call_args.args[0],
                         ['/managed/framework/python', str(self.tool_dir / 'esptool.py'), '--help'])
        self.assertNotIn('--port', run.call_args.args[0])

    def test_missing_tool_fails_explicitly(self):
        self.package_dir = None
        with self.assertRaisesRegex(RuntimeError, 'esptool package not installed'):
            self.module['esptool_command'](self.env)

    def test_oversize_model_never_runs_esptool(self):
        with self.model.open('wb') as stream:
            stream.truncate(0xE60000 + 1)
        with mock.patch.dict(os.environ, self.environment), mock.patch('subprocess.run') as run:
            with self.assertRaisesRegex(RuntimeError, 'exceeds'):
                self.targets['upload_model']([], [], self.env)
        run.assert_not_called()

    def test_missing_model_never_runs_esptool(self):
        self.model.unlink()
        with mock.patch.dict(os.environ, self.environment), mock.patch('subprocess.run') as run:
            with self.assertRaisesRegex(RuntimeError, 'model not found'):
                self.targets['upload_model']([], [], self.env)
        run.assert_not_called()


if __name__ == '__main__':
    unittest.main()
