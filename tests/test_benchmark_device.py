"""Offline collector tests: serial I/O is represented only by byte fixtures."""
import copy
import csv
import hashlib
import os
import tempfile
import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
LEGACY_RECEIPT = ROOT / 'docs/benchmarks/2026-12-09/initial-legacy.json'
spec = importlib.util.spec_from_file_location('benchmark_device', ROOT / 'scripts/benchmark_device.py')
assert spec is not None and spec.loader is not None
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def metrics(**changes):
    value = dict(schema_version=1, prompt_tokens=3, generated_tokens=2,
                 tokenize_us=100, prefill_us=1000, ttft_us=1200,
                 decode_loop_us=4000, forward_us=3000, sampling_us=100,
                 output_us=100, request_us=5100, stop_reason='eot',
                 itl_us=[1800], internal_free_before_bytes=500,
                 internal_free_after_bytes=400, internal_min_free_bytes=350,
                 psram_free_before_bytes=900, psram_free_after_bytes=800,
                 psram_min_free_bytes=700)
    value.update(changes)
    return value


def output(value=None):
    return ('Q: Era uma vez\r\nA: Olá coração!\r\n'
            '--- 2 tokens in 0.00 s ---\r\n'
            'throughput: 500.00 tok/s  (2.00 ms/token)\r\n'
            'METRICS ' + json.dumps(metrics() if value is None else value) + '\r\nREADY> ')


class ParsingTests(unittest.TestCase):
    def test_serial_delivery_is_explicit_and_drops_reject(self):
        legacy_metrics = bench.parse(output(), 'p')
        self.assertEqual(legacy_metrics['serial_delivery_status'], 'unverified')
        delivered = bench.parse(output(metrics(serial_dropped_tokens=0, serial_dropped_bytes=0)), 'p')
        self.assertEqual(delivered['serial_delivery_status'], 'verified_no_drops')
        for changes in (dict(serial_dropped_tokens=1, serial_dropped_bytes=5),
                        dict(serial_dropped_tokens=0, serial_dropped_bytes=1),
                        dict(serial_dropped_tokens=-1), dict(serial_dropped_bytes=True)):
            with self.subTest(changes=changes):
                self.assertTrue(bench.validate('fp=0816e63c', [bench.parse(output(metrics(**changes)), 'p')]))

    def test_exact_metrics_override_rounded_legacy_timing(self):
        raw = output()
        row = bench.parse(raw, 'Era uma vez')
        self.assertEqual(row['answer'], 'Olá coração!')
        self.assertEqual(row['metrics'], metrics())
        self.assertEqual(row['raw_output'], raw)
        self.assertEqual(row['telemetry_status'], 'measured')
        self.assertEqual(row['ms'], 4)
        self.assertEqual(row['ms_per_token'], 2)
        self.assertEqual(bench.validate('build: fp=0816e63c\n', [row]), [])

    def test_real_legacy_receipt_remains_accepted_without_fabrication(self):
        receipt = json.loads(LEGACY_RECEIPT.read_text())
        old = receipt['passes'][0]['rows'][0]
        raw = ('A: ' + old['answer'] + '\n--- 83 tokens in 14.46 s ---\n'
               'throughput: 5.74 tok/s  (110.00 ms/token)\nREADY> ')
        row = bench.parse(raw, old['prompt'])
        self.assertEqual(row['answer'], old['answer'])
        self.assertEqual(row['tokens'], 83)
        self.assertEqual(row['ms'], 14460)
        self.assertIsNone(row['metrics'])
        self.assertEqual(row['telemetry_status'], 'not_available_legacy')
        self.assertEqual(bench.validate('\n'.join(receipt['passes'][0]['banner']), [row]), [])


class ValidationTests(unittest.TestCase):
    def test_invalid_metrics_are_rejected_not_downgraded_to_legacy(self):
        variants = [metrics(generated_tokens=3), metrics(itl_us=[]),
                    metrics(prefill_us=-1), metrics(request_us=float('nan')),
                    metrics(request_us=1), metrics(ttft_us=9000),
                    metrics(stop_reason='sampling_error'), metrics(schema_version=2),
                    metrics(output_us=True), metrics(itl_us=[-2]),
                    metrics(forward_us=999999)]
        missing = metrics()
        del missing['tokenize_us']
        variants += [missing, [], None]
        for value in variants:
            with self.subTest(value=value):
                raw = output(value) if value is not None else output().replace('METRICS {', 'METRICS broken{')
                self.assertTrue(bench.validate('fp=0816e63c', [bench.parse(raw, 'p')]))
        self.assertTrue(bench.validate('fp=0816e63c', [bench.parse(output() + '\nMETRICS {}', 'p')]))
        self.assertTrue(bench.validate('fp=0816e63c', [bench.parse(output().replace('READY>', 'timeout'), 'p')]))

    def test_malformed_fingerprint_and_false_ready_suffix_are_rejected(self):
        for banner in ('fp=abc', 'fp=0816e63cZ', 'fp=0816e63cff'):
            with self.subTest(banner=banner):
                self.assertTrue(bench.validate(banner, [bench.parse(output(), 'p')]))
        self.assertTrue(bench.validate('fp=0816e63c', [bench.parse(output().replace('READY>', 'NOTREADY>'), 'p')]))

    def test_device_schema_and_model_identity(self):
        device = dict(schema_version=1, model_bytes=100, model_fnv1a32='0816e63c',
                      cpu_mhz=240, flash_bytes=16000000, psram_bytes=8000000,
                      managed_sram_bytes=100, managed_psram_bytes=200,
                      internal_free_bytes=500, internal_min_free_bytes=400,
                      psram_free_bytes=900, psram_min_free_bytes=800,
                      display_present=False, worker_cores=2, profile_enabled=True,
                      sdk_version='fixture-sdk')
        banner = 'DEVICE ' + json.dumps(device) + '\nREADY> send a UTF-8 prompt\n'
        self.assertEqual(bench.fingerprint(banner), '0816e63c')
        self.assertEqual(bench.parse_device(banner), device)
        self.assertEqual(bench.validate(banner, [bench.parse(output(), 'p')]), [])
        self.assertTrue(bench.validate(banner.replace('240', '-1'), []))
        self.assertTrue(bench.validate(banner + 'build: fp=00000000\n', []))
        self.assertTrue(bench.validate(banner.replace('"sdk_version"', '"missing"'), []))
        self.assertTrue(bench.validate('DEVICE broken\nfp=0816e63c', []))


class BytePort:
    def __init__(self, chunks):
        self.chunks = iter(chunks)
        self.closed = False
        self.writes = []

    def read(self, size):
        value = next(self.chunks, b'')
        if isinstance(value, Exception):
            raise value
        return value

    def setDTR(self, value):
        pass

    def reset_input_buffer(self):
        pass

    def write(self, value):
        self.writes.append(value)

    def flush(self):
        pass

    def close(self):
        self.closed = True


class SerialTests(unittest.TestCase):
    def test_boot_ready_description_does_not_wait_for_timeout(self):
        raw = 'build: fp=0816e63c\r\nREADY> send a UTF-8 prompt\r\n'
        port = BytePort([raw.encode(), RuntimeError('read past READY')])
        self.assertEqual(bench.read_until(port, 1), raw)

    def test_split_utf8_is_decoded_incrementally(self):
        raw = output()
        chunks = [bytes([value]) for value in raw.encode()]
        self.assertEqual(bench.read_until(BytePort(chunks), 3), raw.rstrip())

    def test_timeout_uses_monotonic_and_preserves_partial_text(self):
        with patch.object(bench.time, 'monotonic', side_effect=[0, 0, 2]), \
                patch.object(bench.time, 'time', side_effect=AssertionError('wall clock used')):
            self.assertEqual(bench.read_until(BytePort([b'partial']), 1), 'partial')

    def test_read_error_preserves_raw_text(self):
        with self.assertRaises(bench.CollectionError) as caught:
            bench.read_until(BytePort([b'partial', OSError('disconnected')]), 1)
        self.assertEqual(caught.exception.raw_output, 'partial')

    def test_detection_rejects_ambiguity_and_covers_usb(self):
        with patch.object(bench.glob, 'glob', side_effect=lambda pattern: ['/dev/ttyUSB0'] if 'ttyUSB' in pattern else []):
            self.assertEqual(bench.detect_port(None), '/dev/ttyUSB0')
        with patch.object(bench.glob, 'glob', return_value=['/dev/a', '/dev/b']):
            with self.assertRaisesRegex(ValueError, 'ambiguous'):
                bench.detect_port(None)
        with patch.object(bench.glob, 'glob', return_value=[]):
            with self.assertRaisesRegex(ValueError, 'no board'):
                bench.detect_port(None)
        self.assertEqual(bench.detect_port('/chosen'), '/chosen')


class SummaryTests(unittest.TestCase):
    def test_summary_uses_integer_microsecond_totals_not_rounded_rows(self):
        rows = [bench.parse(output(metrics(decode_loop_us=v, forward_us=500,
                                           request_us=v + 1100, itl_us=[1])), 'p') for v in (1000, 1001)]
        result = bench.summarize([{'rows': rows}])
        self.assertEqual(result['generation_tok_per_s'], 4000000 / 2001)
        rows[0]['complete'] = False
        with self.assertRaises(ValueError):
            bench.summarize([{'rows': rows}])

    def test_exact_weighted_summary_and_linear_percentiles(self):
        one = bench.parse(output(), 'p')
        two = bench.parse(output(metrics(decode_loop_us=8000, request_us=9100,
                                         ttft_us=2200, itl_us=[2800])), 'p')
        passes = [{'rows': [one], 'fingerprint': '0816e63c'},
                  {'rows': [two], 'fingerprint': '0816e63c'}]
        summary = bench.summarize(passes)
        self.assertEqual(summary['tokens'], 4)
        self.assertEqual(summary['decode_loop_us'], 12000)
        self.assertEqual(summary['ms'], 12)
        self.assertEqual(summary['ms_per_token'], 3)
        self.assertAlmostEqual(summary['tok_per_s'], 1e6 * 4 / 12000)
        self.assertEqual(summary['generation_tok_per_s'], summary['tok_per_s'])
        self.assertAlmostEqual(summary['request_tok_per_s'], 1e6 * 4 / 14200)
        self.assertEqual(summary['prefill_tok_per_s'], 3000)
        self.assertEqual(summary['median_ms_per_pass'], 6)
        self.assertEqual(summary['ttft_us'], dict(count=2, mean=1700, median=1700,
                                                min=1200, max=2200, p50=1700, p95=2150))
        self.assertEqual(summary['itl_us']['count'], 2)
        self.assertEqual(summary['itl_us']['p95'], 2750)
        self.assertEqual(summary['decode_us_per_token']['mean'], 3000)
        self.assertIn('linear', summary['percentile_method'])
        self.assertIn('ready-to-ready', summary['itl_definition'])

    def test_legacy_summary_has_no_invented_microseconds(self):
        old = json.loads(LEGACY_RECEIPT.read_text())
        summary = bench.summarize(old['passes'])
        self.assertEqual(summary['tokens'], 83)
        self.assertEqual(summary['ms'], 14460)
        self.assertIsNone(summary['request_tok_per_s'])
        self.assertIsNone(summary['decode_loop_us'])
        self.assertIsNone(summary['ttft_us'])

    def test_invalid_stats_refused(self):
        for values in ([1, float('nan')], [float('inf')], [-1], [True]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                bench.describe(values)
        self.assertIsNone(bench.describe([]))
        self.assertEqual(bench.describe([7])['p95'], 7)
        with self.assertRaises(ValueError):
            bench.summarize([])

    def test_passes_and_baseline_require_same_model_and_answers(self):
        old = json.loads(LEGACY_RECEIPT.read_text())
        passes = copy.deepcopy(old['passes'])
        self.assertEqual(bench.validate_passes(passes, old), [])
        passes[0]['firmware_sha256'] = 'different-firmware-is-allowed'
        self.assertEqual(bench.validate_passes(passes, old), [])
        changed = copy.deepcopy(old)
        changed['fingerprint'] = '00000000'
        self.assertTrue(bench.validate_passes(passes, changed))
        passes.append(copy.deepcopy(passes[0]))
        passes[1]['fingerprint'] = '00000000'
        self.assertTrue(bench.validate_passes(passes))
        passes[1]['fingerprint'] = '0816e63c'
        passes[1]['rows'][0]['answer'] = 'different'
        self.assertTrue(bench.validate_passes(passes))
        passes[1]['rows'][0]['answer'] = passes[0]['rows'][0]['answer']
        passes[1]['rows'][0]['prompt'] = 'different'
        self.assertTrue(bench.validate_passes(passes))


class MetadataTests(unittest.TestCase):
    def test_local_hashes_git_and_utc_provenance(self):
        with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as directory:
            model = Path(directory) / 'model.bin'
            model.write_bytes(b'hello')
            info = bench.model_info(model)
            self.assertEqual(info['bytes'], 5)
            self.assertEqual(info['fnv1a32'], '4f9f2cab')
            self.assertEqual(info['sha256'], hashlib.sha256(b'hello').hexdigest())
            metadata = bench.collect_metadata(model)
            self.assertEqual(metadata['expected_model'], info)
            self.assertRegex(metadata['recorded_at_utc'], r'\+00:00$')
            self.assertRegex(metadata['git']['head'], r'^[0-9a-f]{40}$')
            self.assertIsInstance(metadata['git']['dirty'], bool)
            for name in ('scripts/benchmark_device.py', 'firmware/historinhas/historinhas.ino',
                         'firmware/historinhas/platformio.ini'):
                self.assertEqual(metadata['source_sha256'][name], hashlib.sha256((ROOT / name).read_bytes()).hexdigest())

    def test_selected_model_is_checked_before_generation(self):
        expected = dict(fnv1a32='0816e63c', bytes=15036876)
        banner = 'build: bytes=15036876 fp=0816e63c sram=29320B\nREADY> '
        self.assertEqual(bench.verify_model(banner, expected), [])
        self.assertTrue(bench.verify_model(banner, dict(expected, fnv1a32='00000000')))
        self.assertTrue(bench.verify_model(banner, dict(expected, bytes=1)))


class CollectionTests(unittest.TestCase):
    def test_collect_records_warmups_and_checks_identity_before_write(self):
        banner = 'build: bytes=5 fp=4f9f2cab\r\nREADY> send a UTF-8 prompt\r\n'
        port = BytePort([banner.encode(), output().encode(), output().encode()])
        details = {}
        with patch.object(bench, 'open_port', return_value=(port, '/fake')), patch.object(bench.time, 'sleep'):
            raw, rows, used = bench.collect('/fake', ['p'], warmup=1, reset_delay=0,
                                            expected_model=dict(bytes=5, fnv1a32='4f9f2cab'),
                                            pass_receipt=details)
        self.assertEqual(raw, banner)
        self.assertEqual(used, '/fake')
        self.assertEqual(len(rows), 1)
        self.assertEqual(len(details['warmup_rows']), 1)
        self.assertEqual(details['warmup_rows'][0]['phase'], 'warmup')
        self.assertEqual(rows[0]['phase'], 'measured')
        self.assertEqual(port.writes, [b'p\n', b'p\n'])
        self.assertTrue(port.closed)
        wrong = BytePort([banner.encode()])
        details = {}
        with patch.object(bench, 'open_port', return_value=(wrong, '/fake')), patch.object(bench.time, 'sleep'):
            with self.assertRaisesRegex(ValueError, 'fingerprint'):
                bench.collect('/fake', ['p'], reset_delay=0,
                              expected_model=dict(bytes=5, fnv1a32='00000000'), pass_receipt=details)
        self.assertEqual(wrong.writes, [])
        self.assertEqual(details['raw_banner'], banner)
        self.assertTrue(wrong.closed)

    def test_cli_runs_independent_passes_with_raw_receipts_and_energy_null(self):
        banner = 'build: bytes=5 fp=4f9f2cab\r\nREADY> send a UTF-8 prompt\r\n'
        ports = [BytePort([banner.encode()] + [output().encode()] * 4) for _ in range(2)]
        with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as directory:
            model, destination = Path(directory) / 'model.bin', Path(directory) / 'receipt.json'
            model.write_bytes(b'hello')
            argv = ['--port', '/fake', '--model', str(model), '--out', str(destination),
                    '--prompt', 'p', '--prompt', 'q', '--passes', '2', '--warmup', '1',
                    '--reset-delay', '0', '--timeout', '2']
            with patch.object(bench, 'open_port', side_effect=[(port, '/fake') for port in ports]) as opened, \
                    patch.object(bench.time, 'sleep'), patch('builtins.print'):
                bench.main(argv)
            result = json.loads(destination.read_text())
            self.assertEqual(opened.call_count, 2)
            self.assertEqual(result['status'], 'accepted')
            self.assertEqual(result['energy']['status'], 'not_measured')
            self.assertIsNone(result['energy']['energy_joules'])
            self.assertIn('external', result['energy']['reason'])
            self.assertEqual(result['summary']['tokens'], 8)
            self.assertEqual(result['passes'][0]['raw_banner'], banner)
            self.assertEqual(result['passes'][0]['rows'][0]['raw_output'], output())
            self.assertEqual(len(result['passes'][0]['warmup_rows']), 2)
            self.assertTrue(all(port.closed for port in ports))

    def test_rejected_timeout_and_disconnect_are_saved_before_exit(self):
        banner = 'build: bytes=5 fp=4f9f2cab\nREADY> '
        for partial in ('A: partial', 'A: failed'):
            with self.subTest(partial=partial), tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as directory:
                model, destination = Path(directory) / 'model.bin', Path(directory) / 'receipt.json'
                model.write_bytes(b'hello')
                port = BytePort([])
                failure = partial if partial.endswith('partial') else bench.CollectionError('disconnect', partial)
                with patch.object(bench, 'open_port', return_value=(port, '/fake')), \
                        patch.object(bench, 'read_until', side_effect=[banner, failure]), \
                        patch.object(bench.time, 'sleep'), patch('builtins.print'):
                    with self.assertRaises(SystemExit):
                        bench.main(['--port', '/fake', '--model', str(model), '--out', str(destination), '--reset-delay', '0'])
                result = json.loads(destination.read_text())
                self.assertEqual(result['status'], 'rejected')
                self.assertEqual(result['passes'][0]['rows'][0]['raw_output'], partial)
                self.assertTrue(result['problems'])
                self.assertTrue(port.closed)

    def test_cli_rejects_invalid_counts_and_times_without_opening_serial(self):
        for option, value in [('--passes', '0'), ('--warmup', '-1'), ('--timeout', '0'),
                              ('--timeout', 'nan'), ('--reset-delay', '-1')]:
            with self.subTest(option=option, value=value), patch.object(bench, 'open_port') as opened, \
                    patch.object(bench.sys, 'stderr'):
                with self.assertRaises(SystemExit):
                    bench.main(['--out', '/unused', option, value])
                opened.assert_not_called()


class ArchivedHardwareReceiptTests(unittest.TestCase):
    """Audit preserved observations; these tests never open a serial port."""

    @classmethod
    def setUpClass(cls):
        cls.archive = ROOT / 'docs/benchmarks/2026-12-09'
        cls.receipt = json.loads((cls.archive / 'evaluation.json').read_text())
        cls.derived = json.loads((cls.archive / 'derived.json').read_text())

    def test_raw_receipts_reconstruct_all_measured_and_warmup_observations(self):
        receipt = self.receipt
        self.assertEqual(receipt['status'], 'accepted')
        self.assertEqual(len(receipt['passes']), 5)
        measured, warmups = [], []
        for item in receipt['passes']:
            self.assertEqual(len(item['rows']), 3)
            self.assertEqual(len(item['warmup_rows']), 3)
            self.assertEqual(bench.parse_device(item['raw_banner']), item['device'])
            self.assertEqual(bench.validate(item['raw_banner'], item['rows'] + item['warmup_rows']), [])
            for row in item['rows'] + item['warmup_rows']:
                reconstructed = bench.parse(row['raw_output'], row['prompt'])
                for key, value in reconstructed.items():
                    self.assertEqual(value, row[key], key)
            measured.extend(item['rows'])
            warmups.extend(item['warmup_rows'])
        self.assertEqual(len(measured), 15)
        self.assertEqual(len(warmups), 15)
        self.assertEqual(bench.summarize(receipt['passes']), receipt['summary'])
        self.assertEqual(receipt['summary']['tokens'], sum(row['tokens'] for row in measured))
        self.assertEqual(receipt['summary']['itl_us']['count'],
                         sum(len(row['metrics']['itl_us']) for row in measured))
        for prompt in receipt['configuration']['prompts']:
            self.assertEqual(len({row['answer'] for row in measured + warmups
                                  if row['prompt'] == prompt}), 1)

    def test_per_prompt_statistics_and_csv_match_raw_acquisition(self):
        receipt, derived = self.receipt, self.derived
        self.assertEqual(derived['summary'], receipt['summary'])
        for entry in derived['per_prompt']:
            selected = [{'rows': [row for row in item['rows']
                                  if row['prompt'] == entry['prompt']]}
                        for item in receipt['passes']]
            self.assertEqual(entry['summary'], bench.summarize(selected))
            self.assertEqual(entry['requests'], 5)
        with (self.archive / 'requests.csv').open(newline='') as source:
            csv_rows = list(csv.DictReader(source))
        self.assertEqual(len(csv_rows), 30)
        by_key = {(row['pass'], row['phase'], row['prompt_id']): row for row in csv_rows}
        self.assertEqual(len(by_key), 30)
        prompt_ids = {entry['prompt']: entry['id'] for entry in derived['per_prompt']}
        for item in receipt['passes']:
            for phase, key in [('warmup', 'warmup_rows'), ('measured', 'rows')]:
                for row in item[key]:
                    csv_row = by_key[(str(item['pass_index']), phase, prompt_ids[row['prompt']])]
                    for field in ('generated_tokens', 'ttft_us', 'decode_loop_us', 'request_us'):
                        self.assertEqual(int(csv_row[field]), row['metrics'][field])

    def test_energy_is_unmeasured_and_model_control_is_preserved(self):
        receipt = self.receipt
        self.assertEqual(receipt['energy']['status'], 'not_measured')
        for key in ('energy_joules', 'average_power_watts', 'joules_per_token'):
            self.assertIsNone(receipt['energy'][key])
        initial = json.loads(LEGACY_RECEIPT.read_text())
        control = json.loads((self.archive / 'instrumented-control.json').read_text())
        self.assertEqual(bench.validate_passes(control['passes'], initial), [])
        self.assertEqual(control['metadata']['source_sha256'], receipt['metadata']['source_sha256'])
        manifest = json.loads((ROOT / 'models/manifest.json').read_text())
        model = manifest['files']['artifacts/versions/v1-distilled-int4-lsq4k/model.bin']
        self.assertEqual(receipt['metadata']['expected_model']['sha256'], model['sha256'])
        self.assertEqual(receipt['metadata']['expected_model']['bytes'], model['bytes'])
        for item in receipt['passes']:
            self.assertEqual(item['fingerprint'], initial['fingerprint'])
            for row in item['rows'] + item['warmup_rows']:
                self.assertEqual(row['metrics']['serial_dropped_tokens'], 0)
                self.assertEqual(row['metrics']['serial_dropped_bytes'], 0)


if __name__ == '__main__':
    unittest.main()
