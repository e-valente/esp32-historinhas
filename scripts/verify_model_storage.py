#!/usr/bin/env python3
"""Verify the preserved model bundle without loading PyTorch or using a GPU."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify_file(path, expected):
    with path.open('rb') as stream:
        if stream.read(128).startswith(b'version https://git-lfs.github.com/spec/v1'):
            raise ValueError(f'{path}: unresolved Git LFS pointer; run git lfs pull')
        stream.seek(0)
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if path.stat().st_size != expected['bytes'] or digest != expected['sha256']:
        raise ValueError(f'{path}: size or SHA-256 mismatch')


def verify(root=ROOT):
    root = Path(root).resolve()
    manifest = json.loads((root / 'models/manifest.json').read_text())
    assert manifest['schema_version'] == 1
    files = manifest['files']
    for name, expected in files.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f'Artifact path outside repository: {name}')
        verify_file(path, expected)
    roles = manifest['roles']
    teacher = roles['best_fp32']
    student = roles['student_master']
    quantized = roles['selected_int4']
    teacher_eval = json.loads((root / teacher['evaluation']).read_text())
    student_eval = json.loads((root / student['evaluation']).read_text())
    bundle = Path(quantized['checkpoint']).parent
    release = json.loads((root / bundle / 'release.json').read_text())
    assert files[teacher['checkpoint']]['sha256'] == teacher_eval['checkpoint_sha256'] == release['teacher_sha256']
    assert files[student['checkpoint']]['sha256'] == student_eval['checkpoint_sha256'] == release['student_master']['sha256']
    assert files[quantized['checkpoint']]['sha256'] == release['model']['sha256']
    assert teacher['perplexity'] == teacher_eval['fp32']['perplexity']
    assert student['perplexity'] == student_eval['fp32']['perplexity']
    assert quantized['perplexity'] == student_eval['int4_dequantized']['perplexity'] == release['validation']['perplexity']
    assert quantized['evaluation'] == student['evaluation']
    assert quantized['selected_lsq_updates'] == release['selected_lsq_updates']
    assert quantized['completed_lsq_budget'] == release['training_budget_lsq_updates']
    for key in ('tokenizer_sha256', 'validation_sha256', 'data_manifest_sha256'):
        assert teacher_eval[key] == student_eval[key], f'Incomparable evaluation: {key}'
    assert teacher_eval['evaluation'] == student_eval['evaluation']
    for name, expected in release['files'].items():
        stored = files[str(bundle / name)]
        assert all(stored[key] == expected[key] for key in ('bytes', 'sha256'))
    lfs_paths = {name for name, info in files.items() if info['storage'] == 'git-lfs'}
    assert lfs_paths == {teacher['checkpoint'], student['checkpoint'], quantized['checkpoint']}
    print(f'PASS: {len(files)} byte-exact artifact files; {len(lfs_paths)} selected LFS weights.')
    print(f"FP32 teacher PPL {teacher['perplexity']}; student master {student['perplexity']}; INT4 {quantized['perplexity']}.")
    print('Artifact integrity only; not retraining, a remote upload, or physical ESP32 validation.')


if __name__ == '__main__':
    verify()
