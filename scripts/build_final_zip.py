"""Assemble only the reviewed final-submission assets and verify every ZIP member."""
import hashlib
import importlib.metadata as md
import json
from pathlib import Path
import platform
import shutil
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / 'final_submission'
APP = STAGE / 'code/business_entity_resolution'
META = APP / 'metadata'

validation = json.loads((META / 'package_validation.json').read_text())
assert validation['full_output_audit']['passed']
assert validation['real_test_subset_reproduction']['passed']
shutil.copyfile(STAGE / 'output/audit.json', META / 'audit.json')

inventory = []
for line in (APP / 'requirements.txt').read_text().splitlines():
    name, version = line.split('==')
    dist = md.distribution(name)
    assert dist.version == version
    notices = []
    for entry in dist.files or []:
        parts = tuple(str(p).lower() for p in entry.parts)
        basename = entry.name.lower()
        if any(p.endswith('.dist-info') for p in parts) and (
                'licenses' in parts or basename.startswith(('license', 'copying', 'notice'))):
            source = Path(dist.locate_file(entry))
            if not source.is_file():
                continue
            destination = APP / 'licenses' / name / Path(*entry.parts[1:])
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            notices.append(destination.relative_to(APP).as_posix())
    inventory.append({'name': name, 'version': version,
                      'license_expression': dist.metadata.get('License-Expression'),
                      'license_metadata': dist.metadata.get('License'), 'notices': notices})
(META / 'environment.json').write_text(json.dumps({
    'python': sys.version, 'platform': platform.platform(),
    'dependencies': inventory,
    'environment_note': 'Installed local environment, verified during packaging. Historical cloud pins are separately preserved.'
}, indent=2), encoding='utf-8')

model = APP / 'runs/model_v6_l63/model.txt'
model_hash = hashlib.sha256(model.read_bytes()).hexdigest()
assert model_hash == json.loads((META / 'provenance.json').read_text())['model_sha256']
leaves = [int(line.split('=')[1]) for line in model.read_text().splitlines() if line.startswith('num_leaves=')]
(META / 'model_structure.json').write_text(json.dumps({
    'sha256': model_hash, 'trees': len(leaves), 'maximum_leaves_per_tree': max(leaves),
    'total_leaves': sum(leaves), 'total_internal_split_nodes': sum(n - 1 for n in leaves),
    'features': 42, 'pretrained_checkpoint': False,
    'training_library': 'LightGBM 4.7.0', 'library_license': 'MIT'
}, indent=2), encoding='utf-8')

files = []
for path in sorted(STAGE.rglob('*')):
    if not path.is_file():
        continue
    rel = path.relative_to(STAGE)
    if '__pycache__' in rel.parts or 'cache' in rel.parts:
        continue
    if rel.parts[0] == 'output' and path.suffix != '.tsv':
        continue
    if path.name == 'package_manifest.json':
        continue
    assert path.suffix.lower() in ('.py', '.md', '.txt', '.tsv', '.json', '.log') or 'licenses' in rel.parts, path
    files.append(path)
manifest = {'team': 'ZeroCivicSense', 'members': [
    {'name': 'Manthan Somani', 'role': 'Team Leader'},
    {'name': 'Charchit Sharma', 'role': 'Team Member'}],
    'best_run': 'model_v6_l63', 'leaderboard_score': 0.918, 'files': {}}
for path in files:
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    manifest['files'][path.relative_to(STAGE).as_posix()] = {'bytes': path.stat().st_size, 'sha256': digest}
manifest_path = META / 'package_manifest.json'
manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
files.append(manifest_path)
output = ROOT / 'ZeroCivicSense_submission.zip'
partial = output.with_suffix('.partial.zip')
with zipfile.ZipFile(partial, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as archive:
    for path in files:
        archive.write(path, path.relative_to(STAGE).as_posix())
print('ZIP written; verifying every archived file against SHA-256.', flush=True)
with zipfile.ZipFile(partial) as archive:
    assert len(archive.namelist()) == len(set(archive.namelist()))
    for name, expected in manifest['files'].items():
        with archive.open(name) as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        assert digest == expected['sha256'], name
    assert set(n.split('/')[0] for n in archive.namelist()) == {'output', 'code', 'Documentation_template.md'}
    assert archive.testzip() is None
partial.replace(output)
with output.open('rb') as stream:
    checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
(ROOT / 'ZeroCivicSense_submission.zip.sha256').write_text(f'{checksum}  {output.name}\n', encoding='ascii')
print(json.dumps({'zip': str(output), 'bytes': output.stat().st_size,
                  'files': len(files), 'sha256': checksum, 'verified': True}, indent=2), flush=True)
