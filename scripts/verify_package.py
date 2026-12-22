"""Verify packaged file sizes and SHA-256 digests using only the Python stdlib."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1] / 'final_submission')
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = root / 'code/business_entity_resolution/metadata/package_manifest.json'
    entries = json.loads(manifest.read_text(encoding='utf-8'))['files']
    failures = []
    for name, expected in entries.items():
        path = root / name
        if not path.is_file():
            failures.append(f'Missing: {name}')
            continue
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if digest != expected['sha256'] or path.stat().st_size != expected['bytes']:
            failures.append(f'Changed: {name}')
    if failures:
        raise SystemExit('\n'.join(failures))
    print(f'PASS: {len(entries)} packaged files match their SHA-256 digests.')


if __name__ == '__main__':
    main()
