"""Run the published model on invented records without touching local caches."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from er.common import ROOT
from er.metrics import read_match_sets


class FrozenInferenceTests(unittest.TestCase):
    def test_frozen_model_and_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            shutil.copytree(ROOT / 'src', root / 'src',
                            ignore=shutil.ignore_patterns('__pycache__'))
            run = Path('runs/model_v6_l63')
            (root / run).mkdir(parents=True)
            for name in ('config.json', 'decision.json', 'decision_tuning.json', 'model.txt'):
                shutil.copyfile(ROOT / run / name, root / run / name)
            expected = json.loads((ROOT / 'reports/model_structure.json').read_text())
            model = (root / run / 'model.txt').read_bytes()
            self.assertEqual(hashlib.sha256(model).hexdigest(), expected['sha256'])

            test = root / 'dataset/test'
            test.mkdir(parents=True)
            sources = {
                1: [('S1-a', 'Acme Robotics Inc', '10 Oak Street', 'US'),
                    ('S1-b', 'Boulangerie Lumière', '20 rue Victor Hugo', 'France'),
                    ('S1-c', 'भारतीय कंपनी', '', 'India'),
                    ('S1-d', 'Unrelated Bakery', '', 'US')],
                2: [('S2-a', 'Acme Robotics', '10 Oak St', 'US'),
                    ('S2-b', 'Boulangerie Lumière', '20 rue Victor Hugo', 'France')],
                3: [('S3-a', 'भारतीय कंपनी', '', 'India')],
            }
            for source, records in sources.items():
                (test / f'test_source{source}.tsv').write_text(
                    'entity_id\tbusiness_name\tbusiness_address\tcountry\n' +
                    ''.join('\t'.join(row) + '\n' for row in records), encoding='utf-8')

            command = [sys.executable, 'src/reproduce.py', '--dataset', 'dataset']
            checkpoint = root / run / 'test_batches/00000/complete.json'
            for attempt in range(2):
                result = subprocess.run(command, cwd=root, capture_output=True,
                                        text=True, encoding='utf-8', errors='replace')
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                out = root / 'regenerated_output'
                self.assertTrue(json.loads((out / 'audit.json').read_text())['passed'])
                predictions = read_match_sets(out / 'matching_results.tsv')
                self.assertEqual(len(predictions), 4)
                self.assertEqual(predictions['S1-b'], {'S2-b'})
                self.assertFalse(predictions['S1-d'])
                if attempt == 0:
                    stamp = checkpoint.stat().st_mtime_ns
                else:
                    self.assertEqual(stamp, checkpoint.stat().st_mtime_ns)
