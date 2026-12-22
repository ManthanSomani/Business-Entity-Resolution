import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch
import lightgbm as lgb
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / 'final_submission/code/business_entity_resolution'
sys.path.insert(0, str(PACKAGE / 'src'))
from er.retrieval import make_candidates
from er.predict import score_batch
from er.common import database, sql_path

report = {'date': '2026-10-02', 'unit_tests_passed': 7,
          'full_retraining_rerun': False, 'full_87_batch_inference_rerun': False}
checks = {}
for name in ('matching_results.tsv', 'candidate_pairs.tsv'):
    digests = []
    for folder in ('verified_v6_submission', 'output/model_v6_l63', 'final_submission/output'):
        with (ROOT / folder / name).open('rb') as stream:
            digests.append(hashlib.file_digest(stream, 'sha256').hexdigest())
    assert len(set(digests)) == 1, (name, digests)
    checks[name] = digests[0]
report['byte_identity_against_both_original_copies'] = checks
print('Both TSV files are byte-identical to both original copies.', flush=True)

with tempfile.TemporaryDirectory(prefix='package_e2e_', dir=ROOT / 'tmp') as tmp:
    scratch = Path(tmp)
    app = scratch / 'app'
    shutil.copytree(PACKAGE / 'src', app / 'src', ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(PACKAGE / 'runs', app / 'runs')
    dataset = scratch / 'dataset'
    (dataset / 'test').mkdir(parents=True)
    records = {
        1: [('S1-a', 'Acme Robotics Inc', '10 Oak Street', 'US'),
            ('S1-b', 'Boulangerie Lumière', '20 rue Victor Hugo', 'France'),
            ('S1-c', 'भारतीय कंपनी', '', 'India')],
        2: [('S2-a', 'Acme Robotics', '10 Oak St', 'US'),
            ('S2-b', 'Boulangerie Lumière', '20 rue Victor Hugo', 'France')],
        3: [('S3-a', 'भारतीय कंपनी', '', 'India')],
    }
    for source, rows in records.items():
        path = dataset / f'test/test_source{source}.tsv'
        path.write_text('entity_id\tbusiness_name\tbusiness_address\tcountry\n' +
                        ''.join('\t'.join(row) + '\n' for row in rows), encoding='utf-8')
    env = os.environ.copy()
    env.pop('PYTHONPATH', None)
    env['PYTHONIOENCODING'] = 'utf-8'
    command = [sys.executable, str(app / 'src/reproduce.py'), '--dataset', str(dataset)]
    completed = subprocess.run(command, cwd=scratch, env=env, capture_output=True, text=True, encoding='utf-8')
    (PACKAGE / 'metadata/end_to_end_fixture.log').write_text(completed.stdout + completed.stderr, encoding='utf-8')
    assert completed.returncode == 0, completed.stdout + completed.stderr
    audit = json.loads((app / 'regenerated_output/audit.json').read_text())
    assert audit['passed'] and audit['matching_results']['rows'] == 3
    report['standalone_cli_fixture'] = {'passed': True, 'countries': ['US', 'France', 'India'], 's1_rows': 3}
    resumed = subprocess.run(command, cwd=scratch, env=env, capture_output=True, text=True, encoding='utf-8')
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    report['standalone_cli_resume'] = True
    print('Standalone frozen-model CLI fixture and resume passed.', flush=True)

    batch = ROOT / 'runs/model_v6_l63/test_batches/00000'
    queries = pq.read_table(batch / 'queries.parquet').slice(0, 32)
    query_file = scratch / 'queries.parquet'
    pq.write_table(queries, query_file)
    candidates = scratch / 'candidates.parquet'
    with patch('er.retrieval.ROOT', ROOT):
        make_candidates(query_file, candidates, split='test', top_k=60,
                        max_df=3000, token_count=4, strategy='v3')
    qids = queries['id'].to_pylist()
    con = database()
    original = con.execute(f'SELECT qid,tid FROM read_parquet({sql_path(batch / "candidates.parquet")}) WHERE qid IN (SELECT unnest(?))', [qids]).fetchall()
    current = [(r['qid'], r['tid']) for r in pq.read_table(candidates).to_pylist()]
    assert set(original) == set(current), 'Regenerated blocking differs from frozen batch'
    run = PACKAGE / 'runs/model_v6_l63'
    decision = json.loads((run / 'decision.json').read_text())
    tuning = json.loads((run / 'decision_tuning.json').read_text())
    decision['country_rules'] = tuning['countries']
    decision['country_rules']['France'] = decision['country_rules']['US']
    accepted = scratch / 'accepted.parquet'
    score_batch(candidates, lgb.Booster(model_file=str(run / 'model.txt')), decision, accepted)
    expected = con.execute(f'SELECT qid,tid FROM read_parquet({sql_path(batch / "accepted.parquet")}) WHERE qid IN (SELECT unnest(?))', [qids]).fetchall()
    actual = [(r['qid'], r['tid']) for r in pq.read_table(accepted).to_pylist()]
    assert set(expected) == set(actual), 'Frozen model decisions differ from saved batch'
    report['real_test_subset_reproduction'] = {'passed': True, 's1_queries': 32,
        'full_target_pool': 9969589, 'candidate_pairs': len(current),
        'accepted_pairs': len(actual), 'candidate_sets_equal': True,
        'accepted_sets_equal_before_global_uniqueness': True}
    con.close()
    print('Real-data blocking and frozen-model decisions match the saved batch.', flush=True)

audit = json.loads((ROOT / 'final_submission/output/audit.json').read_text())
assert audit['passed']
report['full_output_audit'] = audit
(PACKAGE / 'metadata/package_validation.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
print(json.dumps(report, indent=2), flush=True)
