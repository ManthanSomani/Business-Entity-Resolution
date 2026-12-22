"""Portable entry point for frozen inference or training from organizer data."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from er.common import ROOT, database, log, normalized_sql, sql_path


def invoke(module, *arguments):
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT / 'src')
    env['PYTHONIOENCODING'] = 'utf-8'
    subprocess.run([sys.executable, '-m', module, *map(str, arguments)],
                   cwd=ROOT, env=env, check=True)


def prepare_dataset(dataset, training):
    """Use an extracted organizer dataset/ directory; no external data needed."""
    data = ROOT / 'data'
    data.mkdir(exist_ok=True)
    con = database()
    try:
        for split in (['train', 'test'] if training else ['test']):
            for source in (1, 2, 3):
                name = f'{split}_source{source}'
                original = dataset / split / f'{name}.tsv'
                if not original.is_file():
                    raise FileNotFoundError(original)
                output = data / f'{name}.parquet'
                if output.exists():
                    log(f'Reusing {output}; use the same input dataset on resume')
                    continue
                partial = output.with_suffix('.partial.parquet')
                log(f'Normalizing {original}')
                con.execute(f"""COPY (
                    SELECT entity_id AS id, business_name AS raw_name,
                           coalesce(business_address, '') AS raw_address, country,
                           {normalized_sql('business_name')} AS name,
                           {normalized_sql('business_address')} AS address,
                           {source}::UTINYINT AS source
                    FROM read_csv({sql_path(original)}, delim='\t', header=true,
                                  all_varchar=true, nullstr='', sample_size=100000)
                ) TO {sql_path(partial)} (FORMAT PARQUET, COMPRESSION ZSTD)""")
                partial.replace(output)
        if training:
            original = dataset / 'train/train_ground_truth.tsv'
            target = data / 'dataset/train/train_ground_truth.tsv'
            target.parent.mkdir(parents=True, exist_ok=True)
            if original.resolve() != target.resolve():
                shutil.copyfile(original, target)
    finally:
        con.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--archive', type=Path, help='Original student_resource.zip')
    inputs.add_argument('--dataset', type=Path, help='Extracted dataset/ with test/ and train/')
    parser.add_argument('--retrain', action='store_true', help='Train a new V6-equivalent model first')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--output', type=Path, default=ROOT / 'regenerated_output')
    args = parser.parse_args()
    if args.archive:
        invoke('er.prepare', '--archive', args.archive.resolve(), '--split',
               'all' if args.retrain else 'test')
    else:
        prepare_dataset(args.dataset.resolve(), args.retrain)
    if args.prepare_only:
        return
    run = 'model_v6_l63'
    if args.retrain:
        run = 'model_v6_retrained'
        invoke('er.train', '--run', run, '--train-size', 100000, '--dev-size', 10000,
               '--holdout-size', 10000, '--seed', 20260928, '--top-k', 60,
               '--max-df', 3000, '--tokens', 4, '--strategy', 'v3',
               '--estimators', 1000, '--leaves', 63)
        invoke('er.decision_tune', '--run', run)
    invoke('er.predict', '--run', run, '--batch-size', 20000)
    result = ROOT / 'output' / run
    invoke('er.audit', '--output', result)
    destination = args.output.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    if destination != result:
        for name in ('matching_results.tsv', 'candidate_pairs.tsv', 'audit.json', 'provenance.json'):
            shutil.copyfile(result / name, destination / name)
    log(f'Regenerated and audited both TSV files in {destination}')


if __name__ == '__main__':
    main()
