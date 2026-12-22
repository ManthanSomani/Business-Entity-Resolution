"""Extract only known challenge members; create reusable, bounded-memory Parquet."""
import argparse
from pathlib import Path
import shutil
import time
import zipfile
from .common import ROOT, database, log, normalized_sql, save_json, sql_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', required=True)
    parser.add_argument('--split', choices=['train', 'test', 'all'], default='all')
    args = parser.parse_args()
    data = ROOT / 'data'
    data.mkdir(exist_ok=True)
    members = ['README.md', 'Documentation_template.md', 'utils/validate_submission.py']
    splits = ['train', 'test'] if args.split == 'all' else [args.split]
    for split in splits:
        members += [f'dataset/{split}/{split}_source{s}.tsv' for s in (1, 2, 3)]
    if 'train' in splits:
        members.append('dataset/train/train_ground_truth.tsv')
    with zipfile.ZipFile(args.archive) as archive:
        for relative in members:
            info = archive.getinfo('student_resource/' + relative)
            target = data / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if target.stat().st_size == info.file_size:
                    continue
                raise ValueError(f'Existing extracted file has different size: {target}')
            log(f'Extracting {relative} ({info.file_size / 1e6:.1f} MB)')
            partial = target.with_suffix(target.suffix + '.partial')
            with archive.open(info) as source, partial.open('wb') as sink:
                shutil.copyfileobj(source, sink, 4 * 1024 * 1024)
            partial.replace(target)
    con = database()
    manifest = {}
    start = time.perf_counter()
    for split in splits:
        for source in (1, 2, 3):
            name = f'{split}_source{source}'
            output = data / (name + '.parquet')
            if not output.exists():
                original = data / 'dataset' / split / (name + '.tsv')
                log(f'Normalizing {name}')
                partial = output.with_suffix('.partial.parquet')
                con.execute(f"""COPY (
                    SELECT entity_id AS id, business_name AS raw_name,
                           coalesce(business_address, '') AS raw_address, country,
                           {normalized_sql('business_name')} AS name,
                           {normalized_sql('business_address')} AS address,
                           {source}::UTINYINT AS source
                    FROM read_csv({sql_path(original)}, delim='\t', header=true, all_varchar=true,
                                  nullstr='', sample_size=100000)
                ) TO {sql_path(partial)} (FORMAT PARQUET, COMPRESSION ZSTD)""")
                partial.replace(output)
            counts = con.execute(f"SELECT country, count(*) FROM read_parquet({sql_path(output)}) GROUP BY country").fetchall()
            manifest[name] = dict(counts)
            log(f'{name}: {counts}')
    manifest['elapsed_seconds'] = time.perf_counter() - start
    save_json(data / f'prepared_{args.split}.json', manifest)
    con.close()


if __name__ == '__main__':
    main()
