"""Strict full-output audit with disk-backed joins instead of giant Python sets."""
import argparse
import json
from pathlib import Path
from .common import ROOT,database,log,save_json,sql_path


def audit(output, data_root=ROOT/'data'):
    output=Path(output).resolve()
    data_root=Path(data_root)
    con=database()
    con.execute(f'CREATE VIEW reference AS SELECT id FROM read_parquet({sql_path(data_root/"test_source1.parquet")})')
    paths=','.join(sql_path(data_root/f'test_source{s}.parquet') for s in (2,3))
    con.execute(f'CREATE TABLE target_ids AS SELECT id FROM read_parquet([{paths}])')
    report={}
    for stem,column in [('matching_results','matched_entity_ids'),('candidate_pairs','candidate_entity_ids')]:
        path=output/(stem+'.tsv')
        with path.open(encoding='utf-8') as stream:
            if stream.readline().rstrip('\r\n') != 'source1_entity_id\t'+column:
                raise ValueError(f'Wrong header in {path}')
        log(f'Auditing {stem}')
        con.execute(f"""CREATE TABLE {stem} AS SELECT source1_entity_id AS qid,coalesce({column},'') AS ids
            FROM read_csv({sql_path(path)},delim='\t',header=true,all_varchar=true,quote='',escape='')""")
        checks={
            'rows':con.execute(f'SELECT count(*) FROM {stem}').fetchone()[0],
            'duplicate_s1':con.execute(f'SELECT count(*)-count(DISTINCT qid) FROM {stem}').fetchone()[0],
            'missing_s1':con.execute(f'SELECT count(*) FROM reference r ANTI JOIN {stem} p ON r.id=p.qid').fetchone()[0],
            'unknown_s1':con.execute(f'SELECT count(*) FROM {stem} p ANTI JOIN reference r ON r.id=p.qid').fetchone()[0],
            'empty_rows':con.execute(f"SELECT count(*) FROM {stem} WHERE ids=''").fetchone()[0],
        }
        con.execute(f"""CREATE TABLE {stem}_edges AS SELECT qid,unnest(string_split(ids,',')) tid
            FROM {stem} WHERE ids<>''""")
        checks['links']=con.execute(f'SELECT count(*) FROM {stem}_edges').fetchone()[0]
        checks['duplicate_links']=con.execute(f'SELECT coalesce(sum(n-1),0) FROM (SELECT count(*) n FROM {stem}_edges GROUP BY qid,tid HAVING count(*)>1)').fetchone()[0]
        checks['unknown_targets']=con.execute(f'SELECT count(*) FROM {stem}_edges e ANTI JOIN target_ids t ON e.tid=t.id').fetchone()[0]
        report[stem]=checks
    report['matches_outside_candidates']=con.execute('''SELECT count(*) FROM matching_results_edges m
        ANTI JOIN candidate_pairs_edges c ON m.qid=c.qid AND m.tid=c.tid''').fetchone()[0]
    errors=[]
    for stem in ('matching_results','candidate_pairs'):
        for key in ('duplicate_s1','missing_s1','unknown_s1','duplicate_links','unknown_targets'):
            if report[stem][key]:
                errors.append(f'{stem}: {key}={report[stem][key]}')
    if report['matches_outside_candidates']:
        errors.append('Matches outside candidate sets')
    report['passed']=not errors
    report['errors']=errors
    save_json(output/'audit.json',report)
    log(json.dumps(report,indent=2))
    con.close()
    return report


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    report=audit(args.output)
    if not report['passed']:
        raise SystemExit(1)


if __name__=='__main__':
    main()
