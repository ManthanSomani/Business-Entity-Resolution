"""Resumable test inference. Final outputs are written only after complete coverage."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import lightgbm as lgb
from .common import ROOT, database, log, save_json, sql_path
from .features import batch_features
from .retrieval import make_candidates


def score_batch(candidates, model, decision, output):
    schema = pa.schema([('qid',pa.string()),('tid',pa.string()),('probability',pa.float64())])
    start = time.perf_counter()
    n = kept = 0
    all_qids=[]; all_tids=[]; all_countries=[]; all_probs=[]
    partial = output.with_suffix('.partial.parquet')
    with pq.ParquetWriter(partial,schema,compression='zstd') as writer:
        for batch in pq.ParquetFile(candidates).iter_batches(batch_size=20000):
            rows = batch.to_pylist()
            x = batch_features(rows)
            model_threads=int(os.environ.get('ER_MODEL_THREADS',os.environ.get('ER_DUCKDB_THREADS','6')))
            probs = model.predict(x,num_threads=model_threads)
            all_qids.extend(r['qid'] for r in rows)
            all_tids.extend(r['tid'] for r in rows)
            all_countries.extend(r['country'] for r in rows)
            all_probs.extend(map(float,probs))
            n += len(rows)
            if n % 100000 == 0:
                log(f'Scoring: {n:,} pairs, {kept:,} accepted, {time.perf_counter()-start:.1f}s')
        rules=decision.get('country_rules',{})
        maxima={}
        for qid,probability in zip(all_qids,all_probs):
            maxima[qid]=max(maxima.get(qid,0.0),probability)
        selected=[]
        for i,(qid,country,probability) in enumerate(zip(all_qids,all_countries,all_probs)):
            rule=rules.get(country,rules.get('default',{}))
            link=float(rule.get('link_threshold',decision['threshold']))
            activation=float(rule.get('activation_threshold',link))
            if probability>=link and maxima[qid]>=activation:
                selected.append(i)
        writer.write_table(pa.Table.from_pydict({
            'qid':[all_qids[i] for i in selected],
            'tid':[all_tids[i] for i in selected],
            'probability':[all_probs[i] for i in selected],
        },schema=schema))
        kept=len(selected)
    partial.replace(output)
    log(f'Scored {n:,} pairs, accepted {kept:,}, {time.perf_counter()-start:.1f}s')
    return {'model_pairs':n,'accepted_pairs':kept,'seconds':time.perf_counter()-start}


def export_candidates(query_file,candidate_file,output):
    con = database()
    con.execute(f"""COPY (
        SELECT q.id AS source1_entity_id, coalesce(c.ids, '') AS candidate_entity_ids
        FROM read_parquet({sql_path(query_file)}) q
        LEFT JOIN (SELECT qid, string_agg(tid, ',' ORDER BY tid) ids
                   FROM read_parquet({sql_path(candidate_file)}) GROUP BY qid) c ON q.id=c.qid
        ORDER BY q.id
    ) TO {sql_path(output)} (HEADER, DELIMITER '\t', QUOTE '', ESCAPE '')""")
    con.close()


def ensure_manifest(path,manifest):
    """Create one shared manifest safely, or verify the existing one."""
    encoded=json.dumps(manifest,indent=2,ensure_ascii=False)
    try:
        with path.open('x',encoding='utf-8') as stream:
            stream.write(encoded)
    except FileExistsError:
        existing=json.loads(path.read_text(encoding='utf-8'))
        if existing != manifest:
            raise ValueError('Inference settings/model changed: use a new run; existing batches must not be mixed')


def assemble_outputs(run,batch_root,source,decision,manifest,batch_size):
    row_count=pq.ParquetFile(source).metadata.num_rows
    total_batches=math.ceil(row_count/batch_size)
    missing=[i for i in range(total_batches) if not (batch_root/f'{i:05d}'/'complete.json').exists()]
    if missing:
        preview=', '.join(map(str,missing[:10]))
        raise ValueError(f'Cannot assemble: {len(missing)} incomplete batches; first indices: {preview}')
    output=ROOT/'output'/run.name
    output.mkdir(parents=True,exist_ok=True)
    final_candidates=output/'candidate_pairs.tsv'
    partial=output/'candidate_pairs.partial.tsv'
    with partial.open('wb') as sink:
        sink.write(b'source1_entity_id\tcandidate_entity_ids\n')
        for index in range(total_batches):
            with (batch_root/f'{index:05d}'/'candidate_pairs.tsv').open('rb') as stream:
                next(stream)
                shutil.copyfileobj(stream,sink,4*1024*1024)
    partial.replace(final_candidates)
    con=database()
    accepted_paths=','.join(sql_path(batch_root/f'{i:05d}'/'accepted.parquet') for i in range(total_batches))
    selection=f'SELECT * FROM read_parquet([{accepted_paths}])'
    if decision['unique_targets']:
        selection += ' QUALIFY row_number() OVER (PARTITION BY tid ORDER BY probability DESC, qid DESC)=1'
    matching=output/'matching_results.partial.tsv'
    con.execute(f"""COPY (
        WITH selected AS ({selection}), grouped AS (
            SELECT qid,string_agg(tid, ',' ORDER BY tid) ids FROM selected GROUP BY qid
        ) SELECT q.id AS source1_entity_id, coalesce(g.ids,'') AS matched_entity_ids
          FROM read_parquet({sql_path(source)}) q LEFT JOIN grouped g ON q.id=g.qid
          ORDER BY q.id
    ) TO {sql_path(matching)} (HEADER, DELIMITER '\t', QUOTE '', ESCAPE '')""")
    matching.replace(output/'matching_results.tsv')
    con.close()
    save_json(output/'provenance.json',{'run':run.name,'s1_rows':row_count,'batches':total_batches,**manifest})
    log(f'Complete test outputs: {output}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run',default='baseline_v3')
    parser.add_argument('--batch-size',type=int,default=20000)
    parser.add_argument('--max-batches',type=int,default=0)
    parser.add_argument('--start-batch',type=int,default=0)
    parser.add_argument('--end-batch',type=int,default=0,help='Exclusive; zero means the final batch')
    parser.add_argument('--no-assemble',action='store_true')
    parser.add_argument('--assemble-only',action='store_true')
    args = parser.parse_args()
    run = ROOT / 'runs' / args.run
    config = json.loads((run/'config.json').read_text())
    decision = json.loads((run/'decision.json').read_text())
    tuning_file=run/'decision_tuning.json'
    if tuning_file.exists():
        tuning=json.loads(tuning_file.read_text())
        decision['country_rules']={country:values for country,values in tuning['countries'].items()}
        if 'US' in decision['country_rules']:
            decision['country_rules']['France']=decision['country_rules']['US']
    model = lgb.Booster(model_file=str(run/'model.txt'))
    batch_root = run / 'test_batches'
    batch_root.mkdir(exist_ok=True)
    manifest_path = batch_root/'manifest.json'
    source = ROOT/'data'/'test_source1.parquet'
    manifest = {'batch_size':args.batch_size,'config':config,'decision':decision,
                'model_sha256':hashlib.sha256((run/'model.txt').read_bytes()).hexdigest(),
                'test_source1_bytes':source.stat().st_size,
                'test_source1_mtime_ns':source.stat().st_mtime_ns}
    ensure_manifest(manifest_path,manifest)
    total_rows=pq.ParquetFile(source).metadata.num_rows
    total_batches=math.ceil(total_rows/args.batch_size)
    end_batch=args.end_batch or total_batches
    if not 0 <= args.start_batch <= end_batch <= total_batches:
        raise ValueError(f'Invalid batch range [{args.start_batch},{end_batch}); total is {total_batches}')
    if args.assemble_only:
        assemble_outputs(run,batch_root,source,decision,manifest,args.batch_size)
        return
    # materialized sample boundaries use stable physical Parquet order and fixed batch size.
    count = 0
    processed = 0
    for index,batch in enumerate(pq.ParquetFile(source).iter_batches(batch_size=args.batch_size)):
        if index < args.start_batch:
            continue
        if index >= end_batch:
            break
        if args.max_batches and index >= args.max_batches:
            log('Benchmark limit reached. No final submission files were written.')
            return
        folder = batch_root / f'{index:05d}'
        folder.mkdir(exist_ok=True)
        query_file = folder/'queries.parquet'
        candidate_file = folder/'candidates.parquet'
        accepted_file = folder/'accepted.parquet'
        candidate_tsv = folder/'candidate_pairs.tsv'
        complete_file = folder/'complete.json'
        count += batch.num_rows
        if complete_file.exists():
            processed += 1
            continue
        start = time.perf_counter()
        log(f'Test batch {index+1}: {batch.num_rows:,} S1 records; cumulative {count:,}')
        if not query_file.exists():
            pq.write_table(pa.Table.from_batches([batch]),query_file,compression='zstd')
        make_candidates(query_file,candidate_file,split='test',top_k=config['top_k'],
                        max_df=config['max_df'],token_count=config['tokens'],strategy=config.get('strategy','v1'))
        stats = score_batch(candidate_file,model,decision,accepted_file)
        export_candidates(query_file,candidate_file,candidate_tsv)
        save_json(complete_file,{'queries':batch.num_rows,**stats,'total_seconds':time.perf_counter()-start})
        processed += 1
        log(f'Finished test batch {index+1} in {time.perf_counter()-start:.1f}s')
    if args.no_assemble or args.start_batch or end_batch != total_batches:
        log(f'Shard complete: batch indices [{args.start_batch},{end_batch})')
        return
    assemble_outputs(run,batch_root,source,decision,manifest,args.batch_size)


if __name__ == '__main__':
    main()
