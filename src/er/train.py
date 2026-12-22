"""Train a sampled baseline, tune on development entities, report held-out results."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import time
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import lightgbm as lgb
from .common import ROOT, database, log, save_json, sql_path
from .features import FEATURE_NAMES, batch_features
from .metrics import evaluate, write_match_sets
from .retrieval import make_candidates


def prepare_sample(run, train_size, dev_size, holdout_size, seed):
    query_file = run / 'queries.parquet'
    labels_file = run / 'truth.json'
    if query_file.exists() and labels_file.exists():
        return query_file, json.loads(labels_file.read_text(encoding='utf-8'))
    con = database()
    total = train_size + dev_size + holdout_size
    ref = ROOT / 'data' / 'train_source1.parquet'
    con.execute(f"""CREATE TABLE sampled AS
      WITH ordered AS (SELECT *, row_number() OVER (ORDER BY md5(id || '{int(seed)}')) AS sample_rank
                       FROM read_parquet({sql_path(ref)}))
      SELECT *, CASE WHEN sample_rank<={int(train_size)} THEN 'train'
                     WHEN sample_rank<={int(train_size+dev_size)} THEN 'dev'
                     ELSE 'holdout' END AS partition
      FROM ordered WHERE sample_rank<={int(total)}""")
    con.execute(f'COPY sampled TO {sql_path(query_file)} (FORMAT PARQUET)')
    ground_truth = ROOT / 'data' / 'dataset' / 'train' / 'train_ground_truth.tsv'
    rows = con.execute(f"""SELECT g.source1_entity_id, coalesce(g.matched_entity_ids, '')
        FROM read_csv({sql_path(ground_truth)}, delim='\t', header=true, all_varchar=true) g
        JOIN sampled q ON g.source1_entity_id=q.id""").fetchall()
    if len(rows) != total:
        raise ValueError(f'Expected {total} ground-truth rows, got {len(rows)}')
    truth = {sid: ids.split(',') if ids else [] for sid, ids in rows}
    seen = {}
    for sid, ids in truth.items():
        for target in ids:
            if target in seen:
                raise ValueError(f'Target shared by sampled S1 groups: {target}')
            seen[target] = sid
    save_json(labels_file, truth)
    con.close()
    return query_file, truth


def featurize(candidates, feature_file):
    if feature_file.exists():
        return
    writer = None
    start = time.perf_counter()
    count = 0
    partial = feature_file.with_suffix('.partial.parquet')
    try:
        for batch in pq.ParquetFile(candidates).iter_batches(batch_size=20000):
            rows = batch.to_pylist()
            x = batch_features(rows)
            columns = {'qid': [r['qid'] for r in rows], 'tid': [r['tid'] for r in rows]}
            columns.update({name: x[:, i] for i, name in enumerate(FEATURE_NAMES)})
            table = pa.table(columns)
            if writer is None:
                writer = pq.ParquetWriter(partial, table.schema, compression='zstd')
            writer.write_table(table)
            count += len(rows)
            if count % 100000 == 0:
                log(f'Features: {count:,} pairs, {count / (time.perf_counter()-start):,.0f} pairs/sec')
    finally:
        if writer:
            writer.close()
    if writer is None:
        raise ValueError('Retriever returned zero candidates')
    partial.replace(feature_file)
    log(f'Features done: {count:,} pairs in {time.perf_counter()-start:.1f}s')


def retrieve_training_candidates(query_file,output,top_k,max_df,tokens,strategy,batch_size=20000):
    """Bound retrieval memory for large experiments and resume completed shards."""
    if output.exists():
        return
    parquet=pq.ParquetFile(query_file)
    if parquet.metadata.num_rows <= batch_size:
        make_candidates(query_file,output,top_k=top_k,max_df=max_df,
                        token_count=tokens,strategy=strategy)
        return
    folder=output.parent/'candidate_batches'
    folder.mkdir(exist_ok=True)
    paths=[]
    for index,batch in enumerate(parquet.iter_batches(batch_size=batch_size)):
        query_batch=folder/f'{index:04d}_queries.parquet'
        candidate_batch=folder/f'{index:04d}_candidates.parquet'
        if not query_batch.exists():
            pq.write_table(pa.Table.from_batches([batch]),query_batch,compression='zstd')
        log(f'Training retrieval shard {index+1}: {batch.num_rows:,} queries')
        make_candidates(query_batch,candidate_batch,top_k=top_k,max_df=max_df,
                        token_count=tokens,strategy=strategy)
        paths.append(candidate_batch)
    con=database()
    quoted=','.join(sql_path(path) for path in paths)
    partial=output.with_suffix('.partial.parquet')
    con.execute(f'COPY (SELECT * FROM read_parquet([{quoted}])) TO {sql_path(partial)} (FORMAT PARQUET,COMPRESSION ZSTD)')
    con.close()
    partial.replace(output)


def predictions(qids, tids, probabilities, threshold, unique_targets=False):
    result = defaultdict(set)
    if unique_targets:
        best = {}
        for qid, tid, prob in zip(qids, tids, probabilities):
            if prob >= threshold and (tid not in best or (float(prob), qid) > best[tid]):
                best[tid] = (float(prob), qid)
        for tid, (_, qid) in best.items():
            result[qid].add(tid)
    else:
        for qid, tid, prob in zip(qids, tids, probabilities):
            if prob >= threshold:
                result[qid].add(tid)
    return result


def candidate_report(truth, qids, tids):
    oracle = defaultdict(set)
    candidate_count = defaultdict(int)
    for qid, tid in zip(qids, tids):
        if qid in truth:
            candidate_count[qid] += 1
            if tid in truth[qid]:
                oracle[qid].add(tid)
    result = evaluate(truth, oracle)
    result['oracle_macro_f0_5'] = result.pop('macro_f0_5')
    result['no_candidates_entities'] = sum(not candidate_count[sid] for sid in truth)
    result['average_candidates'] = sum(candidate_count.values()) / len(truth)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', default='baseline_v3')
    parser.add_argument('--train-size', type=int, default=6000)
    parser.add_argument('--dev-size', type=int, default=1500)
    parser.add_argument('--holdout-size', type=int, default=1500)
    parser.add_argument('--seed', type=int, default=20260927)
    parser.add_argument('--top-k', type=int, default=60)
    parser.add_argument('--max-df', type=int, default=3000)
    parser.add_argument('--tokens', type=int, default=4)
    parser.add_argument('--strategy', choices=['v1','v2','v3','v4'], default='v3')
    parser.add_argument('--evaluate-holdout', action='store_true', help='Open held-out results only after the approach is frozen')
    parser.add_argument('--estimators',type=int,default=500)
    parser.add_argument('--leaves',type=int,default=31)
    parser.add_argument('--reuse-data-from',default='',help='Hard-link sampled queries/candidates/features from a compatible run')
    args = parser.parse_args()
    run = ROOT / 'runs' / args.run
    run.mkdir(parents=True, exist_ok=True)
    config_file = run / 'config.json'
    config = vars(args)
    if config_file.exists():
        previous=json.loads(config_file.read_text())
        previous.setdefault('strategy','v1')
        previous.setdefault('evaluate_holdout',True)
        if previous != config:
            raise ValueError('Run configuration differs; use a new --run name')
    save_json(config_file, config)
    if args.reuse_data_from:
        source=ROOT/'runs'/args.reuse_data_from
        source_config=json.loads((source/'config.json').read_text())
        for key in ('train_size','dev_size','holdout_size','seed','top_k','max_df','tokens','strategy'):
            if source_config.get(key,{'strategy':'v1'}.get(key)) != config[key]:
                raise ValueError(f'Cannot reuse data: {key} differs')
        for name in ('queries.parquet','truth.json','candidates.parquet','features.parquet'):
            target=run/name
            if not target.exists():
                os.link(source/name,target)
    query_file, truth_lists = prepare_sample(run, args.train_size, args.dev_size, args.holdout_size, args.seed)
    queries = pq.read_table(query_file).to_pylist()
    partition = {q['id']: q['partition'] for q in queries}
    countries = {q['id']: q['country'] for q in queries}
    truth = {sid: set(ids) for sid, ids in truth_lists.items()}
    candidates = run / 'candidates.parquet'
    retrieve_training_candidates(query_file,candidates,args.top_k,args.max_df,args.tokens,args.strategy)
    feature_file = run / 'features.parquet'
    featurize(candidates, feature_file)
    table = pq.read_table(feature_file)
    qids = np.asarray(table['qid'].to_pylist(), dtype=object)
    tids = np.asarray(table['tid'].to_pylist(), dtype=object)
    x = np.column_stack([table[name].to_numpy() for name in FEATURE_NAMES]).astype(np.float32)
    y = np.fromiter((tid in truth[qid] for qid,tid in zip(qids,tids)), dtype=np.uint8)
    partitions = np.asarray([partition[sid] for sid in qids])
    training = partitions == 'train'
    development = partitions == 'dev'
    holdout = partitions == 'holdout'
    log(f'Training on {training.sum():,} candidate pairs ({y[training].sum():,} positives)')
    model = lgb.LGBMClassifier(n_estimators=args.estimators, learning_rate=0.06, num_leaves=args.leaves,
        min_child_samples=50, reg_lambda=2.0, colsample_bytree=0.9,
        n_jobs=6, random_state=args.seed, verbosity=-1, deterministic=True, force_col_wise=True)
    model.fit(x[training], y[training], eval_set=[(x[development],y[development])],
              eval_metric='binary_logloss', feature_name=FEATURE_NAMES,
              callbacks=[lgb.early_stopping(40),lgb.log_evaluation(100)])
    model.booster_.save_model(str(run / 'model.txt'))
    probabilities = model.booster_.predict(x, num_threads=6)
    dev_truth = {sid: ids for sid,ids in truth.items() if partition[sid]=='dev'}
    log('Selecting threshold and assignment policy on development entities only')
    trials = []
    for unique in (False, True):
        for threshold in np.arange(0.05, 0.996, 0.01):
            pred = predictions(qids[development],tids[development],probabilities[development],threshold,unique)
            score = evaluate(dev_truth,pred)['macro_f0_5']
            trials.append({'threshold':round(float(threshold),4),'unique_targets':unique,'macro_f0_5':score})
    best = max(trials,key=lambda t:(t['macro_f0_5'],t['threshold']))
    save_json(run / 'threshold_trials.json', trials)
    save_json(run / 'decision.json', {**best, 'feature_names':FEATURE_NAMES})
    report = {'configuration':config, 'best_iteration':model.best_iteration_, 'decision':best,
              'candidates_search_pool':'All 10,320,219 training S2/S3 records',
              'training_note':'S1 groups are disjoint; no held-out labels are used for fitting or candidate generation.',
              'validation_caveat':'Canonical token frequencies use unlabeled reference text, including held-out records. Candidate records span the full source pool. Conflict policy sees sampled S1 queries only.',
              'partitions':{}}
    evaluation_partitions = [('dev',development)]
    if args.evaluate_holdout:
        evaluation_partitions.append(('holdout',holdout))
    for label, mask in evaluation_partitions:
        local_truth = {sid:ids for sid,ids in truth.items() if partition[sid]==label}
        pred = predictions(qids[mask],tids[mask],probabilities[mask],best['threshold'],best['unique_targets'])
        result = evaluate(local_truth,pred)
        result['blocking'] = candidate_report(local_truth,qids[mask],tids[mask])
        result['by_country'] = {}
        for country in sorted(set(countries.values())):
            subtruth = {sid:ids for sid,ids in local_truth.items() if countries[sid]==country}
            if subtruth:
                result['by_country'][country] = evaluate(subtruth,{sid:pred[sid] for sid in subtruth})
        report['partitions'][label] = result
        write_match_sets(run / f'{label}_matching_results.tsv',sorted(local_truth),pred)
        log(f'{label}: macro F0.5={result["macro_f0_5"]:.6f}, candidate ceiling={result["blocking"]["oracle_macro_f0_5"]:.6f}')
    importance = model.booster_.feature_importance(importance_type='gain')
    report['feature_importance_gain'] = dict(sorted(zip(FEATURE_NAMES,map(float,importance)),key=lambda v:-v[1]))
    save_json(run / 'report.json',report)
    pq.write_table(pa.table({'qid':qids.tolist(),'tid':tids.tolist(),'probability':probabilities}),run/'scored_candidates.parquet',compression='zstd')
    log(f'Report: {run / "report.json"}')


if __name__ == '__main__':
    main()
