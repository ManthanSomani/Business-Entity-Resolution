"""Development experiment: expand very confident candidates through exact target aliases.

This uses model predictions, never development labels, to choose anchors. Labels are
read only after scoring to measure candidate recall and macro F0.5.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from .common import ROOT,database,log,save_json,sql_path
from .features import FEATURE_NAMES,batch_features
from .metrics import evaluate
from .train import candidate_report,predictions


def featurize_and_score(candidate_file,model,output):
    if output.exists():
        return
    qids=[]; tids=[]; anchor_probs=[]; scores=[]
    for batch in pq.ParquetFile(candidate_file).iter_batches(batch_size=20000):
        rows=batch.to_pylist()
        x=batch_features(rows)
        qids.extend(r['qid'] for r in rows)
        tids.extend(r['tid'] for r in rows)
        anchor_probs.extend(r['anchor_probability'] for r in rows)
        scores.extend(model.predict(x,num_threads=6).tolist())
    pq.write_table(pa.table({'qid':qids,'tid':tids,'anchor_probability':anchor_probs,
                             'probability':scores}),output,compression='zstd')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',default='baseline_v3')
    parser.add_argument('--minimum-anchor',type=float,default=0.80)
    parser.add_argument('--max-expanded',type=int,default=80)
    args=parser.parse_args()
    run=ROOT/'runs'/args.run
    candidate_out=run/'expanded_dev_candidates.parquet'
    scored_out=run/'expanded_dev_scored.parquet'
    if not candidate_out.exists():
        con=database()
        candidates=run/'candidates.parquet'; scores=run/'scored_candidates.parquet'; queries=run/'queries.parquet'
        suffixes="'inc','incorporated','llc','llp','pllc','ltd','limited','private','pvt','co','corp','corporation','company','com'"
        signature=lambda col: f"array_to_string(list_sort(list_filter(string_split({col},' '), x -> x NOT IN ({suffixes}))), '')"
        con.execute(f"""CREATE TABLE anchors AS
          SELECT c.qid,c.tid,c.country,c.tname,c.taddress,s.probability anchor_probability,
                 {signature('c.tname')} name_key
          FROM read_parquet({sql_path(candidates)}) c
          JOIN read_parquet({sql_path(scores)}) s USING(qid,tid)
          JOIN read_parquet({sql_path(queries)}) q ON q.id=c.qid
          WHERE q.partition='dev' AND s.probability>={float(args.minimum_anchor)}""")
        paths=','.join(sql_path(ROOT/'data'/f'train_source{s}.parquet') for s in (2,3))
        con.execute(f"""CREATE TABLE targets AS SELECT *,{signature('name')} name_key
          FROM read_parquet([{paths}])""")
        log('Expanding confident development anchors through exact target name/address keys')
        con.execute(f"""CREATE TABLE expanded_ids AS
          WITH links AS (
            SELECT a.qid,t.id tid,max(a.anchor_probability) anchor_probability
            FROM anchors a JOIN targets t ON a.country=t.country AND a.name_key=t.name_key
            WHERE length(a.name_key)>=4 GROUP BY a.qid,t.id
            UNION ALL
            SELECT a.qid,t.id tid,max(a.anchor_probability) anchor_probability
            FROM anchors a JOIN targets t ON a.country=t.country AND a.taddress=t.address
            WHERE length(a.taddress)>=8 GROUP BY a.qid,t.id
          ), merged AS (
            SELECT qid,tid,max(anchor_probability) anchor_probability FROM links GROUP BY qid,tid
          ) SELECT * FROM merged
            ANTI JOIN read_parquet({sql_path(candidates)}) c USING(qid,tid)
            QUALIFY row_number() OVER (PARTITION BY qid ORDER BY anchor_probability DESC,tid)<={int(args.max_expanded)}""")
        con.execute(f"""COPY (
          SELECT e.qid,e.tid,e.anchor_probability,0::FLOAT ns,0::FLOAT ads,0 nh,0 ah,
                 q.country,q.name qname,q.address qaddress,t.name tname,t.address taddress,t.source,
                 greatest(jaro_winkler_similarity(q.name,t.name),
                          CASE WHEN t.address='' THEN 0 ELSE jaro_winkler_similarity(q.address,t.address) END)*0.7
                 + least(jaro_winkler_similarity(q.name,t.name),
                         CASE WHEN t.address='' THEN 0 ELSE jaro_winkler_similarity(q.address,t.address) END)*0.3 retrieval_score
          FROM expanded_ids e JOIN read_parquet({sql_path(queries)}) q ON e.qid=q.id
          JOIN targets t ON e.tid=t.id
        ) TO {sql_path(candidate_out)} (FORMAT PARQUET,COMPRESSION ZSTD)""")
        count=con.execute('SELECT count(*) FROM expanded_ids').fetchone()[0]
        log(f'Generated {count:,} new development pairs')
        con.close()
    model=lgb.Booster(model_file=str(run/'model.txt'))
    featurize_and_score(candidate_out,model,scored_out)
    original=pq.read_table(run/'scored_candidates.parquet').to_pylist()
    expanded=pq.read_table(scored_out).to_pylist()
    query_rows=pq.read_table(run/'queries.parquet').to_pylist()
    partitions={r['id']:r['partition'] for r in query_rows}
    truth_all={k:set(v) for k,v in json.loads((run/'truth.json').read_text()).items()}
    truth={k:v for k,v in truth_all.items() if partitions[k]=='dev'}
    original=[r for r in original if r['qid'] in truth]
    trials=[]
    for anchor_threshold in (0.80,0.90,0.95,0.98,0.995):
        added=[r for r in expanded if r['anchor_probability']>=anchor_threshold]
        rows=original+added
        qids=np.asarray([r['qid'] for r in rows],dtype=object)
        tids=np.asarray([r['tid'] for r in rows],dtype=object)
        probs=np.asarray([r['probability'] for r in rows])
        blocking=candidate_report(truth,qids,tids)
        for final_threshold in np.arange(0.50,0.996,0.01):
            pred=predictions(qids,tids,probs,final_threshold,False)
            metric=evaluate(truth,pred)['macro_f0_5']
            trials.append({'anchor_threshold':anchor_threshold,'final_threshold':round(float(final_threshold),3),
                           'macro_f0_5':metric,'candidate_oracle':blocking['oracle_macro_f0_5'],
                           'expanded_pairs':len(added)})
    best=max(trials,key=lambda x:(x['macro_f0_5'],x['final_threshold']))
    save_json(run/'expansion_report.json',{'best':best,'trials':trials})
    log(json.dumps(best,indent=2))


if __name__=='__main__':
    main()
