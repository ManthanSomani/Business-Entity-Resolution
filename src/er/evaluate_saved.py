"""One-shot evaluation of an already frozen model/decision on a saved partition."""
import argparse,json
from collections import defaultdict
import pyarrow.parquet as pq
from .common import ROOT,log,save_json
from .decision_tune import predict_grouped
from .metrics import evaluate
from .train import candidate_report


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    parser.add_argument('--partition',default='holdout')
    args=parser.parse_args()
    run=ROOT/'runs'/args.run
    queries=pq.read_table(run/'queries.parquet',columns=['id','partition','country']).to_pylist()
    selected={r['id'] for r in queries if r['partition']==args.partition}
    countries={r['id']:r['country'] for r in queries}
    truth_all={k:set(v) for k,v in json.loads((run/'truth.json').read_text()).items()}
    truth={qid:truth_all[qid] for qid in selected}
    scored=[r for r in pq.read_table(run/'scored_candidates.parquet').to_pylist() if r['qid'] in selected]
    decision=json.loads((run/'decision.json').read_text())
    tuning=json.loads((run/'decision_tuning.json').read_text())
    rules=tuning['countries']
    best_target={}
    for row in scored:
        value=(float(row['probability']),row['qid'],row['tid'])
        if row['tid'] not in best_target or value[:2]>best_target[row['tid']][:2]:
            best_target[row['tid']]=value
    grouped=defaultdict(list)
    for probability,qid,tid in best_target.values():
        grouped[qid].append((probability,tid))
    for items in grouped.values():
        items.sort(reverse=True)
    pred={}
    for country in sorted(set(countries[qid] for qid in selected)):
        rule=rules.get(country,rules.get('US',{'link_threshold':decision['threshold'],
                                               'activation_threshold':decision['threshold']}))
        local={qid:grouped[qid] for qid in selected if countries[qid]==country}
        pred.update(predict_grouped(local,rule['link_threshold'],rule['activation_threshold']))
    qids=[r['qid'] for r in scored]; tids=[r['tid'] for r in scored]
    report=evaluate(truth,pred)
    report['blocking']=candidate_report(truth,qids,tids)
    report['by_country']={}
    for country in sorted(set(countries[qid] for qid in selected)):
        local={qid:truth[qid] for qid in selected if countries[qid]==country}
        report['by_country'][country]=evaluate(local,{qid:pred.get(qid,set()) for qid in local})
    save_json(run/f'{args.partition}_frozen_evaluation.json',report)
    log(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
