"""Tune group-aware decisions on development entities without refitting the model."""
import argparse,json
from collections import defaultdict
import numpy as np
import pyarrow.parquet as pq
from .common import ROOT,log,save_json
from .metrics import evaluate


def predict_grouped(rows,link_threshold,activation_threshold):
    result={}
    for qid,items in rows.items():
        if items and items[0][0] >= activation_threshold:
            result[qid]={tid for probability,tid in items if probability>=link_threshold}
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',default='model_v5_100k')
    args=parser.parse_args()
    run=ROOT/'runs'/args.run
    truth_all={k:set(v) for k,v in json.loads((run/'truth.json').read_text()).items()}
    queries=pq.read_table(run/'queries.parquet',columns=['id','partition','country']).to_pylist()
    dev={r['id'] for r in queries if r['partition']=='dev'}
    countries={r['id']:r['country'] for r in queries}
    scored=pq.read_table(run/'scored_candidates.parquet').to_pylist()
    # Reproduce the selected target-uniqueness constraint before group decisions.
    best_target={}
    for row in scored:
        if row['qid'] not in dev:
            continue
        candidate=(float(row['probability']),row['qid'])
        if row['tid'] not in best_target or candidate>best_target[row['tid']][:2]:
            best_target[row['tid']]=(candidate[0],candidate[1],row['tid'])
    grouped=defaultdict(list)
    for probability,qid,tid in best_target.values():
        grouped[qid].append((probability,tid))
    for items in grouped.values():
        items.sort(reverse=True)
    report={'countries':{}}
    combined={}
    for country in sorted(set(countries[qid] for qid in dev)):
        local_truth={qid:truth_all[qid] for qid in dev if countries[qid]==country}
        local_rows={qid:grouped[qid] for qid in local_truth}
        # Coordinate search: link cutoff, entity activation cutoff, repeat.
        link=0.59; activation=0.59
        trials=[]
        for _ in range(2):
            for value in np.arange(0.35,0.901,0.01):
                if value>activation:
                    continue
                pred=predict_grouped(local_rows,float(value),activation)
                trials.append((evaluate(local_truth,pred)['macro_f0_5'],float(value),activation))
            _,link,activation=max(trials)
            activation_trials=[]
            for value in np.arange(link,0.991,0.01):
                pred=predict_grouped(local_rows,link,float(value))
                activation_trials.append((evaluate(local_truth,pred)['macro_f0_5'],link,float(value)))
            score,link,activation=max(activation_trials)
            trials.extend(activation_trials)
        pred=predict_grouped(local_rows,link,activation)
        score=evaluate(local_truth,pred)['macro_f0_5']
        report['countries'][country]={'link_threshold':round(link,4),
            'activation_threshold':round(activation,4),'macro_f0_5':score}
        combined.update(pred)
    report['combined_macro_f0_5']=evaluate({qid:truth_all[qid] for qid in dev},combined)['macro_f0_5']
    report['france_policy']='Use US thresholds: both use Latin-script business names; no labeled French records exist.'
    save_json(run/'decision_tuning.json',report)
    log(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
