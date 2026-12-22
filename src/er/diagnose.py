import argparse
import json
from .common import ROOT,database,sql_path,save_json,log


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',default='baseline_v1')
    args=parser.parse_args()
    run=ROOT/'runs'/args.run
    con=database()
    import pyarrow as pa
    truth=json.loads((run/'truth.json').read_text())
    links=[(sid,tid) for sid,ids in truth.items() for tid in ids]
    con.register('truth_arrow',pa.table({'qid':[q for q,t in links],'tid':[t for q,t in links]}))
    con.execute('CREATE TABLE truth AS SELECT * FROM truth_arrow')
    con.execute(f'CREATE TABLE queries AS SELECT * FROM read_parquet({sql_path(run/"queries.parquet")})')
    con.execute(f'CREATE VIEW candidates AS SELECT qid,tid FROM read_parquet({sql_path(run/"candidates.parquet")})')
    targets=','.join(sql_path(ROOT/'data'/f'train_source{s}.parquet') for s in (2,3))
    rows=con.execute(f"""SELECT q.id,q.country,q.name,q.address,t.id,t.name,t.address
      FROM truth l JOIN queries q ON l.qid=q.id
      JOIN read_parquet([{targets}]) t ON l.tid=t.id
      ANTI JOIN candidates c ON l.qid=c.qid AND l.tid=c.tid
      WHERE q.partition='dev' ORDER BY q.id LIMIT 40""").fetchall()
    save_json(run/'retrieval_misses_dev.json',rows)
    for row in rows[:20]:
        log(json.dumps(row,ensure_ascii=False))


if __name__=='__main__':
    main()
