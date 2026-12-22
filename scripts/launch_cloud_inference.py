"""Launch disjoint inference workers on one large SageMaker CPU instance."""
import argparse
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',default='model_v6_l63')
    parser.add_argument('--batch-size',type=int,default=40000)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--memory-per-worker',default='22GB')
    parser.add_argument('--threads-per-worker',type=int,default=7)
    args=parser.parse_args()
    source=ROOT/'data'/'test_source1.parquet'
    total=math.ceil(pq.ParquetFile(source).metadata.num_rows/args.batch_size)
    logs=ROOT/'runs'/args.run/'cloud_logs'
    logs.mkdir(parents=True,exist_ok=True)
    processes=[]
    for worker in range(args.workers):
        start=math.floor(total*worker/args.workers)
        end=math.floor(total*(worker+1)/args.workers)
        env=os.environ.copy()
        env['PYTHONPATH']=str(ROOT/'src')
        env['PYTHONIOENCODING']='utf-8'
        env['ER_DUCKDB_MEMORY']=args.memory_per_worker
        env['ER_DUCKDB_THREADS']=str(args.threads_per_worker)
        env['ER_MODEL_THREADS']=str(args.threads_per_worker)
        env['ER_DUCKDB_TEMP']=str(ROOT/'cache'/f'duckdb_tmp_cloud_{worker}')
        command=[sys.executable,'-m','er.predict','--run',args.run,
                 '--batch-size',str(args.batch_size),'--start-batch',str(start),
                 '--end-batch',str(end),'--no-assemble']
        log_path=logs/f'worker_{worker}.log'
        stream=log_path.open('a',encoding='utf-8')
        print(f'worker {worker}: batches [{start},{end}), log={log_path}',flush=True)
        processes.append((worker,subprocess.Popen(command,cwd=ROOT,env=env,
                           stdout=stream,stderr=subprocess.STDOUT),stream))
        time.sleep(3)
    failed=[]
    for worker,process,stream in processes:
        code=process.wait()
        stream.close()
        print(f'worker {worker} exited {code}',flush=True)
        if code:
            failed.append(worker)
    if failed:
        raise SystemExit(f'Workers failed: {failed}; inspect cloud_logs before retrying')
    print('All workers completed. Starting strict final assembly.',flush=True)
    env=os.environ.copy()
    env['PYTHONPATH']=str(ROOT/'src')
    env['ER_DUCKDB_MEMORY']=args.memory_per_worker
    env['ER_DUCKDB_THREADS']=str(args.threads_per_worker)
    env['ER_MODEL_THREADS']=str(args.threads_per_worker)
    subprocess.run([sys.executable,'-m','er.predict','--run',args.run,
                    '--batch-size',str(args.batch_size),'--assemble-only'],
                   cwd=ROOT,env=env,check=True)


if __name__=='__main__':
    main()
