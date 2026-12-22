#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

export PYTHONPATH="$PWD/src"
export PYTHONIOENCODING=utf-8

python -m unittest discover -s tests -v

memory_gb=$(awk '/MemTotal/ {printf "%d", $2/1024/1024}' /proc/meminfo)
if (( memory_gb >= 160 )); then
  workers=5
  worker_memory=26GB
  worker_threads=8
  batch_size=40000
elif (( memory_gb >= 110 )); then
  workers=4
  worker_memory=22GB
  worker_threads=7
  batch_size=40000
elif (( memory_gb >= 55 )); then
  workers=2
  worker_memory=14GB
  worker_threads=6
  batch_size=30000
else
  workers=1
  worker_memory=10GB
  worker_threads=6
  batch_size=20000
fi

echo "Detected ${memory_gb} GiB RAM: ${workers} workers, batch ${batch_size}, ${worker_threads} threads/worker"

nohup python scripts/launch_cloud_inference.py \
  --run model_v6_l63 \
  --batch-size "$batch_size" \
  --workers "$workers" \
  --memory-per-worker "$worker_memory" \
  --threads-per-worker "$worker_threads" \
  > cloud_launcher.log 2>&1 &

echo "launcher pid: $!"
echo "monitor with: tail -f cloud_launcher.log"
echo "worker logs: tail -f runs/model_v6_l63/cloud_logs/worker_*.log"
