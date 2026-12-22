#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage: bash scripts/run_sagemaker_shard.sh FIRST_BATCH LAST_BATCH" >&2
  echo "Batch numbers are the 1-based numbers printed in the inference log." >&2
  exit 2
fi

first_batch=$1
last_batch=$2
if (( first_batch < 1 || last_batch < first_batch || last_batch > 87 )); then
  echo "Invalid inclusive batch range ${first_batch}-${last_batch}; expected 1-87" >&2
  exit 2
fi

cd "$(dirname "$0")/.."

if [[ ! -d .venv ]]; then
  python3 -m venv .venv
fi
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

export PYTHONPATH="$PWD/src"
export PYTHONIOENCODING=utf-8
export ER_DUCKDB_MEMORY=2200MB
export ER_DUCKDB_THREADS=1
export ER_MODEL_THREADS=2
export ER_DUCKDB_TEMP="$PWD/cache/duckdb_tmp_shard_${first_batch}_${last_batch}"

start_index=$((first_batch - 1))
end_index=$last_batch

python -m er.predict \
  --run model_v6_l63 \
  --batch-size 20000 \
  --start-batch "$start_index" \
  --end-batch "$end_index" \
  --no-assemble

archive="cloud_shard_batches_${first_batch}_${last_batch}.tar.gz"
files=()
for ((index=start_index; index<end_index; index++)); do
  folder=$(printf 'runs/model_v6_l63/test_batches/%05d' "$index")
  files+=("$folder/accepted.parquet" "$folder/candidate_pairs.tsv" "$folder/complete.json")
done
tar -czf "$archive" "${files[@]}"

echo "Shard complete: $archive"
if [[ -n "${BUCKET:-}" ]]; then
  aws s3 cp "$archive" "s3://${BUCKET}/results/${archive}"
  echo "Uploaded to s3://${BUCKET}/results/${archive}"
else
  echo "BUCKET is not set; download the archive from JupyterLab or upload it manually."
fi
