import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[2]


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def sql_path(path):
    return "'" + str(Path(path).resolve()).replace("\\", "/").replace("'", "''") + "'"


def database():
    import duckdb
    memory_limit = os.environ.get('ER_DUCKDB_MEMORY', '4GB')
    thread_count = int(os.environ.get('ER_DUCKDB_THREADS', min(6, os.cpu_count() or 4)))
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{memory_limit}'")
    con.execute(f"SET threads={thread_count}")
    con.execute("SET preserve_insertion_order=false")
    temp = Path(os.environ.get('ER_DUCKDB_TEMP', ROOT / 'cache' / 'duckdb_tmp'))
    temp.mkdir(parents=True, exist_ok=True)
    con.execute(f"SET temp_directory={sql_path(temp)}")
    return con


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def normalized_sql(column):
    # Preserve letters/marks in every script; no ASCII-only deletion of Indian names.
    return f"trim(regexp_replace(lower(nfc_normalize(coalesce({column}, ''))), '[^\\p{{L}}\\p{{M}}\\p{{N}}]+', ' ', 'g'))"
