"""Disk-backed rare-token candidate generation, followed by lexical top-k filtering.

All S2/S3 records are scanned. Ground-truth labels are never used in retrieval.
Only the final, post-filter candidates are sent to the matching model.
"""
import time
from pathlib import Path
from .common import ROOT, database, log, sql_path


def token_frequencies(con, split):
    output = ROOT / 'cache' / f'{split}_reference_token_frequency.parquet'
    if output.exists():
        return output
    ref = ROOT / 'data' / f'{split}_source1.parquet'
    log(f'Building {split} canonical token frequencies')
    parts = []
    for field in ('name', 'address'):
        parts.append(f"""SELECT country, '{field}' AS field, token, count(*)::INTEGER AS df
            FROM (SELECT country, unnest(list_distinct(string_split({field}, ' '))) AS token
                  FROM read_parquet({sql_path(ref)}))
            WHERE length(token) >= 2
            GROUP BY country, token""")
    partial = output.with_suffix('.partial.parquet')
    con.execute(f"COPY ({' UNION ALL '.join(parts)}) TO {sql_path(partial)} (FORMAT PARQUET, COMPRESSION ZSTD)")
    partial.replace(output)
    return output


def make_candidates(query_path, output, split='train', top_k=60, max_df=3000, token_count=4, strategy='v1'):
    if strategy not in ('v1', 'v2', 'v3', 'v4'):
        raise ValueError(f'Unknown retrieval strategy: {strategy}')
    output = Path(output)
    if output.exists():
        log(f'Reusing candidates: {output}')
        return
    start = time.perf_counter()
    con = database()
    frequencies = token_frequencies(con, split)
    con.execute(f'CREATE TABLE queries AS SELECT * FROM read_parquet({sql_path(query_path)})')
    parts = []
    for field in ('name', 'address'):
        parts.append(f"""SELECT q.id AS qid, q.country, '{field}' AS field, tok AS token, f.df,
                    1.0 / ln(2 + f.df) AS weight
            FROM (SELECT id, country, unnest(list_distinct(string_split({field}, ' '))) AS tok FROM queries) q
            JOIN read_parquet({sql_path(frequencies)}) f
              ON q.country=f.country AND q.tok=f.token AND f.field='{field}'
            WHERE f.df <= {int(max_df)} AND length(tok)>=2
            QUALIFY row_number() OVER (PARTITION BY q.id ORDER BY f.df, tok) <= {int(token_count)}""")
    con.execute('CREATE TABLE qkeys AS ' + ' UNION ALL '.join(parts))
    con.execute('CREATE TABLE hits (qid VARCHAR, tid VARCHAR, ns FLOAT, ads FLOAT, nh INTEGER, ah INTEGER)')
    query_count = con.execute('SELECT count(*) FROM queries').fetchone()[0]
    for source in (2, 3):
        target = ROOT / 'data' / f'{split}_source{source}.parquet'
        for field in ('name', 'address'):
            log(f'Retrieval: {query_count:,} queries against full {split} S{source}, {field}')
            name = field == 'name'
            # Bound each complementary view before joining long text or computing
            # string similarities. No model predictions or labels enter this step.
            prefilter = '' if strategy == 'v1' else '''
                QUALIFY row_number() OVER (
                    PARTITION BY k.qid ORDER BY sum(k.weight) DESC, count(*) DESC, t.id
                ) <= 128'''
            con.execute(f"""INSERT INTO hits
                SELECT k.qid, t.id,
                    {'sum(k.weight)' if name else '0'}, {'0' if name else 'sum(k.weight)'},
                    {'count(*)' if name else '0'}, {'0' if name else 'count(*)'}
                FROM (SELECT id, country, unnest(list_distinct(string_split({field}, ' '))) AS token
                      FROM read_parquet({sql_path(target)})) t
                JOIN qkeys k ON t.country=k.country AND t.token=k.token AND k.field='{field}'
                GROUP BY k.qid, t.id {prefilter}""")
    if strategy in ('v3','v4'):
        # Exact whole-name rescue is independent of per-token frequency caps.
        # These are normalization rules, not an external business dictionary.
        suffixes="'inc','incorporated','llc','llp','pllc','ltd','limited','private','pvt','co','corp','corporation','company','com'"
        signature=f"array_to_string(list_sort(list_filter(string_split(name,' '), x -> x NOT IN ({suffixes}))), '')"
        con.execute(f'CREATE TABLE name_keys AS SELECT id,country,{signature} AS signature FROM queries')
        for source in (2,3):
            target=ROOT/'data'/f'{split}_source{source}.parquet'
            log(f'Retrieval: exact normalized whole-name rescue, S{source}')
            con.execute(f"""INSERT INTO hits
                SELECT q.id,t.id,0,0,0,0
                FROM name_keys q JOIN (
                    SELECT id,country,{signature} AS signature
                    FROM read_parquet({sql_path(target)})
                ) t ON q.country=t.country AND q.signature=t.signature
                WHERE length(q.signature)>=4""")
    if strategy == 'v4':
        # Sixteen two-hash MinHash bands over compact-name trigrams recover
        # misspellings and joined/split words without an external vocabulary.
        # A pair needs one matching two-value band; the lexical ranker still decides
        # whether it belongs in the model candidate set.
        suffixes="'inc','incorporated','llc','llp','pllc','ltd','limited','private','pvt','co','corp','corporation','company','com'"
        compact=f"array_to_string(list_filter(string_split(name,' '), x -> x NOT IN ({suffixes})), '')"
        def char_keys(relation):
            return f"""SELECT id,country,band, hash(
                list_min(list_transform(
                    range(1, greatest(length(compact)-1, 2)),
                    i -> hash(substr(compact,i,3) || ':' || (band*2)::VARCHAR)
                ))::VARCHAR || ':' ||
                list_min(list_transform(
                    range(1, greatest(length(compact)-1, 2)),
                    i -> hash(substr(compact,i,3) || ':' || (band*2+1)::VARCHAR)
                ))::VARCHAR) AS char_key
              FROM (SELECT *, {compact} compact FROM {relation})
              CROSS JOIN range(0,16) bands(band)
              WHERE length(compact)>=3"""
        con.execute('CREATE TABLE qchars AS '+char_keys('queries'))
        for source in (2,3):
            target=ROOT/'data'/f'{split}_source{source}.parquet'
            relation=f'read_parquet({sql_path(target)})'
            log(f'Retrieval: compact-name character MinHash, S{source}')
            con.execute(f"""INSERT INTO hits
                SELECT q.id,t.id,0,0,count(*)::INTEGER,0
                FROM qchars q JOIN ({char_keys(relation)}) t
                  ON q.country=t.country AND q.band=t.band AND q.char_key=t.char_key
                GROUP BY q.id,t.id
                QUALIFY row_number() OVER (
                    PARTITION BY q.id ORDER BY count(*) DESC,t.id
                ) <= 128""")
    log('Aggregating candidate evidence')
    con.execute('CREATE TABLE merged AS SELECT qid, tid, sum(ns)::FLOAT ns, sum(ads)::FLOAT ads, sum(nh)::INTEGER nh, sum(ah)::INTEGER ah FROM hits GROUP BY qid, tid')
    raw_count = con.execute('SELECT count(*) FROM merged').fetchone()[0]
    con.execute('DROP TABLE hits')
    # Only bring records actually retrieved into the join with query text.
    paths = [sql_path(ROOT / 'data' / f'{split}_source{s}.parquet') for s in (2, 3)]
    con.execute(f"""CREATE TABLE targets AS SELECT t.* FROM read_parquet([{','.join(paths)}]) t
        SEMI JOIN (SELECT DISTINCT tid FROM merged) m ON t.id=m.tid""")
    # Fast deterministic lexical filtering; scores/labels from the ML model are not used here.
    # Ranking by a mix of name and address retains complementary evidence.
    candidate_sql = f"""WITH compared AS (
        SELECT m.*, q.country, q.name qname, q.address qaddress,
               t.name tname, t.address taddress, t.source,
               jaro_winkler_similarity(q.name, t.name) AS name_jw,
               CASE WHEN t.address='' THEN 0 ELSE jaro_winkler_similarity(q.address,t.address) END AS address_jw
        FROM merged m JOIN queries q ON m.qid=q.id JOIN targets t ON m.tid=t.id
    ), ranked AS (
        SELECT *,
          greatest(name_jw, address_jw)*0.50 + least(name_jw,address_jw)*0.35
          + least(ns+ads, 4)*0.025 + CASE WHEN nh>0 AND ah>0 THEN 0.05 ELSE 0 END AS retrieval_score
        FROM compared
    ) SELECT * EXCLUDE (name_jw,address_jw) FROM ranked
      QUALIFY row_number() OVER (PARTITION BY qid ORDER BY retrieval_score DESC, tid) <= {int(top_k)}"""
    if strategy in ('v2','v3','v4'):
        per_view = max(1, int(top_k) // 3)
        combined_slots = max(1, int(top_k) - 2 * per_view)
        candidate_sql = f"""WITH qtext AS (
            SELECT *, array_to_string(list_sort(string_split(name,' ')), ' ') sorted_name,
                      array_to_string(list_sort(string_split(address,' ')), ' ') sorted_address
            FROM queries
        ), ttext AS (
            SELECT *, array_to_string(list_sort(string_split(name,' ')), ' ') sorted_name,
                      array_to_string(list_sort(string_split(address,' ')), ' ') sorted_address
            FROM targets
        ), compared AS (
            SELECT m.*, q.country, q.name qname, q.address qaddress,
                   t.name tname, t.address taddress, t.source,
                   greatest(jaro_winkler_similarity(q.name,t.name),
                            jaro_winkler_similarity(q.sorted_name,t.sorted_name)) name_jw,
                   CASE WHEN q.address='' OR t.address='' THEN 0 ELSE
                     greatest(jaro_winkler_similarity(q.address,t.address),
                              jaro_winkler_similarity(q.sorted_address,t.sorted_address)) END address_jw
            FROM merged m JOIN qtext q ON m.qid=q.id JOIN ttext t ON m.tid=t.id
        ), scored AS (
            SELECT *, greatest(name_jw,address_jw)*0.70 + least(name_jw,address_jw)*0.30
              + least(ns+ads,4)*0.01 AS retrieval_score
            FROM compared
        ), ranked AS (
            SELECT *,
              row_number() OVER (PARTITION BY qid ORDER BY name_jw+address_jw*0.03 DESC, ns DESC, tid) nr,
              row_number() OVER (PARTITION BY qid ORDER BY address_jw+name_jw*0.03 DESC, ads DESC, tid) ar,
              row_number() OVER (PARTITION BY qid ORDER BY name_jw+address_jw DESC, ns+ads DESC, tid) cr
            FROM scored
        ) SELECT * EXCLUDE(name_jw,address_jw,nr,ar,cr) FROM ranked
          WHERE nr<={per_view} OR ar<={per_view} OR cr<={combined_slots}"""
    partial = output.with_suffix('.partial.parquet')
    con.execute(f'COPY ({candidate_sql}) TO {sql_path(partial)} (FORMAT PARQUET, COMPRESSION ZSTD)')
    partial.replace(output)
    count = con.execute(f'SELECT count(*) FROM read_parquet({sql_path(output)})').fetchone()[0]
    log(f'Retrieval complete: {raw_count:,} preliminary -> {count:,} final pairs; {time.perf_counter()-start:.1f}s')
    from .common import save_json
    save_json(output.with_suffix('.retrieval.json'), {
        'queries': query_count, 'preliminary_pairs': raw_count, 'model_candidate_pairs': count,
        'seconds': time.perf_counter()-start, 'top_k': top_k,
        'max_reference_token_frequency': max_df, 'query_tokens_per_field': token_count,
        'pool': f'ALL {split} S2 and S3 records',
        'strategy': strategy,
    })
    con.close()
