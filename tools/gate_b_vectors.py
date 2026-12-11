"""Measure a bounded legacy conversion and cosine index inside a rollback-only transaction."""
from src.pg_config import open_database, connection_parameters
import json
import numpy as np


def trial(conn, table):
    if table not in {"fg_frames", "fg_observations"}:
        raise ValueError(table)
    model = "openclip-vit-b-32-laion2b"
    rows = conn.execute(f"""SELECT ctid::text AS tid, semantic_vec FROM {table}
        WHERE embedding_512 IS NULL AND semantic_model=%s AND octet_length(semantic_vec)=2048
        ORDER BY video_id, timestamp_seconds LIMIT 500 FOR UPDATE SKIP LOCKED""", (model,)).fetchall()
    count = 0
    for row in rows:
        vec = np.frombuffer(row["semantic_vec"], dtype="<f4")
        if np.isfinite(vec).all() and np.linalg.norm(vec) > 0:
            count += conn.execute(f"""UPDATE {table} SET embedding_512=%s
                WHERE ctid=%s::tid AND embedding_512 IS NULL""", (vec,row["tid"])).rowcount
    sample = conn.execute(f"""SELECT embedding_512, camera_id FROM {table}
        WHERE embedding_512 IS NOT NULL AND semantic_model=%s ORDER BY video_id, timestamp_seconds LIMIT 1""",
        (model,)).fetchone()
    if not sample:
        return dict(updated=count)
    query = f"""SELECT ctid::text AS tid, embedding_512 <=> %s AS distance FROM {table}
        WHERE camera_id=%s AND semantic_model=%s AND embedding_512 IS NOT NULL
        ORDER BY distance LIMIT 5"""
    args = (sample["embedding_512"], sample["camera_id"], model)
    result = dict(updated=count)
    for mode in ("exact","planner","forced"):
        conn.execute("SET LOCAL enable_seqscan = " + ("off" if mode=="forced" else "on"))
        conn.execute("SET LOCAL enable_indexscan = " + ("off" if mode=="exact" else "on"))
        # Keep exact scope, prevent the camera B-tree from winning this diagnostic.
        statement = query.replace("camera_id=%s", "(camera_id || '')=%s") if mode=="forced" else query
        plan = conn.execute("EXPLAIN (ANALYZE,FORMAT JSON) "+statement,args).fetchone()["QUERY PLAN"][0]
        result[mode] = dict(ms=plan["Execution Time"], cosine_index="_cosine" in json.dumps(plan),
                            distances=[r["distance"] for r in conn.execute(statement,args)])
    conn.execute("SET LOCAL enable_seqscan = on")
    return result


if __name__ == "__main__":
    cfg = connection_parameters()
    if (cfg["host"], cfg["dbname"], cfg["user"]) != ("127.0.0.1","gateb","gateb"):
        raise SystemExit("Disposable local gateb only")
    with open_database() as conn:
        try:
            print(json.dumps({t:trial(conn,t) for t in ("fg_frames","fg_observations")},indent=2))
        finally:
            conn.rollback()
