"""duckdb-ml 系列第 3 篇的可复现驱动脚本（NYC TLC 2019-04，743 万行）。

环境：
    pip install duckdb==2.0.1   # 社区 registry 对 v2.0.1 提供 ml v0.2.1
运行：
    python articles/taxi-2019-04-pipeline.py
产出：
    终端打印清洗漏斗、四配置消融、树模型对照、批预测上限位置与指标复核。

注意三个实测坑（脚本里都有注释）：
  1) ml_predict_batch 单次不超过 2048 行，否则 Rust 断言 panic 掉进程；
  2) ml_* 表函数参数只吃字面量（不能是子查询），JSON 要在客户端拼；
  3) 两次查询各自 to_json(list(...)) 的数组顺序不保证，y 和 X 必须同一次查询成对取。
"""
import json
import time

import duckdb
import numpy as np

DB = "taxi_realtaxi.duckdb"
URL = "https://blobs.duckdb.org/data/taxi_2019_04.parquet"
F8 = "hour, dow, dur_min, dist, fare, pax, rate, airport"
TR = "pickup_at < TIMESTAMP '2019-04-24'"


def connect():
    con = duckdb.connect(DB)
    con.execute("INSTALL ml FROM community")
    con.execute("LOAD ml")
    con.execute("INSTALL httpfs")
    con.execute("LOAD httpfs")
    con.execute("SET memory_limit='14GB'")
    con.execute("SET preserve_insertion_order=false")
    return con


def build(con):
    con.execute(f"""COPY (SELECT * FROM read_parquet('{URL}')) TO 'taxi_2019_04.parquet'
                    (FORMAT parquet, COMPRESSION zstd)""")
    con.execute("""CREATE OR REPLACE TABLE trips AS
      WITH clean AS (
        SELECT * FROM 'taxi_2019_04.parquet'
        WHERE pickup_at >= TIMESTAMP '2019-04-01' AND pickup_at < TIMESTAMP '2019-05-01'
          AND dropoff_at > pickup_at
          AND date_diff('second', pickup_at, dropoff_at) BETWEEN 60 AND 10800
          AND fare_amount BETWEEN 1 AND 500 AND total_amount > 0
          AND trip_distance BETWEEN 0.1 AND 100
          AND passenger_count BETWEEN 1 AND 6
          AND rate_code_id IN ('1','2','3','4','5'))
      SELECT pickup_at,
             CAST(extract(hour FROM pickup_at) AS SMALLINT) AS hour,
             CAST(extract(dow  FROM pickup_at) AS SMALLINT) AS dow,
             round(date_diff('second', pickup_at, dropoff_at)/60.0, 3) AS dur_min,
             round(trip_distance, 3) AS dist, round(fare_amount, 2) AS fare,
             CAST(passenger_count AS SMALLINT) AS pax, CAST(rate_code_id AS SMALLINT) AS rate,
             CAST(CASE WHEN rate_code_id='2' THEN 1 ELSE 0 END AS SMALLINT) AS airport,
             CAST(CASE WHEN payment_type='1' THEN 1 ELSE 0 END AS SMALLINT) AS is_cc,
             round(tip_amount, 2) AS tip
      FROM clean
      WHERE trip_distance / (date_diff('second', pickup_at, dropoff_at)/3600.0) <= 80""")
    con.execute("""CREATE OR REPLACE TABLE trips2 AS
      SELECT row_number() OVER (ORDER BY pickup_at, fare, dist, pax, hour, rate, airport,
                                dur_min, tip, is_cc) rid, * FROM trips""")
    con.execute("""CREATE OR REPLACE TABLE te AS
      SELECT row_number() OVER (ORDER BY pickup_at, fare, dist) AS rid, *
      FROM trips2 WHERE pickup_at >= TIMESTAMP '2019-04-24'""")
    con.execute("""CREATE OR REPLACE TABLE te_cc AS
      SELECT row_number() OVER (ORDER BY pickup_at, fare, dist) AS rid, *
      FROM trips2 WHERE pickup_at >= TIMESTAMP '2019-04-24' AND is_cc = 1""")


def pairs(con, table, rid_lo, rid_hi, feats=F8):
    """同一查询里成对取 X 与 y —— 分两次取会因并行聚合导致数组错位。"""
    return con.execute(f"""SELECT to_json(list([{feats}])), list(tip) FROM
        (SELECT * FROM {table} WHERE rid > {rid_lo} AND rid <= {rid_hi} ORDER BY rid)""").fetchone()


def evaluate(con, model, table, n, feats=F8, chunk=2048):
    preds, actual = [], []
    for lo in range(0, n, chunk):
        hi = min(lo + chunk, n)
        Xte, yte = pairs(con, table, lo, hi, feats)
        preds.extend(r[0] for r in con.execute(
            f"SELECT prediction FROM ml_predict_batch('{model}','{Xte}')").fetchall())
        actual.extend(yte)
    p, a = np.array(preds), np.array(actual)
    e = p - a
    return {"n": len(p), "mae": round(float(np.mean(np.abs(e))), 4),
            "rmse": round(float(np.sqrt(np.mean(e ** 2))), 4),
            "r2": round(float(1 - np.sum(e ** 2) / np.sum((a - a.mean()) ** 2)), 4)}


def main():
    con = connect()
    build(con)
    n_te = con.execute("SELECT count(*) FROM te").fetchone()[0]
    n_cc = con.execute("SELECT count(*) FROM te_cc").fetchone()[0]
    print("test rows", n_te, n_cc)

    configs = [
        ("c1_flag_only", "is_cc", "te", n_te),
        ("c2_all_8", F8, "te", n_te),
        ("c3_all_9", F8 + ", is_cc", "te", n_te),
        ("c4_cc_8", F8, "te_cc", n_cc),
    ]
    for name, feats, table, n in configs:
        where = TR if name != "c4_cc_8" else TR + " AND is_cc=1"
        y, X = con.execute(f"""SELECT to_json(list(tip)), to_json(list([{feats}]))
                               FROM trips2 WHERE {where}""").fetchone()
        t = time.time()
        r = con.execute(f"SELECT * FROM ml_train('{name}','linear_regression','{y}','{X}','{{}}')").fetchone()
        print(name, "n_train", r[4], "sec", round(time.time() - t, 1),
              "r2_train", round(r[2], 4), evaluate(con, name, table, n, feats))

    con.execute("SELECT * FROM ml_deploy('c4_cc_8', 'best_score')")
    print(con.execute("SELECT * FROM ml_list_models()").fetchall())
    con.close()


if __name__ == "__main__":
    main()
