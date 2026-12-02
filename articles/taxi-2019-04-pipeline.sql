-- =====================================================================
-- duckdb-ml 系列第 3 篇：真实数据端到端（NYC TLC 2019-04，743 万行）
-- 环境：DuckDB 2.0.1 + ml v0.2.1（INSTALL ml FROM community）
-- 运行：duckdb taxi.db < articles/taxi-2019-04-pipeline.sql
-- 说明：ml_* 表函数的参数只吃字面量，所以第 5 步的 JSON 必须在客户端拼好
--       再作为字符串传进来；下面第 5 步用 SQL 演示产物形态，实际执行见
--       articles/taxi-2019-04-pipeline.py（分块 + 拼 JSON）。
-- =====================================================================

-- 1) 从 URL 直读并落地（127 MB → 101 MB，约 11 秒）
INSTALL httpfs;
LOAD httpfs;
COPY (SELECT * FROM read_parquet('https://blobs.duckdb.org/data/taxi_2019_04.parquet'))
  TO 'taxi_2019_04.parquet' (FORMAT parquet, COMPRESSION zstd);

-- 2) 清洗 + 特征工程（漏斗：7,433,139 → 7,187,635，保留 96.70%）
CREATE OR REPLACE TABLE trips AS
WITH clean AS (
  SELECT * FROM 'taxi_2019_04.parquet'
  WHERE pickup_at >= TIMESTAMP '2019-04-01' AND pickup_at < TIMESTAMP '2019-05-01'
    AND dropoff_at > pickup_at
    AND date_diff('second', pickup_at, dropoff_at) BETWEEN 60 AND 10800
    AND fare_amount BETWEEN 1 AND 500 AND total_amount > 0
    AND trip_distance BETWEEN 0.1 AND 100
    AND passenger_count BETWEEN 1 AND 6
    AND rate_code_id IN ('1','2','3','4','5')
)
SELECT pickup_at,
       CAST(extract(hour FROM pickup_at) AS SMALLINT) AS hour,
       CAST(extract(dow  FROM pickup_at) AS SMALLINT) AS dow,
       round(date_diff('second', pickup_at, dropoff_at)/60.0, 3) AS dur_min,
       round(trip_distance, 3) AS dist,
       round(fare_amount, 2)   AS fare,
       CAST(passenger_count AS SMALLINT) AS pax,
       CAST(rate_code_id AS SMALLINT)    AS rate,
       CAST(CASE WHEN rate_code_id = '2' THEN 1 ELSE 0 END AS SMALLINT) AS airport,
       CAST(CASE WHEN payment_type = '1' THEN 1 ELSE 0 END AS SMALLINT) AS is_cc,
       round(tip_amount, 2) AS tip
FROM clean
WHERE trip_distance / (date_diff('second', pickup_at, dropoff_at)/3600.0) <= 80;

-- 3) 确定性主键：抽样/时间切分都靠它（ORDER BY hash(rid) 可复现；
--    不要用多列 hash，列值有重复时顺序不唯一）
CREATE OR REPLACE TABLE trips2 AS
SELECT row_number() OVER (
         ORDER BY pickup_at, fare, dist, pax, hour, rate, airport, dur_min, tip, is_cc
       ) AS rid, *
FROM trips;

-- 4) 时间切分
CREATE OR REPLACE TABLE te AS
SELECT row_number() OVER (ORDER BY pickup_at, fare, dist) AS rid, *
FROM trips2 WHERE pickup_at >= TIMESTAMP '2019-04-24';
CREATE OR REPLACE TABLE te_cc AS
SELECT row_number() OVER (ORDER BY pickup_at, fare, dist) AS rid, *
FROM trips2 WHERE pickup_at >= TIMESTAMP '2019-04-24' AND is_cc = 1;

-- 5) 训练（全量、不抽样）。参数只能是字面量：先拼 JSON，再传字符串。
SET memory_limit = '14GB';           -- 553 万行 X 约 280 MB JSON，默认 3 GB 会 OOM
SET preserve_insertion_order = false;
SELECT * FROM ml_train('tip_cc_lin', 'linear_regression',
  '<y_json：SELECT to_json(list(tip)) …>',
  '<x_json：SELECT to_json(list([hour,dow,dur_min,dist,fare,pax,rate,airport])) …>',
  '{}');
-- 返回：model_name | algorithm | r_squared | mse | n_samples | n_features
-- 参考值：4,010,354 行 · 训练 R² 0.5599

-- 6) 部署
SELECT * FROM ml_deploy('tip_cc_lin', 'best_score');
SELECT * FROM ml_list_models();

-- 7) 打分（⛔ 单次上限 2048 行：2049 行会 panic 掉整个进程）
--    客户端按 rid 切 2048 行一块，循环调用：
SELECT prediction FROM ml_predict_batch('tip_cc_lin', '<2048 行的 x_json>');

-- 8) 指标复核（actual / predicted 两个 JSON 数组）
SELECT ml_metrics('<actual_json>', '<predicted_json>', 'regression');
