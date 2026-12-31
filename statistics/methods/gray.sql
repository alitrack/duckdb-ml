-- Load the local ml build with ml_gray_test before reading this file.
CREATE OR REPLACE TEMP MACRO ml_stat_gray_test(durations,statuses,arms) AS TABLE
WITH inputs AS (SELECT statuses::DOUBLE[] AS codes),
results AS (
 SELECT unnest(ml_gray_test(to_json(struct_pack("time":=durations::DOUBLE[],
 event:=CASE WHEN len(list_filter(codes,lambda v:v IS NULL OR NOT isfinite(v) OR v<0 OR v<>floor(v) OR v>2147483647))>0
 THEN error('gray_test: invalid event code') ELSE codes::INTEGER[] END,
 "group":=arms::VARCHAR[]))::VARCHAR)::JSON::STRUCT(cause INTEGER,status VARCHAR,statistic DOUBLE,df INTEGER,p_value DOUBLE)[]) AS r FROM inputs
)
SELECT r.* FROM results ORDER BY r.cause;
