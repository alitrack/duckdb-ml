CREATE OR REPLACE TEMP MACRO ml_stat_cox_ph_long(test_rows,event_rows) AS TABLE
WITH data AS (SELECT test_rows AS stats,unnest(event_rows) AS e),
expanded AS (SELECT *,generate_subscripts(e.raw,1) AS j FROM data)
SELECT e.row_id AS row_id,stats[j].covariate AS covariate,e.time AS "time",e.time_raw AS time_raw,
 e.raw[j] AS residual_raw,e.scaled[j] AS residual_scaled,stats[j].p AS covp,stats[-1].p AS global_p
FROM expanded ORDER BY covariate,time_raw,row_id;
