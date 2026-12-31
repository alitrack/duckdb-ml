CREATE TEMP TABLE pred AS FROM ml_stat_apply_design((SELECT dictionary FROM saved),['x','g','h'],
 [[1,3,1],[NULL,1,5],[0,2,4],[-1,3,4]]);
CREATE TEMP TABLE scores AS FROM ml_stat_score_cox((SELECT model FROM saved),(SELECT columns FROM pred),
 (SELECT features FROM pred),[1,8,15,22,29]);
SELECT IF(row_ids=[1,3,4] AND excluded_ids=[2] AND len(columns)=17
 AND features[2]=list_resize([]::DOUBLE[],17,0.0)
 AND NOT EXISTS (FROM duckdb_extensions() WHERE extension_name='ml' AND loaded),
 'Replay OK',error('dictionary mismatch')) FROM pred;
-- Efron survival::survfit at t=15. Row IDs from score_cox index the retained matrix.
WITH expected(id,s) AS (VALUES (1,.597398319501790787),(3,.609760958089154981),(4,.507682784185901514)),
 actual AS (SELECT row_ids[row_id] AS id,survival FROM scores CROSS JOIN pred WHERE t=15)
SELECT IF(count(*)=3 AND countif(abs(survival-s)<1e-9)=3 AND (SELECT count(*) FROM scores)=15,
 'Survival OK',error('survival mismatch')) FROM actual FULL JOIN expected USING(id);
