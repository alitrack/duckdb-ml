-- Load competing_cif.sql first. Supply absolute event risks at one common horizon.
CREATE OR REPLACE TEMP MACRO ml_stat__decision_rates(durations,statuses,probabilities,horizon,thresholds,target_code,estimator,strict_cut) AS TABLE
WITH args AS MATERIALIZED (
 SELECT durations::DOUBLE[] AS ds,statuses::DOUBLE[] AS es,probabilities::DOUBLE[] AS ps,
 horizon::DOUBLE AS tau,thresholds::DOUBLE[] AS grid,target_code::DOUBLE AS cause,
 estimator::VARCHAR AS method
), obs AS MATERIALIZED (
 SELECT generate_subscripts(ds,1) AS rid,unnest(ds) AS tm,unnest(es) AS code,unnest(ps) AS p,
        tau,cause,method,len(ds) AS total_n FROM args WHERE CASE
 WHEN ds IS NULL OR es IS NULL OR ps IS NULL OR len(ds)=0 OR len(ds)<>len(es) OR len(ds)<>len(ps)
 OR tau IS NULL OR NOT isfinite(tau) OR tau<0 OR tau>list_max(ds)
 OR grid IS NULL OR len(grid) NOT BETWEEN 1 AND 1000 OR grid<>list_sort(list_distinct(grid))
 OR len(list_filter(grid,lambda v:v<0 OR v>1 OR (NOT strict_cut AND v=1)))>0
 OR method IS NULL OR method NOT IN ('aj','complete_case')
 OR cause IS NULL OR cause<>floor(cause) OR cause NOT BETWEEN 1 AND 2147483647
 OR len(list_filter(ds,lambda v:v IS NULL OR NOT isfinite(v) OR v<0))>0
 OR len(list_filter(es,lambda v:v IS NULL OR v<>floor(v) OR v NOT BETWEEN 0 AND 2147483647))>0
 OR len(list_filter(ps,lambda v:v IS NULL OR v NOT BETWEEN 0 AND 1))>0
 THEN error('dca: invalid inputs')
 WHEN method='complete_case' AND len(list_filter(es,lambda v:v<>0 AND v<>cause))>0
 THEN error('dca: complete_case requires one cause')
 WHEN method='complete_case' AND list_max(ds)<=tau AND NOT list_contains(es,cause) THEN error('dca: no eligible subjects') ELSE true END
), kept AS MATERIALIZED (
 SELECT *,IF(tm<=tau AND code=cause,1,0) AS hit FROM obs
 WHERE method='aj' OR tm>tau OR code=cause
), grid_rows AS (
 SELECT generate_subscripts(grid,1) AS id,unnest(grid) AS pt FROM args
 UNION ALL SELECT 0,0.0  -- treat everyone, independent of the supplied grid
), members AS MATERIALIZED (
 SELECT id,rid,tm,hit,IF(method='complete_case' OR code=0,0,IF(code=cause,1,2)) AS e
 FROM kept JOIN grid_rows ON id=0 OR p>pt OR (NOT strict_cut AND p=pt)
), packed AS (
 SELECT list(tm ORDER BY id,rid) AS times_in,list(e ORDER BY id,rid) AS codes_in,
 list(id::VARCHAR ORDER BY id,rid) AS groups_in FROM members
), incidence AS (
 SELECT arm::BIGINT AS id,arg_max(cif,t) AS risk_at_t
 FROM ml_stat__cif_curve((SELECT times_in FROM packed),(SELECT codes_in FROM packed),(SELECT groups_in FROM packed),true)
 WHERE cause=1 AND t<=horizon::DOUBLE GROUP BY arm
), sizes AS (
 SELECT id,count(*) AS selected,max(tm) AS last_time,avg(hit) AS fraction FROM members GROUP BY id
), estimates AS MATERIALIZED (
 SELECT id,pt,coalesce(selected,0) AS selected,CASE WHEN method='complete_case' THEN fraction
 WHEN last_time>=tau THEN coalesce(risk_at_t,0) END AS incidence_rate
 FROM grid_rows LEFT JOIN sizes USING(id) LEFT JOIN incidence USING(id) CROSS JOIN args
), rates AS (
 SELECT tau,method,cause,len(ds) AS input_n,a.selected AS n,g.pt AS threshold,g.selected,g.incidence_rate,
 a.incidence_rate AS prevalence,
 IF(g.selected=0,0,g.selected/a.selected*g.incidence_rate) AS tp_rate,
 IF(g.selected=0,0,g.selected/a.selected*(1-g.incidence_rate)) AS fp_rate
 FROM estimates g CROSS JOIN estimates a CROSS JOIN args WHERE g.id>0 AND a.id=0
)
SELECT tau AS evaluation_time,method AS estimator_used,cause::INTEGER AS target,input_n,n,input_n-n AS excluded_n,
 threshold,selected,incidence_rate,prevalence,tp_rate,fp_rate FROM rates;

CREATE OR REPLACE TEMP MACRO ml_stat_survival_dca(durations,statuses,probabilities,horizon,thresholds, target_code := 1, estimator := 'aj') AS TABLE
SELECT * EXCLUDE(odds),tp_rate-fp_rate*odds AS model,
 prevalence-(1-prevalence)*odds AS treat_all,0::DOUBLE AS treat_none
FROM (SELECT *,threshold/(1-threshold) AS odds FROM ml_stat__decision_rates(
 durations,statuses,probabilities,horizon,thresholds,target_code,estimator,false)) ORDER BY threshold;
