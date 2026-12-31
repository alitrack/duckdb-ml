-- Load competing_cif.sql first. Supply absolute event risks at one common horizon.
CREATE OR REPLACE TEMP MACRO ml_stat_survival_calibration(durations,statuses,probabilities,horizon,
 bins := 10, binning := 'quantile', target_code := 1, estimator := 'aj') AS TABLE
WITH args AS MATERIALIZED (
 SELECT durations::DOUBLE[] AS ds,statuses::DOUBLE[] AS es,probabilities::DOUBLE[] AS ps,
 horizon::DOUBLE AS tau,bins::DOUBLE AS k,target_code::DOUBLE AS cause,
 binning::VARCHAR AS rule,estimator::VARCHAR AS method
), obs AS MATERIALIZED (
 SELECT generate_subscripts(ds,1) AS rid,unnest(ds) AS tm,unnest(es) AS code,unnest(ps) AS p,
        tau,k::BIGINT AS nb,cause,rule,method,len(ds) AS total_n FROM args WHERE CASE
 WHEN ds IS NULL OR es IS NULL OR ps IS NULL OR len(ds)=0 OR len(ds)<>len(es) OR len(ds)<>len(ps)
 OR tau IS NULL OR NOT isfinite(tau) OR tau<0 OR tau>list_max(ds)
 OR k IS NULL OR k<>floor(k) OR k NOT BETWEEN 1 AND 1000
 OR rule IS NULL OR rule NOT IN ('equal_width','quantile') OR method IS NULL OR method NOT IN ('aj','complete_case')
 OR cause IS NULL OR cause<>floor(cause) OR cause NOT BETWEEN 1 AND 2147483647
 OR len(list_filter(ds,lambda v:v IS NULL OR NOT isfinite(v) OR v<0))>0
 OR len(list_filter(es,lambda v:v IS NULL OR v<>floor(v) OR v NOT BETWEEN 0 AND 2147483647))>0
 OR len(list_filter(ps,lambda v:v IS NULL OR v NOT BETWEEN 0 AND 1))>0
 THEN error('calibration: invalid inputs')
 WHEN method='complete_case' AND len(list_filter(es,lambda v:v<>0 AND v<>cause))>0
 THEN error('calibration: complete_case requires one cause') ELSE true END
), kept AS MATERIALIZED (
 SELECT *,IF(tm<=tau AND code=cause,1,0) AS hit FROM obs
 WHERE method='aj' OR tm>tau OR code=cause
), ordered AS (
 SELECT list(p ORDER BY p) AS vals,first(nb) AS k,first(rule) AS rule FROM kept
), fractions AS (
 SELECT *,unnest(range(0,k+1)) AS idx FROM ordered
 WHERE CASE WHEN vals IS NULL THEN error('calibration: no eligible subjects') ELSE true END
), positions AS (
 SELECT *,IF(idx=k,1.0,idx*(1.0/k))*(len(vals)-1) AS pos FROM fractions
), cuts AS (
 SELECT list(DISTINCT IF(vals[floor(pos)::BIGINT+1]=vals[ceil(pos)::BIGINT+1],vals[floor(pos)::BIGINT+1],
   (1-(pos-floor(pos)))*vals[floor(pos)::BIGINT+1]+(pos-floor(pos))*vals[ceil(pos)::BIGINT+1])) AS qs,
   first(rule) AS rule,first(k) AS k FROM positions
), limits AS (
 SELECT CASE WHEN rule='quantile' AND len(qs)>=3 THEN list_sort(qs)
 ELSE list_transform(range(0,k+1),lambda i:IF(i=k,1.0,i*(1.0/k))) END AS edges,
 IF(rule='quantile' AND len(qs)>=3,'quantile','equal_width') AS used FROM cuts
), assigned AS MATERIALIZED (
 SELECT *,1+len(list_filter(edges[2:-2],lambda edge:p>edge)) AS bin FROM kept CROSS JOIN limits
), summary AS (
 SELECT bin,first(used) AS binning_used,first(method) AS estimator_used,first(tau) AS eval_time,
  first(cause)::INTEGER AS target,first(total_n) AS input_n,count(*) AS n,
  first(edges[bin]) AS lower_edge,first(edges[bin+1]) AS upper_edge,avg(p) AS mean_predicted,
  sum(hit)::BIGINT AS events,countif(tm<=tau AND code>0 AND code<>cause) AS competing,
  countif(tm<=tau AND code=0) AS censored,countif(tm>=tau) AS at_risk,
  max(tm) AS last_time,avg(hit) AS crude,stddev_samp(hit)/sqrt(count(*)) AS crude_se
 FROM assigned GROUP BY bin
), packed AS MATERIALIZED (
 SELECT list(tm ORDER BY rid) AS times_in,list(IF(method='complete_case' OR code=0,0,IF(code=cause,1,2)) ORDER BY rid) AS codes_in,
        list(bin::VARCHAR ORDER BY rid) AS groups_in FROM assigned
), observed AS (
 SELECT arm::BIGINT AS bin,arg_max(cif,t) AS estimate,arg_max(std_error,t) AS se
 FROM ml_stat__cif_variance((SELECT times_in FROM packed),(SELECT codes_in FROM packed),(SELECT groups_in FROM packed),true)
 WHERE cause=1 AND t<=horizon::DOUBLE GROUP BY arm
), results AS (
 SELECT s.* EXCLUDE(crude,crude_se),input_n-(sum(n) OVER ())::BIGINT AS excluded_n,
 CASE WHEN estimator_used='complete_case' THEN crude WHEN last_time>=eval_time THEN coalesce(estimate,0) END AS mean_observed,
 CASE WHEN estimator_used='complete_case' THEN crude_se WHEN last_time>=eval_time AND n>1 THEN coalesce(se,0) END AS se_observed
 FROM summary s LEFT JOIN observed USING(bin)
)
SELECT *,mean_observed-mean_predicted AS calibration_gap FROM results ORDER BY bin;
