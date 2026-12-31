-- Fixed predictions. Resample aligned subject tuples, never individual columns.
CREATE OR REPLACE TEMP MACRO ml_stat__risk_samples(durations,statuses,probabilities,horizon,reps,rng_seed,width_hint) AS TABLE
WITH input_arrays AS MATERIALIZED (
 SELECT durations::DOUBLE[] AS times0,statuses::DOUBLE[] AS outcomes0,probabilities::DOUBLE[] AS risks0
), aligned AS MATERIALIZED (
 SELECT * FROM input_arrays WHERE CASE WHEN len(times0)::DOUBLE*reps*width_hint>10000000 THEN error('bootstrap: more than 10000000 subject-grid draws')
 WHEN outcomes0 IS NULL OR risks0 IS NULL OR len(times0)<>len(outcomes0)
 OR len(times0)<>len(risks0) THEN error('bootstrap: unequal input lengths') ELSE true END
), sampled AS (
 SELECT replicate,list(times0[subject_id] ORDER BY position_id) AS draw_t,
 list(outcomes0[subject_id] ORDER BY position_id) AS draw_e,list(risks0[subject_id] ORDER BY position_id) AS draw_p
 FROM aligned CROSS JOIN ml_stat_bootstrap_rows(len(durations),reps,rng_seed) GROUP BY replicate
)
-- Keep denominator-only estimates when a draw lacks horizon support. Mask all
-- event estimates at the temporary evaluation time, except known empty selections.
SELECT *,list_max(draw_t)>=horizon::DOUBLE AS supported,
 IF(replicate=0,horizon::DOUBLE,least(horizon::DOUBLE,list_max(draw_t))) AS eval_at FROM sampled;

-- Only return bounds for a defined point with at least 100 estimable replicates.
CREATE OR REPLACE TEMP MACRO ml_stat__boot_summary(rep,val,total) AS struct_pack(
 estimate := max(val) FILTER(rep=0), requested := total::BIGINT,
 valid := count(val) FILTER(rep>0), failed := total::BIGINT-count(val) FILTER(rep>0),
 lower_ci := IF(max(val) FILTER(rep=0) IS NOT NULL AND count(val) FILTER(rep>0)>=100,
   quantile_cont(val,0.025) FILTER(rep>0),NULL),
 upper_ci := IF(max(val) FILTER(rep=0) IS NOT NULL AND count(val) FILTER(rep>0)>=100,
   quantile_cont(val,0.975) FILTER(rep>0),NULL));

CREATE OR REPLACE TEMP MACRO ml_stat_bootstrap_dca(durations,statuses,probabilities,horizon,thresholds,
 repeats := 200,seed := 42,target_code := 1) AS TABLE
WITH samples AS MATERIALIZED (FROM ml_stat__risk_samples(durations,statuses,probabilities,horizon,repeats,seed,len(thresholds))),
points AS MATERIALIZED (
 SELECT replicate,threshold,unnest(['model', 'treat_all']) AS metric,unnest([IF(supported OR selected=0,model,NULL),IF(supported,treat_all,NULL)]) AS value_at_point
 FROM samples,LATERAL ml_stat_survival_dca(draw_t,draw_e,draw_p,eval_at,thresholds,target_code)
), stats AS (
 SELECT threshold,metric,ml_stat__boot_summary(replicate,value_at_point,repeats) AS bounds FROM points
 GROUP BY threshold,metric HAVING countif(replicate=0)=1
)
SELECT threshold,metric,bounds.* FROM stats ORDER BY threshold,metric;

CREATE OR REPLACE TEMP MACRO ml_stat_bootstrap_cic(durations,statuses,probabilities,horizon,thresholds,
 repeats := 200,seed := 42,target_code := 1,population := 1000) AS TABLE
WITH samples AS MATERIALIZED (FROM ml_stat__risk_samples(durations,statuses,probabilities,horizon,repeats,seed,len(thresholds))),
points AS MATERIALIZED (
 SELECT replicate,threshold,unnest(['high_risk', 'with_event', 'without_event']) AS metric,unnest([high_risk,IF(supported OR selected=0,with_event,NULL),IF(supported OR selected=0,without_event,NULL)]) AS value_at_point
 FROM samples,LATERAL ml_stat_survival_cic(draw_t,draw_e,draw_p,eval_at,thresholds,population,target_code)
), stats AS (
 SELECT threshold,metric,ml_stat__boot_summary(replicate,value_at_point,repeats) AS bounds FROM points
 GROUP BY threshold,metric HAVING countif(replicate=0)=1
)
SELECT threshold,metric,bounds.* FROM stats ORDER BY threshold,metric;

CREATE OR REPLACE TEMP MACRO ml_stat_bootstrap_calibration(durations,statuses,probabilities,horizon,bins,
 repeats := 200,seed := 42,target_code := 1) AS TABLE
WITH samples AS MATERIALIZED (FROM ml_stat__risk_samples(durations,statuses,probabilities,horizon,repeats,seed,bins)),
points AS MATERIALIZED (
 SELECT replicate,bin,unnest(['mean_observed', 'mean_predicted', 'calibration_gap']) AS metric,unnest([IF(supported,mean_observed,NULL),mean_predicted,IF(supported,calibration_gap,NULL)]) AS value_at_point
 FROM samples,LATERAL ml_stat_survival_calibration(draw_t,draw_e,draw_p,eval_at,bins,'equal_width',target_code)
), stats AS (
 SELECT bin,metric,ml_stat__boot_summary(replicate,value_at_point,repeats) AS bounds FROM points
 GROUP BY bin,metric HAVING countif(replicate=0)=1
)
SELECT bin,metric,bounds.* FROM stats ORDER BY bin,metric;
