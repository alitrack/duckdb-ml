-- Load competing_cif.sql and survival_dca.sql first. CIC uses risk > threshold.
CREATE OR REPLACE TEMP MACRO ml_stat__impact_scale(population) AS
 CASE WHEN population IS NULL OR population::DOUBLE NOT BETWEEN 1 AND 2147483647
 OR population::DOUBLE<>floor(population::DOUBLE) THEN error('cic: expected positive integer population')
 ELSE population::INTEGER END;

CREATE OR REPLACE TEMP MACRO ml_stat_survival_cic(durations,statuses,probabilities,horizon,thresholds,
 population := 1000, target_code := 1, estimator := 'aj') AS TABLE
SELECT evaluation_time,estimator_used,target,input_n,n,excluded_n,threshold,selected,
 population_size,population_size::DOUBLE*selected/n AS high_risk,
 population_size*tp_rate AS with_event,population_size*fp_rate AS without_event
FROM ml_stat__decision_rates(durations,statuses,probabilities,horizon,thresholds,target_code,estimator,true)
CROSS JOIN (SELECT ml_stat__impact_scale(population) AS population_size)
ORDER BY threshold;

-- Encode observed cases at time one and known controls after time one.
CREATE OR REPLACE TEMP MACRO ml_stat_binary_cic(outcomes,probabilities,thresholds,population := 1000) AS TABLE
SELECT n,threshold,selected,population_size,high_risk,with_event,without_event
FROM ml_stat_survival_cic(list_transform(outcomes::DOUBLE[],lambda y:IF(y=1,1,2)),outcomes,
 probabilities,1,thresholds,population,1,'complete_case') ORDER BY threshold;
