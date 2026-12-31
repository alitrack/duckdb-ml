-- Load bootstrap.sql and cox_validation.sql with a trusted ml build.
-- The original model determines all survival-probability cut points.
CREATE OR REPLACE TEMP MACRO ml_stat_cox_calibration_runs(durations,statuses,features,horizon,
 group_size := 150,repeats := 200,seed := 42,ties := 'breslow') AS TABLE
WITH params AS MATERIALIZED (
 SELECT horizon::DOUBLE AS tau,group_size::DOUBLE AS m,len(durations) AS n0
), config AS MATERIALIZED (
 SELECT tau,greatest(1,floor(n0/m)::BIGINT) AS ng FROM params WHERE CASE
 WHEN tau IS NULL OR NOT isfinite(tau) OR tau<=0 OR tau>list_max(durations::DOUBLE[])
 OR m IS NULL OR NOT isfinite(m) OR m<>floor(m) OR m<2 OR list_sum(statuses::DOUBLE[])<5
 THEN error('calibrate_cox: check horizon, group size and minimum five events')
 WHEN floor(n0/m)>1000 THEN error('calibrate_cox: at most 1000 groups') ELSE true END
), fits AS MATERIALIZED (
 SELECT *,CASE WHEN list_sum(be)<5 THEN 'few_events' WHEN list_max(bt)<tau THEN 'short_followup'
 WHEN beta IS NULL THEN 'fit_failed' ELSE 'ok' END AS fit_status
 FROM ml_stat__cox_resample_fits(durations,statuses,features,repeats,seed,ties) CROSS JOIN config
), persons AS MATERIALIZED (
 SELECT replicate,tau,beta,true AS is_train,unnest(bt) AS t,unnest(be) AS e,unnest(bx) AS x FROM fits WHERE fit_status='ok'
 UNION ALL
 SELECT replicate,tau,beta,false,unnest(full_t),unnest(full_e),unnest(full_x) FROM fits WHERE fit_status='ok'
), weights AS MATERIALIZED (
 SELECT * EXCLUDE(beta,x),exp(list_inner_product(x,beta)) AS w FROM persons
), exits AS (
 SELECT replicate,t,sum(e)::BIGINT AS deaths,sum(IF(e=1,w,0.0)) AS death_weight,sum(w) AS weight
 FROM weights WHERE is_train GROUP BY replicate,t
), sets AS (
 SELECT *,sum(weight) OVER (PARTITION BY replicate ORDER BY t DESC) AS denom FROM exits
), increments AS (
 -- Each training risk set includes same-time censors. Discount only tied deaths.
 SELECT replicate,CASE WHEN t>tau OR deaths=0 THEN 0.0
 WHEN denom<=0 OR NOT isfinite(denom) THEN error('calibrate_cox: invalid denominator')
 WHEN ties='efron' AND deaths>1 THEN
   (SELECT sum(1.0/(denom-(j/deaths)*death_weight) ORDER BY j) FROM range(deaths) r(j))
 ELSE deaths/denom END AS delta_h
 FROM sets CROSS JOIN config
), baseline AS (
 SELECT replicate,sum(CASE WHEN delta_h IS NULL OR delta_h<0 OR NOT isfinite(delta_h)
 THEN error('calibrate_cox: invalid increment') ELSE delta_h END) AS h FROM increments GROUP BY replicate
), scored AS MATERIALIZED (
 SELECT replicate,is_train,t,e,tau,CASE WHEN w<=0 OR NOT isfinite(w) OR NOT isfinite(h) THEN error('calibrate_cox: rescale features')
 ELSE exp(-h*w) END AS surv FROM weights JOIN baseline USING(replicate)
), ordered AS (
 SELECT list_sort(list_concat([0.0,1.0],list(surv))) AS vals FROM scored WHERE replicate=0 AND is_train
), positions AS (
 SELECT vals,IF(i=ng,1.,i*(1./ng))*(len(vals)-1) AS pos FROM ordered CROSS JOIN config,range(ng+1) r(i)
), edges AS (
 SELECT list_sort(list_distinct(list(lo+(hi-lo)*(pos-floor(pos))))) AS cuts FROM (
 SELECT pos,vals[floor(pos)::BIGINT+1] AS lo,vals[ceil(pos)::BIGINT+1] AS hi FROM positions)
), bins AS (
 SELECT i AS bin,cuts[i] AS lower_edge,cuts[i+1] AS upper_edge FROM edges,range(1,len(cuts)) r(i)
), grouped AS (
 SELECT replicate,is_train,bin,t,tau,count(*) AS exits_at_t,sum(e) AS deaths,sum(p) AS predicted_sum
 FROM (SELECT *,IF(surv<1e-10,0,surv) AS p FROM scored) JOIN bins
 ON p>=lower_edge AND (p<upper_edge OR (upper_edge=1 AND p=1)) GROUP BY replicate,is_train,bin,t,tau
), risksets AS (
 SELECT *,sum(exits_at_t) OVER(PARTITION BY replicate,is_train,bin ORDER BY t DESC) AS risk FROM grouped
), estimates AS (
 SELECT replicate,is_train,bin,sum(exits_at_t)::BIGINT AS n,sum(predicted_sum)/sum(exits_at_t) AS predicted,
 product(IF(t<=tau+1e-6,(risk-deaths)/risk,1.0)) AS km,max(t)+1e-6>=first(tau) AS supported
 FROM risksets GROUP BY replicate,is_train,bin
), usable AS (
 SELECT *,IF(n>=2 AND (supported OR km=0),km,NULL) AS observed FROM estimates
), paired AS (
 SELECT f.replicate,f.tau AS eval_time,b.*,f.fit_status,a.n AS training_n,a.predicted AS training_predicted,
 a.observed AS training_km,o.n AS original_n,o.predicted AS original_predicted,o.observed AS original_km
 FROM fits f CROSS JOIN bins b LEFT JOIN usable a ON a.replicate=f.replicate AND a.bin=b.bin AND a.is_train
 LEFT JOIN usable o ON o.replicate=f.replicate AND o.bin=b.bin AND NOT o.is_train
)
SELECT *, (training_km-training_predicted)-(original_km-original_predicted) AS optimism
FROM paired ORDER BY replicate,bin;

CREATE OR REPLACE TEMP MACRO ml_stat_calibrate_cox(durations,statuses,features,horizon,
 group_size := 150,repeats := 200,seed := 42,ties := 'breslow') AS TABLE
WITH runs AS MATERIALIZED (FROM ml_stat_cox_calibration_runs(durations,statuses,features,horizon,group_size,repeats,seed,ties)),
summary AS (
 SELECT eval_time,bin,lower_edge,upper_edge,coalesce(max(original_n) FILTER(replicate=0),0) AS n,
 max(original_predicted) FILTER(replicate=0) AS predicted,max(original_km) FILTER(replicate=0) AS apparent,
 countif(replicate>0) AS requested,count(optimism) FILTER(replicate>0) AS valid,
 countif(replicate>0 AND fit_status<>'ok') AS excluded_fits,
 countif(replicate>0 AND fit_status='ok' AND optimism IS NULL) AS unpaired,
 avg(optimism) FILTER(replicate>0) AS mean_optimism FROM runs GROUP BY eval_time,bin,lower_edge,upper_edge
)
SELECT *,IF(valid>=100,apparent-mean_optimism,NULL) AS corrected,predicted AS ideal FROM summary ORDER BY bin;

-- Return the diagonal endpoints even when only one KM group is available.
CREATE OR REPLACE TEMP MACRO ml_stat_cox_calibration_points(durations,statuses,features,horizon,
 group_size := 150,repeats := 200,seed := 42,ties := 'breslow') AS TABLE
WITH summary AS MATERIALIZED (FROM ml_stat_calibrate_cox(durations,statuses,features,horizon,group_size,repeats,seed,ties)),
points AS (
 SELECT unnest(['apparent','corrected']) AS series,bin AS point_id,predicted AS x,
 unnest([apparent,corrected]) AS y FROM summary
 UNION ALL SELECT 'ideal',i,i::DOUBLE,i::DOUBLE FROM range(2) r(i)
)
SELECT * FROM points ORDER BY series,point_id;
