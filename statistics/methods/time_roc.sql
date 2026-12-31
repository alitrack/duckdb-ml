-- Pooled reverse Kaplan-Meier. At a tie, events leave before censoring.
CREATE OR REPLACE TEMP MACRO ml_stat__ipcw_sample(durations,statuses,markers,horizon,target_code) AS TABLE
WITH args AS MATERIALIZED (
 SELECT durations::DOUBLE[] AS ds,statuses::DOUBLE[] AS es,markers::DOUBLE[] AS xs,
        horizon::DOUBLE AS tau,target_code::DOUBLE AS cause
), obs AS MATERIALIZED (
 SELECT generate_subscripts(ds,1) AS subject_id,unnest(ds) AS t,unnest(es) AS e,unnest(xs) AS score,tau,cause FROM args WHERE CASE
 WHEN ds IS NULL OR es IS NULL OR xs IS NULL OR len(ds)=0 OR len(es)<>len(ds) OR len(xs)<>len(ds)
 OR tau IS NULL OR NOT isfinite(tau) OR tau<0 OR tau>list_max(ds)
 OR cause IS NULL OR NOT isfinite(cause) OR cause<>floor(cause) OR cause NOT BETWEEN 1 AND 2147483647
 OR len(list_filter(ds,lambda v:v IS NULL OR NOT isfinite(v) OR v<0))>0
 OR len(list_filter(es,lambda v:v IS NULL OR NOT isfinite(v) OR v<>floor(v) OR v NOT BETWEEN 0 AND 2147483647))>0
 OR len(list_filter(xs,lambda v:v IS NULL OR NOT isfinite(v)))>0
 THEN error('ipcw: invalid arrays, horizon or cause') ELSE true END
), exits AS (
 SELECT t,countif(e=0) AS cens,sum(count(*)) OVER (ORDER BY t ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING)
        -countif(e<>0) AS at_censor FROM obs GROUP BY t
), km AS (
 SELECT t,product(CASE WHEN cens=0 THEN 1.0 ELSE (at_censor-cens)::DOUBLE/at_censor END)
        OVER (ORDER BY t) AS g FROM exits
), weights AS (
 SELECT t,lag(g,1,1.0) OVER (ORDER BY t) AS before_g,g FROM km
)
SELECT obs.*,1/before_g AS event_w,coalesce(min(g) FILTER(t<=tau) OVER (),1.0) AS horizon_g
FROM obs JOIN weights USING(t);

-- timeROC uses strict comparisons on both sides. NULL cutoff denotes the origin.
CREATE OR REPLACE TEMP MACRO ml_stat_time_roc(durations,statuses,markers,horizon,target_code := 1) AS TABLE
WITH bins AS (
 SELECT score,sum(IF(t<tau AND e=cause,event_w,0)) AS pos,
        sum(IF(t>tau,1/nullif(horizon_g,0),0)) AS free,
        sum(IF(t<tau AND e<>0 AND e<>cause,event_w,0)) AS other_w
 FROM ml_stat__ipcw_sample(durations,statuses,markers,horizon,target_code) GROUP BY score
 UNION ALL SELECT NULL,0,0,0
), cumulative AS (
 SELECT score AS cutoff,sum(pos) OVER w/nullif(sum(pos) OVER (),0) AS tp,
        sum(free) OVER w/nullif(sum(free) OVER (),0) AS fp_1,
        sum(free+other_w) OVER w/nullif(sum(free+other_w) OVER (),0) AS fp_2
 FROM bins WINDOW w AS (ORDER BY score DESC NULLS FIRST)
), segments AS (
 SELECT *, (tp+lag(tp) OVER w)/2 AS height,fp_1-lag(fp_1) OVER w AS dx1,fp_2-lag(fp_2) OVER w AS dx2
 FROM cumulative WINDOW w AS (ORDER BY cutoff DESC NULLS FIRST)
)
SELECT cutoff,tp,fp_1,fp_2,sum(height*dx1) OVER () AS auc_1,sum(height*dx2) OVER () AS auc_2
FROM segments ORDER BY cutoff DESC NULLS FIRST;

-- Probability of the target event by tau, including events exactly at tau.
CREATE OR REPLACE TEMP MACRO ml_stat_time_brier(durations,statuses,probabilities,horizon,target_code := 1) AS TABLE
SELECT count(*) AS n,min(horizon_g) AS censor_survival,
 CASE WHEN min(score)<0 OR max(score)>1 THEN error('time_brier: expected probabilities')
      WHEN min(horizon_g)=0 THEN NULL
      ELSE sum(CASE WHEN t>tau THEN score*score/horizon_g
                    WHEN e<>0 THEN event_w*(IF(e=cause,1,0)-score)^2 ELSE 0 END)/count(*) END AS brier
FROM ml_stat__ipcw_sample(durations,statuses,probabilities,horizon,target_code);
