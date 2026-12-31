-- Load time_roc.sql first. One row per subject and control definition.
CREATE OR REPLACE TEMP MACRO ml_stat__auc_iid(durations,statuses,markers,horizon,target_code) AS TABLE
WITH cohort AS MATERIALIZED (
 SELECT *,count(*) OVER () AS n,min(score) OVER ()=max(score) OVER () AS constant_score,
        countif(t=tau AND e<>0) OVER ()>0 OR count(*) OVER ()<>count(DISTINCT t) OVER () AS grouped,
        countif(t<tau AND e<>0 AND e<>cause) OVER () AS competing
 FROM ml_stat__ipcw_sample(durations,statuses,markers,horizon,target_code)
), weights AS (
 SELECT *,IF(t<tau AND e=cause,event_w,0) AS a,
        CASE WHEN t>tau THEN 1/nullif(horizon_g,0)
             WHEN def=2 AND t<tau AND e<>0 AND e<>cause THEN event_w ELSE 0 END AS b
 FROM cohort CROSS JOIN (VALUES (1),(2)) AS defs(def)
), ranks AS (
 SELECT *,sum(a) OVER d AS sa,sum(b) OVER d AS sb,
   (sum(b) OVER (PARTITION BY def ORDER BY score RANGE UNBOUNDED PRECEDING)-sum(b) OVER tied/2)/nullif(sum(b) OVER d,0) AS wins,
   (sum(a) OVER (PARTITION BY def ORDER BY score DESC RANGE UNBOUNDED PRECEDING)-sum(a) OVER tied/2)/nullif(sum(a) OVER d,0) AS losses
 FROM weights WINDOW d AS (PARTITION BY def),tied AS (PARTITION BY def,score)
), estimates AS (
 SELECT *,sum(wins*a) OVER (PARTITION BY def)/nullif(sa,0) AS auc FROM ranks
), direct AS (
 -- For competing controls timeROC uses F*(1-F). When an event lies exactly
 -- at the horizon or times tie, use the observed control denominator as in the ROC curve.
 SELECT *,a/nullif(sa,0)*(wins-auc)+b/nullif(sb,0)*(losses-auc)
   + IF(def=2 AND competing>0 AND NOT grouped,auc*(a+b)/nullif(sb,0),0) AS contribution
 FROM estimates
), blocks AS (
 SELECT def,t,first(grouped) AS use_exact,count(*) AS exits,countif(e=0) AS cens,sum(contribution) AS mass FROM direct GROUP BY def,t
), tails AS (
 SELECT *,sum(exits) OVER w-exits+cens AS risk, sum(mass) OVER w-mass AS later
 FROM blocks WINDOW w AS (PARTITION BY def ORDER BY t DESC ROWS UNBOUNDED PRECEDING)
), jumps AS (
 SELECT *,IF(t<=horizon::DOUBLE AND cens>0 AND risk>cens,later/IF(use_exact,risk-cens,risk),0) AS jump FROM tails
), correction AS (
 SELECT *,coalesce(sum(jump*cens/nullif(risk,0)) OVER
  (PARTITION BY def ORDER BY t ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),0) AS prior
 FROM jumps
)
-- Grouped log-IPCW derivative is 1/(risk-cens) for the censoring jump
-- minus cens/(risk*(risk-cens)) for each person at risk of censoring.
SELECT subject_id,def,auc,CASE WHEN horizon_g=0 OR auc IS NULL THEN NULL WHEN constant_score THEN 0
 ELSE n*(contribution-prior+IF(e=0,jump*(1-cens::DOUBLE/risk),0)) END AS influence
FROM direct JOIN correction USING(def,t);

CREATE OR REPLACE TEMP MACRO ml_stat__auc_z(level_arg) AS CASE level_arg::DOUBLE
 WHEN 0.90 THEN 1.6448536269514722::DOUBLE WHEN 0.95 THEN 1.959963984540054::DOUBLE
 WHEN 0.99 THEN 2.5758293035489004::DOUBLE ELSE error('time_auc: use 0.90, 0.95 or 0.99') END;

-- Normal two-sided tail via the central power series or Mills continued fraction.
CREATE OR REPLACE TEMP MACRO ml_stat__auc_tail(z_abs) AS CASE WHEN z_abs IS NULL THEN NULL
 WHEN z_abs<2 THEN 1-sqrt(2/pi())*z_abs*exp(-z_abs*z_abs/2)*
  list_reduce(range(41,2,-2)::DOUBLE[],lambda acc,k:1+acc*z_abs*z_abs/k,1::DOUBLE)
 ELSE sqrt(2/pi())*exp(-z_abs*z_abs/2)/(z_abs+
  list_reduce(range(160,0,-1)::DOUBLE[],lambda acc,k:k/(z_abs+acc),0::DOUBLE)) END;

CREATE OR REPLACE TEMP MACRO ml_stat_time_auc_ci(durations,statuses,markers,horizon,target_code := 1,confidence := 0.95) AS TABLE
WITH stats AS (
 SELECT def,first(auc) AS auc,stddev_samp(influence)/sqrt(count(*)) AS se
 FROM ml_stat__auc_iid(durations,statuses,markers,horizon,target_code) GROUP BY def
)
SELECT *,auc-ml_stat__auc_z(confidence)*se AS lower_ci,auc+ml_stat__auc_z(confidence)*se AS upper_ci
FROM stats ORDER BY def;

CREATE OR REPLACE TEMP MACRO ml_stat_compare_time_auc(durations,statuses,marker_a,marker_b,horizon,target_code := 1,confidence := 0.95) AS TABLE
WITH stats AS (
 SELECT def,first(x.auc) AS auc_a,first(y.auc) AS auc_b,
  stddev_samp(x.influence)/sqrt(count(*)) AS se_a,stddev_samp(y.influence)/sqrt(count(*)) AS se_b,
  stddev_samp(x.influence-y.influence)/sqrt(count(*)) AS se_diff
 FROM ml_stat__auc_iid(durations,statuses,marker_a,horizon,target_code) x
 JOIN ml_stat__auc_iid(durations,statuses,marker_b,horizon,target_code) y USING(subject_id,def) GROUP BY def
), delta AS (
 SELECT *,auc_a-auc_b AS difference,CASE WHEN se_diff>1e-14 THEN (auc_a-auc_b)/se_diff END AS z FROM stats
)
SELECT *,difference-ml_stat__auc_z(confidence)*se_diff AS lower_ci,difference+ml_stat__auc_z(confidence)*se_diff AS upper_ci,
 ml_stat__auc_tail(abs(z)) AS p_value FROM delta ORDER BY def;
