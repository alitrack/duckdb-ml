-- Standalone scoring. Supply one saved model, aligned feature rows and a shared time grid.
CREATE OR REPLACE TEMP MACRO ml_stat_score_cox(saved, feature_names, features, ticks) AS TABLE
WITH args AS MATERIALIZED (
 SELECT saved AS m,feature_names::VARCHAR[] AS names,features::DOUBLE[][] AS xs,ticks::DOUBLE[] AS grid
), valid AS MATERIALIZED (
 SELECT * FROM args WHERE CASE WHEN m.kind IS NULL OR m.kind NOT IN ('cox-breslow-v1','cox-efron-v1')
   OR names IS NULL OR names IS DISTINCT FROM m.columns OR len(names)=0
   OR len(list_distinct(names))<>len(names) OR len(list_filter(names,lambda s:trim(s)=''))>0
   OR m.beta IS NULL OR len(m.beta)<>len(names)
   OR len(list_filter(m.beta,lambda b:b IS NULL OR NOT isfinite(b)))>0
   OR m.baseline IS NULL OR len(m.baseline)=0
   OR len(list_filter(m.baseline,lambda b:b.t IS NULL OR NOT isfinite(b.t) OR b.t<=0
      OR b.hazard IS NULL OR NOT isfinite(b.hazard) OR b.hazard<0))>0
   OR xs IS NULL OR len(xs)=0 OR len(list_filter(xs,lambda x:x IS NULL OR len(x)<>len(names)
      OR len(list_filter(x,lambda v:v IS NULL OR NOT isfinite(v)))>0))>0
   OR grid IS NULL OR len(grid)=0 OR len(list_distinct(grid))<>len(grid)
   OR len(list_filter(grid,lambda t:NOT isfinite(t) OR t<0))>0
 THEN error('score_cox: invalid model, feature order, data or ticks') ELSE true END
), points AS (
 SELECT unnest(m.baseline) AS pt,generate_subscripts(m.baseline,1) AS i FROM valid
), ordered AS (
 SELECT pt.t AS t0,pt.hazard AS h,lag(pt.t) OVER w AS prev_t,lag(pt.hazard) OVER w AS prev_h
 FROM points WINDOW w AS (ORDER BY i)
), bounds AS (
 SELECT CASE WHEN countif(t0<=prev_t OR h<prev_h)>0 OR max(h)<=0
        THEN error('score_cox: invalid baseline') ELSE max(t0) END AS last_t FROM ordered
), grid_times AS (SELECT unnest(grid) AS t FROM valid),
lookup AS (
 SELECT t,coalesce(h,0.0) AS h0 FROM grid_times ASOF LEFT JOIN ordered ON t>=t0
), profiles AS (
 SELECT generate_subscripts(xs,1) AS row_id, unnest(xs) AS x, m.beta AS beta FROM valid
), risks AS (
 SELECT row_id, exp(list_inner_product(x,beta)) AS relative_risk FROM profiles
)
SELECT row_id,t,t>last_t AS beyond_followup,relative_risk,h0 AS baseline_cumulative_hazard,
       h0*relative_risk AS cumulative_hazard,exp(-h0*relative_risk) AS survival
FROM risks CROSS JOIN lookup CROSS JOIN bounds
WHERE CASE WHEN last_t IS NULL OR relative_risk<=0 OR NOT isfinite(relative_risk)
 OR NOT isfinite(h0*relative_risk) THEN error('score_cox: unstable prediction') ELSE true END
ORDER BY row_id,t;
