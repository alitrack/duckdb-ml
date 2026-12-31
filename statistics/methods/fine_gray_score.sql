-- No ml dependency. Default to the distinct target event times as in predict.crr.
CREATE OR REPLACE TEMP MACRO ml_stat_score_fine_gray(saved,feature_names,features,ticks := NULL) AS TABLE
WITH args AS MATERIALIZED (
 SELECT saved AS m,feature_names::VARCHAR[] AS names,features::DOUBLE[][] AS xs,ticks::DOUBLE[] AS requested
), checked AS MATERIALIZED (
 SELECT *,coalesce(requested,m.times) AS grid FROM args WHERE CASE
 WHEN m.kind IS DISTINCT FROM 'fine-gray-v1' OR m.target IS NULL OR m.target<=0
 OR names IS NULL OR names IS DISTINCT FROM m.columns OR len(names)=0 OR list_unique(names)<>len(names)
 OR len(list_filter(names,lambda v:trim(v)=''))>0
 OR m.beta IS NULL OR len(m.beta)<>len(names) OR m.center IS NULL OR len(m.center)<>len(names)
 OR len(list_filter(list_concat(m.beta,m.center),lambda v:v IS NULL OR NOT isfinite(v)))>0
 OR m.times IS NULL OR len(m.times)=0 OR m.hazard IS NULL OR len(m.times)<>len(m.hazard)
 OR m.followup IS NULL OR NOT isfinite(m.followup) OR m.followup<m.times[-1]
 OR len(list_filter(m.times,lambda t,i:t IS NULL OR NOT isfinite(t) OR t<=0 OR (i>1 AND t<=m.times[i-1])))>0
 OR len(list_filter(m.hazard,lambda h,i:h IS NULL OR NOT isfinite(h) OR h<=0 OR (i>1 AND h<m.hazard[i-1])))>0
 OR xs IS NULL OR len(xs)=0 OR len(list_filter(xs,lambda x:x IS NULL OR len(x)<>len(names)
    OR len(list_filter(x,lambda v:v IS NULL OR NOT isfinite(v)))>0))>0
 OR len(requested)=0 OR list_unique(requested)<>len(requested)
 OR len(list_filter(requested,lambda t:NOT isfinite(t) OR t<0))>0
 THEN error('score_fine_gray: invalid model, feature order, data or ticks') ELSE true END
), jumps AS (SELECT unnest(m.times) AS jump_t,unnest(m.hazard) AS h FROM checked),
grid_times AS (SELECT unnest(grid) AS t FROM checked),
lookup AS (SELECT t,coalesce(h,0.0) AS h0 FROM grid_times ASOF LEFT JOIN jumps ON t>=jump_t),
profiles AS (SELECT generate_subscripts(xs,1) AS row_id,unnest(xs) AS x,m FROM checked),
risks AS (
 SELECT row_id,m.target AS target,m.followup AS last_t,
 exp(list_inner_product(list_transform(x,lambda v,i:v-m.center[i]),m.beta)) AS multiplier FROM profiles
), evaluated AS (
 SELECT row_id,target,t,t>last_t AS beyond_followup,h0 AS centered_subhazard,h0*multiplier AS subhazard
 FROM risks CROSS JOIN lookup WHERE CASE WHEN multiplier<=0 OR NOT isfinite(multiplier) OR NOT isfinite(h0*multiplier)
 THEN error('score_fine_gray: numeric overflow or underflow') ELSE true END
)
SELECT *,CASE WHEN subhazard<1e-5 THEN subhazard*(1-subhazard*(0.5-subhazard/6))
 ELSE 1-exp(-subhazard) END AS cif FROM evaluated ORDER BY row_id,t;
