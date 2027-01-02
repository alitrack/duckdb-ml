-- Continuous two-slope Gaussian regression, one fit per supplied knot.
CREATE OR REPLACE TEMP MACRO ml_stat_threshold(x0,y0,knots0,adjust0 := []) AS TABLE
WITH inputs AS MATERIALIZED (
 SELECT x0::DOUBLE[] AS xs,y0::DOUBLE[] AS ys,knots0::DOUBLE[] AS ks,adjust0::DOUBLE[][] AS controls
), checked AS MATERIALIZED (
 SELECT xs,ys,controls,CASE WHEN len(xs)=len(ys) AND len(xs)>3+len(controls)
 AND list_count(xs)=len(xs) AND list_count(ys)=len(ys) AND list_count(ks)=len(ks)
 AND len(ks)>0 AND list_unique(ks)=len(ks) AND list_unique(xs)>=3
 AND list_bool_and(list_transform(list_concat(xs,ys,ks),lambda v:isfinite(v)))
 AND isfinite(list_max(xs)-list_min(ks)) AND isfinite(list_min(xs)-list_max(ks))
 AND list_min(ks)>list_min(xs) AND list_max(ks)<list_max(xs)
 AND list_count(controls)=len(controls) AND len(list_filter(controls,lambda col:
   len(col)<>len(xs) OR list_count(col)<>len(xs) OR NOT list_bool_and(list_transform(col,lambda v:isfinite(v)))))=0
 THEN ks ELSE error('threshold: expected aligned finite columns, positive residual df and distinct interior knots') END AS grid
 FROM inputs
), candidates AS MATERIALIZED (
 SELECT xs,ys,controls,unnest(grid) AS knot FROM checked
), fitted AS MATERIALIZED (
 SELECT knot,len(xs) AS n_used,len(controls) AS q,ml_ols_summary(json_object(
 'columns',list_concat(['below','above'],list_transform(range(1,len(controls)+1),lambda j:'adjust_'||j)),
 'rows',list_transform(range(1,len(xs)+1),lambda i:list_concat(
   [least(xs[i]-knot,0),greatest(xs[i]-knot,0)],list_transform(controls,lambda col:col[i]))),
 'target',ys)::VARCHAR)::JSON AS report FROM candidates
), parsed AS MATERIALIZED (
 SELECT *, (report->'coefficients')::STRUCT(term VARCHAR[],estimate DOUBLE,std_error DOUBLE,conf_low DOUBLE,conf_high DOUBLE,t_statistic DOUBLE,p_value DOUBLE,vif DOUBLE)[] AS co,
 list_sum(list_transform((report->'residuals')::DOUBLE[],lambda e:e*e)) AS rss FROM fitted
), scores AS (
 SELECT knot,n_used,co[1].estimate AS at_knot,co[2].estimate AS slope_left,co[3].estimate AS slope_right,
 co[2].std_error AS se_left,co[3].std_error AS se_right,
 CASE WHEN (report->>'n')::BIGINT=n_used AND len(co)=q+3
 AND co[2].term=['below'] AND co[3].term=['above']
 AND isfinite(co[1].estimate) AND isfinite(co[2].estimate) AND isfinite(co[3].estimate)
 AND isfinite(co[2].std_error) AND isfinite(co[3].std_error) AND isfinite(rss) AND rss>0
 THEN rss ELSE error('threshold: invalid OLS report') END AS residual_ss,report FROM parsed
)
SELECT *,row_number() OVER (ORDER BY residual_ss,knot) AS fit_rank FROM scores ORDER BY fit_rank;
