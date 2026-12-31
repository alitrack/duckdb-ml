-- Numeric features in a fixed column order. One materialized Newton fit.
CREATE OR REPLACE TEMP MACRO ml_stat_fit_cox(feature_names, durations, statuses, features, ties := 'breslow') AS TABLE
WITH inputs AS (
 SELECT feature_names::VARCHAR[] AS cols, durations::DOUBLE[] AS ts,
        statuses::DOUBLE[] AS es, features::DOUBLE[][] AS xs, ties::VARCHAR AS method
), fit AS MATERIALIZED (
 SELECT *, ml_cox_summary((CASE WHEN method='efron'
     THEN json_object('time',ts,'event',es,'x',xs,'ties',method)
     ELSE json_object('time',ts,'event',es,'x',xs) END)::VARCHAR)::JSON AS report
 FROM inputs WHERE CASE WHEN method IS NULL OR method NOT IN ('breslow','efron')
 THEN error('fit_cox: ties must be breslow or efron') WHEN cols IS NULL OR len(cols)=0 OR len(cols)<>len(list_distinct(cols))
   OR len(list_filter(cols, lambda v: trim(v)=''))>0 OR xs IS NULL OR ts IS NULL OR es IS NULL
   OR len(xs)=0 OR len(xs)<>len(ts) OR len(xs)<>len(es)
   OR len(list_filter(xs, lambda v: v IS NULL OR len(v)<>len(cols)))>0
 THEN error('fit_cox: invalid names or dimensions') ELSE true END
), estimates AS MATERIALIZED (
 SELECT *, (report->'$.terms[*].beta')::DOUBLE[] AS beta FROM fit
 WHERE CASE WHEN (report->>'ties') IS DISTINCT FROM method
 THEN error('fit_cox: extension returned a different tie method') ELSE true END
), subjects AS (
 SELECT unnest(ts) AS t, unnest(es) AS e, unnest(xs) AS x, beta FROM estimates
), weights AS (
 SELECT t,e,exp(list_inner_product(x,beta)) AS w FROM subjects
), grouped AS (
 SELECT t, count(*) AS n, sum(e)::BIGINT AS events, sum(IF(e=1,w,0.0)) AS deaths_weight,
        sum(CASE WHEN w<=0 OR NOT isfinite(w) THEN error('fit_cox: rescale predictors') ELSE w END) AS weight
 FROM weights GROUP BY t
), sets AS (
 SELECT t,events,deaths_weight,sum(n) OVER w AS risk,sum(weight) OVER w AS denom
 FROM grouped WINDOW w AS (ORDER BY t DESC ROWS UNBOUNDED PRECEDING)
), increments AS (
 -- Expand tied deaths only. Censors contribute to the full denominator throughout.
 SELECT t,risk,events,CASE WHEN NOT isfinite(denom) OR denom<=0
   THEN error('fit_cox: rescale predictors')
   WHEN method='efron' AND events>1 THEN
     (SELECT sum(1.0/(denom-(j/events)*deaths_weight) ORDER BY j) FROM range(events) r(j))
   ELSE events/denom END AS delta_h
 FROM sets CROSS JOIN (SELECT method FROM estimates)
), steps AS (
 SELECT t,risk::BIGINT AS risk,events,
   sum(CASE WHEN events>0 AND (delta_h IS NULL OR delta_h<=0 OR NOT isfinite(delta_h))
       THEN error('fit_cox: unstable baseline increment') ELSE delta_h END) OVER (ORDER BY t ROWS UNBOUNDED PRECEDING) AS h
 FROM increments
), baseline AS (
 SELECT list(struct_pack(t:=t,risk:=risk,events:=events,
   hazard:=CASE WHEN isfinite(h) THEN h ELSE error('fit_cox: baseline overflow') END,
   survival:=exp(-h)) ORDER BY t) AS curve FROM steps
)
SELECT report, struct_pack(kind:='cox-' || method || '-v1',columns:=cols,beta:=beta,baseline:=curve) AS model
FROM estimates CROSS JOIN baseline;
