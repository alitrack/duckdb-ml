-- Aalen-Johansen for one initial state and mutually exclusive absorbing causes.
CREATE OR REPLACE TEMP MACRO ml_stat__cif_curve(durations, statuses, arms, allow_empty) AS TABLE
WITH inputs AS (SELECT durations::DOUBLE[] AS ts, statuses::DOUBLE[] AS codes, arms::VARCHAR[] AS labels),
checked AS MATERIALIZED (
 SELECT * FROM inputs WHERE CASE
 WHEN ts IS NULL OR codes IS NULL OR labels IS NULL OR len(ts)=0 OR len(ts)<>len(codes) OR len(ts)<>len(labels)
 THEN error('competing_cif: expected equal nonempty arrays')
 WHEN len(list_filter(ts,lambda v:v IS NULL OR NOT isfinite(v) OR v<0))>0
 THEN error('competing_cif: invalid follow-up')
 WHEN len(list_filter(codes,lambda v:v IS NULL OR NOT isfinite(v) OR v<0 OR v<>floor(v) OR v>2147483647))>0
 THEN error('competing_cif: invalid event code')
 WHEN NOT allow_empty AND list_max(codes)=0 THEN error('competing_cif: no observed cause')
 WHEN len(list_filter(labels,lambda v:v IS NULL OR trim(v)=''))>0 THEN error('competing_cif: invalid group')
 ELSE true END
), subjects AS MATERIALIZED (
 SELECT unnest(ts) AS t, unnest(codes)::INTEGER AS code, unnest(labels) AS arm FROM checked
), counts AS MATERIALIZED (
 SELECT arm,t,code,count(*) AS n FROM subjects GROUP BY arm,t,code
), totals AS (
 SELECT arm,t,sum(n)::BIGINT AS exits,sum(CASE WHEN code>0 THEN n ELSE 0 END)::BIGINT AS failures
 FROM counts GROUP BY arm,t
), sets AS (
 -- All subjects enter at baseline. Count exits at t or later, including tied censors.
 SELECT *,sum(exits) OVER (PARTITION BY arm ORDER BY t ASC
 ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING)::BIGINT AS risk FROM totals
), steps AS (
 SELECT *,coalesce(product((risk-failures)/risk) OVER (PARTITION BY arm ORDER BY t
 ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),1.0) AS s_before FROM sets
), expanded AS (
 SELECT s.*,k.cause,coalesce(c.n,0) AS events FROM steps s
 CROSS JOIN (SELECT DISTINCT code AS cause FROM counts WHERE code>0) k
 LEFT JOIN counts c ON c.arm=s.arm AND c.t=s.t AND c.code=k.cause
), curve AS (
 SELECT *,sum(s_before*(events/risk)) OVER (PARTITION BY arm,cause ORDER BY t ROWS UNBOUNDED PRECEDING) AS cif FROM expanded
)
SELECT arm,cause,t,risk,events,failures-events AS competing,exits-failures AS censored,
 s_before,s_before*((risk-failures)/risk) AS survival,
 lag(cif,1,0.0) OVER (PARTITION BY arm,cause ORDER BY t) AS cif_before,cif
FROM curve ORDER BY cause,arm,t;

CREATE OR REPLACE TEMP MACRO ml_stat_competing_cif(durations,statuses,arms) AS TABLE
FROM ml_stat__cif_curve(durations,statuses,arms,false);

-- Preserve the start, both sides of every jump and the final follow-up point.
CREATE OR REPLACE TEMP MACRO ml_stat_cif_points(durations, statuses, arms) AS TABLE
WITH curve AS MATERIALIZED (FROM ml_stat_competing_cif(durations,statuses,arms)),
points AS (
 SELECT arm,cause,0.0::DOUBLE AS t,0 AS phase,0.0::DOUBLE AS y FROM curve GROUP BY arm,cause
 UNION ALL SELECT arm,cause,t,1,cif_before FROM curve WHERE events>0
 UNION ALL SELECT arm,cause,t,2,cif FROM curve WHERE events>0
 UNION ALL SELECT arm,cause,max(t),3,max(cif) FROM curve GROUP BY arm,cause
)
SELECT y AS CIF,t AS "Time",arm || ' ' || cause::VARCHAR AS ID FROM points ORDER BY cause,arm,t,phase;
-- Each exit contributes a squared linear function of the current CIF.
-- Accumulate its three coefficients once per group and cause.
CREATE OR REPLACE TEMP MACRO ml_stat__cif_variance(durations,statuses,arms,allow_empty) AS TABLE
WITH weights AS (
 SELECT *,s_before*s_before/(risk*risk::DOUBLE) AS scale,
 coalesce(1.0/nullif(survival,0),0) AS inv_s,
 CASE WHEN events>1 THEN events::DOUBLE*(risk-events)/(risk-1) ELSE events END AS target,
 CASE WHEN competing>1 THEN competing::DOUBLE*(risk-competing)/(risk-1) ELSE competing END AS other
 FROM ml_stat__cif_curve(durations,statuses,arms,allow_empty)
), moments AS (
 SELECT *,scale*target AS w,scale*(target+other)*inv_s*inv_s AS q FROM weights
), estimates AS (
 SELECT *,sum(w*(1+2*cif*inv_s)+q*cif*cif) OVER hist
 -2*cif*sum(w*inv_s+q*cif) OVER hist+cif*cif*sum(q) OVER hist AS estimate
 FROM moments WINDOW hist AS (PARTITION BY arm,cause ORDER BY t ROWS UNBOUNDED PRECEDING)
), jumps AS (
 SELECT arm,cause,t,cif,events,coalesce(last_value(CASE WHEN events>0 THEN
 CASE WHEN NOT isfinite(estimate) OR estimate < -1e-10 THEN error('unstable CIF variance') ELSE greatest(0,estimate) END END IGNORE NULLS)
 OVER (PARTITION BY arm,cause ORDER BY t ROWS UNBOUNDED PRECEDING),0.0) AS variance FROM estimates
)
SELECT *,lag(variance,1,0.0) OVER (PARTITION BY arm,cause ORDER BY t) AS variance_before,
 sqrt(variance) AS std_error FROM jumps ORDER BY cause,arm,t;

CREATE OR REPLACE TEMP MACRO ml_stat_cif_variance(durations,statuses,arms) AS TABLE
FROM ml_stat__cif_variance(durations,statuses,arms,false);
