-- One record per group and distinct observed/requested time. Requires ml_km_summary.
CREATE OR REPLACE TEMP MACRO ml_stat_km_grouped(labels, durations, statuses, ticks) AS TABLE
WITH args AS (
 SELECT labels::VARCHAR[] AS gs, durations::DOUBLE[] AS ts,
        statuses::DOUBLE[] AS es, ticks::DOUBLE[] AS grid
), checked AS MATERIALIZED (
 SELECT * FROM args WHERE CASE
   WHEN NOT coalesce(len(gs)>0 AND len(gs)=len(ts) AND len(gs)=len(es),false)
     THEN error('km_grouped: expected equal nonempty subject lists')
   WHEN len(list_filter(gs, lambda v: v IS NULL OR trim(v)=''))>0
     THEN error('km_grouped: missing group')
   WHEN len(list_filter(ts, lambda v: v IS NULL OR NOT isfinite(v) OR v<0))>0
     THEN error('km_grouped: invalid time')
   WHEN len(list_filter(es, lambda v: v IS NULL OR v NOT IN (0,1)))>0
     THEN error('km_grouped: expected 0/1 events')
   WHEN grid IS NULL OR len(grid)=0 OR len(list_distinct(grid))<>len(grid)
     OR len(list_filter(grid, lambda v: v IS NULL OR NOT isfinite(v) OR v<0))>0
     THEN error('km_grouped: expected distinct finite nonnegative ticks')
   ELSE true END
), subjects AS (
 SELECT unnest(gs) AS arm, unnest(ts) AS t, unnest(es) AS e,
        generate_subscripts(gs,1) AS pos FROM checked
), fits AS MATERIALIZED (
 SELECT arm, count(*) AS n, max(t) AS last_seen,
   ml_km_summary(json_object('time',list(t ORDER BY pos),'event',list(e ORDER BY pos))::VARCHAR)
     ::JSON::STRUCT(first_at_half DOUBLE,curve STRUCT(time DOUBLE,risk BIGINT,events BIGINT,censored BIGINT,
       survival DOUBLE,se DOUBLE,lower DOUBLE,upper DOUBLE)[]) AS fit
 FROM subjects GROUP BY arm
), points AS (
 SELECT arm, unnest(fit.curve) AS pt FROM fits
), timeline AS (
 SELECT coalesce(p.arm,g.arm) AS arm, coalesce(p.pt.time,g.tick) AS t,
        g.tick IS NOT NULL AS requested, p.pt IS NOT NULL AS observed,
        coalesce(p.pt.events,0) AS events, coalesce(p.pt.censored,0) AS censored, p.pt
 FROM points p FULL JOIN (SELECT arm,unnest(grid) AS tick FROM fits CROSS JOIN checked) g
 ON p.arm=g.arm AND p.pt.time=g.tick
), steps AS (
 SELECT *, last_value(pt IGNORE NULLS) OVER w AS current_pt
 FROM timeline WINDOW w AS (PARTITION BY arm ORDER BY t ROWS UNBOUNDED PRECEDING)
)
SELECT arm,t,observed,requested,t>last_seen AS beyond_followup,n,
       CASE WHEN observed THEN current_pt.risk WHEN current_pt IS NULL THEN n
            ELSE current_pt.risk-current_pt.events-current_pt.censored END AS risk,events,censored,
       coalesce(current_pt.survival,1.0) AS survival,
       CASE WHEN current_pt IS NULL THEN 0.0 ELSE current_pt.se END AS se,
       CASE WHEN current_pt IS NULL THEN 1.0 ELSE current_pt.lower END AS lower,
       CASE WHEN current_pt IS NULL THEN 1.0 ELSE current_pt.upper END AS upper,
       fit.first_at_half AS first_at_half
FROM steps JOIN fits USING(arm) ORDER BY arm,t;
