-- Explicit knots, Hmisc norm=2. Use linear extrapolation beyond the last knot.
CREATE OR REPLACE TEMP MACRO ml_stat__rcs_term(v,a,b,c,w) AS (
 CASE WHEN v IS NULL THEN NULL
 WHEN v<=a THEN 0.0
 WHEN v>=c THEN ((b-a)/w)*((c-a)/w)*((c-a)+(c-b))
   + (3*((b-a)/w)*((c-a)/w))*(v-c)
 WHEN v<=b THEN (v-a)*pow((v-a)/w,2)
 ELSE (b-a)*(pow((b-a)/w,2)+3*((b-a)/w)*((v-b)/w)
           +pow((v-b)/w,2)*(3-(v-b)/(c-b))) END
);

CREATE OR REPLACE TEMP MACRO ml_stat_rcs_basis(variable0,knots0,values0) AS TABLE
WITH raw AS (SELECT variable0::VARCHAR AS nm,knots0::DOUBLE[] AS k,values0::DOUBLE[] AS xs),
valid AS MATERIALIZED (
 SELECT *,k[-1]-k[1] AS span0 FROM raw WHERE CASE
 WHEN nm IS NULL OR trim(nm)='' OR xs IS NULL OR len(xs)=0 THEN error('rcs: invalid input')
 WHEN k IS NULL OR len(k)<3 OR list_sort(k)<>k OR list_unique(k)<>len(k)
 OR NOT isfinite(k[-1]-k[1]) THEN error('rcs: expected increasing finite knots')
 WHEN len(list_filter(xs,lambda v:NOT isfinite(v)))>0 THEN error('rcs: nonfinite data')
 ELSE true END
), expanded AS MATERIALIZED (
 SELECT nm,k,list_transform(xs,lambda x:list_prepend(x,list_transform(k[:-3],
   lambda t:ml_stat__rcs_term(x,t,k[-2],k[-1],span0)))) AS xx FROM valid
)
SELECT nm AS variable,k AS knots,
 list_transform(range(1,len(k)),lambda j:'rcs2-v1:'||nm||':'||k::VARCHAR||':'||j::VARCHAR) AS names,
 list_transform(range(1,len(k)),lambda j:[]::VARCHAR[]) AS levels,xx AS features
FROM expanded WHERE CASE WHEN len(list_filter(flatten(xx),lambda z:NOT isfinite(z)))>0
 THEN error('rcs: numerical overflow') ELSE true END;
