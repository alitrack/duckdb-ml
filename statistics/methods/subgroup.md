# Subgroup estimates and interaction tests

Load the trusted local `duckdb-ml` build from this revision first. This revision requires `ml_count_summary` when binding the subgroup macro, including for older methods. Pair it with the matching extension build. The build must support `lr_last` for logistic and Cox fits and `f_last` for OLS. From the `statistics/` directory run the synthetic example below.

```sql
.read methods/subgroup.sql
.read tests/subgroup.sql
SELECT category,n,events,measure,ratio,lower95,upper95,p,status,
 IF(row_id=0,interaction_p,NULL) AS p_interaction
FROM forest WHERE method='logit' ORDER BY row_id;
```

`ml_stat_subgroup_forest(method, modifier, levels, groups, exposure, outcome, time0 := [], adjust0 := [])` accepts parallel subject lists sorted by the same unique key. Call once per categorical modifier and preserve its declared level order. The first level is the interaction reference. Supply numeric exposure values, including 0/1 for binary comparisons. Ratios are per one-unit increase. Optional adjustment rows must be rectangular numeric lists. Encode factors before calling. Omit the modifier from adjustment rows.

Use `logit` with binary outcomes and empty times, or `efron` or `breslow` with complete 0/1 event flags and positive right-censored times. Missing exposure, group or adjustment cells exclude subjects from every fit for that modifier. `excluded` is the number excluded from the input cohort, repeated per row. Unknown levels and invalid outcomes are errors.

Row zero has a null category and fits exposure plus optional adjustments on all retained subjects. Each later row refits that formula independently in one level, allowing adjustment coefficients and Cox baseline hazards to vary. `n` and `events` use the corresponding analysis sample. For logistic and Cox fits report `ratio` and its 95% Wald limits on a log axis with a reference at 1. `p` is the two-sided coefficient test.

For `gaussian`, supply a complete finite response and empty times. Read `beta` with t-based 95% limits on a linear axis centered at zero. `events` and `ratio` are null. The pooled interaction uses a partial F test with `interaction_df` numerator and `interaction_df2` denominator degrees of freedom. Read `interaction_f` instead of `interaction_chisq`.

For `poisson` and `quasipoisson`, supply integer counts with equal exposure and empty times. `events` is the sum of counts and can exceed `n` (total at most 2^53−1). `MR` is the ratio of expected counts per unit increase. Poisson uses normal intervals on the log scale and a likelihood ratio interaction test. Quasi-Poisson uses t intervals and an F test with the pooled full model's Pearson dispersion. Each stratum estimates its own dispersion for its slope. A failed joint test does not invalidate a successful stratum fit.

```sql
FROM ml_stat_subgroup_forest('poisson','arm',['A','B'],
 ['A','A','A','A','A','A','B','B','B','B','B','B'],
 [0,0,0,1,1,1,0,0,0,1,1,1],[1,2,3,3,4,8,6,7,5,2,4,3]);
```

For a linear trend, use `ml_stat_trend_scores(values, levels, scores0 := [])` as exposure. Declare levels in order. Defaults are 1 through K. Custom scores must be finite, nonconstant and aligned with levels. Use increasing scores for an increasing exposure scale. NULL observations remain NULL, unknown values raise an error. The slope p-value tests a linear trend per score unit, distinct from an omnibus categorical test. Qualify outer column names in lateral calls.

```sql
FROM ml_stat_subgroup_forest('gaussian','arm',['A','B'],
 ['A','A','A','A','B','B','B','B'],
 ml_stat_trend_scores(['L','M','H','X','L','M','H','X'],['L','M','H','X']),
 [4,2,3,0,-2,1,0,3]);
```

The pooled test (likelihood ratio for logistic and Cox fits) compares exposure + adjustments + group with the same model plus all exposure-by-group products. It uses a common adjustment effect and, for Cox, a common baseline. Display the repeated `interaction_p` once per modifier. With K observed declared levels the test has K−1 degrees of freedom. The p-values are unadjusted for multiplicity.

Check `status` and `interaction_status` separately. Keep counts for failed rows and leave estimates blank. `empty`, `empty_level`, `constant_exposure`, `no_outcome_variation` and `fit_failed` indicate insufficient data or an unsuccessful fit. An absent declared level suppresses the pooled test. A failed separate fit need not invalidate the pooled fit. `fit_failed` alone does not identify a cause.

Run `ML_EXTENSION=/absolute/path/to/ml.duckdb_extension sh tests/subgroup.sh` with optional `DUCKDB_BIN`. The resulting Parquet file holds forest data for an independent reader. The SQL excludes model prediction, trend tests, survey weighting and non-binomial GLMs.

## Render a forest plot

Export all rows from one fit, including row zero and failed levels. Keep the original column names, numeric types and nulls. Never combine cohorts, even if their labels match. The renderer checks counts and shared fields but cannot verify provenance.

```sql
COPY (SELECT * FROM forest WHERE method='logit') TO 'rows.json' (FORMAT JSON, ARRAY true);
```

Serve the JSON and this example from the `statistics/` directory on the same local origin. Use a classic script in a browser with Canvas and SVG support. The renderer needs no network, database or statistical runtime once the array is available.

```html
<script src="methods/forest.js"></script>
<main></main>
<script>
fetch('rows.json').then(response => response.json()).then(rows => {
  const plot = forestSVG(rows)
  document.querySelector('main').append(plot)
  const xml = new XMLSerializer().serializeToString(plot)
  const link = document.createElement('a')
  link.href = URL.createObjectURL(new Blob([xml], {type:'image/svg+xml'}))
  link.download = 'forest.svg'
  link.textContent = 'Save SVG'
  document.querySelector('main').append(link)
})
</script>
```

The layout uses browser font metrics. Use horizontal scrolling for long labels. A single interaction result applies to the whole plot. Failed fits keep their counts and status. MR, OR and HR require positive finite limits. Beta accepts signed finite limits. RR, configurable column mappings and full theme controls remain outside this renderer.

Open `tests/forest.html` to run the synthetic browser checks (`body.dataset.result` should be `pass`). For integration run `ML_EXTENSION=/absolute/path/to/ml.duckdb_extension sh tests/forest.sh` with Chromium and GNU base64. Optional overrides are `DUCKDB_BIN` and `CHROMIUM_BIN`. The test uses a new DuckDB process to read Parquet and writes six self-contained SVG files under the printed directory.

## R reference

Run in an empty directory. Each output lists overall followed by groups 2, 1 and 3. The columns are n, events, beta, SE, ratio, lower and upper limits, coefficient p, interaction chi-square and interaction p.

```r
library(survival)
i=1:480
x=(i*37)%%11/5-1
z=i%%7-3
g=i%%3+1
y=as.numeric((i*47+i*i)%%103<48+z*3+x*(g-2)*26)
t=1+(i*13)%%29+floor((x+1)*(g-1)*3)
e=as.numeric(i%%4!=0)
x[i%%23==0]=NA; z[i%%31==0]=NA; g[i%%19==0]=NA
for(adj in 0:1)for(m in c('logit','efron','breslow')) {
 d=na.omit(data.frame(x,z=if(adj)z else 0,g=factor(g,levels=c(2,1,3)),t,e,y))
 fit=function(rhs,dd=d){
  f=as.formula(paste(if(m=='logit')'y' else 'Surv(t,e)','~',rhs,if(adj)'+z' else ''))
  if(m=='logit')glm(f,data=dd,family=binomial(),control=glm.control(epsilon=1e-15)) else
  coxph(f,data=dd,ties=m,control=coxph.control(eps=1e-10,toler.chol=1e-13))
 }
 lr=2*(as.numeric(logLik(fit('x*g')))-as.numeric(logLik(fit('x+g'))))
 out=t(sapply(c(0,2,1,3),function(v){
  a=if(v==0)d else d[d$g==v,];o=fit('x',a);b=coef(o)['x'];s=sqrt(vcov(o)['x','x'])
  c(nrow(a),sum(if(m=='logit')a$y else a$e),b,s,exp(b),exp(b-qnorm(.975)*s),exp(b+qnorm(.975)*s),2*pnorm(-abs(b/s)),lr,pchisq(lr,2,lower.tail=FALSE))
 }))
 write.table(out,paste0(m,adj),row.names=FALSE,col.names=FALSE)
 print(c(m,adj,out[1,c(1,9,10)]))
}
```
