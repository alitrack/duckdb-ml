# Batch univariable Cox regression

Load a trusted `ml` build exposing `ml_cox_summary` and read [cox_screen.sql](cox_screen.sql). Each numeric column gets a separate, unadjusted model. The four-argument form defaults to Breslow and keeps the original request format. For Efron and the full test suite use local `duckdb-ml` build from this revision or an equivalent build. A 0/1 indicator estimates the hazard ratio for 1 versus 0.

```sql
CREATE TEMP TABLE results AS FROM ml_stat_cox_screen(
 ['marker','constant'],[1,1,2,2,3,3,4,4],[1,1,1,0,1,1,1,0],
 [[1,3],[0,3],[0,3],[1,3],[1,3],[0,3],[0,3],[1,3]]);
SELECT feature_id,covariate,n,events,excluded,status FROM results ORDER BY feature_id;
SELECT covariate,hr,lower95,upper95,p FROM results WHERE status='ok' ORDER BY feature_id;
```

The marker has HR 0.5. The constant remains in the audit output with NULL estimates. Use the second query for forest plot data with a logarithmic HR axis and reference line at 1. Report failed fits alongside the plot.

To use Efron, append `, ties := 'efron'` after the feature matrix inside `ml_stat_cox_screen(...)`. The choice applies to the entire batch. Only `'breslow'` and `'efron'` are accepted. Efron runs a small synthetic capability check before fitting the columns. An unsupported build or a successful fit reporting a different method aborts the batch. Record the method alongside exported results because the output schema is unchanged.

Use one row per independent subject. Build the time, event and feature arrays with the same unique key and filter, e.g. `list(t ORDER BY id)`, `list(e ORDER BY id)` and `list([age,marker] ORDER BY id)`. Names must be distinct and nonblank. All times must be positive and finite. Events must be 1 for failure or 0 for right censoring. Invalid outcomes or incompatible input dimensions abort the batch.

`feature_id` is the one-based input column. Only SQL NULL predictors are omitted, separately for each column. `n` and `events` count retained rows and events before fitting. `excluded` counts omissions. Different columns may use different subjects. `all_missing`, `constant`, `no_events` and `nonfinite` indicate unusable columns. `fit_failed` covers solver errors, including singular information or nonconvergence. For the underlying error run `ml_cox_summary` on that column alone with the same rows. Inputs must be numeric before calling the macro.

Successful fits include log hazard ratio `beta`, its standard error `se`, Wald `z`, per-unit `hr`, 95% Wald limits and raw two-sided `p`. Multiple testing and confounding require separate assessment. There is no automatic variable selection, factor grouping, subgroup analysis, weighting or time-dependent modeling. Wide inputs expand to one observation per subject and feature. Split very wide matrices by column if needed.

Run `sh tests/cox_screen.sh` with `ML_EXTENSION` pointing to an absolute path to the trusted build and optional `DUCKDB_BIN`. The [fixture](../tests/cox_screen.sql) uses synthetic data and R survival 3.5-8 reference values.
