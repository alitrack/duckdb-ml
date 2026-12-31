# Proportional hazards diagnostics

Load a trusted local `ml` build exposing `ml_cox_zph` and read [cox_ph.sql](cox_ph.sql) and [cox_ph_long.sql](cox_ph_long.sql) in DuckDB. The prediction artifact alone lacks the individual risk sets. Supply original subject-level arrays in the same unique key order, including censored subjects. This call fits once. Do not combine its results with coefficients from another model.

```sql
CREATE TEMP TABLE ph AS FROM ml_stat_cox_ph(
 ['x'], [1,1,2,2,3,3,4,4], [1,1,1,0,1,1,1,0],
 [[1],[0],[0],[1],[1],[0],[0],[1]], 'km');
SELECT unnest(tests,recursive:=true) FROM ph;
FROM ml_stat_cox_ph_long((SELECT tests FROM ph),(SELECT residuals FROM ph));
```

The test table includes one score test per numeric column and a joint `GLOBAL` test. A small p-value suggests time variation on the chosen axis. A large value does not establish proportional hazards. `variance` gives the residual scaling matrix. `report` includes the fitted coefficients.

Plot `residual_scaled` against `time` for each covariate. It includes the fitted coefficient as in `cox.zph` y. `residual_raw` is the observed value minus the risk-weighted mean. `time_raw` is the original event time. `row_id` is the one-based input position, including censored rows in the numbering. Use it to resolve ties. `covp` and `global_p` repeat the corresponding test probabilities. Pass the two lists unchanged from the same diagnostic row.

Default `km` uses one minus survival immediately before each event. `rank` uses midranks including censors. `identity` and `log` use positive times and their natural logarithms respectively. Exact ties use Breslow. Only fixed numeric columns, independent right-censored subjects and unit weights are supported. No Efron correction, multi-column term grouping, strata, custom functions or historical R model import. Singular information and constant event axes are rejected.

Run [the fixture](../tests/cox_ph.sql) after loading the SQL macros in a fresh session. It checks against R survival 3.5-8 with `coxph(ties="breslow")` and `cox.zph(terms=FALSE)`.
