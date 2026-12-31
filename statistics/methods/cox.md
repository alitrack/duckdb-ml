# Cox survival prediction

Load a trusted `duckdb-ml` build with `ml_cox_summary`. For `ties := 'efron'` use the local `duckdb-ml` build from this revision. The four-argument call retains Breslow and sends the legacy request. Read [cox_fit.sql](cox_fit.sql) in DuckDB. Use one row per subject, positive times, 1 for events and 0 for right censoring. Aggregate all arrays using the same unique ordering key. The feature names identify the ordered numeric columns. Apply any encoding and scaling consistently before fitting and prediction.

```sql
CREATE TEMP TABLE fitted AS SELECT * FROM ml_stat_fit_cox(
  ['x'], [1,1,1,1,3,3], [1,1,1,0,0,0], [[1],[1],[0],[0],[1],[0]]);
SELECT report, model.beta, model.baseline FROM fitted;
COPY (SELECT model FROM fitted) TO 'cox.parquet' (FORMAT PARQUET);
```

The JSON report and typed model come from one Newton fit. The model kind records the tie method as `cox-breslow-v1` or `cox-efron-v1`. The requested method must match the extension report.

To fit the same data with Efron ties, run this in the training session.

```sql
CREATE TEMP TABLE ef AS FROM ml_stat_fit_cox(
  ['x'], [1,1,1,1,3,3], [1,1,1,0,0,0], [[1],[1],[0],[0],[1],[0]], ties := 'efron');
COPY (SELECT model FROM ef) TO 'ef.parquet' (FORMAT PARQUET);
```

`baseline.hazard` is **cumulative** hazard at zero covariates, aligned with R `basehaz(centered=FALSE)`. For each observed time let S be the sum of exp(xβ) over all subjects still at risk, including same-time censors. Let d count the deaths and D be the sum of exp(xβ) over those deaths. Breslow adds d/S. Efron sums `1 / (S − (j/d) D)` for j from 0 through d−1. Only deaths are discounted. Censor-only times preserve the preceding estimate. The artifact includes aggregate event times and counts. Protect it as study data.

In a new DuckDB session read [cox_score.sql](cox_score.sql). Scoring requires only DuckDB and the saved model.

```sql
SELECT * FROM ml_stat_score_cox((SELECT model FROM read_parquet('cox.parquet')),
  ['x'], [[0],[1]], [0,1,2,3,4]);
```

For Efron replace `cox.parquet` with `ef.parquet` in the scoring example. At time 1 the Efron baseline cumulative hazard is 0.382567703 and the two survival probabilities are 0.682107709 and 0.407492228. The scorer uses the stored curve directly for either kind.

`row_id` indexes the input rows starting at 1. Keep the corresponding external keys. `t` is the requested time. The shared grid must contain distinct nonnegative finite times. For log relative risk η the cumulative hazard is H₀(t) exp(η) and survival is exp(−H₀(t) exp(η)). Before the first event survival is 1. At an event the estimate includes that event. After the maximum follow-up, `beyond_followup` flags a carried-forward value. Do not interpret it as evidence beyond observation. For the example at time 1, H₀ is 1/3 and survival is approximately 0.716531 and 0.513417.

This is an unweighted, unstratified proportional hazards model with fixed covariates and exact equality of observed times. No delayed entry, competing risks, individual prediction intervals, encoding pipeline or continued training. Use well-scaled features. Exponent overflow or zero risk from underflow is rejected. Reload only trusted, intact artifacts. Name checks cannot detect mislabeled values.

Run `sh tests/cox_prediction.sh` from the repository with `ML_EXTENSION` set to an absolute path to the trusted Efron-capable local binary and optionally `DUCKDB_BIN` set to the CLI. The [regression fixture](../tests/cox_prediction.sql) includes R survival 3.5-8 reference values.
