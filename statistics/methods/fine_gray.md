# Fine–Gray regression for a specified cause

Load a trusted local `ml` build with `ml_fine_gray` and read [fine_gray.sql](fine_gray.sql). The extension uses `so-survival` and `so-linalg` 0.8.1 (Rust 1.97 or newer). No released binary is assumed. R is only a reference for validation.

```sql
CREATE TEMP TABLE result AS FROM ml_stat_fine_gray(['x0','x1'],[1,1,1,2,2,2,3,3,4,4,5,6],[1,0,3,3,1,0,1,3,0,1,3,1],[[0,1],[1,2],[0,-1],[1,0],[1,-1],[1,1],[0,0],[0,1],[1,0],[1,2],[0,0],[0,-1]],1);
SELECT covariate,beta,shr,se,z,p_value FROM result ORDER BY idx;
SELECT covariate,shr,inverse_shr,lower95,upper95 FROM result ORDER BY idx;
SELECT DISTINCT target,n,events,competing,censored,loglik,lr,df FROM result;
```

Pass unique nonblank names, strictly positive follow-up times, integer outcome codes, a numeric design matrix with one row per person and an optional target (default 1). Aggregate all arrays in the same unique subject order. Zero codes denote right censoring. Positive codes through 2147483647 other than the target denote competing events. Preserve those codes. The example includes five target events, four competitors and three censored subjects. Its first sHR is about 0.946. Changing the target to 3 gives about 0.488.

One unpenalized fit supplies all rows. `shr` is exp(beta), a subdistribution hazard ratio, not a risk ratio. `se` is the censoring-adjusted sandwich standard error on beta. The two-sided Wald p-value is unrounded. Limits are 95% Wald intervals on the sHR scale. `loglik` is the log pseudo-likelihood, `lr` is twice its improvement over the null model and `df` counts coefficients. These model values repeat on each term.

The solver and inverse information come from `so-survival`. The adapter computes the censoring contribution using the prior-competitor contrast in `cmprsk::crr` 2.2-11. The library's own sandwich uses the opposite sign for that contrast. The [fixed regression](../tests/fine_gray.sql) checks both target choices with tied events and censoring. Run `ML_EXTENSION=/absolute/path/to/ml.duckdb_extension sh tests/fine_gray.sh`. R reference fits use tighter convergence than the default. Use raw coefficients and covariance before display rounding.

Assume independent baseline subjects, one pooled censoring distribution and 1–256 fixed numeric predictors, fewer than subjects. Omit the intercept and encode factors before fitting. Time zero is rejected because the R reference can evaluate censoring weights on the other side of a zero-time jump. No delayed entry, time-varying effects, clustered inference, separate censoring strata or RDS export.

## Individual cumulative incidence

Use the current [training SQL](fine_gray.sql) with an `ml_fine_gray` build that returns `center`, `baseline_times`, `centered_subhazard` and `followup`. The earlier inference-only build still supports `ml_stat_fine_gray` with this SQL. Update the SQL together with the extension because older strict JSON casts reject additional fields.

```sql
CREATE TEMP TABLE trained AS FROM ml_stat_fit_fine_gray(['x0','x1'],[1,1,1,2,2,2,3,3,4,4,5,6],[1,0,3,3,1,0,1,3,0,1,3,1],[[0,1],[1,2],[0,-1],[1,0],[1,-1],[1,1],[0,0],[0,1],[1,0],[1,2],[0,0],[0,-1]],3);
SELECT report FROM trained;
COPY (SELECT model FROM trained) TO 'fg.parquet' (FORMAT PARQUET);
```

In a fresh DuckDB process read only [fine_gray_score.sql](fine_gray_score.sql). The model contains the target, ordered feature names, coefficients, training means, target event times, centered cumulative subhazards and last observed follow-up. It supports scoring without the training extension or raw subject records.

```sql
FROM ml_stat_score_fine_gray((SELECT model FROM read_parquet('fg.parquet')),
                     ['x0','x1'],[[0,0],[1,-1]],[0,2.5,5,6,7]);
```

Omit the last argument to evaluate at distinct target event times as in `predict.crr`. A custom grid must contain unique finite nonnegative times. Results are sorted by 1-based input `row_id` and time. Use the training encodings, units and column order. For this example the target is 3. At time 5 the two CIFs are 0.485251 and 0.331996. The curve stays flat at 6, the last observation. At 7 the last value is repeated with `beyond_followup=true`. This flag identifies unsupported follow-up, not a new event estimate.

The cumulative subhazard at time t equals the last centered cumulative subhazard through t times `exp((x - center) dot beta)`. It starts at zero. The CIF is `1 - exp(-subhazard)`, evaluated by a cubic expansion below 1e-5 to avoid cancellation. Each model estimates one cause. Separate cause models need not sum to a valid joint distribution. This version provides point estimates only. The artifact cannot resume training.

Run `ML_EXTENSION=/absolute/path/to/ml.duckdb_extension sh tests/fine_gray_prediction.sh` to check the R reference, time grid, independent Parquet replay and invalid inputs.
