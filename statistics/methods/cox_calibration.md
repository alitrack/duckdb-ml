# Bootstrap correction for a grouped Cox calibration curve

The horizontal axis is **predicted survival** at one horizon. The vertical axis is Kaplan–Meier survival. Use [fixed-risk intervals](bootstrap.md) separately for uncertainty conditional on supplied event probabilities. To display event risk instead, complement both axes and reverse the point order.

## Run

Load a trusted `ml` build with `ml_cox_summary` and `ml_concordance` in the DuckDB CLI. The full suite uses local duckdb-ml build from this revision with Efron support. The test entry point is `ML_EXTENSION=/absolute/path/to/ml.duckdb_extension sh tests/cox_validation.sh`. Use your own trusted build.

```sql
.read methods/bootstrap.sql
.read methods/cox_validation.sql
.read methods/cox_calibration.sql
FROM ml_stat_calibrate_cox([1,2,3,4,5,6,7,8],[1,1,1,1,1,0,0,0],[[1],[0],[0],[1],[1],[0],[1],[0]],4,8,500,42);
FROM ml_stat_cox_calibration_points([1,2,3,4,5,6,7,8],[1,1,1,1,1,0,0,0],[[1],[0],[0],[1],[1],[0],[1],[0]],4,8,500,42);
```

The small example has one group. See the [three-group regression fixture](../tests/cox_calibration.sql) for a complete example with 60 synthetic subjects. Supply positive follow-up times, binary events (0 for right censoring), fixed numeric feature rows and a positive horizon within follow-up. Use the same unique subject ordering throughout. Optional arguments are target group size (default 150, integer ≥2), repeats (200) and seed (42), followed by `ties` (`'breslow'` by default). Append `, ties := 'efron'` inside any calibration call to change the original fit and all refits. A conflicting method in a successful report raises an error. Use independent subjects and assume independent censoring within groups. Each call runs its own deterministic fits. Keep the same seed to replay them.

## Interpretation

1. Fit an unpenalized Cox model and estimate cumulative baseline hazard from that fit's risk sets through the horizon. For d deaths, risk weight S and death weight D at one time, add `d/S` for Breslow or sum `1/(S-j*D/d)` for j from 0 through d−1 for Efron. Same-time censors contribute to S only. Score survival as `exp(-H0 * exp(xβ))`. Form `max(1, floor(n / group_size))` groups, capped by rejecting requests above 1000. Take type-7 quantiles of the original predicted survivals augmented with 0 and 1. Collapse duplicate cuts. Intervals include the left boundary and the last includes 1. Predictions below 1e-10 are treated as zero for grouping and averaging.
2. Refit on each [subject bootstrap](bootstrap.md) sample. Use that fit's coefficients and baseline for both the sample and the original cohort. Assign both sets of predictions to the original cuts. Estimate KM within each group, including events through the horizon with a 1e-6 time tolerance. Groups with fewer than two members lack a KM estimate. Follow-up ending early is usable only if KM has reached zero.
3. Compute the gap `KM − mean predicted survival` on each side. The average paired difference `training gap − original cohort gap` is `mean_optimism`. Subtract it from the original KM estimate to get `corrected`. Values outside [0,1] are retained. The sign may differ across groups.

`ml_stat_cox_calibration_runs` includes the original fit as replicate zero and reports both sides per group. `fit_status` distinguishes fewer than five events, short training follow-up and fit failures in that order. The original cohort needs at least five events and a successful fit. Numerical overflow aborts the call. `ml_stat_calibrate_cox` reports `requested = valid + excluded_fits + unpaired` per group. Only usable pairs enter the mean. Missing original KM or fewer than 100 valid pairs leave `corrected` NULL. This reporting floor does not ensure stability. Review exclusions before interpreting results.

`ml_stat_cox_calibration_points` returns `series`, `point_id`, `x`, `y`. Draw `apparent` and `corrected` in point order, keep gaps for NULL values and join the `ideal` endpoints (0,0) and (1,1).

## Reference and limits

The grouped method follows [rms 6.7-1 calibrate.cph](https://github.com/cran/rms/blob/6.7-1/R/calibrate.cph.s) with KM groups and observed-minus-predicted differences. Reference checks used `survival::coxph` with both tie methods, `basehaz`, `rms` groupkm source and Hmisc cut2 on identical resampling indices. The default cph tie method can differ. This component excludes hare smoothing, variable selection, strata, weights, imputation, confidence bands, saved R objects and rendering. It does not claim full package equivalence.
