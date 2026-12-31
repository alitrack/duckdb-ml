# Cumulative incidence with competing risks

Read [competing_cif.sql](competing_cif.sql) in DuckDB. No extensions are needed. Supply one row per subject at baseline, with a finite nonnegative follow-up time, a status and a nonblank group. Status 0 denotes right censoring. Positive integer codes through 2147483647 identify mutually exclusive first events. Use the same unique ordering key for all three arrays. For a single cohort repeat one group label.

```sql
FROM ml_stat_competing_cif([1,1,2,3],[1,2,0,1],['A','A','A','A']);
FROM ml_stat_cif_points([1,1,2,3],[1,2,0,1],['A','A','A','A']);
```

`ml_stat_competing_cif` gives one row per group, globally observed cause and distinct group time, including censor-only times. At time t, `risk` includes everyone followed to at least t, including same-time censors. `events`, `competing` and `censored` count exits at t. `s_before` and `survival` are all-cause event-free probabilities immediately before and after t. The Aalen–Johansen increment is `s_before * events / risk`. Adding it to `cif_before` gives `cif`. In the example, both causes reach 0.25 at time 1. At time 3 the first cause reaches 0.75 and the second stays at 0.25.

`ml_stat_cif_points` emits `CIF`, `Time`, `ID` for step plots. ID joins the group and cause with a space. Keep the returned order, including duplicate times for the start, left and right jump limits, and the end of follow-up. After storage, order by ID, Time and CIF to restore each curve. A cause absent in one group has a zero line through that group's last observation. At least one cause must be observed across the entire input.

The [test](../tests/competing_cif.sql) checks synthetic points against R `cmprsk` 2.2-11 `cuminc` and checks probability conservation. Run `sh tests/run.sh` at the `statistics/` directory. This method estimates unweighted curves with no delayed entry.
## Variance and Gray tests

`ml_stat_cif_variance` uses the same three inputs and needs only native DuckDB. It returns the variance before and after each time and the post-jump standard error. Each prior exit contributes a squared linear function of the current CIF. The SQL sums three coefficients with separate finite-sample corrections for tied target events and tied competitors. Variance stays constant between target jumps. Tiny negative roundoff through 1e-10 is clipped to zero.

```sql
FROM ml_stat_cif_variance([1,1,2,3],[1,2,0,1],['A','A','A','A']);
```

For group comparison load a trusted local `ml` build exposing `ml_gray_test`, then read [gray.sql](gray.sql). No released build is assumed. Run `ML_EXTENSION=/absolute/path/to/ml.duckdb_extension sh tests/gray.sh` for the separate regression checks.

```sql
FROM ml_stat_gray_test([0,1,1,2,3,3,1,2,3,4],[1,1,2,0,0,2,0,1,0,0],['A','A','A','A','A','A','B','B','B','B']);
```

Gray's unstratified K-sample test uses rho=0 and returns one omnibus chi-square statistic per cause, K-1 degrees of freedom and an unadjusted upper-tail p-value. It accepts 2–64 groups and 1–64 observed causes. The example gives statistics 0.1057666 and 1.5154206. Inspect `status` first. Singular or unstable results have NULL statistics and p-values, including cases where `cmprsk` uses the sentinel statistic -1. For covariate effects, see [Fine–Gray regression](fine_gray.md). Neither interface exports R objects.
