# Survival calibration at a fixed horizon

Compare the mean predicted event risk in each bin with its observed incidence. Plot `mean_predicted` on the horizontal axis and `mean_observed` on the vertical axis with the identity line as reference. A positive `calibration_gap` means the model underestimated risk in that bin.

```sql
.read methods/competing_cif.sql
.read methods/survival_calibration.sql
FROM ml_stat_survival_calibration([1,2,3,4,1,2,3,4],[1,0,1,0,0,1,1,0],[0,.1,.2,.5,.6,.7,.8,1],3,2,'equal_width');
FROM ml_stat_survival_calibration([1,2,3,4,1,2,3,4],[1,0,1,0,0,1,1,0],[0,.1,.2,.5,.6,.7,.8,1],3,2,'equal_width',1,'complete_case');
```

For the first bin the default keeps four people and estimates 0.625 incidence at time 3. The complete-case calculation uses three and returns 2/3. The predicted mean changes too. Compare estimators on the same validation data and report exclusions.

Pass aligned arrays of follow-up times, statuses and event probabilities followed by the evaluation time. Use one unique subject key to order all arrays. For each model and horizon, use `1-survival` from `ml_stat_score_cox` for a single event or `cif` from `ml_stat_score_fine_gray` for the chosen target. Check model follow-up first. Use held-out predictions to evaluate generalization. The optional arguments in order are

* `bins` defaults to 10 and accepts integers 1 through 1000.
* `binning` defaults to `quantile` (R type 7). Duplicate cuts collapse. Fewer than three distinct breaks trigger `equal_width` over [0,1]. Both rules include the right edge and the first left edge. Empty bins are omitted. `binning_used`, `lower_edge` and `upper_edge` describe the actual bins.
* `target_code` defaults to 1. Use 0 for right censoring and positive integer codes for mutually exclusive first events.
* `estimator` defaults to `aj`. The Aalen–Johansen estimator reduces to one minus Kaplan–Meier for a single event. `se_observed` uses the [CIF variance](competing_cif.md) with tied-event corrections. Assume independent censoring within bins. A bin ending before the horizon returns NULL for incidence, its standard error and the gap. An observed zero can have zero estimated standard error and does not rule out risk.
* `complete_case` reproduces the single-event plot calculation on complete input. Remove subjects censored at or before the horizon **before** computing cuts. Use the proportion with an event by the horizon and its sample standard deviation divided by the square root of bin size. This can bias calibration. Competing causes and an empty retained cohort are rejected.

`input_n` and `excluded_n` are cohort totals repeated on each row. `n`, `events`, `competing`, `censored` and `at_risk` describe retained subjects per bin. Event and censor counts include the horizon. Risk counts are taken immediately before it. A singleton has NULL standard error. Missing or invalid inputs and horizons outside [0, maximum follow-up] raise errors.

This component supplies curve coordinates for one model at a time. It excludes bootstrap optimism correction, cross-validation refits, smooth calibration, rendering and historical RDS loading.

For pointwise intervals on fixed predictions see [subject bootstrap](bootstrap.md).
