# Decision curves at a fixed horizon

```sql
.read methods/competing_cif.sql
.read methods/survival_dca.sql
FROM ml_stat_survival_dca([1,2,3,4],[1,0,1,0],[.8,.7,.5,.1],3,[0,.5,.9]);
FROM ml_stat_survival_dca([1,2,3,4],[1,0,1,0],[.8,.7,.5,.1],3,[0,.5,.9],1,'complete_case');
```

Supply follow-up times, statuses and absolute risks ordered by the same unique subject key, then the horizon and 1 to 1000 strictly increasing thresholds in [0,1). Zero selects everyone. At one the odds are undefined, so the historical plot endpoint filled with zero is rejected. The horizon must be between zero and maximum follow-up. Use held-out `1-survival` from `ml_stat_score_cox` for a single event or `cif` from `ml_stat_score_fine_gray` for the target cause. Check prediction support first. Compare models on the same cohort, target and horizon. Run once per model.

Status zero means right censoring. Positive integers identify mutually exclusive first events. The sixth argument `target_code` defaults to 1. The last argument `estimator` selects the method.

* `aj` keeps everyone. Estimate target incidence through the horizon in the full cohort and separately among people with risk at least the threshold. Aalen–Johansen reduces to one minus Kaplan–Meier for one event. Assume independent censoring within each population. If a nonempty selected group ends before the horizon, its model benefit is NULL. An empty group has zero benefit and undefined incidence.
* `complete_case` accepts a single cause. Remove subjects censored at or before the horizon, then use event proportions among retained subjects. This reproduces the multi-model plot calculation for complete inputs below threshold one. Exclusions may introduce bias. An empty retained cohort raises an error.

Plot `model`, `treat_all` and `treat_none` against `threshold`. Negative benefits are retained. For selected fraction `q = selected / n` and selected incidence `r`, the estimated true and false positive fractions of the retained cohort are `q*r` and `q*(1-r)`. Net benefit subtracts the latter weighted by threshold odds from the former. Treating everyone uses `q=1` and full retained prevalence. Treating nobody gives zero. At 0.5 in the first example the model yields 0.75 versus 0.25 for treating everyone. These synthetic estimates illustrate the calculation only.

The calculation follows the conditional-risk approach in [dcurves 0.5.1](https://github.com/cran/dcurves/blob/0.5.1/R/test_consequences.R). It materializes selected subjects per threshold. Split large grids into ordered batches to limit memory. No bootstrap intervals, model fitting, rendering or historical object loading.

For pointwise intervals on fixed predictions see [subject bootstrap](bootstrap.md).
