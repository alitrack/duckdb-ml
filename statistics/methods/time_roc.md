# Time-dependent discrimination and prediction error

Load `methods/time_roc.sql` in plain DuckDB. Each call evaluates one marker at one horizon on a validation cohort. Aggregate durations, status codes and scores in the same unique subject order. Use 0 for censoring and positive integers for mutually exclusive first events. The optional last argument is the target cause (default 1). Times are finite and nonnegative. Horizons beyond the maximum observation are rejected.

```sql
from ml_stat_time_roc([1,1,2,3,4,5],[1,0,2,1,0,1],[4,3,1,2,2,4],3.5);
from ml_stat_time_brier([1,1,2,3,4,5],[1,0,2,1,0,1],[.8,.6,.2,.4,.4,.8],3);
```

`ml_stat_time_roc` follows [timeROC](https://github.com/cran/timeROC/blob/master/R/timeROC_3.R) with marginal weights. High values indicate higher risk. Target events strictly before the horizon are cases. Observations exactly at the horizon belong to neither group. Each distinct marker gives a cutoff (`score >= cutoff`). The NULL cutoff is the origin and provides one summary row per call. Ties move together. Trapezoidal areas give half credit for ties.

* `tp` is sensitivity. `fp_1` and `auc_1` compare cases against subjects still event-free after the horizon.
* `fp_2` and `auc_2` also include earlier competing events as controls. In the example AUC changes from 0.472222 to 0.648148. Choose the definition before evaluating models. Missing denominators yield NULL for the affected rates and areas.

`ml_stat_time_brier` requires target probabilities in [0,1]. Use `1-survival` from a single-event Cox prediction or `cif` from Fine–Gray for the corresponding cause. Use predictions at the evaluation horizon within model follow-up. The binary outcome is one for target events **at or before** the horizon. Earlier competing events are known zeros. Sum weighted squared errors over the original cohort and divide by its full size. The example at time 3 gives 0.256667. A zero censoring survival at the horizon returns NULL conservatively.

Both methods assume independent censoring. Estimate pooled censoring survival G on the evaluation cohort with reverse Kaplan–Meier, removing tied events before censoring. Observed events use 1/G(T−), subjects observed beyond the horizon use 1/G(horizon), and earlier censoring contributes zero. No conditional weights, delayed entry, integrated Brier score or rendering are provided.

The fixed regression uses timeROC source with marginal weights obtained directly from the prodlim reverse KM kernel. Brier is checked separately by weighted squared errors. The plot catalog tracks calculations separately from rendering.

## Pointwise intervals and paired comparisons

Load `methods/time_roc.sql` and then `methods/time_auc.sql`. Use two fixed scores for the same subjects in the same order, ideally from held-out predictions. Both markers must have the same direction and horizon. Length checks cannot detect a permuted marker. Supply one shared duration and outcome vector. The last two optional arguments are target cause (default 1) and confidence (0.90, 0.95 or 0.99, default 0.95).

```sql
FROM ml_stat_time_auc_ci([1,2,3,4,5,6,7,8],[1,0,3,1,3,1,0,1],[4,3,1,2,2,4,1,3],5.5);
FROM ml_stat_compare_time_auc([1,2,3,4,5,6,7,8],[1,0,3,1,3,1,0,1],[4,3,1,2,2,4,1,3],[1,3,2,4,3,1,2,4],5.5);
```

`def` selects the two control definitions above. The single-marker call returns AUC, standard error and an untruncated pointwise Wald interval in probability units. With small samples the limits may exceed [0,1]. In the paired call, `difference` and its limits refer to A minus B. The unadjusted two-sided test uses the sample standard deviation of paired influence differences divided by the square root of cohort size as its standard error. `z` and `p_value` are NULL when that error is at most 1e-14. Neither simultaneous bands nor multiplicity adjustment is included. Training uncertainty is excluded.

The calculation uses weighted midranks and time-ordered sums. For distinct times away from horizon events the reference is [timeROC](https://github.com/cran/timeROC/tree/master/R) with `iid=TRUE` and marginal censoring. In the competing-control definition the denominator is F times (1−F), with F the estimated target incidence. A constant marker gives zero influence. If censoring survival is zero the point estimate is retained where defined but inference is unavailable.

With repeated follow-up times or an event exactly at the horizon, the method differentiates the actual normalized weighted case-control statistic. This avoids order-dependent censoring updates and respects the strict horizon boundary. For a censoring block of size d among r at risk after tied events, the log inverse-weight derivative for one subject is its censor indicator divided by (r−d) minus its at-risk indicator times d/[r(r−d)]. Only later weighted observations contribute. These grouped standard errors can differ from timeROC. The fixed grouped test uses values checked by independent subject-weight perturbation.
