# Clinical impact curves from predicted risks

At each threshold plot `high_risk` and `with_event` against `threshold`. Their gap is `without_event`, the estimated number flagged without the target event. Counts are scaled to a reference population, default 1000, and may be fractional. `selected` and `n` are the unscaled high-risk count and retained sample size.

```sql
.read methods/competing_cif.sql
.read methods/survival_dca.sql
.read methods/clinical_impact.sql
FROM ml_stat_binary_cic([0,1,1,0],[0,.5,.5,.8],[0,.5,.8,1]);
FROM ml_stat_survival_cic([1,2,3,4],[1,0,1,0],[.8,.7,.5,.1],3,[.4,.5],100);
FROM ml_stat_survival_cic([1,2,3,4],[1,3,0,3],[.9,.8,.7,.1],3,[.5],800,3);
```

Supply aligned arrays ordered by a unique subject key. Thresholds must be strictly increasing, 1 to 1000 values in [0,1]. The population must be an integer from 1 through 2147483647. Each call handles one model. The shared decision calculation materializes selected rows per threshold, so split large grids into batches when memory is limited.

* `ml_stat_binary_cic(outcomes, probabilities, thresholds, population)` uses observed 0/1 outcomes. Following the cohort opt-in calculation in [rmda 1.6](https://github.com/cran/rmda/blob/1.6/R/subroutines.R), risk must **exceed** the threshold. At 0.5 in the first example only the score of 0.8 qualifies, giving 250 flagged per 1000 and zero flagged with events. [DCA](survival_dca.md) includes ties and excludes threshold one. CIC accepts one and flags nobody.
* `ml_stat_survival_cic(durations, statuses, probabilities, horizon, thresholds, population, target_code, estimator)` defaults to target 1 and `aj`. Use absolute risk by the horizon, such as Cox `1-survival` or Fine–Gray `cif`. Zero denotes right censoring and other positive causes compete with the target. Multiply the scaled high-risk count by Aalen–Johansen incidence among selected subjects, assuming independent censoring within this group. If a nonempty group ends before the horizon, both event components are NULL. An empty group returns zero counts.
* `complete_case` accepts a single cause and excludes censoring at or before the horizon before computing both proportions. Report `excluded_n` because this can bias estimates. The original Cox plotting workflow can refit a binary model after exclusions. Supply its fitted probabilities separately to reproduce that calculation.

These are point estimates for supplied predictions. Model refitting, case-control prevalence correction, opt-out policies, bootstrap intervals, RDS loading and plot rendering are outside scope.

For pointwise intervals on fixed predictions see [subject bootstrap](bootstrap.md).
