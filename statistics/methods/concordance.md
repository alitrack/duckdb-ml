# Harrell concordance for right-censored outcomes

Load a trusted `ml` build with `ml_concordance` and read [concordance.sql](concordance.sql).

```sql
FROM ml_stat_harrell_c([1,1,1,2,2,3],[1,1,0,1,0,0],[3,3,2,1,1,2]);
```

Supply nonnegative follow-up times, event flags (1 for an event, 0 for censoring) and finite scores for independent subjects. Order every array by the same unique subject key. Default `risk` means higher values predict earlier events, as with Cox linear predictors. Pass `'survival'` as the fourth argument for higher values predicting longer survival. This is equivalent to `survival::concordance` with `timewt="n"`, `timefix=FALSE` and `reverse=TRUE` for risk or `FALSE` for survival.

The example gives 8 concordant and 1 discordant pair, with 1 score tie among 10 comparable pairs. The event paired with another event at identical time and score contributes to `tied_both`. C is 0.85 with infinitesimal jackknife SE 0.13874437. Reversing direction gives 0.15. A score tie earns half credit. Two events at exactly the same time count only in `tied_time` (different scores) or `tied_both`. An event and censor at the same time are comparable. An earlier censor provides no comparison with a later subject. With zero comparable pairs both estimates are NULL.

For model evaluation use one score per subject on held-out data. The [regression test](../tests/concordance.sql) loads a single fitted Cox model for both cohorts and selects one prediction time to avoid duplicating subjects. Run it after reading `cox_fit.sql`, `cox_score.sql` and `concordance.sql` in the same empty session. For a general scoring pipeline retain the subject key and use the linear predictor directly when available. Rounding scores or exponentiating extreme values can change ties.

This estimates ranking discrimination. It does not measure calibration or correct for optimism from training on the evaluation data. No survey weights, clustering, delayed entry, interval rows, time-dependent scores or IPCW weighting.
