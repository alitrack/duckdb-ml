# Cox regression for one categorical predictor

Load a trusted local `duckdb-ml` build with `ml_cox_summary` supporting `lr_last`. No R runtime is required. Run `ML_EXTENSION=/absolute/path/to/ml.duckdb_extension sh tests/cox_factor.sh` to check the [synthetic example](../tests/cox_factor.sql).

```sql
.read methods/cox_factor.sql
FROM ml_stat_cox_factor('Stage', ['II','I','III','I','II','III','I','II','III','II','I','III'],
 ['I','II','III'],'II',[1,1,1,2,2,3,3,4,4,5,5,6],[1,1,0,1,1,1,0,1,1,1,0,1],ties:='efron');
```

Stage II is the reference. The output retains I, II, III in the supplied order. To adjust for additional numeric predictors, supply `adjust := ...` with one fixed-width row per subject before `ties`. Build all arrays using the same unique subject key and order. Omit `adjust` for a factor alone. The same treatment coding applies in both models. The default tie method is `breslow`.

## Reading the table

Use `variable_name` as the forest plot heading, `level_id` for order and `category` for labels. Show `level_n` and `level_events` per level. For `is_reference`, display HR 1 without an interval or p-value. All other rows report the hazard ratio versus `reference_level`, 95% Wald interval and two-sided Wald `p`. The model assumes proportional hazards and independent subjects with right censoring.

Show `overall_p` once per variable. It tests all K−1 indicators together using twice the difference in maximized partial log likelihood (`lr_chisq`, `lr_df` = K−1). The reduced model retains all adjustment columns, or fixes all coefficients to zero for an unadjusted factor. Both models use the same `ties_method` and subjects. Changing the reference changes contrasts but leaves the overall test invariant up to rounding.

## Data requirements

Use distinct nonblank labels, an explicit reference and at least two levels. Supply positive finite follow-up and binary event codes for every row. A NULL category or NULL adjustment value excludes the subject from both models. `n` and `excluded` refer to the whole cohort. Unknown labels, empty levels after exclusions, nonfinite adjustments or failed fits stop the call. The full design must have at most 256 columns and fewer columns than complete subjects. Sparse levels and separation can make estimates unreliable. No interaction, trend test, strata or automatic selection is performed.
