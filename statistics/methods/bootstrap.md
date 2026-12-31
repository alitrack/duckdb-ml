# Subject bootstrap for validation and pointwise intervals

Use `ml_stat_validate_cox` to estimate optimism from refitting a fixed design. For held-out predictions use `ml_stat_bootstrap_dca`, `ml_stat_bootstrap_cic` or `ml_stat_bootstrap_calibration` to quantify sampling variation conditional on those predictions. Keep one independent subject per row. Sort every input array by the same unique key. Repeated visits, clustered data and time-varying predictors need a different sampling scheme.

## Standalone curve intervals

Run in the DuckDB CLI from the `statistics/` directory. These examples need only SQL.

```sql
.read methods/competing_cif.sql
.read methods/survival_dca.sql
.read methods/clinical_impact.sql
.read methods/survival_calibration.sql
.read methods/bootstrap.sql
.read methods/curve_intervals.sql
FROM ml_stat_bootstrap_dca([1,2,3,4,1,2,3,4],[1,0,1,0,0,1,1,0],[0,.1,.2,.5,.6,.7,.8,1],3,[0,.5],200,42);
FROM ml_stat_bootstrap_cic([1,2,3,4,1,2,3,4],[1,3,0,3,0,3,1,0],[0,.1,.2,.5,.6,.7,.8,1],3,[0,.5],200,42,3);
FROM ml_stat_bootstrap_calibration([1,2,3,4,1,2,3,4],[1,0,1,0,0,1,1,0],[0,.1,.2,.5,.6,.7,.8,1],3,2,200,42);
```

Pass times, event codes, absolute risks at one horizon, that horizon and the threshold grid (or number of bins). Optional trailing parameters are `repeats` (200), `seed` (42), `target_code` (1) and, for CIC only, `population` (1000). Zero indicates censoring. Other positive causes compete. Use held-out Cox `1-survival` or Fine–Gray `cif` within model follow-up. For observed binary outcomes use time 1 for cases, 2 for controls, event codes 1 and 0 respectively and horizon 1.

* [DCA](survival_dca.md) uses risk ≥ threshold and reports model and treat-all benefit. Treat-none is always zero.
* [CIC](clinical_impact.md) uses risk > threshold and reports scaled high-risk, event and non-event counts.
* [Calibration](survival_calibration.md) uses fixed equal-width bins so a bin has the same boundaries across draws. Only bins present in the original cohort appear. Each gap is calculated within its draw before taking quantiles.

`estimate` uses the original cohort. `lower_ci` and `upper_ci` are pointwise 95% percentile limits (linear interpolation, R type 7). `valid` and `failed` sum to `requested` for each metric. The AJ estimator assumes independent censoring within each group. Missing bins and insufficient follow-up can make estimates unavailable. A nonempty group ending before the horizon still contributes predictions and selection counts. An empty selection contributes zero impact and zero model benefit. Only defined draws enter the quantiles. Bounds are NULL for an undefined original estimate or fewer than 100 valid draws. This reporting floor does not guarantee precision. Substantial exclusions can bias results. Inspect counts and check stability with larger runs and different seeds. These are conditional intervals, without simultaneous coverage or model refitting.

## Cox internal validation

Load a trusted `ml` build with `ml_cox_summary` and `ml_concordance` first. The full test suite needs local duckdb-ml build from this revision or equivalent Efron support. Run `ML_EXTENSION=/absolute/path/to/ml.duckdb_extension sh tests/cox_validation.sh` with your own trusted build. The [SQL fixture](../tests/cox_validation.sql) contains a complete 60-subject example.

```sql
.read methods/bootstrap.sql
.read methods/cox_validation.sql
FROM ml_stat_validate_cox([1,1,1,1,3,3],[1,1,1,0,0,0],[[1],[1],[0],[0],[1],[0]],100,42);
```

Pass times, binary events, a numeric row per subject, repeats and seed. Both validation macros accept a final `ties := 'efron'` to select Efron for the original and all resampled fits. The default `breslow` keeps the legacy request. Harrell C retains its own comparable-pair rules. `ml_stat_cox_bootstrap_runs` returns coefficients, Harrell C on the resample and on the original cohort using **the same resample fit**, their difference and status. Replicate zero fits the original data and errors on an invalid fit. `ml_stat_validate_cox` subtracts mean optimism over usable draws from apparent C. Inspect `fit_failed` and `no_pairs`. The small example deliberately yields too few usable draws and a NULL corrected C. The corrected C is a point estimate. The procedure assumes fixed predictors, binary events and no data-driven preprocessing or selection. It does not implement rms calibration correction, external validation or intervals for corrected C.

## Replay and resource limits

`ml_stat_bootstrap_rows(n, repeats, seed)` returns one-based `subject_id` by `replicate` and `position_id`. Order by those last two keys when exporting. Replicate zero is the identity and excluded from every bootstrap statistic. Each subsequent replicate draws n times with replacement using the lower 64-bit DuckDB MD5 number of the decimal seed, replicate and position joined by colons, modulo n plus one. This deterministic mapping is for reproducible sampling. The same ordered cohort and seed give paired draws across methods.

Use 2 or more subjects, 100–10000 repeats, seed 0–2147483647 and at most 10 million sampled rows. Curve calls also cap subjects × repeats × thresholds (or bins) at 10 million. Wide designs and large grids can require substantial memory. Split threshold grids with identical seeds if needed. The limits reject oversized requests without truncation.
