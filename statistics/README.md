# Statistical analysis with DuckDB

Run the DuckDB CLI from `statistics/` with `-bail`. The two `.sql` loaders use CLI `.read` commands in dependency order. In a client library execute the referenced files as SQL in that order on one connection. `LOAD ml` alone only registers native functions. Use a fresh connection or reserve the `ml_stat_` prefix for this suite. Reloading replaces temporary definitions in that namespace.

```sql
.read core.sql
FROM ml_stat_fit_simple([1,2,3,4,5], [2,5,7,9,10]);
```

The example uses DuckDB regression aggregates. The 68 core macros include design transforms, evaluation and scoring of saved reports. They run without `ml`. For fitting, use a trusted extension built from this revision. Community v0.4.0 lacks the survival reports and trailing block tests. Continue in the same session with the appropriate local path.

```sql
LOAD '/absolute/path/to/ml.duckdb_extension';
.read fit.sql
FROM ml_stat_cox_ph(['x'],[1,1,2,2,3,3,4,4],[1,1,1,0,1,1,1,0],[[1],[0],[0],[1],[1],[0],[0],[1]],'log');
```

The second loader adds 48 macros. The complete set has 94 entry points and 22 internal `ml_stat__*` helpers. Pass aligned lists ordered by a stable unique subject key. Materialize a report before deriving multiple tables. For native artifacts use `ml_predict_mixed` or `ml_ols_intervals`. The SQL scoring interfaces consume the matching SQL fit report and dictionary for offline prediction. Keep those paired. Scoring does not restore the training registry or refit a model.

## Tests

```sh
ML_EXTENSION=/absolute/path/to/ml.duckdb_extension sh tests/suite.sh
```

The runner uses unsigned loading for this explicitly selected local build. Use only a binary you trust. Override `DUCKDB_BIN` to select the CLI. Set `BROWSER_TEST=1` to include the standalone [forest SVG renderer](methods/subgroup.md). The tests use synthetic inputs and fixed numerical references. They require no R or Python runtime. Test outputs stay under `artifacts/` or the system scratch directory.

## Method guides

[Subject bootstrap for validation and pointwise intervals](methods/bootstrap.md) · [Clinical impact curves from predicted risks](methods/clinical_impact.md) · [Cumulative incidence with competing risks](methods/competing_cif.md) · [Harrell concordance for right-censored outcomes](methods/concordance.md) · [Cox survival prediction](methods/cox.md) · [Bootstrap correction for a grouped Cox calibration curve](methods/cox_calibration.md) · [Cox regression for one categorical predictor](methods/cox_factor.md) · [Proportional hazards diagnostics](methods/cox_ph.md) · [Batch univariable Cox regression](methods/cox_screen.md) · [A reusable numeric design for regression](methods/design.md) · [Fine–Gray regression for a specified cause](methods/fine_gray.md) · [Binary logistic regression with a saved design](methods/logit.md) · [Multiple linear regression with independent interval prediction](methods/ols_design.md) · [Restricted cubic splines with fixed knots](methods/rcs.md) · [Restricted cubic spline dose-response curves](methods/rcs_curve.md) · [Subgroup estimates and interaction tests](methods/subgroup.md) · [Survival calibration at a fixed horizon](methods/survival_calibration.md) · [Decision curves at a fixed horizon](methods/survival_dca.md) · [Time-dependent discrimination and prediction error](methods/time_roc.md)

## SQL reference

| Source | Entry points |
|---|---|
| [bootstrap](methods/bootstrap.sql) | `ml_stat_bootstrap_rows` |
| [clinical_impact](methods/clinical_impact.sql) | `ml_stat_survival_cic`, `ml_stat_binary_cic` |
| [competing_cif](methods/competing_cif.sql) | `ml_stat_competing_cif`, `ml_stat_cif_points`, `ml_stat_cif_variance` |
| [concordance](methods/concordance.sql) | `ml_stat_harrell_c` |
| [cox_calibration](methods/cox_calibration.sql) | `ml_stat_cox_calibration_runs`, `ml_stat_calibrate_cox`, `ml_stat_cox_calibration_points` |
| [cox_factor](methods/cox_factor.sql) | `ml_stat_cox_factor` |
| [cox_fit](methods/cox_fit.sql) | `ml_stat_fit_cox` |
| [cox_ph](methods/cox_ph.sql) | `ml_stat_cox_ph` |
| [cox_ph_long](methods/cox_ph_long.sql) | `ml_stat_cox_ph_long` |
| [cox_score](methods/cox_score.sql) | `ml_stat_score_cox` |
| [cox_screen](methods/cox_screen.sql) | `ml_stat_cox_screen` |
| [cox_validation](methods/cox_validation.sql) | `ml_stat_cox_bootstrap_runs`, `ml_stat_validate_cox` |
| [curve_intervals](methods/curve_intervals.sql) | `ml_stat_bootstrap_dca`, `ml_stat_bootstrap_cic`, `ml_stat_bootstrap_calibration` |
| [design](methods/design.sql) | `ml_stat_fit_design`, `ml_stat_apply_design` |
| [fine_gray](methods/fine_gray.sql) | `ml_stat_fine_gray`, `ml_stat_fit_fine_gray` |
| [fine_gray_score](methods/fine_gray_score.sql) | `ml_stat_score_fine_gray` |
| [gray](methods/gray.sql) | `ml_stat_gray_test` |
| [km_grouped](methods/km_grouped.sql) | `ml_stat_km_grouped` |
| [logit_fit](methods/logit_fit.sql) | `ml_stat_fit_logit` |
| [logit_score](methods/logit_score.sql) | `ml_stat_score_logit` |
| [ols](methods/ols.sql) | `ml_stat_fit_simple`, `ml_stat_score_simple` |
| [ols_fit](methods/ols_fit.sql) | `ml_stat_fit_ols` |
| [ols_score](methods/ols_score.sql) | `ml_stat_score_ols` |
| [rcs](methods/rcs.sql) | `ml_stat_rcs_basis` |
| [rcs_curve](methods/rcs_curve.sql) | `ml_stat_rcs_curve` |
| [rcs_fit](methods/rcs_fit.sql) | `ml_stat_fit_rcs` |
| [rcs_knots](methods/rcs_knots.sql) | `ml_stat_rcs_knots` |
| [subgroup](methods/subgroup.sql) | `ml_stat_subgroup_forest`, `ml_stat_trend_scores` |
| [survival_calibration](methods/survival_calibration.sql) | `ml_stat_survival_calibration` |
| [survival_dca](methods/survival_dca.sql) | `ml_stat_survival_dca` |
| [time_auc](methods/time_auc.sql) | `ml_stat_time_auc_ci`, `ml_stat_compare_time_auc` |
| [time_roc](methods/time_roc.sql) | `ml_stat_time_roc`, `ml_stat_time_brier` |

## Formula fragments

```sql
SELECT ml_stat_formula(['age','sex'], 'age', 'rcs', '4', 'sex + rcs(age, 4)');
-- rcs(age, 4) + sex
```

Pass column names, selected name, transform, parameter text, prior text and smooth basis (default `tp`). Validate the column against the source schema and forward the source table unchanged. Use `(none)` or `identity` for a bare name, `ns` or `bs` for df, `poly` for degree, `s` for basis and k, `I` for a bare exponent such as `2`, or `rcs` for knot count. Other function names use positional arguments. Blank parameters omit the argument. The new term comes first. Matching prior terms and empty pieces drop out. Other repeats keep their order.

Use only flat, plus-separated terms without embedded plus signs. The result is unescaped display text. Never execute it. For numeric restricted cubic splines use the [basis functions](methods/rcs.md) and retain the fitted knots for scoring.

## Natural cubic regression splines

```sql
CREATE TEMP TABLE spec AS FROM ml_stat_ns_knots([1,2,3,4,5,6,7], 3);
FROM ml_stat_rcs_basis('x', (SELECT knots FROM spec), [0,2,4,8]);
```

Use only the training rows selected for fitting. The macro ignores NULLs and requires finite values, integer `df` from 2 through the distinct value count minus one, and strictly increasing knots. For `df=1` use an ordinary linear term. The endpoints are the sample extremes and the interior knots are type 7 quantiles at `j/df` for `j` from 1 through `df-1`. Repeated knots raise an error.

Use the same variable name and saved knots to construct training and scoring features. [The OLS example](tests/ns.sh) saves the knots, dictionary and fitted model together. With an intercept and full rank, the basis spans the same space as `splines::ns(x, df)` with default boundaries. Its columns and coefficients differ. Refit with this basis before scoring. The OLS report's last-column test does not test the whole spline.

## Cubic B-splines

```sql
CREATE TEMP TABLE breaks AS FROM ml_stat_bs_knots([1,2,3,4,5,6,7], 5);
FROM ml_stat_bs_basis('x', (SELECT knots FROM breaks), [0,2,4,8]);
```

For regression with a separate intercept, `ml_stat_bs_knots(training_values, df)` uses the two sample extremes and `df-3` interior type 7 quantiles at `j/(df-2)`. Choose complete training rows first. NULL inputs are ignored for knot selection. Use integer df from 3 (default) through the distinct finite value count minus one. Tied breaks raise an error.

`ml_stat_bs_basis` accepts a strictly increasing list including both boundaries once. It pads each boundary to multiplicity four and drops the first basis column, matching cubic `splines::bs` with `intercept=FALSE`. Missing inputs retain an all-NULL row. The outer polynomial pieces continue beyond the boundaries, where predictions can be unstable. Prefer scoring within the training range. Save the exact breaks and variable name with the model and dictionary, as in [the OLS regression test](tests/bs.sh). The last-column test in the fit report covers one coefficient only.

## Orthogonal polynomials

```sql
CREATE TEMP TABLE transform_params AS FROM ml_stat_poly_fit([3,1,1,8,10,4],3);
FROM ml_stat_poly_basis('x',(SELECT spec FROM transform_params),[1,3,6,NULL]);
```

For one numeric variable, fit on the complete training rows in stable order. Choose a positive integer degree (default 1) below the number of distinct values. Repeated observations contribute separately. The transform uses a scaled three-term recurrence with unit-length columns and a positive leading coefficient, following the convention of R `stats::poly` with `raw=FALSE`. Use a separate intercept. The native `polynomial_regression` trainer expands raw powers.

Save `spec` with the model and dictionary. Apply it unchanged to training rows and new data using the same variable name. Scoring preserves NULL rows. Both stages reject nonfinite inputs. Training checks orthogonality to tolerance `1e-9` and can reject ill-conditioned samples. Start with low degrees. Training stores the preceding columns for checks and the work grows quadratically with degree. Extrapolation can be unstable. The [OLS example](tests/poly.sh) scores in a separate process. The last-column test in the OLS report covers only the highest degree.

## Explicit powers

```sql
FROM ml_stat_power_basis('x', [-1,0.5,2], [1,4,9]);
```

For `I(x^2)` pass `[2]`. The example requests three separate columns in order, corresponding to `I(x^(-1))`, `I(x^0.5)` and `I(x^2)`. Pass distinct finite numeric exponents and finite or NULL values. DuckDB computes each power in double precision. A zero exponent returns one even for NULL, following R. Omit that constant when fitting with an intercept. Other exponents propagate NULL. A negative base with a fractional power, zero with a negative power, and overflow raise an error for the batch.

Use `ml_stat_formula` only for display. Supply numeric exponents directly and save the returned `exponents` with the dictionary and fitted model. Use the same variable name and column order when scoring. See the [OLS replay test](tests/power.sh). The reported last-column test applies only to the final power.

## One Gaussian thin plate smooth

After loading the current native build, core.sql and fit.sql, run

```sql
CREATE TEMP TABLE smooth AS FROM ml_stat_summary_gam_gaussian(
 [0,1,2,3,4,5,6,7], [0.1,1,1.3,1,0.2,-0.6,-1,-0.8], 5);
SELECT n,k,edf,smooth_edf,residual_df,gcv,scale_est,adjusted_r_squared,deviance_explained FROM smooth;
FROM ml_stat_score_gam_gaussian((SELECT model FROM smooth), [0,2.5,7]);
```

`ml_stat_summary_gam_gaussian` calls `ml_stat_fit_gam_gaussian` once and keeps the same model. The original fit interface still returns `n`, `k`, `edf`, `gcv` and `model`. The summary adds the smooth EDF (`edf - 1`), residual degrees of freedom (`n - edf`) and residual variance (`scale_est = gcv * (n - edf) / n`). Adjusted R² compares the residual variance with the sample variance of the response. Deviance explained is `1 - RSS / TSS` as a fraction. Both ratios are NULL for a constant response. These diagnostics describe the training sample. They do not test the significance of the smooth.

This fits an intercept and one unweighted `s(x, bs='tp', k=...)` with Gaussian errors, identity link and second-derivative penalty. Pass aligned finite `x` and `y` lists. The native equivalent is `ml_gam_gaussian` with one JSON string containing `x`, `y` and optional `k` (default 10). The optional `at` grid requests inference. Select 3 to 64 basis functions, at most the number of distinct inputs and strictly below the row count. The dense eigensolver supports up to 512 distinct inputs and 20,000 rows. Larger or numerically deficient designs raise errors.

The solver retains the largest absolute cubic-kernel eigenvalues, removes the constant and linear constraints from the penalized part and minimizes generalized cross-validation by a log grid and local refinement including both limiting fits. `edf` includes the intercept. Numerically affine responses use the unpenalized line. The search may select a different minimum from other optimizers. Multiple smooths, REML and other families are outside this interface.

### Gaussian smooth inference

```sql
CREATE TEMP TABLE inference AS FROM ml_stat_infer_gam_gaussian(
 [0,1,2,3,4,5,6,7], [0.1,1,1.3,1,0.2,-0.6,-1,-0.8], [0,2.5,7], 5);
SELECT intercept,t,p,smooth_ref_df,smooth_p,basis_f,basis_p FROM inference;
SELECT unnest(points,recursive := true) FROM inference;
```

Pass 1 to 4096 finite evaluation points to a current source build. This returns the fitted model and inference from one call. The parametric `intercept` is the response mean under the centered smooth. Its two-sided `t` test uses `n - edf` residual degrees of freedom. Its 95% interval uses a normal quantile. The model's internal radial intercept has a different meaning.

`smooth_p` tests the whole centered smooth including its linear component. The reference rank is the trace of twice the smooth influence matrix minus its square. Fractional ranks use a sign-averaged weighted chi-square test with rounded residual degrees of freedom and numerical characteristic-function inversion. Treat very small probabilities as approximate, especially below 1e-8. `basis_f` and `basis_p` separately compare the unpenalized full basis to a constant with `df1 = k - 1` and `df2 = n - k`. This F statistic does not correspond to `smooth_p`. Both tests include the linear trend.

Each point retains input order and reports the fitted mean, conditional Bayesian standard error and pointwise normal 95% limits with smoothing held fixed. These intervals exclude new observation noise and are not simultaneous bands. Store the points for offline use. The compact model alone replays point estimates only. Inference rejects numerically affine responses and effectively zero residual variation in the full basis. Use the fit interface for point estimates in those cases.

Save the typed `model` with `COPY smooth TO 'smooth.parquet' (FORMAT PARQUET)`. In a new session load `core.sql`, restore `smooth` with `CREATE TEMP TABLE smooth AS FROM 'smooth.parquet'` and repeat the scoring query. Scoring uses SQL only, with linear continuation outside the observed range. See [the independent replay test](tests/gam.sh).

### Prior weights for Gaussian fits

```sql
CREATE TEMP TABLE weighted_curve AS FROM ml_stat_fit_weighted_gam_gaussian(
 [0,1,2,3,4,5,6,7], [0.1,1,1.3,1,0.2,-0.6,-1,-0.8], [1,2,1,3,1,2,1,1], 5);
SELECT edf,gcv,scale_est,adjusted_r_squared,deviance_explained FROM weighted_curve;
FROM ml_stat_score_gam_gaussian((SELECT model FROM weighted_curve), [0,2.5,7]);
```

Use a current source build. Supply one finite positive prior weight per row in the same order as `x` and `y`. The native JSON request accepts `weights` alongside `x`, `y` and optional `k`. The fitter keeps the original weight scale and uses the actual row count in GCV. Multiplying all weights by a constant scales GCV and residual variance by that factor. The model's `weights` field stores radial coefficients for ordinary SQL replay. Scoring needs no observation weights.

Deviance explained compares weighted residual and null sums of squares. For adjusted R², the calculation follows `summary.gam` by taking the sample variances of residuals and deviations from the weighted response mean after multiplying each by its row's square root weight. Both ratios are NULL for a constant response. Zero weights and weighted inference (`at` with `weights`) are unsupported and raise errors.

### Adjusting one smooth for ordinary predictors

```sql
CREATE TEMP TABLE adjusted AS FROM ml_stat_fit_adjusted_gam_gaussian(
 [0,1,2,3,4,5,6,7], [0.1,1,1.3,1,0.2,-0.6,-1,-0.8],
 [[0],[1],[0],[1],[0],[1],[0],[1]], ['group'], 5);
SELECT parametric_intercept,model.names,model.coefficients,smooth_edf FROM adjusted;
FROM ml_stat_score_adjusted_gam_gaussian((SELECT model FROM adjusted),
 [2.5,2.5], [[0],[1]], ['group']);
```

The model fits one thin plate smooth and 1 to 32 unpenalized numeric columns jointly. Pass one covariate row per observation, unique nonblank column names in order, optional `k` (default 10) and optional positive prior weights. The native JSON fields are `covariates` and `names`. For `p` ordinary columns the sample size must exceed `k + p`. Encode categorical predictors before fitting and reuse the same coding at prediction time. Rank-deficient designs raise an error.

`parametric_intercept` uses the smooth centered over training rows, as in `mgcv`. The nested smooth stores the offset used for prediction. Save the complete `model` to Parquet and use the adjusted scoring macro in a session with `core.sql`. Supply the same ordered names and one row of values per prediction. The scorer checks labels and dimensions, but cannot detect values swapped under unchanged labels. This interface provides coefficients, diagnostics and point predictions. Use the inference call below for intervals. Formula-generated interactions and additional smooths are unsupported.

### Parameter tests and mean intervals with covariates

```sql
CREATE TEMP TABLE adjusted_ci AS FROM ml_stat_infer_adjusted_gam_gaussian(
 [0,1,2,3,4,5,6,7], [0.1,1,1.3,1,0.2,-0.6,-1,-0.8],
 [[0],[1],[0],[1],[0],[1],[0],[1]], ['group'],
 [2.5,2.5], [[0],[1]], ['group'], 5, [1,2,1,3,1,2,1,1]);
SELECT smooth_edf, smooth_ref_df, smooth_f_low, smooth_f_high, smooth_p FROM adjusted_ci;
SELECT unnest(parameters,recursive := true) FROM adjusted_ci;
SELECT unnest(points,recursive := true) FROM adjusted_ci;
```

Pass the training lists and names, then the evaluation grid, evaluation rows and matching ordered names. The final two arguments are optional `k` and prior weights. The native request adds `evaluate` with `x`, `rows` and `names` to the adjusted fit input. Supply 1 to 4096 points. The label `(Intercept)` is reserved. Do not combine `evaluate` with `at`.

The report preserves the fitted model and diagnostics. `parameters` starts with the intercept for the centered smooth, followed by each ordinary coefficient. Two-sided t tests use residual degrees of freedom `n - edf`. Parameter intervals use normal 95% limits as in `confint.default`. `points` contains fitted means, conditional Bayesian standard errors and pointwise normal 95% limits in input order. The calculation holds smoothing fixed and includes covariance between terms. It excludes new observation noise and does not provide simultaneous bands. Inference requires positive residual variation in the full basis. Save the report to retain intervals. The portable model alone replays means.

The adjusted report also tests whether the entire centered smooth, including its linear trend, is zero after accounting for the ordinary terms. Use `smooth_p` for the approximate joint test and `smooth_ref_df` for the reference degrees of freedom. For fractional rank, the signs of eigenvectors can change the F statistic displayed by `summary.gam`. `smooth_f_low` and `smooth_f_high` are the two ordered values, not confidence limits. The test averages their tail probabilities. At integer rank the two values coincide. Very small probabilities may round to zero or differ in relative terms across numerical integrations.

Check the fitted EDF and GCV before comparing tests between implementations. With weak signals and irregular spacing, different local GCV minima can change even the significance decision. In a synthetic weighted example with `x = (i/64)^2` and `k = 14`, the default R fit gave p about 0.268. Searching a wider smoothing grid in R lowered GCV from 0.02423 to 0.01888 and gave p about 0.00078, consistent with this fit. This test conditions on the selected smoothing parameter.

### Several Gaussian smooths in one fit

Use `ml_stat_fit_additive_gam_gaussian(rows0, y0, names0, dims0, weights0 := NULL)` for an additive model with separate univariate thin plate smooths. In this example `[8,6]` assigns basis dimensions to `x` and `z`. The remaining column `a` is linear. The weights argument is optional and positional (SQL parameter `weights0`).

```sql
CREATE TEMP TABLE joint_inputs AS WITH obs AS (SELECT i,x,ceil(v*16)/16 AS z,sin(1.3*i) AS a FROM (SELECT i,i/96.0 AS x,(i*37%97)/97.0 AS v FROM range(1,97) t(i)))
SELECT list([x,z,a] ORDER BY i) AS zs,list(1+(i%5)*0.4 ORDER BY i) AS ws,
 list(sin(7*x)+0.6*cos(5*z)+0.14*sin(i*2.1)+0.1*cos(0.61*i)+1*0.4*a ORDER BY i) AS ys FROM obs;
CREATE TEMP TABLE joint AS FROM ml_stat_fit_additive_gam_gaussian((SELECT zs FROM joint_inputs),(SELECT ys FROM joint_inputs),['x','z','a'],[8,6],(SELECT ws FROM joint_inputs));
SELECT edf, gcv, smooth_edf, model.intercept, model.coefficients FROM joint;
FROM ml_stat_score_additive_gam_gaussian((SELECT model FROM joint),[[-0.1,0.6,0],[0.4,1.2,1],[1.2,-0.2,-1]],['x','z','a']);
```

Each row contains the smooth inputs first, followed by up to 32 ordinary numeric variables. Use the same unique column names in the same order for scoring. Supply finite data, positive finite prior weights, 2 to 6 smooths, and at most 20,000 observations. Each dimension is at least 3 and cannot exceed the number of distinct values (at most 512 per smooth). The intercept, ordinary columns and `sum(k - 1)` smooth columns together must number at most 64 and fewer than the observations. Rank deficient or poorly conditioned designs are rejected.

The native `ml_gam_gaussian` request uses `rows`, `y`, `names`, `smooths` (the dimensions), and optional `weights`. Each smooth has zero arithmetic mean over training rows. The model stores a shared intercept, these ordered smooths and the trailing linear coefficients. `smooth_edf` follows smooth input order and includes each linear trend. GCV is optimized jointly by cycling over separate penalties with a grid and local refinement. Different minima can produce different fits from other optimizers. The fit and score interfaces support additive effects without tensor interactions. Save `joint` as Parquet and load `core.sql` in a fresh process to score its `gaussian-additive-v1` model without the extension.

### Inference for multiple smooths

Use the `joint_inputs` table above. The inference call fits once and returns the same model format plus `residual_df`, `scale_est`, `tests` and `points`.

```sql
CREATE TEMP TABLE joint_ci AS FROM ml_stat_infer_additive_gam_gaussian(
 (SELECT zs FROM joint_inputs), (SELECT ys FROM joint_inputs), ['x','z','a'], [8,6],
 [[-0.1,0.6,0],[0.4,1.2,1],[1.2,-0.2,-1]], ['x','z','a'], (SELECT ws FROM joint_inputs));
SELECT unnest(tests,recursive := true) FROM joint_ci;
SELECT generate_subscripts(points,1) AS row_id, unnest(points,recursive := true) FROM joint_ci;
```

Pass 1 to 4096 finite evaluation rows and the exact training column names in order. Native requests add `evaluate` with `rows` and `names`. Inference requires positive residual variation in the full basis.

`tests` follows the smooth input order. Each row tests the entire centered term, including its linear trend, conditional on all other terms. `edf` describes the fitted term. `ref_df` is the test reference rank. For fractional rank, `f_low` and `f_high` are the two possible F statistics under eigenvector sign changes. Use `p`, the average of the two tail probabilities. These are approximate tests conditional on the selected penalties. Very small probabilities can round to zero.

`points` follows evaluation row order. Each `estimate` is a fitted mean. Its `se` includes covariance across smooths and ordinary terms. `lower` and `upper` give pointwise normal 95% limits for the mean, excluding observation noise and smoothing parameter uncertainty. Save the complete report to keep these results. The model alone supports mean replay on new rows. New intervals require a fresh inference call.

## Gaussian GAMs with categorical main effects

`ml_stat_learn_design(names, refs, rows)` learns a treatment dictionary on complete training rows.
Give one reference per factor and NULL for each numeric variable. Each factor needs at least two
observed levels. The reference comes first, followed by sorted remaining labels. Use VARCHAR rows
for mixed data. Missing values, unseen labels and reordered columns are rejected by the GAM interface.

`ml_stat_infer_factor_gam_gaussian(rows,y,names,dims,refs,newrows,newnames,weights0 := NULL)`
uses the first 1–6 numeric columns as smooths (one basis dimension each). Put at least one factor
and any additional numeric main effects after them. Up to 32 expanded ordinary columns are supported.
Use a current native build for inference. Save `model` with its dictionary for SQL-only scoring.

```sql
CREATE TEMP TABLE example_factor AS FROM ml_stat_infer_factor_gam_gaussian(
  [['1','A'],['2','B'],['3','C'],['4','A'],['5','B'],['6','C'],['7','A'],['8','B'],['9','C']],
  [1,3,2,5,7,4,6,9,8], ['x','arm'], [4], [NULL,'B'], [['3','A']], ['x','arm']);
SELECT ordinary_tests, coefficients FROM example_factor;
FROM ml_stat_score_factor_gam_gaussian((SELECT model FROM example_factor),[['3','A']],['x','arm']);
```

`coefficients` reports each contrast against the chosen reference and each numeric slope.
`ordinary_tests` gives one conditional Wald F test per original ordinary variable using the joint
covariance block and residual degrees of freedom. For a three-level factor the null sets both contrasts
to zero. `tests` covers smooths and `points` gives pointwise mean intervals. All inference conditions
on the selected penalties. Factor-specific curves and interactions are outside this interface.

## Group-specific slopes and smooth curves

For a common smooth and different linear slopes, use
`ml_stat_infer_interaction_gam_gaussian(rows,y,names,dims,refs,pairs,newrows,newnames,weights0 := NULL)`.
For example, `names=['x','arm','a']`, `dims=[6]`, `refs=[NULL,'B',NULL]` and `pairs=[['arm','a']]`
fit `s(x,k=6) + arm * a`. Each pair needs a factor and an ordinary numeric column. The main effects
remain in the model. Each `ordinary_tests` row identifies the original `variables`. The interaction
row tests equal slopes across groups. The factor main effect compares groups at `a=0`.
`coefficients` retains both sides of each product. Replay with `ml_stat_score_factor_gam_gaussian`.
The reusable `ml_stat_learn_design` also accepts an optional fourth argument for interaction pairs.

For `group + s(x,by=group,k=k)` use
`ml_stat_infer_by_gam_gaussian(x,y,groups,reference,grid,newgroups,k0 := 10,weights0 := NULL)`.
Supply 2–6 unordered labels and one observed reference. The joint model uses one common thin plate
basis centered across the training rows, separate penalties per level and one residual scale.
The design must have full rank with at most 64 columns (`levels * k`) and fewer columns than rows.
The reference is first in `model.names`. `group_test` tests the group offsets, and each row of `tests`
tests whether that group's centered smooth is zero. Neither test establishes equal curve shapes.
`points` contains conditional pointwise mean intervals. For SQL-only predictions, save `model`
and supply one known label for each new value in the same order.

```sql
CREATE TEMP TABLE curves AS FROM ml_stat_infer_by_gam_gaussian(
  range(1,25),list_transform(range(1,25),lambda i:sin(i/4.0)+0.3*(i%2)+0.1*cos(i)),
  repeat(['A','B'],12),'A',[8,8],['A','B'],5);
SELECT group_test,tests,points FROM curves;
FROM ml_stat_score_by_gam_gaussian((SELECT model FROM curves),[8,8],['A','B']);
```

## Pairwise differences between group curves

`ml_stat_contrast_by_gam_gaussian(x,y,groups,left_group,right_group,grid,k0 := 10,weights0 := NULL)`
fits all groups together and compares two distinct observed labels. The same limits as for group
smooths apply. Use 1–4096 grid values and check the observed range of each group before extrapolating.

```sql
CREATE TEMP TABLE delta_report AS FROM ml_stat_contrast_by_gam_gaussian(
  range(1,25),list_transform(range(1,25),lambda i:sin(i/4.0)+0.3*(i%2)+0.1*cos(i)),
  repeat(['A','B'],12),'A','B',[6,8,10],5);
SELECT left_group,right_group,shape_test,unnest(differences) FROM delta_report;
```

- `differences` gives the fitted mean on the left minus the mean on the right, including group
  offsets. Each row contains `x`, `estimate`, `se`, `lower` and `upper` in grid order. For a design
  row difference D, the variance is D V D' using the full joint coefficient covariance V. The 95%
  intervals are pointwise and conditional on the fitted penalties. No simultaneous or multiple-pair
  adjustment is applied.
- `shape_test` asks whether the two curves can differ by a constant alone. This separate partial F
  test uses the full **unpenalized** thin plate basis at the specified k and the same prior weights.
  It constrains the linear trend and radial coefficients to agree, leaving group offsets and all
  other curves free. For g groups the degrees of freedom are k − 1 and n − g k. The test assumes
  independent Gaussian errors with variance proportional to inverse weight and a fixed basis.
  Its result does not depend on the prediction grid. A constant shift may give a nonzero pointwise
  difference without evidence of different shapes.
- `model` supports `ml_stat_score_by_gam_gaussian` for offline mean predictions. Subtract predictions
  at matching x values to replay the difference. Save the report to retain intervals and the test.

## Simultaneous difference bands for all group pairs

`ml_stat_bands_by_gam_gaussian(x,y,groups,grid,k0 := 10,weights0 := NULL)` fits a fixed,
unpenalized thin plate basis with independent group offsets and slopes. Choose k before testing.
For 2–6 groups, supply complete rows, a full-rank design, positive prior weights if used, and
1–4096 finite grid values. With g groups, g k must be at most 64 and below the sample size.

```sql
CREATE TEMP TABLE comparisons AS FROM ml_stat_bands_by_gam_gaussian(
  range(1,61),list_transform(range(1,61),lambda i:sin(i/6.0)+0.1*cos(i)),
  repeat(['A','B','C'],20),[10,20,30,40,50],5);
SELECT p.left_group,p.right_group,p.shape_test.holm,unnest(p.band) AS difference
FROM comparisons,unnest(pairs) t(p);
```

Each unordered pair appears once in sorted label order. `band` reports the left minus right mean,
including offsets, with its standard error and simultaneous lower and upper limits. The center
comes from weighted least squares on the full basis and can differ from the GCV-smoothed pointwise
contrast above. The band assumes independent Gaussian errors with variance inversely proportional
to the weights and a correctly specified fixed basis. Check common data support before extrapolation.

For m = g(g−1)/2 pairs the critical multiplier is `sqrt(k * qf(1 - 0.05/m, k, n - g*k))` in R notation.
Scheffé covers every linear combination of a pair's k coefficient differences. Bonferroni across
pairs gives at least 95% joint coverage for the entire family of curves under these assumptions.
The grid only selects where to report the band. Save `pairs` for offline use.

`shape_test` separately tests equal shapes with offsets free (k−1 restrictions). It returns the raw
p-value and `holm`, `bonferroni` and `bh_fdr` across all m shape tests. Use Holm for family-wise
error control. BH targets false discovery rate under independence or appropriate positive dependence,
which shared groups need not satisfy. The tests and bands have separate error guarantees.

## Term-level collinearity diagnostics

With the matching `ml` build, load `methods/design.sql` and `methods/ols_fit.sql` or
`methods/logit_fit.sql`. Pass `gvif0 := true` to `ml_stat_fit_ols` or `ml_stat_fit_logit`
for at least two terms. The default leaves `report` unchanged.

```sql
CREATE TEMP TABLE cells AS SELECT list([i//10%3,i//30] ORDER BY i) AS xs,
 list((i%10<[1, 2, 4, 5, 7, 8][1+i//10])::INT ORDER BY i) AS ys FROM range(60) t(i);
CREATE TEMP TABLE inflation AS FROM ml_stat_fit_ols(['g','h'],[['0', '1', '2'],['0', '1']],
 (SELECT xs FROM cells),(SELECT ys FROM cells),[['g','h']],gvif0 := true);
SELECT unnest((report->'gvif')::STRUCT(block_id INT,df INT,gvif DOUBLE,adjusted DOUBLE)[]) AS term FROM inflation;
```

Match `block_id` to `term_map` for the main effects and interactions. The example gives
GVIFs of 4, 3 and 8 for g, h and their interaction. For a term with d slope columns,
`adjusted` is GVIF raised to 1/(2d). For d = 1 the raw OLS value equals the column VIF,
while the adjusted value is its square root. Compare thresholds on the intended scale.
These are term-wise diagnostics. Changing reference levels with interactions can change
the subspaces being compared. Interpret results in the context of the chosen coding.

The calculation uses the model-based slope covariance C of the full fit, excluding the
intercept. For block B and complement H, GVIF = det(C_BB) det(C_HH) / det(C).
Logistic fits use the fitted information matrix. Raw JSON callers of `ml_ols_summary`,
`ml_ols_diagnostics` and `ml_logit_summary` may supply `gvif_blocks` with one integer per
numeric design column in order, e.g. `[1,1,2,3,3]`. IDs start at 1 and each next ID must
repeat or increase by one. Encode categories before supplying IDs. Save the report and
term map for later display. The prediction artifact alone omits these diagnostics.

## Compare regression fits on the same observations

`ml_stat_criteria(report)` reads the JSON `report` from `ml_stat_fit_ols`, `ml_stat_fit_logit`
or `ml_stat_fit_cox`. Keep the unmodified report. A scoring model alone lacks fit statistics.
With the matching extension and both SQL loaders, run

```sql
CREATE TEMP TABLE fit AS FROM ml_stat_fit_ols(['x'],[[]],[[1],[2],[3],[4],[5]],[2,5,5,8,11]);
SELECT ml_stat_criteria(report) AS metrics FROM fit;
```

The result includes `family`, `ties`, `n`, `bic_n`, `parameters`, `log_likelihood`, `aic` and `bic`.
For saved reports, only `core.sql` and DuckDB JSON support are needed. No refit occurs.

| Family | Likelihood | Parameters counted | BIC sample size |
|---|---|---|---|
| OLS | Gaussian ML with variance RSS/n and the normalizing constant | Slopes, intercept and variance | Fitted rows |
| Binary logistic | Bernoulli | Slopes and intercept | Fitted rows |
| Cox | Partial likelihood with the reported tie method | Slopes | Observed events |

AIC uses `-2 log L + 2 k`. BIC uses `-2 log L + k ln(bic_n)`. Logistic results reuse the
native scores after checking consistency. Gaussian results follow the full likelihood convention
of R `AIC(lm(...))`, which differs from `extractAIC` used for stepwise selection.
Compare lower scores only within a compatible likelihood on the same outcome and subject IDs.
For Cox keep the risk sets and tie method fixed. Equal row counts alone cannot establish this.
The macro checks required summary fields and assumes a trusted report from a supported fit.

## Stepwise AIC for numeric predictors

Load the matching `ml` build. `ml_step_aic` takes a JSON string and returns a JSON string.
This example starts with b and c, adds a, then removes c and b.

```sql
CREATE TEMP TABLE step_data AS SELECT list([i%7,i%11,i%3] ORDER BY i) AS xs,
 list(2*(i%7)+(i*i%17)/3.0 ORDER BY i) AS y,
 list((((37*i+i*i)%101)<12+12*(i%7))::INT ORDER BY i) AS z,
 list((i*7)%23+1+2*(i%7) ORDER BY i) AS t,
 list((i%5!=0)::INT ORDER BY i) AS e FROM range(1,101) r(i);
SELECT ml_step_aic(json_object('family','ols','direction','both','columns',['a','b','c'],'rows',xs,'target',y,'start',['b','c'])::VARCHAR)::JSON AS result FROM step_data;
```

Use `family` = `ols`, `logit` (binary 0/1) or `cox` (event 0/1 in `target`, positive
`time` array, `ties` = `breslow` by default or `efron`). Supply the same complete rows
for every candidate. Each of 1–32 numeric columns is one independently selectable term.
Use more rows than the number of candidate columns plus one. Grouped factors, hierarchy
constraints, weights and mandatory predictors are outside this interface.

`direction` accepts `forward`, `backward` or `both`. `columns` defines the upper scope.
Omitting `start` starts with all columns, so forward makes no additions. Use `start: []`
in the JSON to start empty. At each step the best single move must lower `score` by more
than 1e-9. Near ties favor deletions then input order. A failed candidate fit or a search
requiring over 100 moves raises an error. This greedy search can miss the global optimum.

`path` records accepted models, starting with the initial fit. `selected` gives design order.
`drop1` lists each single deletion from the final fit and its change in score. `report` is
the final fit summary, or a minimal null-model summary for an empty selection. For OLS the
MASS step score is `n ln(RSS/n) + 2 (p+1)` with p slopes. It omits constants used by the
full Gaussian AIC. Logistic uses native AIC and Cox uses minus twice the partial log likelihood
plus twice the slope count. Coefficient tests are conditional on the chosen model and do
not account for the search. This function does not load serialized models or register a fit.

## OLS diagnostic plot data

Save `row_ids` and `report` together from one `ml_stat_fit_ols` result in a single-row
`fit` table. With just `core.sql`, JSON and the saved table, run

```sql
FROM ml_stat_ols_plot((SELECT row_ids FROM fit),(SELECT report FROM fit));
```

`row_id` is the original one-based input position, including gaps for exclusions.
Use `fitted` with `residual` or `scale_location` (square root of absolute standardized
residual), and `leverage` with `rstandard` and `cooks_distance`. `rstudent` and `dffits`
are deletion diagnostics. `qq_rank` orders standardized residuals from one, breaking ties
by row ID. The renderer supplies theoretical quantiles. Use trusted outputs in their
original order. Checks for increasing positive IDs, lengths and finite values cannot
detect a same-length substitution from a different fit. No refitting or rendering occurs.

## Recursive simple moving averages

Load `core.sql` for all three operations. Pass an evenly spaced series in
chronological order with finite values and no missing slots.

```sql
CREATE TEMP TABLE sample_sma AS SELECT [1,2,4,3,5,4] AS obs;
CREATE TEMP TABLE chosen AS
SELECT s.obs,o.width FROM sample_sma s,
LATERAL ml_stat_sma_order(s.obs,3) o WHERE o.selected;
CREATE TEMP TABLE smooth_fit AS
SELECT f.* FROM chosen c,LATERAL ml_stat_fit_sma(c.obs,c.width) f;
FROM ml_stat_forecast_sma((SELECT model FROM smooth_fit),4);
```

`ml_stat_sma_order(y,K)` compares widths 1 through K on the same n-K
one-step targets. Each forecast uses only the preceding observations.
Choose minimum RMSE, breaking exact ties in favor of smaller widths. This
score measures selection performance on the given series. Reserve a separate
holdout to evaluate the chosen model. The search rejects more than 100 million
window elements, counted as `(n-K)*K*(K+1)/2`.

Skip selection for a known width. Widths and K must be integers in 1..n-1.
`ml_stat_fit_sma(y,k)` returns aligned fits and residuals with k leading NULLs,
`n_used = n-k` and a portable model storing the last k values oldest first.
Each step appends the forecast and drops the oldest value. The example selects
width 2 and predicts 4.5, 4.25, 4.375 and 4.3125. Replay accepts an integer
horizon in 1..10000. It returns point predictions only. This method uses no
backcasting or information criterion.

## Mean, naive and seasonal naive forecasts

Use regularly spaced observations in time order. Leave NULL slots in place.
All other values must be finite. Both fits return aligned `fitted` and
`residuals` lists, `n_used` and a portable `model`.

```sql
CREATE TEMP TABLE baselines AS
FROM ml_stat_fit_naive([1,2,NULL,4,5,NULL], 2)
UNION ALL FROM ml_stat_fit_mean([1,2,NULL,4,5,NULL]);
SELECT b.model.kind AS method, p.* FROM baselines b,
LATERAL ml_stat_forecast_baseline(b.model, 6) p ORDER BY method, horizon;
```

* `core.sql` supports naive fitting and replay of both methods. Omit the
  positive integer period for a random walk (period 1). Each phase uses
  its last observed value. The example repeats 5, 4. A row without prior
  history in its phase has a NULL fit. Each phase needs an observation,
  and at least one error pair must exist overall. `n_used` counts these
  pairs. Gaussian intervals use their root mean square error multiplied
  by `sqrt(ceil(h / period))`. Missing slots do not add extra forecast steps.
* Mean fitting also needs `fit.sql` and `ml`. The fit at every slot is the
  full sample mean. `n_used` counts nonmissing values (at least two).
  For independent normal observations the prediction scale is the sample
  standard deviation times `sqrt(1 + 1/n_used)`. The model stores Student t
  critical values from `ml_t_critical` for `n_used - 1` degrees of freedom.

Save the model column as Parquet for offline replay. Horizons are integers
from 1 through 10000. Intervals are pointwise at 80% and 95%. These
baselines omit drift, transformations and bootstrap simulation.

## Simple exponential smoothing

Use `ml_stat_fit_ses(observations, alpha0, initial0)` for a regularly spaced
series with no trend or seasonality. Supply finite values in time order. Omit
both optional arguments for estimation or use NULL for either unknown. A
fixed alpha can range from 0 through 1. To start at the first observation,
pass it as the third argument. The native `ml_ses` function accepts a JSON
object with `observations` and optional `alpha` and `initial` fields.

```sql
CREATE TEMP TABLE smoothed AS FROM ml_stat_fit_ses([20,12,17,22,16,15,23,14]);
SELECT initial_level, model.alpha, model.level, sse FROM smoothed;
COPY (SELECT model FROM smoothed) TO 'ses.parquet' (FORMAT parquet);
-- In a fresh session with core.sql loaded
FROM ml_stat_forecast_ses((SELECT model FROM 'ses.parquet'), 6);
```

Each fitted value is the level **before** observing that row. Its residual
updates the level by `alpha * residual`. The objective includes every row.
For each alpha, estimate the starting level by linear least squares unless
fixed. Search 65 evenly spaced alpha values in [0.0001, 0.9999] and refine
sampled minima with Brent's method. Endpoints remain candidates. The search
is approximate and a constant series cannot identify alpha. The innovation
variance is `SSE / (n_used - k)` where `k` counts the estimated parameters. Require at least two rows and
positive residual degrees of freedom.

The `ses-additive-v1` model stores alpha, final level and innovation variance.
For integer horizons 1 through 10000 the point forecast stays at the final
level. `std_error` is `sqrt(sigma2 * (1 + (h - 1) * alpha^2))`. The 80% and
95% pointwise prediction intervals assume independent Gaussian innovations
and exclude uncertainty in the estimated parameters. Replay needs only the
core SQL macros. It does not update the model.

## Vector autoregression

`ml_stat_fit_var(names, rows, p)` fits a reduced-form VAR with an intercept.
Pass equally spaced observations in chronological order, oldest first. Each row
holds the same m finite values in the order of the unique, nonblank series names.
Use m ≥ 2, integer p ≥ 1, m × p ≤ 64 and more than (m + 1)p + 1 rows. The
shared lag design must have full rank. Each equation uses `ml_ols_summary`
with its usual conditioning and residual variance checks.

```sql
CREATE TEMP TABLE sample AS SELECT list([sin(i*.7)+i%5,cos(i*.31)+i%7] ORDER BY i) AS obs FROM range(80) t(i);
CREATE TEMP TABLE fitted AS FROM ml_stat_fit_var(['a','b'],(SELECT obs FROM sample),2);
SELECT n_used, model.series, reports[1]->'coefficients' FROM fitted;
FROM ml_stat_forecast_var((SELECT model FROM fitted),3);
```

The example fits 78 rows. Its first prediction is approximately `[2.29565, 3.30443]`.
`reports[j]` is the OLS report for series j. Each row of `model.weights` starts
with the intercept, then all series at lag 1 in input order, then lag 2 and so on.
Report terms `x1` through `x(m*p)` follow that order. `model.history` holds the
last p observed rows, newest first, flattened in the same order. Treat saved
models as sensitive data when observations are confidential.

Save `model` as a Parquet struct. In a fresh process with `core.sql` loaded,
`ml_stat_forecast_var(model, horizon)` returns one vector per step, with the
series names alongside. Pass an unchanged model and 1 to 10000 steps. Each
step uses the complete previous vector. Forecasts are point estimates and
can diverge for unstable fits. The interface does not select p, check stability,
fit exogenous terms or compute prediction intervals.

### VARX with contemporaneous external predictors

Use one row per equally spaced time point. Aggregate both matrices in the same
unique time order. Each equation uses an intercept, p lags of all responses,
then the q external values **at the response time**. The first p driver rows
are required for alignment and excluded from estimation. Use unique nonblank
names across both lists, q ≥ 1, mp + q ≤ 64 and N > p + mp + q + 1. The design
must have full rank. Report terms `x1` through `x(mp+q)` follow this order.

```sql
CREATE TEMP TABLE varx_sample AS SELECT list([sin(i*.7)+i%5,cos(i*.31)+i%7] ORDER BY i) AS obs,
 list([sin(i*.7),cos(i*.31)] ORDER BY i) AS drivers FROM range(80) t(i);
CREATE TEMP TABLE varx_fit AS FROM ml_stat_fit_varx(['a','b'],(SELECT obs FROM varx_sample),2,
 ['u','v'],(SELECT drivers FROM varx_sample));
FROM ml_stat_forecast_varx((SELECT model FROM varx_fit),['u','v'],[[1,0],[0,1],[2,-1]]);
```

The first conditional prediction is approximately `[3.088802, 3.457566]`.
Save the `model` struct as Parquet for pure SQL replay with `core.sql`.
Pass future driver names in the saved order, followed by one complete row per
forecast step (1–10000 rows). The first row is for the next time point. The
caller supplies the scenario and ensures the values match their labels and
timestamps. Future external values are never predicted or carried forward.

`varx-intercept-v1` supports fixed-order fitting and conditional point forecasts.
The VAR order, stability, interval and dynamics interfaces apply to ordinary VAR.

### Multi-step prediction intervals

With `ml` built from this revision and both loaders, reuse `sample` above.

```sql
CREATE TEMP TABLE uncertain AS
FROM ml_stat_fit_var_interval(['a','b'],(SELECT obs FROM sample),2);
FROM ml_stat_forecast_var_interval((SELECT interval_model FROM uncertain),3,0.95);
```

Save `interval_model` alone as a Parquet struct for interval forecasts at new
horizons (1–10000) and levels (strictly between zero and one). It pairs the
usual point model with the full innovation covariance from the same fit.
The point model alone lacks this covariance. Pass `interval_model.model` to
`ml_stat_forecast_var` for pure SQL point forecasts. Interval replay requires
`ml_var_widths` from the extension. It returns JSON pairs of standard errors
and half-widths by horizon and series for the table macro.

For residual matrix E and T fitted rows, use E′E / (T − mp − 1). Require at
least m residual degrees of freedom and positive definite covariance for
interval replay. At horizon h the error covariance sums Φⱼ Σ Φⱼ′ for j from
0 through h−1, with Φ₀ = I. This follows the `vars::predict.varest` convention.
`std_error`, `lower_bound` and `upper_bound` follow the series order of
`prediction`. For series a at step 3 the example gives 1.819731 with a 95%
interval of [−1.297700, 4.937161]. These marginal Gaussian prediction intervals
assume fixed coefficients and serially independent innovations. They exclude
parameter uncertainty and provide no simultaneous coverage guarantee.

### Impulse responses and forecast error variance decomposition

Reuse the saved `interval_model` above with the current `ml` extension.

```sql
FROM ml_stat_var_dynamics((SELECT interval_model FROM uncertain),3);
```

For H forecast steps and m series, the result has H × m × m rows. Each
row describes one `impulse` acting on one `response`. `irf_lag` starts at
zero (impact). `fevd_horizon` starts at one (one-step forecast error).

- `irf` is the response to a unit innovation, the corresponding entry of Φⱼ.
- `orthogonal_irf` is the response to a standardized orthogonal shock, from
  Φⱼ L where L is the lower Cholesky factor of the innovation covariance.
- `fevd` sums the squared orthogonal responses for this shock from lag zero
  through j and divides by the total over all shocks for the same response.
  The shares sum to one. In the example the share of a in the three-step
  error variance of b is about 0.00960028.

Cholesky identification depends on the saved series order. Choose an order
with a defensible contemporaneous interpretation. Reordering the input can
change both orthogonal responses and variance shares. These point estimates
alone cannot establish causality. As for intervals, covariance must be positive
definite. H must be an integer from 1 to 10000, with at most 1000000 output
rows per call. Larger requests fail explicitly.

### Checking stability before forecasting

With a build of `ml` that registers `ml_var_stability`, use the fitted model
above or its saved Parquet struct. The scalar accepts the JSON text of one
`var-intercept-v1` model and returns JSON text. No training rows are needed.

```sql
WITH diagnostics AS (
  SELECT ml_var_stability(to_json(model)::VARCHAR)::JSON AS d FROM fitted
)
SELECT (d->>'spectral_radius')::DOUBLE AS radius,
       (d->>'stable')::BOOLEAN AS stable,
       (d->>'near_boundary')::BOOLEAN AS near_boundary,
       d->'roots' AS roots FROM diagnostics;
```

The example has radius about 0.614532. `roots` lists companion eigenvalues
(`real`, `imag`, `modulus`) in descending modulus order, excluding the intercept.
`stable` means the largest modulus is strictly below one. `margin` is one minus
that modulus. `near_boundary` flags an absolute margin at most 1e-8 even if the
computed value falls just below one. This flag is a numerical warning only.
Poor scaling and repeated roots can cause larger errors. Inspect borderline
fits before extrapolating. This diagnostic has no p-value and does not change
pure SQL forecast behavior.

### Choosing the lag order

`ml_stat_var_order(names, rows, max_lag)` compares intercept VARs from lag 1
through P = `max_lag`. It uses the same T = N − P response rows for every fit.
For m series, require mP ≤ 64 and T ≥ mP + 1 + m so that the residual covariance
can have full rank. Singular or ill-conditioned regressions stop the comparison.

```sql
CREATE TEMP TABLE orders AS
FROM ml_stat_var_order(['a','b'], (SELECT obs FROM sample), 4);
SELECT * FROM orders ORDER BY lag_order;
FROM ml_stat_fit_var(['a','b'], (SELECT obs FROM sample),
                     (SELECT lag_order FROM orders WHERE best_bic));
```

For the sample above, BIC selects 3 and AIC, Hannan–Quinn and final prediction
error select 4. Each `best_*` flag marks one minimum, favoring the smaller lag
on exact ties. Refit the chosen order on the original input to use all available
rows. Selection scores describe the common sample only.

At lag p, q = mp + 1 parameters per equation and D = det(E′E / T) for the
residual matrix E. AIC, HQ and BIC add `m*q/T` times 2, `2*ln(ln(T))` and
`ln(T)` respectively to `log_det` = ln(D). FPE is `D*((T+q)/(T-q))^m`.
Its minimum is computed on the log scale. These system criteria follow the
`vars::VARselect` convention. Individual equation AICs omit residual correlation.

## Augmented Dickey-Fuller unit root test

`ml_stat_adf(series, differences0 := 0, lag0 := NULL)` tests a unit root
against trend stationarity. Supply a finite, equally spaced list in time order.
Apply zero, one or two differences before testing. For the resulting length N,
set k explicitly (0 to 62) or use the default `trunc(pow(N-1,1.0/3))`.
The fit requires N > 2k + 4 and a full-rank design with nonzero residual variance.

```sql
CREATE TEMP TABLE walk AS
SELECT i,sum((i*i+3*i)%101-50) OVER (ORDER BY i) AS y FROM range(100) t(i);
FROM ml_stat_adf((SELECT list(y ORDER BY i) FROM walk));
```

This gives k = 4, 95 fitted rows, statistic −2.556412 and P ≈ 0.346142.
The OLS regression includes an intercept, time, the lagged level and k lagged
first differences. The level t statistic uses Dickey-Fuller critical values
(Banerjee et al., 1993, Table 4.2, p. 103), interpolated first at N−1 and then
at the statistic as in `tseries::adf.test`. Sample sizes outside the grid use
the nearest endpoint. `p_range` reports `below` for P < 0.01 and `above` for
P > 0.99, with `p_value` clipped to the indicated bound. Otherwise it returns
`within`. This procedure uses a fixed lag count throughout the regression.

## Two-way ANOVA and ANCOVA

`ml_stat_factorial(y, a, b, adjust0 := [], type0 := 'I')` fits two crossed factors with their interaction and optional additive numeric covariates. Supply each covariate as one list. Factor labels are compared as strings. Use complete observations in the same order throughout. Both factors need at least two levels and every cell must be represented. The OLS engine rejects rank deficiency, ill-conditioning, perfect fits and nonpositive residual degrees of freedom.

```sql
FROM ml_stat_factorial([2,3,1,7,4,6,3,5,6],[1,1,1,1,2,2,2,2,2],[1,1,1,2,1,1,2,2,2]);
FROM ml_stat_factorial([2,3,1,7,4,6,3,5,6],[1,1,1,1,2,2,2,2,2],[1,1,1,2,1,1,2,2,2],[[2,4,1,3,5,1,4,2,1]],'III');
```

Type I tests terms sequentially in the order A, B, each covariate, A:B. Swapping A and B can change their tests. Type III tests each block conditional on all others, using sum-to-zero contrasts and equal weighting of factor levels. Both use the full model error mean square. Each term row includes residual degrees of freedom, residual SS, MSE, F, its upper-tail probability and partial eta squared (term SS divided by term SS plus residual SS). The model assumes independent observations, common slopes and constant error variance.

Requires a build supporting `anova_blocks` in `ml_ols_summary`. For a custom numeric design, supply one consecutive block ID per column, starting at 1 with at least two blocks (for example `[1,1,2]`). The optional `anova` array reports sequential and adjusted tests of those columns. Adjusted main effects depend on the chosen coding when interactions are present.

## Continuous threshold regression

After loading `ml`, `core.sql` and `fit.sql`, pass the exposure, outcome and a grid of distinct interior knots. A single knot fits a prespecified model. The optional fourth argument is a list of numeric adjustment **columns**. Aggregate every column in the same unique row-key order. Use finite, complete data with at least three distinct exposures and positive residual degrees of freedom. Invalid knots, singular designs and numerically perfect fits fail the query.

```sql
SELECT knot, at_knot, slope_left, slope_right, se_left, se_right, residual_ss, fit_rank
FROM ml_stat_threshold([1,2,3,4,5,6,7],[1,3,2,5,8,9,13],[3,4,5]);
```

Each row is a separate unweighted Gaussian OLS fit on the same observations. At knot `k`, the two predictors are `min(x-k,0)` and `max(x-k,0)`. The intercept `at_knot` is the fitted value at `k` with adjustment columns set to zero. The example ranks knot 3 first with slopes 0.5 and 2.5. `fit_rank` orders by increasing residual sum of squares, then smaller knot for exact ties. Keep `knot` with the original OLS `report` to reconstruct the design. The report includes fitted values, residuals and coefficients in input order (intercept, left, right, then adjustments). Its overall F test compares against an intercept-only model. It does not test for a breakpoint. Standard errors condition on a fixed knot. Searching the grid introduces selection uncertainty that these errors do not cover.

## Bivariate Granger F test

`ml_stat_granger(cause, effect, lag_order)` tests whether past values of the first
series improve linear prediction of the second given its own history. Swap inputs to
test the opposite direction. Load `core.sql` and `fit.sql` with a matching `ml` build.

```sql
CREATE TEMP TABLE series AS SELECT list(x ORDER BY i) AS a,list(y ORDER BY i) AS b
FROM (SELECT i,cos(i*.7)+i%4+((i*i+11*i)%53)/41 AS x,((i*i+7*i)%37)/19+sin(i)+i%9+0.3*cos((i-1)*.7) AS y FROM range(203) t(i));
SELECT * EXCLUDE(report) FROM ml_stat_granger((SELECT a[:100] FROM series),(SELECT b[:100] FROM series),2);
```

Pass finite, equally spaced series aligned on the same unique time key. Lists have no
time metadata, so check for gaps and duplicates before aggregation. Missing values are
rejected. Choose an integer order k from 1 to 32 (at most 64 lag columns), with more
than 3k + 1 observations. Both models use the same final n − k rows. The unrestricted
OLS regression includes an intercept, effect lags 1 through k and cause lags 1 through k.
`ml_ols_summary` tests the last k slopes jointly against zero. `report` retains that fit.
`n_used`, `df1` and `df2` equal n − k, k and n − 3k − 1. `f_statistic` and `p_value`
use the classical partial F test. Singular or numerically perfect fits can fail.
Check stationarity, lag choice and residual assumptions separately. Predictive evidence
alone cannot establish a causal mechanism. This interface excludes multivariate VAR
restrictions, bootstrap inference and automatic differencing.
