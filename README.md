# duckdb-ml

**Lightweight, columnar-native, train+inference ML extension for DuckDB.**
Zero Python dependencies. 35 algorithms + Mendelian Randomization suite in pure Rust.

```sql
-- Train
SELECT * FROM ml_train('my_model', 'random_forest', '[..]', '[[..]]', '{"n_estimators":100}');

-- Predict (single)
SELECT * FROM ml_predict('my_model', '[3.0, 4.5]');

-- Predict (batch)
SELECT * FROM ml_predict_batch('my_model', '[[1.0,2.0],[3.0,4.0]]');
SELECT * FROM ml_predict_batch('my_model', '@my_model'); -- re-use training data

-- AutoML: compare all regression algorithms
SELECT * FROM ml_compare('exp', '[...]', '[[..]]', '[]', 'regression');

-- Deploy + rollback
SELECT * FROM ml_deploy('my_model', 'best_score');
SELECT * FROM ml_deploy('my_model', 'rollback');

-- Data version tracking
SELECT * FROM ml_snapshot('my_model', 'train_data', 4, 250, 'target', '["x1","x2"]', 'abc123');
SELECT * FROM ml_list_snapshots('my_model');

-- Embedding (ONNX encoder, AD-001): f32 LE blob per row
UPDATE media SET embeds = ml_embed('clip', features_json);

-- Similarity: full-scan cosine Top-K over an embedding column
SELECT ml_similarity_value(
    '[0.1, 0.2, ...]',
    (SELECT to_json(list({'row_id': id, 'embeds': embeds})) FROM media),
    10, 0.3);

-- Association rules (market basket, Apriori)
SELECT ml_assoc_rules(
    (SELECT to_json(list({'tid': txn_id, 'items': items}))
     FROM (SELECT txn_id, list(item_id ORDER BY item_id) AS items
           FROM orders GROUP BY txn_id) t),
    0.05,  -- min_support (fraction)
    0.6);  -- min_confidence (fraction)
```

## Algorithms (35)

| Category | Algorithms |
|----------|-----------|
| **Regression** | `linear_regression`, `ridge_regression`, `lasso_regression`, `elastic_net`, `robust` (Huber), `polynomial_regression` (degree ≥ 1, per-feature powers, no interaction terms) |
| **Kernel** | `svm` (classification), `svr` (ε-SVR regression: linear/rbf/poly/sigmoid kernels, hand-written working-set SMO) |
| **Trees** | `decision_tree`, `random_forest` (regression), `tree_classifier` (binary CART), `rf_classifier` (Gini splits, majority vote; string labels auto-encoded), `adaboost` (SAMME weighted stump ensemble) |
| **Generalized Linear** | `logistic_regression` (binary), `multilogistic` (softmax multi-class), `ordinal` (cumulative-logit ordered multi-class) |
| **Survival** | `cox` (proportional hazards, via `ml_cox_train`), `kaplan_meier` (product-limit curve, via `ml_km_train`; legacy prediction falls back to the last event or zero if 50% is unreached) |
| **Data Aug** | `ml_smote(x_json, y_json, k, dup_ratio)` — deterministic minority oversampling (JSON out) |
| **Ensemble** | `ml_voting(models_json, features_json, mode)` — hard majority / mean over registered models |
| **Time Series** | `arima` (ARIMA(p,d,q) forecasting) |
| **Tree** | `decision_tree`, `random_forest` |
| **Gradient Boosting** | `xgboost_regression`, `xgboost_binary` (pure-Rust GBDT); `xgboost_binary` + `num_class>2` → multi-class softmax (multi:softprob, K trees/round) |
| **Neural** | `mlp_regressor` (1-layer, ReLU, SGD+momentum) |
| **Distance** | `knn_regressor`, `knn_classifier` |
| **Bayesian** | `naive_bayes` |
| **Kernel** | `svm` (binary SVC, linear/Gaussian kernel, libsvm SMO core) |
| **Clustering** | `kmeans`, `fuzzy_cmeans` (soft-assignment, fuzziness m), `dbscan` (density-based, noise detection, linfa-clustering), `agglomerative` (hierarchical, single/complete/average linkage) |
| **Dim Reduction** | `pca` (unsupervised), `lda` (supervised, generalized eigenproblem S_b v = λ S_w v, ridge-Cholesky + deflated power iteration), `tsne` (nonlinear 2D embedding, deterministic; predict = nearest-row embedding) |
| **External** | `xgboost_regressor`, `xgboost_classifier` (load via `ml_load_xgboost`), `onnx` (load via `ml_load_onnx`) |

## Paired model comparisons (v0.4.0)

```sql
SELECT ml_compare('{
  "kind":"binary", "target":[0,1,0,1,0,1,0,1],
  "models":[
    {"name":"A","scores":[0.2,0.4,0.3,0.5,0.1,0.8,0.6,0.9]},
    {"name":"B","scores":[0.1,0.3,0.6,0.7,0.5,0.4,0.8,0.9]},
    {"name":"C","scores":[0.3,0.6,0.7,0.5,0.4,0.3,0.6,0.8]}],
  "threshold":0.5, "decision_thresholds":[0.1,0.3,0.5],
  "bootstrap":{"seed":73,"repeats":2000}
}');
```

Supply 2–16 uniquely named models with scores for **the same observations in
exactly the same order**. Only lengths are checked for alignment. Use independent
validation subjects, fixed models and prespecified thresholds. Repeated or
clustered rows and pooled cross-validation predictions violate the independence
assumption. Inference excludes training uncertainty.

* `models[].evaluation` contains the corresponding single-model report. Plot
  `curve` for ROC and PR, and `decision_curve` for net benefit if requested.
  `pairs` lists every input pair once. `delta` always means left minus right.
  Higher AUC and average precision are better. Lower errors are better.
* `binary` expects probabilities of event 1 and both numeric classes 0 and 1.
  Paired DeLong uses within-subject differences of case and control placements
  with half credit for ties. It reports a two-sided normal p-value and a nominal
  95% interval clipped to [−1,1]. For zero variance or fewer than two observations
  per class, check `status` and a null p-value. Exact two-sided McNemar compares
  correctness at the shared inclusive threshold (default 0.5), using twice the
  smaller binomial tail capped at one. No discordances give p=1.
* Each test family gets separate `holm`, `bonferroni` and Benjamini–Hochberg
  `bh_fdr` adjustments across all planned pairs. Unavailable tests count as p=1
  internally and have no adjusted values. Prefer Holm under arbitrary dependence.
* `regression` uses numeric predictions and reports RMSE and MAE differences.
  Omit both threshold options. Optional bootstrap intervals for either kind use
  the metrics below with shared resampled row indices across models and pairs.
  Intervals are marginal, without multiplicity adjustment. Limits are 500,000
  scores and 10 million rows × model pairs × repeats for bootstrap.

## Prediction diagnostics (v0.4.0)

```sql
SELECT ml_binary_eval('{
  "target":[0,1,0,1,0,1], "positive_probability":[0.1,0.3,0.3,0.5,0.8,0.9],
  "decision_thresholds":[0.1,0.3,0.5], "bootstrap":{"seed":73,"repeats":2000}
}');
SELECT ml_regression_eval('{
  "target":[2,4,6,8], "predictions":[3,4,4,10],
  "bootstrap":{"seed":73,"repeats":2000}
}');
```

* `decision_thresholds` adds `decision_curve` to binary evaluation. Use 1–1000
  strictly increasing probabilities inside (0,1). At each threshold t, scores
  at or above t count as positive. Plot `model`, `treat_all` and `treat_none`
  against `threshold`. Net benefit per person is (TP − FP × t/(1−t))/n.
  Use a representative event prevalence and a clinically relevant threshold
  range. A Youden maximum alone does not establish a treatment threshold.
* `ml_regression_eval` accepts nonempty aligned arrays. It returns `n`, `mae`,
  `mse`, `rmse`, `r2` (null for constant targets), the two input arrays and
  `residuals` (target minus prediction) in row order. Plot predictions against
  residuals or compare predictions with targets along the identity line.
* Optional `bootstrap` returns 95% percentile intervals with linear interpolation
  at fractional ranks (B−1)q. Supply a seed and 100–10000 repeats B, with at most
  10 million sampled rows total. Binary resampling preserves class sizes (at
  least two per class) for ROC AUC, average precision and Brier score. Regression
  samples aligned pairs (at least two rows) for RMSE and MAE. `constant` flags
  identical replicates. Small samples can give misleadingly narrow intervals.
* Use independent held-out observations for inference. These intervals condition
  on fixed predictions and exclude fitting uncertainty. For descriptive K-fold
  diagnostics, align one `ml_resample` run's `scores` with the original target
  (encode the positive class as 1). Remove unscored holdout rows from both arrays.
  Avoid interpreting DeLong or row bootstrap limits on correlated out-of-fold
  predictions, repeated observations or clustered subjects as independent-sample
  confidence intervals.

## Binary probability evaluation (v0.4.0)

`ml_binary_eval(request_json)` accepts aligned, nonempty `target` (numeric 0/1,
both classes required) and `positive_probability` (probability of event 1 in
[0,1]). Pass held-out predictions in label order. For a saved logistic model,
use `ml_predict_mixed` and extract `positive_probability`. No fitting occurs.

```sql
SELECT ml_binary_eval('{
  "target":[0,0,1,0,1,1,0,1],
  "positive_probability":[0.1,0.2,0.4,0.5,0.5,0.7,0.8,0.9],
  "threshold":0.5, "groups":4
}') AS evaluation;
```

* `metrics` uses probability **at least** `threshold` (default 0.5), including ties.
  Legacy `ml_metrics` keeps its strict greater-than rule. Undefined PPV or NPV
  is null. `brier` is the mean squared probability error.
* Plot `curve` as (fpr,tpr) or (recall,precision). The initial null threshold
  means predict none, with precision 1 by plotting convention. Remaining points
  include each distinct score in descending order. `average_precision` sums
  precision times recall increments. `roc_auc` gives half credit to ties and
  never flips the score direction. `delong_95` uses the unpaired-observation
  DeLong placement variance and a clipped normal interval for one AUC. Check
  `status` for fewer than two of either class or a degenerate zero-width interval.
* `youden.thresholds` lists all observed scores maximizing sensitivity + specificity
  − 1. A maximum of zero gives no improvement over a constant decision. Choose
  thresholds on development data and freeze them before final validation.
* `calibration` uses ascending nearest-rank cuts (`groups` defaults to 10, range
  3–100), extending each cut through ties and skipping empty groups. Plot
  `mean_probability` against `observed_rate`. `hosmer_lemeshow` uses effective
  groups minus two degrees of freedom. Check `status` before reading the statistic.
  Fewer than three groups, zero expected cells or overflow prevent this test.
  `sparse` warns of expected counts below five. The p-value is approximate,
  sensitive to grouping and not proof of calibration.
* The full JSON request and response must fit in memory. One sort serves both
  curves and calibration. Output grows with the number of distinct probabilities.

## Portable multiclass models (v0.4.0)

Use `multilogistic`, `rf_multiclass` or `xgboost_multiclass` with
`ml_train_named` / `ml_train_mixed` and the matching prediction function.
The JSON artifact stores the sorted class list and fitted weights or trees.
Use 3–256 distinct nonempty strings or integers in ±(2^53−1), all of one type.
Prediction returns `predictions`, `classes` and one `probabilities` row per input.
Column j always corresponds to `classes[j]`. Forests report tree vote fractions.
The other models use softmax. The built-in GBDT allows up to 10,000 trees
across all classes. This API does not import external XGBoost or R models.

```sql
SELECT ml_multiclass_eval('{
  "classes":["z","a","m"], "target":["a","m","z","a","a","m"],
  "probabilities":[[0.5,0.5,0],[0.1,0.8,0.1],[1,0,0],
                   [0.2,0.7,0.1],[0.1,0.9,0],[0.5,0.5,0]]
}');
```

Supply probability columns in the declared order. The first maximum wins.
Each row must sum to one within 1e-9. The confusion matrix uses true rows
and predicted columns. Undefined precision, recall and F1 count as zero
in all summaries. Undefined kappa or per-class OvR AUC returns null, as
does macro AUC if any class lacks positives or negatives. Tied scores earn
half credit for AUC. `clipped` counts true-class probabilities floored to
f64 epsilon for natural-log loss.

For `ml_resample`, each non-null score is a probability vector in `classes`
order. Limits are 10 million rows × repeats × classes and 5 million
folds × repeats × classes². Run `python3 scripts/test_multiclass.py duckdb
/path/to/ml.duckdb_extension --sklearn` for the optional reference check.

## Explaining saved mixed models (v0.4.0)

Use a supervised v3 artifact from `ml_train_mixed` or `(result->'model')::VARCHAR`
from `ml_tune`. All three functions reuse its imputation rules, encoding and
scaling. Supply raw rows in the declared input order. Use representative held-out
rows for importance and choose the reference population explicitly for attribution.

```sql
CREATE TEMP TABLE fit AS SELECT ml_train_mixed('linear_regression', '{
  "columns":["x"],"rows":[[0],[1],[2],[3]],"target":[1,3,5,7],
  "categorical":[],"numeric_fill":"mean","category_fill":"mode",
  "standardize":true}') AS m;
SELECT ml_permutation_importance(m, '{"columns":["x"],"rows":[[4],[5],[6]],
  "target":[9,11,13],"seed":42,"repeats":5,"metric":"rmse"}') FROM fit;
SELECT ml_partial_dependence(m, '{"columns":["x"],"rows":[[4],[5],[6]],
  "feature":"x","grid":[1,2,3],"ice":true}') FROM fit;
SELECT ml_explain_mixed(m, '{"columns":["x"],"row":[4],
  "background":[[0],[1],[2],[3]]}') FROM fit;
```

* Permutation importance uses the same nine objective names and directions as
  `ml_tune`. Each raw column is shuffled separately using the same sequence of
  permutations. Optional `features` selects columns. Positive deltas indicate
  degradation. Negative values are retained. `sd` is the sample deviation across
  repeats (null for one). Binary metrics require both classes.
* Partial dependence replaces one raw feature with each grid value. Each point
  gives the mean prediction and optionally ICE scores in input row order.
  For both curves and local explanations, binary models use `classes[1]`.
  Multiclass models require `class` with the actual label. Curves use probabilities
  for classifiers. Grid values follow the saved unknown-level and null policies.
* Local explanations return `columns` in training order, with aligned `shap`
  and tree `split_counts`. Each coalition keeps selected features from `row`
  and takes the remaining features together from one background row. Values
  are exact interventional Shapley contributions for this empirical background,
  subject to floating-point rounding. All indicators for one feature move together.
  Split counts are structural frequencies. Multiclass boosting counts only trees
  for the requested class. Correlated inputs can yield implausible combinations.
  These explanations describe the fitted model and do not establish causality.
* `baseline + sum(shap)` reconstructs `output`. Read `scale` before interpreting
  the result. Regression uses predictions, classification trees and forests use
  probabilities, logistic and binary boosting use logits, and softmax models use
  one class logit. `score` gives the ordinary prediction or selected probability.
  For linear terms `coefficients` reports fitted and original encoded units,
  including intercepts. `standardized` indicates saved sample z-scoring.
  Polynomial powers above degree one have no single raw slope.
* Limits per request include 1–100 repeats, 1–256 grid values, 4,096 scoring
  calls, 10 million rows × calls × max(encoded width, class output width) for
  multiclass (encoded width otherwise), and 512 million model bytes × calls.
  Attribution accepts 1–10,000 background rows and up to 10 million tree visits.
  The mixed encoding limits still apply. Requests, models and results must fit
  in memory. Run `python3 scripts/test_explain.py CLI EXTENSION` for the
  exhaustive three-feature coalition check and cross-process SQL tests.

## Model selection with `ml_tune` (v0.4.0)

```sql
CREATE TEMP TABLE search_result AS SELECT ml_tune('{
  "seed":42,"k":3,"outer_k":3,"metric":"rmse",
  "candidates":[
    {"algorithm":"ridge_regression","grid":{"lambda":[0.1,1,10]}},
    {"algorithm":"decision_tree","grid":{"max_depth":[1,3],"min_samples_leaf":[1,2]}}
  ],
  "data":{"columns":["x"],"categorical":[],"numeric_fill":"mean",
          "category_fill":"mode","standardize":true,
          "rows":[[0],[1],[2],[3],[4],[5],[6],[null],[8],[9],[10],[11]],
          "target":[0,3,6,9,12,10,13,16,19,22,20,23]}
}') AS result;
SELECT result->'best', result->'nested'->'runs'->0->'evaluation',
       ml_predict_mixed((result->'model')::VARCHAR, '{"columns":["x"],"rows":[[12]]}')
FROM search_result;
```

Each grid expands in sorted parameter-name order, preserving value order.
An omitted grid uses training defaults. Supply all parameters in grids, leaving
`data.params` empty. Use the supervised algorithms and data schema from
`ml_resample`. Choose one objective for all candidates.

| Task | Minimize | Maximize |
| --- | --- | --- |
| Regression | `rmse`, `mae` | `r2` |
| Binary | `brier` | `roc_auc`, `f1` (threshold 0.5) |
| Multiclass | `log_loss` | `accuracy`, `macro_f1` |

Set `random_trials` to sample a fixed number of combinations without replacement
from the finite grid. The same sample is used throughout. Each comparison uses
identical seeded K-fold splits and pools held-out scores before computing the
objective. Ties retain search order. `leaderboard` covers all tried candidates.
`best.score` is a selection score. `model` is the winner refitted on all rows.

Optional `outer_k` estimates the performance of the selection procedure.
Each outer fold reruns selection on its training rows only, then refits the
winner for that fold. See `nested.runs[0].evaluation` for pooled outer metrics
and `folds[].inner_best` for local winners. Without `outer_k`, `nested` is null.
Use independent rows and ensure every inner training split has adequate data.

Maximum 1,024 explicit combinations and 500 fits, including refits. The fit
count is `(trials * k + 1) * (1 + outer folds)` with zero outer folds by default.
The resampling limits also apply. Invalid parameter ranges, duplicate explicit
combinations, failed fits or undefined objectives abort the search. Requests and
results are held in memory. Run `python3 scripts/test_tune.py CLI EXTENSION`
for cross-process replay, fold isolation and negative tests.

## Resampling mixed features (v0.4.0)

```sql
SELECT ml_resample('tree_classifier', '{
  "seed":42, "repeats":2, "split":{"method":"kfold","k":3},
  "data":{"columns":["x"], "categorical":[],
          "numeric_fill":"mean", "category_fill":"mode",
          "rows":[[1],[2],[3],[4],[5],[6],[7],[8],[9],[10],[11],[12]],
          "target":[0,0,0,1,0,1,0,1,1,1,0,1]}
}')->'runs' AS validation_runs;
```

`data` follows `ml_train_mixed`. All nine portable regressors, four binary
classifiers and three multiclass classifiers are supported. Each fit learns imputation, levels and scaling on its
training rows alone. Unseen levels fail by default. Use `unknown: "baseline"`
inside `data` to opt into reference-level coding. A failed fold aborts the request.
Use independent rows. These splits do not isolate groups or preserve time order.

* `seed` is a required unsigned 64-bit integer. Keep row order and the build fixed
  to reproduce shuffles and forest sampling. `repeats` defaults to 1 (range 1–100).
  Limits are 500 fits and 1,000,000 input rows summed over repeats per request.
* K-fold shuffles rows and balances fold sizes. Classification stratifies
  by class, with at least `k` rows per class. Regression requires at least `k` rows.
  Choose `k` from 2 through 100. For random test splits use
  `"split":{"method":"holdout","test_fraction":0.25}` instead. Round test size
  per stratum to nearest integer (half up). Both subsets must contain each stratum.
* Each `runs` entry has zero-based `fold_id` and `scores` arrays in input order.
  K-fold scores each row once. Holdout uses fold 0 for test rows and null in
  both arrays for training rows. Runs remain separate. Each `evaluation` is
  recomputed from that run's held-out scores. `folds` reports individual results.
* Regression reports MSE, RMSE, MAE and R² (null for constant test targets).
  Binary scores refer to `classes[1]`, with sorted labels. ROC AUC, average
  precision, Brier score and confusion metrics follow `ml_binary_eval` with
  an inclusive 0.5 cutoff, including tied forest votes. Pooled AUC across folds
  compares scores from different fits. No independence-based intervals are given.
  Refit on all development data separately when you need a deployable model.

## Metrics & Model Validation

Model-quality tools (MADlib `pred_metrics` / `validation` counterparts):

```sql
-- Binary classification: confusion matrix, accuracy, precision, recall, F1, ROC AUC
SELECT ml_metrics('[1,0,1,0,1]', '[0.9,0.1,0.8,0.3,0.6]', 'binary');

-- Regression: MSE, RMSE, MAE, R²
SELECT ml_metrics('[1.0,2.0,3.0]', '[0.9,2.2,3.1]', 'regression');

-- Auto task detection (actuals ∈ {0,1} → binary, else regression)
SELECT ml_metrics('[1,0,1]', '[1,1,0]');

-- K-fold holdout validation for supported supervised regressors
SELECT ml_cross_validate('linear_regression',
    '[[0.0],[1.0],[2.0],[3.0],[4.0],[5.0]]',
    '[1.0,3.0,5.0,7.0,9.0,11.0]',
    '{"lambda": 0.1}',  -- hyperparameters, or NULL
    '5');               -- folds (optional, default 5)
```

- `ml_metrics`: binary accepts labels **or probabilities** (threshold 0.5 for
  the confusion matrix; ROC AUC uses the raw scores with tie handling).
- `ml_cross_validate`: deterministic sequential folds (fold f = indices with
  `i % k == f`). Each model fits only the training rows, then predicts the held-out
  rows. Per-fold and mean `mse`/`r2` therefore describe held-out predictions.
  The mean is an unweighted mean of the folds where that metric is defined;
  `r2` is `null` for fewer than two validation rows or a constant validation
  target, and `mean_r2` is `null` when no fold has a defined R².
  Supported algorithms: `linear_regression`, `ridge_regression`, `elastic_net`,
  `robust`, `lasso_regression`, `polynomial_regression`, `decision_tree`,
  `random_forest`, `knn_regressor`, `mlp_regressor`, `svr`, and
  `xgboost_regression`. Classification, clustering, survival, dimensionality
  reduction, and forecasting require task-specific validation and are rejected.
  The optional folds argument is an integer string, defaults to `5` when NULL,
  and is read separately for each input row. Invalid values fail explicitly.
  Training or prediction failures identify the fold; failed folds are not skipped.
  Temporary CV models do not enter the global model registry.

For a holdout-sensitive regression example, alternating targets below produce
`mse = 400` in both folds and `mean_mse = 400` (each training fold has a constant
but different target from its validation fold):

```sql
SELECT ml_cross_validate('linear_regression',
    '[[0],[1],[2],[3],[4],[5],[6],[7]]',
    '[0,20,0,20,0,20,0,20]', '{}', '2');
```

> **Note on descriptive statistics** — duckdb-ml deliberately focuses on ML
> algorithms only. For descriptive statistics, hypothesis tests (t / χ² / F)
> and R-style distributions, use the community
> [stats_duck](https://github.com/duckdb/community-extensions) plugin:
> `INSTALL stats_duck; LOAD stats_duck;` — it composes cleanly with `ml_*`
> functions in the same query.

## Fit once for inference and prediction (v0.4.0)

`ml_fit_summary(algorithm, request_json)` returns one JSON string with two objects.
`report` is the same statistical output as `ml_ols_summary` or `ml_logit_summary`.
`artifact` is a portable v3 model built directly from that solver's coefficients
and learned encoding rules. Store the result once, then read each object as needed.

```sql
CREATE TABLE runs AS
SELECT ml_fit_summary('logistic_regression', '{
  "columns":["group"], "categorical":["group"],
  "rows":[["A"],["A"],["A"],["A"],["B"],["B"],["B"],["B"]],
  "target":[0,0,0,1,0,1,1,1]
}') AS result;

SELECT result->'report'->'coefficients' AS terms FROM runs;
SELECT ml_predict_mixed(result->'artifact',
  '{"columns":["group"],"rows":[["B"],["A"]]}') FROM runs;
```

For B and A the predicted event probabilities are approximately 0.75 and 0.25.

* Use `linear_regression` or `logistic_regression` with the corresponding inference
  request below. No second training call or registry lookup is needed. Existing
  `ml_train_mixed` models continue to use their original training algorithms.
* `report.fitted` follows input order. Compare it to `predictions` for linear fits
  and `positive_probability` for logistic fits (event 1, class threshold 0.5).
  The logistic report also provides the probabilities needed for a training ROC.
  Use separate validation data for out-of-sample metrics.
* The intercept and slopes use the reported units after categorical encoding.
  The stored numeric transform is identity. Unseen categories raise an error.
  The artifact includes learned rules and labels. Only share trusted artifacts.
  Keep reports separate when sending a scoring model to another process because
  reports include row-level fitted values and OLS residuals.
* The function replays the serialized model on the training rows before returning.
  Tolerances are `1e-10 * max(1, abs(fitted))` for OLS and `1e-12` absolute for
  event probabilities, with matching classes. Large offsets or rounding at a
  class boundary can cause an error even if inference alone succeeds. This check
  adds a scoring pass and requires the input and predictions to fit in memory.

## Binary logistic inference (v0.4.0)

Set `"slope_cov":true` in `ml_logit_summary` or `ml_cox_summary` to include
`slope_cov`, the full p by p covariance of the original-scale slopes in column-major
order, excluding the logistic intercept. Use coefficient order, excluding the intercept,
for contrasts. The default omits this quadratic output. It works with `lr_last`.

For numeric designs, optional `lr_last` (integer 1 through p) in the logistic
request tests the final k columns jointly. `lr_test` gives `df`, `chisq`,
`p` and `reduced_loglik` from the same observations. The reduced fit retains
all preceding columns and the intercept. For k=p it uses the intercept alone.
Pre-encode factors and put the complete block last. Raw `categorical` inputs
are incompatible with this option. The existing `lr_p_value` compares the
whole model with the intercept alone.

`ml_count_summary(family, request_json)` fits independent integer counts
with a log link, intercept and equal exposure. It returns an inference
report without registering a model. Use a build containing this function.

```sql
SELECT ml_count_summary('quasipoisson', '{
  "columns":["x"], "rows":[[0],[0],[0],[1],[1],[1]],
  "target":[1,2,3,3,4,8], "f_last":1
}');
```

The fitted means here are 2 and 5. The slope exponentiates to 2.5.
`coefficients` lists the intercept then encoded terms. `estimate`, `std_error`
and `statistic` refer to the log scale. `mean_ratio`, `lower` and `upper`
are exponentiated estimates and 95% limits (baseline mean for the intercept).

- `poisson` fixes dispersion at 1 and uses normal Wald inference.
  Optional `lr_last` requests a likelihood ratio chi-square test.
- `quasipoisson` uses Pearson chi-square divided by residual df, with
  Student t inference. Optional `f_last` requests a deviance reduction
  divided by the tested df and full-model dispersion, with an F reference.

Each test drops the last K numeric predictors together, retaining the
intercept and the same observations. Use explicit numeric coding for these
tests. Require full rank, positive residual df and nonnegative integer
responses with a positive total. Nonconvergence, ill-conditioned fits,
unrepresentable ratio limits and effectively zero quasi dispersion raise
errors. No offset, weights, robust errors or predictive artifact are provided.
See [subgroup estimates](statistics/methods/subgroup.md) for interaction tests.

`ml_logit_summary(request_json)` fits an unpenalized Bernoulli model with an
intercept and a logit link. Supply independent observations with both numeric
outcomes 0 and 1. `fitted` gives the probability of 1 in input order. This query
returns a JSON string and leaves the prediction registry untouched.

```sql
SELECT ml_logit_summary('{
  "columns":["exposed"], "rows":[[0],[0],[0],[0],[1],[1],[1],[1]],
  "target":[0,0,0,1,0,1,1,1]
}') AS report;
```

The exposed group has three events out of four, the other group one out of four.
The estimated odds ratio is 9, with a wide 95% Wald interval of about 0.37 to 221.
These eight observations illustrate the API. Wald inference is asymptotic and can
be unreliable for small samples or sparse events.

* Use the same predictor names, `categorical` declarations and explicit missing
  value policies as OLS below. No target imputation, weights or regularization.
  Inference treats imputed predictors as observed. `term` uses the OLS convention.
* Each term includes `estimate`, `std_error`, `z_statistic`, `wald_chi2`, two-sided
  `p_value`, `conf_low` and `conf_high` on the coefficient scale. `odds_ratio`,
  `or_low` and `or_high` exponentiate those estimates and 95% Wald limits. For
  the intercept they describe baseline odds at zero numeric inputs.
* The report includes event count, degrees of freedom, log likelihood, null log
  likelihood, deviance, null deviance, AIC, BIC, McFadden pseudo-R² and the
  likelihood-ratio test against the intercept-only fit (`lr_chi2`, `lr_p_value`).
* The solver uses damped Newton steps and a weighted SVD. It recomputes standard
  errors at the returned probabilities. It requires small score and step, positive
  residual degrees of freedom, a weighted design condition number below 1e8 and
  numerical evidence of class overlap. The query fails after 80 iterations or on
  unstable estimates, including unrepresentable odds intervals. The overlap check
  can also reject extreme finite fits. A failure alone cannot diagnose separation.
* This analysis refits raw data independently of the gradient-descent prediction
  trainer. It does not attach inference to saved weights or change existing models.

## OLS influence and prediction intervals (v0.4.0)

For pre-encoded numeric OLS, optional `f_last` (integer 1 through p) tests
all final k slopes jointly, conditional on earlier columns and the intercept.
`report.f_test` contains `statistic`, `df1`, `df2` and `p`. `critical_95` is the
two-sided 95% Student t multiplier for the full residual degrees of freedom.
The test uses classical homoskedastic covariance from the same SVD as the fit.
Use the last k design columns for a complete factor or interaction. Do not
combine this option with raw `categorical` declarations.

Use `ml_ols_diagnostics(request_json)` for one OLS fit with the same inputs as
`ml_ols_summary`. Save `interval_model` separately to score future rows in another
process. Its nested `artifact` remains a v3 model for `ml_predict_mixed`.

```sql
CREATE TEMP TABLE reg AS
SELECT ml_ols_diagnostics('{
  "columns":["x"], "rows":[[1],[2],[3],[4],[5]], "target":[2,5,5,8,11]
}') AS result;
SELECT result->'report'->'diagnostics' AS diagnostics FROM reg;
SELECT ml_ols_intervals(result->'interval_model',
  '{"columns":["x"],"rows":[[3],[6]]}') FROM reg;
```

* `report.diagnostics.rows` follows training order. Each row gives leverage,
  internally and externally studentized residuals (`rstandard`, `rstudent`),
  `cooks_distance` and `dffits`. VIF remains per encoded slope in `report.coefficients`.
* `report.diagnostics.robust_se` contains HC0 through HC3 in coefficient order,
  intercept first. Reported tests and intervals still use classical standard errors.
* `ml_ols_intervals(interval_model, batch_json)` accepts the same raw columns and
  rows as `ml_predict_mixed`. Each `fit` has pointwise 95% limits for the mean
  (`conf_low`, `conf_high`) and a new independent observation (`pred_low`, `pred_high`).
  Both use the Student t distribution under classical homoskedastic normal errors.
* Keep the complete trusted interval model together. Its version 1 geometry stores
  sample size, residual scale, centers, scales and a column-major SVD factor, without
  training rows. Structural checks cannot authenticate edited values. A plain v3
  model lacks this information. Geometry storage grows quadratically in encoded width.
* Detailed fits reject residual df below two, near-unit leverage, unstable deleted
  variance or extreme centering offsets. Use the ordinary summary for classical
  inference if applicable. Indistinguishable or non-finite bounds raise an error.

## Instrumental variables with one endogenous exposure

`ml_iv_2sls(exposure, instruments, outcome[, covariates])` fits one independent model per SQL row. Pass JSON strings with numeric vectors for exposure and outcome, and row-major matrices for instruments and optional covariates. Keep the observations in the same order in every argument. The function supplies the intercept.

```sql
SELECT id, ml_iv_2sls('[1,3,2,5,4,7]', '[[1],[2],[3],[4],[5],[6]]', y) AS fit
FROM (VALUES (1, '[1,2,1,6,5,7]'), (2, '[7,5,6,1,2,1]')) AS groups(id,y)
ORDER BY id;
```

The exposure coefficients are approximately +1.2222 and −1.2222. Each JSON result reports `beta`, `se`, `t_stat`, `p_value`, first-stage `f_stat`, `n` and `n_instruments`. The same fit returns `df_residual`, `residual_std_error`, `r_squared`, `adj_r_squared` and a `coefficients` array ordered as `intercept`, `exposure`, then `covariate_1` onwards in input order. Each term includes `estimate`, `std_error`, `t_stat`, two-sided `p_value`, and approximate 95% normal limits `conf_low` and `conf_high` (estimate ± 1.96 standard errors). Tests use residual degrees of freedom and homoskedastic standard errors. Residuals use observed exposure. R² may be negative and both R² fields are null for constant outcomes. Zero standard errors yield null tests in the array. The legacy top-level t and p fields retain their 0 and 1 fallback for zero exposure standard error.

Earlier builds could repeat the first fit across a batch. Recompute analyses that supplied multiple models in one query. A single fit with many observations does not use that batching path.

## OLS inference (v0.4.0)

`ml_ols_summary(request_json)` fits ordinary least squares with an intercept and
returns a JSON string. Supply the original observations. Saved prediction artifacts
lack the residual information needed for inference. Existing `ml_ols` and training
functions keep their original behavior. To get one SQL row per coefficient, run

```sql
WITH model AS (
  SELECT ml_ols_summary('{
    "columns":["x"], "rows":[[1],[2],[3],[4],[5]],
    "target":[2,5,5,8,11]
  }') AS report
)
SELECT value->'term' AS term,
       (value->>'estimate')::DOUBLE AS estimate,
       (value->>'std_error')::DOUBLE AS std_error,
       (value->>'t_statistic')::DOUBLE AS t_statistic,
       (value->>'p_value')::DOUBLE AS p_value,
       (value->>'conf_low')::DOUBLE AS conf_low,
       (value->>'conf_high')::DOUBLE AS conf_high
FROM model, json_each(report, '$.coefficients')
ORDER BY key::INTEGER;
```

The slope is 2.1 with standard error 0.3 and a two-sided p-value near 0.005986.

* Supply `columns`, `rows` and a complete numeric `target`. For string predictors,
  use `categorical` as in mixed training below. Missing feature cells require an
  explicit `numeric_fill` or `category_fill` for the affected type. The report
  includes `missing_cells`, `columns` and `rules`. Inference treats filled values
  as observed and ignores imputation uncertainty. Prefer complete data for inference.
* Coefficients use original units. `term` is `[]` for the intercept, `[name]` for
  a number and `[name, level]` for an indicator relative to the first sorted label.
  `vif` applies to each encoded predictor individually, with null for the intercept.
  Tests use classical homoskedastic errors and fixed 95% Student t intervals.
  Exact small-sample t and F inference assumes independent normal errors with
  constant variance and a correctly specified conditional mean.
* `n`, `df_model`, `df_residual`, `r_squared`, `adj_r_squared`, `sigma`,
  `f_statistic` and `f_p_value` describe the whole fit. `fitted` and `residuals`
  follow input order. The F test compares against the intercept-only model.
* Predictors are centered and normalized internally for SVD. `condition_number`
  excludes the intercept. The query rejects constant columns, nonpositive residual
  degrees of freedom, condition numbers at least 1e8, residual sums of squares
  at or below 1e-24 times the centered total, and out-of-range arithmetic.
  The mixed encoder limits below apply. Include only the rows needed for one fit
  as all observations and diagnostics are held in memory.

## Mixed features and missing values (v0.4.0)

`ml_train_mixed` fits the encoder and the model on the same training rows. Split off
validation data before calling it. Save its v3 JSON string and pass raw rows to
`ml_predict_mixed`. The example returns predictions of 60 and 70.

```sql
CREATE TABLE fitted AS SELECT ml_train_mixed('linear_regression', '{
  "columns":["age","city"], "categorical":["city"],
  "numeric_fill":"median", "category_fill":"mode",
  "rows":[[10,"A"],[20,"B"],[30,"A"],[40,"B"],[null,null]],
  "target":[20,50,60,90,50], "standardize":true
}') AS m;
SELECT ml_predict_mixed(m, '{
  "columns":["city","age"], "rows":[["B",null],[null,35]]
}') FROM fitted;
```

* List string features in `categorical` (use `[]` for numeric inputs only). Other
  columns must be numbers. JSON `null` means missing. Empty strings and the string
  `"null"` are ordinary categories. Column names must match exactly in any order.
* Set `numeric_fill` to `mean` or `median` and `category_fill` to `mode` or `separate`.
  Both settings are required. Rules use observed training values only. Labels sort
  by UTF-8 byte order. The earliest tied label wins a mode tie. The
  first sorted label is the omitted reference. `separate` adds
  a final missing indicator only when training includes missing values in that column.
* `unknown` defaults to `error`. This includes a new null under `separate`.
  Set `unknown` to `baseline` at training to map unseen categories to the reference.
  All-missing features and categories with fewer than two effective levels fail.
* The `rules` array follows raw column order. `inner.columns` stores JSON tuple
  strings such as `["age"]`, `["city","B"]` and `["city",null]`. The inner v2
  model optionally standardizes all encoded columns, including indicators. Use
  trusted artifacts only. Raw category labels are stored in clear text.
* The same fourteen algorithms and target rules as named training apply. For categorical
  polynomial regression above degree one, supply positive `lambda` because powers of
  binary indicators are redundant. Dense encoding accepts up to 1,024 input and
  1,024 encoded features and 10 million encoded cells per batch before polynomial
  expansion. Polynomial expansion also has a 1,024-feature limit. Use bounded batches.

## Named features and preprocessing (v0.4.0)

`ml_train_named(algorithm, training_json)` returns a self-contained v2 JSON string.
It trains in a private registry and does not replace any live model. Persist that string
and call `ml_predict_named(artifact, batch_json)` with raw numeric rows. This example
predicts 290 (up to floating-point rounding) after swapping the input columns.

```sql
CREATE TABLE models AS
SELECT ml_train_named('linear_regression', '{
  "columns":["age","weight"],
  "rows":[[25,60],[35,55],[45,75],[55,65]],
  "target":[230,235,315,305],
  "standardize":true
}') AS artifact;

SELECT ml_predict_named(artifact, '{
  "columns":["weight","age"], "rows":[[70,40]]
}') FROM models;
```

* The fourteen algorithms marked for saved scoring below support named training. Supply
  `target` for regression or binary classification. Omit it for PCA. Optional `params`
  accepts algorithm-specific numeric settings. Ridge requires positive `lambda`.
  Polynomial `degree` is 1–32. Iteration counts are integers from 1 to 1,000,000.
* `standardize` defaults to false. When true, training stores column means and sample
  standard deviations (denominator n−1). Constant columns and fewer than two rows
  are rejected in this mode. Coefficients and PCA loadings refer to transformed inputs.
  Scoring reuses these statistics even for a single observation.
* Names are case-sensitive and exact. Supply each nonblank name once. Missing, extra,
  duplicate or renamed columns, null cells and inconsistent widths fail the query.
  Rows follow the supplied column order. Names cannot detect incorrectly labelled values
  or changed units. Only use artifacts from trusted sources.
* The positional v1 APIs below retain their existing behavior. Keep the two formats
  separate. An old artifact cannot recover missing feature names or training statistics.

## Portable scoring (v0.4.0)

Train and save in a persistent DuckDB database, then reopen that database (optionally read-only) and load the same extension.

```sql
SELECT ml_train_model('risk', 'logistic_regression', '[0,0,1,1]',
                      '[[-2],[-1],[1],[2]]', '{}');
SELECT ml_coefficients('risk'), ml_predict_proba('risk', '[[-1],[1]]');
CREATE TABLE saved_models AS SELECT ml_export_model('risk') AS payload;
-- After restarting and loading ml
SELECT ml_predict_saved(payload, '[[-1],[1]]') FROM saved_models;
```

The four functions return JSON text. Save the versioned payload explicitly.
`ml_predict_saved` scores directly without registration, deployment state or retraining.
Supply rows in the original feature order with the same preprocessing. Input column names,
preprocessing and training data are outside this format. Use only trusted artifacts with
known provenance. Validation checks structure and version, not statistical authenticity.

* Regression returns `predictions`. `ml_coefficients` reports feature weights and a separate
  intercept. Polynomial terms are grouped by feature in ascending powers through `degree`.
* Binary logistic training requires both 0 and 1 or two distinct strings. The positive class
  is the second entry of `classes` (sorted for strings). `ml_predict_proba` and saved scoring
  return `positive_probability` and `predictions` with a 0.5 cutoff. Retraining replaces
  the model and its labels together. The Rust registry now uses `insert_labeled` in place
  of separate `insert_label_map` calls.
* PCA returns the same fields as `ml_pca_output`. String targets are supported for export
  for binary logistic regression and the binary trees below. Unsupported models and malformed rows raise errors.

### Portable trees

```sql
SELECT ml_train_model('cart', 'tree_classifier', '[0,0,0,1,0,1,1,1]',
                      '[[0],[0],[0],[0],[2],[2],[2],[2]]', '{}');
CREATE TABLE saved_cart AS SELECT ml_export_model('cart') AS payload;
SELECT ml_predict_saved(payload, '[[1],[1.5]]') FROM saved_cart;
-- positive_probability [0.25, 0.75], predictions [0, 1]
```

* The six tree algorithms below support positional, named and mixed scoring.
  Binary exports require both 0 and 1 or two distinct string labels. The second
  sorted class is positive. `ml_predict_proba` returns the same class and
  probability fields as saved scoring. No coefficient vector is available.
* CART routes equality left and reports the positive fraction in each Gini leaf.
  RF reports the fraction of trees voting positive. Both break a 50% tie in
  favor of class zero. `ml_binary_eval` uses an inclusive threshold, so at 0.5
  its confusion matrix can differ on ties. Vote shares are uncalibrated.
* Locally trained GBDT uses the registered scorer's strict `<` split. Stored
  leaves already include shrinkage. Scoring adds their sum to the base margin
  and applies sigmoid for binary models. The saved learning rate is descriptive.
  Live `ml_predict` for binary GBDT returns a probability. Saved `predictions`
  use a 0.5 inclusive cutoff. Compare live scores to `positive_probability`.
* Named and mixed fits accept integer `max_depth` (1–32), `n_estimators`
  (forests and GBDT, 1–10000), `min_samples_split` and `min_samples_leaf`
  (CART and forests, 1–10^9), positive GBDT `learning_rate` and `subsample`
  in (0, 1]. Portable trees reject depth above 32 or more than 10000 trees.
  Multiclass, externally loaded XGBoost and AdaBoost exports remain unsupported.

### Algorithm audit

Run `python3 scripts/test_portable.py duckdb /absolute/path/to/ml.duckdb_extension`
with a trusted local build. This checks training and finite prediction on a small fixture,
explicit rejection for external formats and unsupported exports, and exact replay of the
listed outputs across fresh CLI processes. It does not assess predictive accuracy.

| Algorithm | Entry | Saved scoring v1 | Coefficients |
|---|---|---|---|
| `linear_regression` | `ml_train_model` | numeric | yes |
| `ridge_regression` | `ml_train_model` | numeric | yes |
| `elastic_net` | `ml_train_model` | numeric | yes |
| `logistic_regression` | `ml_train_model` | probability and class | yes |
| `multilogistic` | `ml_train_model` | — | — |
| `ordinal` | `ml_train_model` | — | — |
| `robust` | `ml_train_model` | numeric | yes |
| `cox` | `ml_cox_train` | — | — |
| `arima` | `ml_train_model` | — | — |
| `onnx` | external (optional ONNX build) | — | — |
| `decision_tree` | `ml_train_model` | numeric | — |
| `tree_classifier` | `ml_train_model` | probability and class | — |
| `random_forest` | `ml_train_model` | numeric | — |
| `rf_classifier` | `ml_train_model` | probability and class | — |
| `kmeans` | `ml_train_model` | — | — |
| `xgboost_regressor` | external XGBoost | — | — |
| `xgboost_classifier` | external XGBoost | — | — |
| `xgboost_regression` | `ml_train_model` | numeric | — |
| `xgboost_binary` | `ml_train_model` | probability and class | — |
| `knn_regressor` | `ml_train_model` | — | — |
| `knn_classifier` | `ml_train_model` | — | — |
| `naive_bayes` | `ml_train_model` | — | — |
| `pca` | `ml_train_model` | projection | — |
| `lasso_regression` | `ml_train_model` | numeric | yes |
| `mlp_regressor` | `ml_train_model` | — | — |
| `dbscan` | `ml_train_model` | — | — |
| `svm` | `ml_train_model` | — | — |
| `svr` | `ml_train_model` | — | — |
| `lda` | `ml_train_model` | — | — |
| `polynomial_regression` | `ml_train_model` | numeric | yes |
| `fuzzy_cmeans` | `ml_train_model` | — | — |
| `adaboost` | `ml_train_model` | — | — |
| `kaplan_meier` | `ml_km_train` | — | — |
| `agglomerative` | `ml_train_model` | — | — |
| `tsne` | `ml_train_model` | — | — |

## PCA projections (v0.4.0)

```sql
SELECT ml_train_model('axes', 'pca', '[]',
    '[[2,0],[-2,0],[0,1],[0,-1]]', '{"k":2}');
SELECT ml_pca_output('axes', '[[2,0],[0,1]]')::JSON;
```

`ml_pca_output(model, rows_json)` returns JSON text containing `center` (feature means),
`loadings` (one unit vector per component, the transpose of R's `prcomp` rotation),
`explained_variance_ratio` (relative to all components, here 0.8 and 0.2) and
`scores` (one row per input, in order). Pass `[]` for metadata only. Supply the
same feature order and preprocessing at inference. `ml_predict` still returns PC1.

New fits use centered, unscaled thin SVD. Standardize externally if needed.
Use `k` or `n_components` in 1..min(rows, columns), default min(2, columns).
At least two rows and nonzero total variance are required. The previous power
iteration could miss directions or stop early. Existing stored vectors are read
unchanged. Refit to correct old fits. Signs may flip and tied axes may rotate.
The Rust `PcaModel::fit` helper now returns a `Result`.

## DBSCAN Clustering

Density-based clustering with noise detection, powered by
[linfa-clustering](https://crates.io/crates/linfa-clustering) (MIT).
`eps` is the neighborhood radius, `min_points` the core-point density;
points with fewer than `min_points` neighbors are noise.

```sql
-- Train (unsupervised: y is a dummy column, ignored by dbscan)
SELECT ml_train_model('m', 'dbscan', '[1,1,1,1]',
    '[[0.0,0.0],[0.1,0.0],[5.0,5.0],[5.1,5.0]]',
    '{"eps": 0.3, "min_points": 2}');

-- Predict: nearest cluster representative (MADlib-style, noise → closest)
SELECT ml_predict_batch_value('m', '[[0.05,0.05],[5.0,5.1]]');
```

The trained model stores per-cluster means + counts; `ml_predict_batch_value`
returns the nearest-cluster label (0..k-1).

## SVM Classification

Binary Support Vector Classifier powered by
[linfa-svm](https://crates.io/crates/linfa-svm) (MIT, libsvm SMO solver).
Labels must be 0/1; choose the kernel with `kernel` (0 = linear, 1 = Gaussian/RBF,
2 = polynomial). Polynomial kernel takes `degree` (default 3) and `coef0`
(default 0).

```sql
-- Linear kernel
SELECT ml_train_model('m', 'svm', '[0,0,1,1]',
    '[[-1.0,-1.0],[-0.9,-0.8],[1.0,1.0],[1.1,1.2]]',
    '{"kernel": 0, "c": 1.0}');

-- Gaussian/RBF kernel (nonlinear boundaries)
SELECT ml_train_model('m', 'svm', '[1,1,0,0]',
    '[[0.2,0.1],[0.1,0.2],[2.0,0.0],[0.0,2.0]]',
    '{"kernel": 1, "gamma": 1.0}');

SELECT ml_predict_batch_value('m', '[[-0.5,-0.5],[0.8,0.9]]');
```

Hyperparameters: `c` (misclassification penalty, default 1.0),
`gamma` (RBF distance multiplier, default 1.0), `kernel` (0/1/2, default RBF).
For RBF, the public kernel is `exp(-gamma * squared_distance)`, matching
scikit-learn's explicit numeric `gamma`. The default remains numeric 1.0;
scikit-learn's string modes `scale` and `auto` are not supported here.

**RBF parameter migration:** earlier versions passed `gamma` directly as linfa's
kernel denominator, computing `exp(-squared_distance / gamma)`. To reproduce an
old training configuration, use `gamma_new = 1 / gamma_old`. Previously saved
model blobs retain their original kernel and predictions; no blob migration is
needed. This correction does not claim full sklearn API compatibility:
classification remains binary with 0/1 labels, and the polynomial kernel remains
`(dot(x, y) + coef0)^degree` (its `gamma` is not applied).
The trained model embeds support vectors + dual coefficients via bincode
(serde); prediction reuses linfa's own decision path. Model blob includes the
feature count, so `ml_predict_batch_value` validates dimensions.

## Multinomial Logistic Regression (multilogistic)

Softmax multi-class classifier (MADlib `multilogistic` counterpart),
hand-rolled full-batch gradient descent over cross-entropy — no new deps.
Class labels can be **any distinct numbers** (e.g. 10/20/30); `predict`
returns the original label values.

```sql
SELECT ml_train_model('m', 'multilogistic', '[10,10,20,20,30,30]',
    '[[-5.0],[-4.9],[0.0],[0.1],[5.0],[5.1]]',
    '{"lr": 0.1, "max_epochs": 1000}');

SELECT ml_predict_batch_value('m', '[[-4.0],[4.0],[0.2]]');
-- [10.0, 30.0, 20.0]
```

Hyperparameters: `lr` (learning rate, default 0.1), `max_epochs` (default 500,
early-stops on loss plateau). Training is deterministic (zero-init weights).

## Ordinal Logistic Regression (ordinal)

Cumulative-logit (proportional odds) ordinal classifier (MADlib `ordinal`
counterpart), hand-rolled full-batch gradient descent over the exact NLL —
no new deps. Thresholds are chained (θ_j = θ_1 + Σ e^{δ}) so ordering is
guaranteed monotone. Labels can be any distinct numbers; `predict` returns
the original label values.

```sql
SELECT ml_train_model('m', 'ordinal', '[0,0,0,1,1,1,2,2,2]',
    '[[-4.0],[-3.0],[-2.0],[0.0],[1.0],[2.0],[4.0],[5.0],[6.0]]',
    '{"lr": 0.1, "max_epochs": 800}');

SELECT ml_predict_batch_value('m', '[[-3.0],[1.0],[5.0]]');
-- [0.0, 1.0, 2.0]
```

Hyperparameters: `lr` (default 0.1), `max_epochs` (default 800).

## Cox Proportional Hazards (cox)

Survival regression (MADlib `cox_prop_hazards` counterpart), hand-rolled
partial likelihood with Breslow or Efron tie handling. Training needs
three arrays (time, event, features), so it has its own entry point:

```sql
SELECT ml_cox_train('m', '[1.2,0.8,2.1,0.5,1.8]',  -- survival times
    '[1,1,0,1,1]',                                 -- event flags (0=censored)
    '[[1.0],[2.0],[0.5],[3.0],[1.5]]',
    '{"lr": 0.05, "max_epochs": 2000}');

SELECT ml_predict_batch_value('m', '[[1.0],[2.0],[0.5]]');
-- relative risks exp(w·x): [9.35, 87.44, 3.06]
```

Predictions are hazard ratios exp(w·x) relative to the baseline (x = 0).
Hyperparameters: `lr` (default 0.05), `max_epochs` (default 2000).
Recalculate models with tied event or censoring times trained before the grouped Breslow fix. Earlier versions could depend on row order.

### Gaussian additive regression (source build)

`ml_gam_gaussian` fits one unweighted thin plate smooth with automatic GCV selection. See [input limits and portable SQL scoring](statistics/README.md#one-gaussian-thin-plate-smooth).

### Right-censored survival reports (source build)

```sql
SELECT ml_km_summary('{"time":[1,1,2,3],"event":[1,0,0,1]}');
-- Fine-Gray regression with so-survival 0.8.1 and cmprsk-compatible censoring correction.
-- Requires Rust >=1.97 to build. Positive times, 0=censored, positive integer causes,
-- one pooled censoring distribution, fixed numeric predictors, no intercept or penalty.
-- Terms include sHR, robust SE, two-sided Wald p and 95% sHR limits.
-- At each target event time in baseline_times, the cumulative subhazard is
-- centered_subhazard[i] * exp((x - center) dot beta). followup is the maximum observed time.
SELECT ml_fine_gray('{"time":[1,1,1,2,2,2,3,3,4,4,5,6],"event":[1,0,3,3,1,0,1,3,0,1,3,1],"target":1,"x":[[0,1],[1,2],[0,-1],[1,0],[1,-1],[1,1],[0,0],[0,1],[1,0],[1,2],[0,0],[0,-1]]}');
-- Gray K-sample tests by cause, unstratified rho=0. Use nonnegative times,
-- integer event codes (0 censored, 1..2147483647 for 1..64 causes), 2..64 groups.
-- Independent subjects enter at baseline. Singular/unstable results have null statistics and p-values.
SELECT ml_gray_test('{"time":[0,1,1,2,3,3,1,2,3,4],"event":[1,1,2,0,0,2,0,1,0,0],"group":["A","A","A","A","A","A","B","B","B","B"]}');
-- Harrell C and IJ standard error for independent, right-censored rows.
-- Higher scores indicate earlier events by default. Use direction=survival for longer survival.
-- Exact time ties. With no comparable pairs c_index and se are null.
SELECT ml_concordance('{"time":[1,1,1,2,2,3],"event":[1,1,0,1,0,0],"score":[3,3,2,1,1,2]}');
SELECT ml_cox_summary('{"time":[1,1,1,2,2,3,3,4,4,5,5,6],"event":[1,1,0,1,1,1,0,1,1,1,0,1],"x":[[0],[1],[0],[1],[1],[0],[1],[0],[0],[1],[0],[0]],"ties":"efron"}');
-- One Breslow fit plus PH tests and event-level diagnostics
SELECT ml_cox_zph('{"time":[1,1,2,2,3,3,4,4],"event":[1,1,1,0,1,1,1,0],"x":[[1],[0],[0],[1],[1],[0],[0],[1]]}');
SELECT ml_cox_summary('{"time":[1,1,1,1],"event":[1,1,1,0],"x":[[1],[1],[0],[0]]}');
```

These JSON reports fit each non-null input independently. They do not read or update named models. Align arrays by a common unique row key. Use 1 for events and 0 for censoring. Times must be nonnegative for KM and positive for Cox. Ties use exact equality.

* KM returns `curve` at every observed time with risk counts before removal, events, censored counts, survival, Greenwood SE and pointwise log-scale 95% limits. SE and limits are null at zero survival. `first_at_half` is the first crossing of 0.5 (within four machine epsilons), null if unreached. Run separately per stratum.
* Add `"lr_last":3` to `ml_cox_summary` to jointly test the last three numeric columns. The integer must be between one and the design width. `lr_test` returns `df`, `reduced_loglik`, `chisq` and the upper-tail `p`. The reduced model refits the leading columns on the same rows with the same tie method. Testing every column uses the zero-coefficient likelihood. Both fits must succeed. Without this option the report is unchanged.
* `ml_cox_summary` and `ml_cox_zph` use Newton steps. Set `"ties":"efron"` in either JSON request or in the final parameters object for `ml_cox_train`. Omitting `ties` selects `breslow`. The trainer accepts `lr`, `max_epochs` and `ties` and rejects malformed JSON and unknown keys. It uses gradient ascent with an iteration budget and can differ from the Newton fit. Efron discounts only tied deaths, keeping same-time censors at full weight. PH diagnostics use the average expected covariate across the tied steps for each death. `terms` gives one-based column, beta, model-based SE, unit HR, Wald 95% HR limits and two-sided p. Use 1–256 finite numeric predictors, fewer than observations, with no intercept. Singular or nonconverging fits raise errors. Scale predictors sensibly. No weights, time-varying covariates, baseline curve or exact conditional likelihood. See [Breslow checks](test/sql/survival.sql) and [Efron checks](test/sql/cox_efron.sql).

### Comparing survival curves (source build)

```sql
SELECT ml_logrank('{"time":[1,1,1,2],"event":[1,1,0,0],"group":["a","a","b","b"]}');
```

Pass aligned arrays of finite nonnegative times, 0/1 event indicators and nonblank string labels for 2–64 groups. Use the same unique ordering key for each array. The default `rho` of 0 gives the ordinary log-rank test. Set `rho` to 1 for the Peto–Peto test, weighted by pooled KM survival just before each event time. Exact ties share the risk set including same-time censors. No strata, delayed entry or case weights.

`groups` contains labels in lexical order, sample sizes and (possibly weighted) observed and expected events. `covariance` uses that order on both axes. `chisq`, `df` and `p` describe the overall asymptotic test. Every group must participate in an informative risk set. Undefined comparisons raise an error. For pairwise tests, subset to each pair before calling the function and adjust the resulting family of p-values separately. [Regression example](test/sql/logrank.sql).

## ARIMA Time Series (arima)

ARIMA(p,d,q) forecaster (MADlib `arima` counterpart), hand-rolled
conditional least squares — pure AR (q=0) uses a closed-form normal-equation
solve (exact, no tuning); ARMA with q>0 uses gradient descent with
central-difference gradients. `predict` takes a one-element feature array
`[h]` and returns the h-step-ahead forecast (future residuals = 0,
differencing reversed exactly).

```sql
SELECT ml_train_model('m', 'arima', '[5,9,12.2,14.76,16.808,18.446]',
    '[[0],[0],[0],[0],[0],[0]]',   -- features are placeholder (unused)
    '{"p": 1, "d": 0, "q": 0}');

SELECT ml_predict_batch_value('m', '[[1]]');
-- one-step forecast, e.g. 19.757 (matches y_t = 5 + 0.8·y_{t-1} exactly)
```

Hyperparameters: `p`/`d`/`q` (AR order / differencing / MA order, defaults
1/1/0), `lr` (default 0.05, ARMA only), `max_epochs` (default 1000, ARMA
only). Orders and iteration counts must be nonnegative integers. Use integer
horizons from 1 through 100000. Supply observations in chronological order.

For `q > 0`, the internal model retains the last `q` innovations computed
from the full differenced series at the final fitted coefficients. Retrain
older MA models because their binary state lacks these innovations. Use the
updated runtime for scoring. Models with `q = 0` keep their binary layout.
Recompute earlier forecasts for `q > 0` or `d > 2`.

## Robust Regression (robust)

Outlier-resistant linear regression (MADlib `robust` counterpart) via Huber
loss + iteratively reweighted least squares (IRLS) — starts from OLS, then
reweights by `w_i = 1` if `|r_i|/(1.4826·MAD) ≤ c` else `c·|r_i|/...`, and
iterates to convergence. Deterministic; same model format as
`linear_regression`.

```sql
SELECT ml_train_model('m', 'robust',
    '[0,3,6,9,12,15,18,21,24,27,1000,33,36,39,42,45,48,51,54,57]',  -- outlier at 1000
    '[[0],[1],[2],[3],[4],[5],[6],[7],[8],[9],[10],[11],[12],[13],[14],[15],[16],[17],[18],[19]]',
    '{"c": 1.345, "max_iters": 50}');

SELECT ml_predict_batch_value('m', '[[20]]');
-- 60.0 (OLS on the same data gives 116.2 — pulled by the outlier)
```

Hyperparameters: `c` (Huber cutoff, default 1.345), `max_iters` (default 50).

## Elastic Net Regression (elastic_net)

Ridge + lasso blend (`α·l1_ratio·‖β‖₁ + α·(1−l1_ratio)·‖β‖₂²`), trained by
cyclical coordinate descent with soft-thresholding (sklearn's algorithm).
`l1_ratio=0` reduces to ridge, `l1_ratio=1` to lasso. Coefficients are on the
raw-feature scale (features are centered internally).

```sql
SELECT ml_train_model('m', 'elastic_net', '[2,5,8,11,14,17,20,23,26,29]',
    '[[0],[1],[2],[3],[4],[5],[6],[7],[8],[9]]',
    '{"alpha": 0.0001, "l1_ratio": 0.5}');
SELECT ml_predict_batch_value('m', '[[10]]');  -- ~32
```

Hyperparameters: `alpha` (overall strength, default 1.0), `l1_ratio`
(L1 mixing, default 0.5), `max_iter` (default 1000).

## Support Vector Regression (svr)

ε-SVR with four kernels (linear/rbf/poly/sigmoid), solved by a
hand-written working-set SMO (libsvm-style pair selection with KKT
checking). Predictions are `Σ βᵢ·K(xᵢ, x) + b` over support vectors.

```sql
SELECT ml_train_model('m', 'svr',
    '[1,4,9,16,25,36,49,64,81,100]',
    '[[1],[2],[3],[4],[5],[6],[7],[8],[9],[10]]',
    '{"kernel": 1, "c": 100, "epsilon": 0.001, "gamma": 0.5}');
SELECT ml_predict_batch_value('m', '[[5.5]]');  -- ~30.25
```

Hyperparameters: `kernel` (0=linear, 1=rbf, 2=poly, 3=sigmoid; default
1), `c` (default 1.0), `epsilon` (tube width, default 0.1), `gamma`
(rbf/poly/sigmoid, default 1/n_features), `degree` (poly, default 3),
`coef0` (poly/sigmoid, default 0), `tol` (SMO tolerance, default 1e-3),
`max_iter` (default 2000). Dataset limit: ≤ 1000 rows (kernel matrix).

## Complete Pipeline Example

```sql
-- 1. Train with AutoML (compares linear, lasso, rf, knn, mlp)
SELECT * FROM ml_compare('house_exp', '[300000,450000,...]',
    '[[3,2,1500],[4,2,2200],...]', '[]', 'regression');

-- 2. Deploy best model
SELECT * FROM ml_deploy('house_exp', 'best_score');

-- 3. Batch predict on training data (auto-cached)
SELECT * FROM ml_predict_batch('house_exp', '@house_exp');

-- 4. Track data version
SELECT * FROM ml_snapshot('house_exp', 'houses_2025', 3, 500,
    'price', '["bedrooms","bathrooms","sqft"]',
    hash_training_data(features, targets));

-- 5. Register an external XGBoost model
SELECT * FROM ml_load_xgboost('xgb_model', '/path/to/model.json');

-- 6. Manual training with custom params
SELECT * FROM ml_train('custom_rf', 'random_forest',
    '[10,20,30,40]', '[[1,2],[3,4],[5,6],[7,8]]',
    '{"n_estimators":200,"max_depth":5}');

-- 7. Query model registry
SELECT * FROM ml_list_models;
```

## Features

- **Train in SQL** — no Python, no Jupyter, no external process
- **AutoML** — `ml_compare` trains all algorithms in parallel, returns comparison table
- **Version Management** — deploy/rollback with strategies (`best_score`, `most_recent`, `rollback`)
- **Batch Prediction** — JSON 2D arrays or `@model_name` cached data references
- **Data Lineage** — `ml_snapshot` records feature columns, sample counts, data hashes
- **Experiment Tracking** — DuckDB-native tables (`duckdb_ml.experiments`, `runs`, `metrics`, `params`)
- **Embeddings** — `ml_embed` (ONNX encoder → f32 LE BLOB, per-row, UPDATE-friendly) + `ml_similarity_value` (full-scan cosine Top-K with threshold, k cap 10000, skip/warning stats, cancellation flag)
- **Association Rules** — `ml_assoc_rules` (Apriori, market basket): support/confidence/lift, min_support + min_confidence filters, itemset-size cap, candidate/rule blowup guards, cancellation flag
- **Model Metrics & Validation** — `ml_metrics` (confusion matrix / PR / F1 / ROC AUC / MSE / MAE / R² with auto task detection) + `ml_cross_validate` (holdout MSE/R² for supported supervised regressors, deterministic folds)

## Association Rules (Apriori)

Market basket analysis over transaction data, matching MADlib's `assoc_rules`
semantics (support = itemset transactions / total, confidence = supp(A∪B)/supp(A),
lift = confidence / supp(B)).

```sql
SELECT ml_assoc_rules(
    (SELECT to_json(list({'tid': txn_id, 'items': items}))
     FROM (SELECT txn_id, list(item_id ORDER BY item_id) AS items
           FROM orders GROUP BY txn_id) t),
    0.05,   -- min_support (0, 1]
    0.6,    -- min_confidence (0, 1]
    4);     -- optional max_itemset_size (0 = unlimited)
```

Returns JSON: `{"rules":[{antecedent,consequent,support,confidence,lift}],
"frequent_itemsets":[{items,support}], "stats":{transactions,candidates,
rules,cancelled,truncated}}`. Unnest into a relation with `from_json`:

```sql
WITH r AS (
    SELECT from_json(ml_assoc_rules(
        (SELECT to_json(list({'tid': txn_id, 'items': items}))
         FROM (SELECT txn_id, list(item_id ORDER BY item_id) AS items
               FROM orders GROUP BY txn_id) t),
        0.05, 0.6),
        '{"rules": [{"antecedent": ["VARCHAR"], "consequent": ["VARCHAR"],
                     "support": "DOUBLE", "confidence": "DOUBLE",
                     "lift": "DOUBLE"}]}') AS parsed
)
SELECT unnest(parsed.rules) AS rule FROM r;
```

- Items accept string/number/bool scalars, deduplicated per transaction;
  `tid` is optional. NULL items skipped; object/array items error.
- Deterministic ordering: confidence desc → support desc → antecedent length asc.
- Defensive caps: 2M candidates / 1M rules per run (truncated flag, no OOM);
  global cancel flag for embedded callers (`set_assoc_cancel(true)`), checks
  every 4096 work units so small scans are never interrupted.

## Embedding & Similarity (AD-001)

Storage follows the Lap pattern: embeddings live in a plain `BLOB` column
(f32 little-endian packed, `4 × dim` bytes), no separate vector database.
Similarity retrieval is an explicit full-scan task — zero external components.

```sql
-- 1. Load an ONNX encoder model (CLIP, MiniLM, ...)
SELECT * FROM ml_load_onnx('clip', '/models/clip_text.onnx', 77);

-- 2. Embed a column into a BLOB column (per-row, works in UPDATE)
CREATE TABLE media_embeds AS
SELECT id, ml_embed('clip', token_ids) AS embeds FROM media;

-- 3. Similarity scan: query vector (JSON or hex) + candidates from a subquery
SELECT ml_similarity_value(
    '[0.1, 0.2, ...]',                       -- query embedding
    (SELECT to_json(list({'row_id': id, 'embeds': embeds})) FROM media_embeds),
    10,                                      -- k (default 10, cap 10000)
    0.3);                                    -- threshold (default 0.0)
```

Result JSON: `{"results":[{"row_id":1,"score":0.99},...],"scanned":N,
"skipped_null":a,"skipped_bad_len":b,"skipped_dim":c,"cancelled":false}`.

- Candidates accept struct form (`{"row_id":N,"embeds":...}`) or pair form
  (`[N, ...]`); embedding payloads accept DuckDB JSON binary strings
  (`to_json(blob)` output, e.g. `"\x00\x00\x80?"`), hex strings, or JSON vectors.
- Score = cosine similarity of L2-normalized vectors, clamped to [-1, 1].
- Rows with blob length % 4 != 0 are skipped and counted; dimension mismatches
  score 0.0 and are counted; NULL embeddings skipped. Empty table → empty result.
- Cancellation: embedded (rlib) callers can `set_similarity_cancel(true)` to
  abort a scan (returns partial top-k with `"cancelled": true`); at the SQL
  layer DuckDB's query interrupt terminates the statement.
- HNSW acceleration (hnsw_rs 0.3.4, MIT/Apache-2.0, pure Rust — evaluated
  2026-08) is deferred until a >500k-row benchmark shows full-scan is too slow.
- **Pure Rust XGBoost** — train GBDT ensembles, serialize to XGBoost-compatible JSON
- **External Models** — load ONNX and pre-trained XGBoost JSON files
- **35 algorithms** — linear, trees, boosting, neural, distance, bayesian, clustering, dim reduction
- **Mendelian Randomization** — ivw, mr-egger, weighted median, 2SLS, presso-style outlier screening, Steiger directionality (validated against R TwoSampleMR)

## Release notes

**v0.4.0**

- Score held-out rows in `ml_cross_validate`. Recompute regression CV metrics produced by v0.3.1 before using them to select models.
- Save supported models for scoring across sessions, including fitted preprocessing for mixed features. See the algorithm audit above for coverage.
- Inspect PCA projections, fit OLS and logistic summaries, and evaluate binary and multiclass predictions.
- Resample independent rows, tune on shared folds, explain predictions and compare paired scores. Grouped and time-ordered splits are not supported by `ml_resample`.

**v0.3.1** (2026-12-09)

- **feat(mvmr):** `ml_mvmr_ivw` and `ml_mvmr_strength` — multivariable MR
  mirroring the R `MVMR` package (intercept-free WLS of outcome associations
  on exposure associations; conditional F statistics for instrument strength).
  Validated bit-identical against R on shared two-exposure data.
- **fix:** MVMR review hardening — shared exposure-SE positivity validation
  (a zero/negative SE previously inflated the strength F silently), relative
  singularity threshold, ill-conditioned-design error instead of clamped SEs,
  `df = 1` inputs accepted to match R semantics.
- **tests:** 240 passing.

**v0.3.0** (2026-12-09)

- **feat(mendelian-randomization):** 8 new SQL functions — `ml_iv_2sls` (individual-level
  two-stage least squares with covariates and first-stage F), `ml_ivw` (inverse-variance
  weighted, fixed/random effects, Cochran Q + I²), `ml_mr_egger` (Bowden 2015 scaled
  parameterisation, intercept = directional pleiotropy test), `ml_weighted_median`
  (Bowden 2016, bootstrap SE), `ml_mr_presso` (Bonferroni-χ² outlier screen — marked
  `presso-approx` in output), `ml_cochran_q`, `ml_steiger` (directionality),
  `ml_radial_mr` (MAD-studentised 5σ outlier screen, order-independent, deterministic
  output indices).
  Validated bit-identical against R `TwoSampleMR` (IVW/Egger/weighted-median) on shared
  simulated summary data; 19 dedicated unit tests plus a calibration regression that
  discriminates a true 5σ screen from the half-normal-MAD variant (~3σ).
- **feat(graph):** `ml_leiden` — Leiden community detection (Traag/Waltman/van Eck 2019),
  pure Rust, registered and unit-tested (7 self-tests incl. delta-vs-full-recompute).
- **deps:** `statrs` 0.19 for distribution tails only (normal/t/χ² CDFs); no new heavy
  dependencies.
- **tests:** 231 passing (was 201 at v0.2.2).
- **review:** five rounds of dual-model adversarial review (glm-5.3 + deepseek-v4.1,
  cross-family swaps); all P0/P1 findings closed.

**v0.2.2** (2026-12-02)

- **fix(xgboost):** leaf values are read from `split_conditions` (post-shrinkage), not
  `base_weights`. Models trained with `learning_rate < 1.0` previously predicted at the
  wrong magnitude; loading the same JSON now returns the values XGBoost itself would.
- **fix(xgboost export):** our own trainer writes `base_weights` as the pre-shrinkage
  weight (`leaf / eta`) and `split_conditions` as the post-shrinkage value, so files we
  emit match XGBoost JSON semantics for external parsers while round-tripping through
  `ml_load_xgboost` unchanged.
- **test(loader):** negative test for a `tree_info` / `trees` length mismatch.
- **feat(onnx):** `ml_load_sentence` and `ml_embed_sentence` (tokenizer + encoder,
  behind the `onnx` feature); `embed_tokens` helper in the ONNX runtime module.
- **build:** local `TARGET_DUCKDB_VERSION` aligned with the CI channel (v1.5.4) that
  produces the published binaries.
- **docs:** algorithm count corrected to 34, test count to 201.

**v0.2.1** (2026-11-29)

- Restored table-function parameter signatures (six functions had regressed to
  zero-argument registration) and the `ml_deploy` result columns.

## Architecture

```mermaid
flowchart TD
    A[ml_train / ml_compare] --> B[Global ModelRegistry]
    B --> C[ml_predict / ml_predict_batch]
    A --> D[Dataset Cache]
    D --> C
    B --> E[ml_deploy / rollback]
    A --> F[ml_snapshot / ml_list_snapshots]
    G[ml_load_xgboost / ml_load_onnx] --> B
    B --> H[ml_embed → BLOB column]
    H --> I[ml_similarity_value: full-scan cosine Top-K]
    J[orders table] --> K[ml_assoc_rules: Apriori support/confidence/lift]
    L[features] --> M[ml_metrics: CM/PR/F1/ROC-AUC or MSE/R2]
    N[features + labels] --> O[ml_cross_validate: k-fold over train family]
```

All models live in a thread-safe global registry (LRU cache, 100 model limit).
Deployment state, snapshot metadata, and cached datasets are all in-memory
(DuckDB loadable extension constraint: no Connection in table functions).
Embeddings live in user tables (BLOB columns); similarity scans decode and
score in a streaming cursor with a cancellation flag.

## Build & Install

```bash
git clone git@github.com:alitrack/duckdb-ml.git
cd duckdb-ml
cargo build --release
```

Load in DuckDB:
```sql
LOAD '/path/to/libduckdb_ml.so';
SELECT duckdb_ml();
```

## Development

```bash
cargo test --lib     # 201 tests
cargo clippy -- -D warnings
cargo fmt
```

## License

MIT
