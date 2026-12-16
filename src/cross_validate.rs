//! K-fold cross validation over the training pipeline (MADlib `validation`
//! counterpart).
//!
//! SQL surface:
//!
//! ```sql
//! SELECT ml_cross_validate(
//!     'linear_regression',           -- algorithm (see ml_train_model)
//!     '[[1.0,2.0],[2.0,3.0],...]',  -- features (n × d)
//!     '[3.0,5.0,...]',              -- targets
//!     '{"lambda": 0.1}',            -- hyperparameters (or NULL)
//!     5);                           -- folds (optional, default 5)
//! ```
//!
//! Deterministic sequential folds (fold f = indices with i % k == f), so the
//! same input always yields the same result. Returns JSON with per-fold and
//! mean held-out `mse` / `r2` for supported supervised regressors. Undefined
//! validation R² is null; other task families are rejected explicitly.

use std::error::Error;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, StringArray};
use arrow::datatypes::DataType;
use arrow::record_batch::RecordBatch;
use duckdb::vscalar::arrow::{ArrowFunctionSignature, VArrowScalar};
use serde_json::json;

use crate::model::Algorithm;
use crate::train;

/// `ml_cross_validate(algorithm, features_json, targets_json, params_json[, k])`
pub struct CrossValidateFn;

impl VArrowScalar for CrossValidateFn {
    type State = ();

    fn invoke(_state: &Self::State, input: RecordBatch) -> Result<ArrayRef, Box<dyn Error>> {
        let n = input.num_rows();
        let n_args = input.num_columns();
        if !(4..=5).contains(&n_args) {
            return Err(
                "ml_cross_validate requires 4..5 args: algorithm, features, targets, params[, k]"
                    .into(),
            );
        }

        let algo_col = col_str(&input, 0)?;
        let features_col = col_str(&input, 1)?;
        let targets_col = col_str(&input, 2)?;
        let params_col = col_str(&input, 3)?;

        let k_col = if n_args >= 5 {
            Some(col_str(&input, 4)?)
        } else {
            None
        };

        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            if algo_col.is_null(i) || features_col.is_null(i) || targets_col.is_null(i) {
                out.push(None);
                continue;
            }
            let k = match k_col {
                Some(c) if !c.is_null(i) => c.value(i).parse::<usize>().map_err(|_| {
                    format!("ml_cross_validate: row {i}: k must be an integer string")
                })?,
                _ => 5,
            };
            let params = if params_col.is_null(i) {
                "null"
            } else {
                params_col.value(i)
            };
            let json = cross_validate_from_json(
                algo_col.value(i),
                features_col.value(i),
                targets_col.value(i),
                params,
                k,
            )?;
            out.push(Some(json));
        }
        let arr = StringArray::from(out);
        Ok(Arc::new(arr))
    }

    fn signatures() -> Vec<ArrowFunctionSignature> {
        vec![
            ArrowFunctionSignature::exact(
                vec![
                    DataType::Utf8,
                    DataType::Utf8,
                    DataType::Utf8,
                    DataType::Utf8,
                    DataType::Utf8,
                ],
                DataType::Utf8,
            ),
            ArrowFunctionSignature::exact(
                vec![
                    DataType::Utf8,
                    DataType::Utf8,
                    DataType::Utf8,
                    DataType::Utf8,
                ],
                DataType::Utf8,
            ),
        ]
    }
}

/// Run k-fold cross validation; returns the JSON payload.
pub fn cross_validate_from_json(
    algorithm_str: &str,
    features_json: &str,
    targets_json: &str,
    params_json: &str,
    k: usize,
) -> Result<String, String> {
    let algorithm = Algorithm::parse_algorithm(algorithm_str)
        .ok_or_else(|| format!("ml_cross_validate: unknown algorithm '{algorithm_str}'"))?;

    if !matches!(
        algorithm,
        Algorithm::LinearRegression
            | Algorithm::RidgeRegression
            | Algorithm::ElasticNetRegression
            | Algorithm::RobustRegression
            | Algorithm::LassoRegression
            | Algorithm::PolynomialRegression
            | Algorithm::DecisionTreeRegressor
            | Algorithm::RandomForestRegressor
            | Algorithm::KNNRegressor
            | Algorithm::MlpRegressor
            | Algorithm::SVR
            | Algorithm::XGBoostRegression
    ) {
        return Err(format!(
            "ml_cross_validate: algorithm '{algorithm_str}' is not supported for regression CV"
        ));
    }

    let x: Vec<Vec<f64>> = serde_json::from_str(features_json)
        .map_err(|e| format!("ml_cross_validate: bad features JSON: {e}"))?;
    let y: Vec<f64> = serde_json::from_str(targets_json)
        .map_err(|e| format!("ml_cross_validate: bad targets JSON: {e}"))?;

    if x.is_empty() {
        return Err("ml_cross_validate: empty dataset".into());
    }
    if x.len() != y.len() {
        return Err(format!(
            "ml_cross_validate: length mismatch: {} features vs {} targets",
            x.len(),
            y.len()
        ));
    }
    let n_features = x[0].len();
    if n_features == 0 || x.iter().any(|row| row.len() != n_features) {
        return Err(
            "ml_cross_validate: features must have a nonzero, consistent column count".into(),
        );
    }
    if x.iter().flatten().chain(y.iter()).any(|v| !v.is_finite()) {
        return Err("ml_cross_validate: features and targets must be finite".into());
    }
    if k < 2 || k > x.len() {
        return Err(format!(
            "ml_cross_validate: k must be in [2, {}], got {k}",
            x.len()
        ));
    }

    let params: std::collections::HashMap<String, f64> =
        if params_json.is_empty() || params_json.trim() == "null" {
            Default::default()
        } else {
            serde_json::from_str(params_json)
                .map_err(|e| format!("ml_cross_validate: bad params JSON: {e}"))?
        };

    let n = x.len();
    let mut folds = Vec::with_capacity(k);
    let mut mean_mse = 0.0f64;
    let mut mean_r2 = 0.0f64;
    let mut r2_scored = 0usize;

    for f in 0..k {
        let mut train_x: Vec<Vec<f64>> = Vec::new();
        let mut train_y: Vec<f64> = Vec::new();
        let mut val_x: Vec<Vec<f64>> = Vec::new();
        let mut val_y: Vec<f64> = Vec::new();
        for i in 0..n {
            if i % k == f {
                val_x.push(x[i].clone());
                val_y.push(y[i]);
            } else {
                train_x.push(x[i].clone());
                train_y.push(y[i]);
            }
        }
        let result = train::train(algorithm, &train_x, &train_y, &params)
            .map_err(|e| format!("ml_cross_validate: fold {f} training failed: {e}"))?;

        let model = model_from_training_result(algorithm, result, n_features, &params)
            .map_err(|e| format!("ml_cross_validate: fold {f} model construction failed: {e}"))?;
        let predictions: Vec<f64> = val_x
            .iter()
            .map(|row| {
                model
                    .predict(row)
                    .map_err(|e| format!("ml_cross_validate: fold {f} prediction failed: {e}"))
            })
            .collect::<Result<_, _>>()?;
        let (fold_mse, fold_r2) = score_holdout(&val_y, &predictions)
            .map_err(|e| format!("ml_cross_validate: fold {f} scoring failed: {e}"))?;
        // Incremental means avoid overflowing a sum of otherwise finite scores.
        mean_mse += (fold_mse - mean_mse) / (f + 1) as f64;
        if let Some(r2) = fold_r2 {
            r2_scored += 1;
            mean_r2 += (r2 - mean_r2) / r2_scored as f64;
        }
        folds.push(json!({
            "fold": f,
            "samples": val_x.len(),
            "mse": fold_mse,
            "r2": fold_r2,
        }));
    }

    let mean_r2 = (r2_scored > 0).then_some(mean_r2);

    Ok(json!({
        "algorithm": algorithm.to_string(),
        "k": k,
        "folds": folds,
        "mean_mse": mean_mse,
        "mean_r2": mean_r2,
    })
    .to_string())
}

fn model_from_training_result(
    algorithm: Algorithm,
    result: crate::train::TrainingResult,
    n_features: usize,
    params: &std::collections::HashMap<String, f64>,
) -> Result<Arc<dyn crate::model::MlModel>, Box<dyn Error>> {
    if let Some(ref blob) = result.model_blob {
        return crate::train::table_fn::register_from_blob(
            algorithm,
            n_features,
            result.num_samples,
            params,
            blob,
        );
    }
    use crate::model::{lasso::LassoModel, linear::LinearModel, poly::PolyModel, MlModel};
    let model: Arc<dyn MlModel> = match algorithm {
        Algorithm::PolynomialRegression => Arc::new(PolyModel::new(
            result.coefficients,
            params.get("degree").copied().unwrap_or(2.0) as usize,
            result.num_samples,
            result.r_squared,
            result.mse,
            params.get("lambda").copied().unwrap_or(0.0),
        )),
        Algorithm::LassoRegression => Arc::new(LassoModel::new(
            result.coefficients,
            result.num_samples,
            result.r_squared,
            result.mse,
            params.get("lambda").copied().unwrap_or(0.1),
        )),
        Algorithm::LinearRegression
        | Algorithm::RidgeRegression
        | Algorithm::RobustRegression
        | Algorithm::ElasticNetRegression => {
            let mut model = LinearModel::new(
                result.coefficients,
                result.num_samples,
                result.r_squared,
                result.mse,
                params.get("lambda").copied().unwrap_or(0.0),
            );
            model.metadata.algorithm = algorithm;
            Arc::new(model)
        }
        _ => return Err(format!("missing fitted model state for {algorithm}").into()),
    };
    Ok(model)
}

fn score_holdout(actual: &[f64], predicted: &[f64]) -> Result<(f64, Option<f64>), String> {
    if actual.is_empty() || actual.len() != predicted.len() {
        return Err("validation targets and predictions must have equal nonzero lengths".into());
    }
    if actual
        .iter()
        .chain(predicted.iter())
        .any(|v| !v.is_finite())
    {
        return Err("non-finite validation target or prediction".into());
    }
    // Center before averaging: a repeated value such as 0.1 must have exactly
    // zero target variance despite rounding in sum(y) / n.
    let origin = actual[0];
    let mean_offset = actual.iter().map(|y| y - origin).sum::<f64>() / actual.len() as f64;
    let residual_ss = actual
        .iter()
        .zip(predicted)
        .map(|(y, p)| (y - p).powi(2))
        .sum::<f64>();
    let total_ss = actual
        .iter()
        .map(|y| ((y - origin) - mean_offset).powi(2))
        .sum::<f64>();
    let mse = residual_ss / actual.len() as f64;
    if !mean_offset.is_finite() || !mse.is_finite() || !total_ss.is_finite() {
        return Err("non-finite validation metric (numeric overflow)".into());
    }
    let r2 = if actual.len() < 2 || total_ss == 0.0 {
        None
    } else {
        let value = 1.0 - residual_ss / total_ss;
        if !value.is_finite() {
            return Err("non-finite validation R2 (numeric overflow)".into());
        }
        Some(value)
    };
    Ok((mse, r2))
}

fn col_str(input: &RecordBatch, idx: usize) -> Result<&StringArray, Box<dyn Error>> {
    input
        .column(idx)
        .as_any()
        .downcast_ref::<StringArray>()
        .ok_or_else(|| format!("ml_cross_validate: arg {idx} is not VARCHAR").into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    #[test]
    fn cv_holdout_not_training_score() {
        let x: Vec<Vec<f64>> = (0..8).map(|i| vec![i as f64]).collect();
        let y: Vec<f64> = (0..8).map(|i| (i % 2 * 20) as f64).collect();
        let out: Value = serde_json::from_str(
            &cross_validate_from_json(
                "linear_regression",
                &serde_json::to_string(&x).unwrap(),
                &serde_json::to_string(&y).unwrap(),
                "{}",
                2,
            )
            .unwrap(),
        )
        .unwrap();
        for fold in out["folds"].as_array().unwrap() {
            assert!((fold["mse"].as_f64().unwrap() - 400.0).abs() < 1e-9);
            assert!(fold["r2"].is_null());
        }
        assert!((out["mean_mse"].as_f64().unwrap() - 400.0).abs() < 1e-9);
        assert!(out["mean_r2"].is_null());
    }

    #[test]
    fn cv_rejects_non_regression_tasks() {
        for algo in ["logistic_regression", "kmeans", "arima", "cox", "pca"] {
            let error = cross_validate_from_json(algo, "[[0],[1],[2],[3]]", "[0,1,0,1]", "{}", 2)
                .unwrap_err();
            assert!(error.contains("not supported"), "{algo}: {error}");
        }
    }

    #[test]
    fn cv_rejects_invalid_feature_shapes() {
        assert!(cross_validate_from_json(
            "linear_regression",
            "[[0],[1,2],[2],[3]]",
            "[0,1,2,3]",
            "{}",
            2
        )
        .is_err());
        assert!(cross_validate_from_json(
            "linear_regression",
            "[[],[],[],[]]",
            "[0,1,2,3]",
            "{}",
            2
        )
        .is_err());
    }

    fn invoke_for_folds(ks: Vec<Option<&str>>) -> Result<ArrayRef, Box<dyn Error>> {
        let n = ks.len();
        let input = RecordBatch::try_from_iter(vec![
            (
                "algorithm",
                Arc::new(StringArray::from(vec!["linear_regression"; n])) as ArrayRef,
            ),
            (
                "features",
                Arc::new(StringArray::from(vec![
                    "[[0],[1],[2],[3],[4],[5],[6],[7]]";
                    n
                ])) as ArrayRef,
            ),
            (
                "targets",
                Arc::new(StringArray::from(vec!["[0,20,0,20,0,20,0,20]"; n])) as ArrayRef,
            ),
            (
                "params",
                Arc::new(StringArray::from(vec!["{}"; n])) as ArrayRef,
            ),
            ("k", Arc::new(StringArray::from(ks)) as ArrayRef),
        ])?;
        CrossValidateFn::invoke(&(), input)
    }

    #[test]
    fn cv_each_row_uses_its_own_folds() {
        let out = invoke_for_folds(vec![Some("2"), Some("3"), None]).unwrap();
        let out = out.as_any().downcast_ref::<StringArray>().unwrap();
        for (i, k) in [2, 3, 5].into_iter().enumerate() {
            let row: Value = serde_json::from_str(out.value(i)).unwrap();
            assert_eq!(row["k"], k);
        }
    }

    #[test]
    fn cv_empty_arrow_batch() {
        assert_eq!(invoke_for_folds(vec![]).unwrap().len(), 0);
    }

    #[test]
    fn cv_invalid_fold_strings_are_rejected() {
        for k in [
            "abc",
            "2.5",
            "NaN",
            "-2",
            "",
            "9999999999999999999999999999",
        ] {
            assert!(invoke_for_folds(vec![Some(k)]).is_err(), "{k}");
        }
    }

    #[test]
    fn cv_score_undefined_and_tiny_variance() {
        assert!(score_holdout(&[0.1, 0.1, 0.1], &[0.0, 0.0, 0.0])
            .unwrap()
            .1
            .is_none());
        assert!(score_holdout(&[1.0], &[0.0]).unwrap().1.is_none());
        assert_eq!(
            score_holdout(&[1e-20, 2e-20], &[1e-20, 2e-20]).unwrap().1,
            Some(1.0)
        );
        assert!(score_holdout(&[], &[]).is_err());
        assert!(score_holdout(&[1.0], &[]).is_err());
        assert!(score_holdout(&[1.0], &[f64::NAN]).is_err());
        assert!(score_holdout(&[1.0], &[f64::INFINITY]).is_err());
        assert!(score_holdout(&[1e308], &[-1e308]).is_err());
    }

    #[test]
    fn cv_tree_uses_holdout() {
        let out: Value = serde_json::from_str(
            &cross_validate_from_json(
                "decision_tree",
                "[[0],[1],[2],[3],[4],[5],[6],[7]]",
                "[0,20,0,20,0,20,0,20]",
                "{}",
                2,
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(out["mean_mse"], 400.0);
        assert!(out["mean_r2"].is_null());
    }

    #[test]
    fn cv_regression_folds() {
        // y = 2x + 1, noiseless: every fold should be perfectly predictable.
        let x: Vec<Vec<f64>> = (0..10).map(|i| vec![i as f64]).collect();
        let y: Vec<f64> = (0..10).map(|i| 2.0 * i as f64 + 1.0).collect();
        let out: Value = serde_json::from_str(
            &cross_validate_from_json(
                "linear_regression",
                &serde_json::to_string(&x).unwrap(),
                &serde_json::to_string(&y).unwrap(),
                "null",
                5,
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(out["algorithm"], "linear_regression");
        assert_eq!(out["k"], 5);
        assert_eq!(out["folds"].as_array().unwrap().len(), 5);
        assert!(out["mean_mse"].as_f64().unwrap() < 1e-9);
        assert!((out["mean_r2"].as_f64().unwrap() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn cv_k_fold_partition_exhausts() {
        let x: Vec<Vec<f64>> = (0..8).map(|i| vec![i as f64]).collect();
        let y: Vec<f64> = (0..8).map(|i| i as f64).collect();
        let out: Value = serde_json::from_str(
            &cross_validate_from_json(
                "linear_regression",
                &serde_json::to_string(&x).unwrap(),
                &serde_json::to_string(&y).unwrap(),
                "{}",
                4,
            )
            .unwrap(),
        )
        .unwrap();
        let samples: Vec<usize> = out["folds"]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| f["samples"].as_u64().unwrap() as usize)
            .collect();
        assert_eq!(samples.iter().sum::<usize>(), 8);
        assert_eq!(samples, vec![2, 2, 2, 2]);
    }

    #[test]
    fn cv_errors() {
        assert!(cross_validate_from_json("bogus", "[[1.0]]", "[1.0]", "null", 2).is_err());
        assert!(
            cross_validate_from_json("linear_regression", "[[1.0]]", "[1.0,2.0]", "null", 2)
                .is_err()
        );
        assert!(
            cross_validate_from_json("linear_regression", "[[1.0]]", "[1.0]", "null", 1).is_err()
        );
        assert!(cross_validate_from_json("linear_regression", "[]", "[]", "null", 2).is_err());
        assert!(
            cross_validate_from_json("linear_regression", "[[1.0]]", "[1.0]", "{bad", 2).is_err()
        );
    }

    #[test]
    fn cv_deterministic() {
        let x: Vec<Vec<f64>> = (0..10).map(|i| vec![i as f64]).collect();
        let y: Vec<f64> = (0..10).map(|i| (i as f64).sin()).collect();
        let a = cross_validate_from_json(
            "linear_regression",
            &serde_json::to_string(&x).unwrap(),
            &serde_json::to_string(&y).unwrap(),
            "null",
            3,
        )
        .unwrap();
        let b = cross_validate_from_json(
            "linear_regression",
            &serde_json::to_string(&x).unwrap(),
            &serde_json::to_string(&y).unwrap(),
            "null",
            3,
        )
        .unwrap();
        assert_eq!(a, b);
    }
}
