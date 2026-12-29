//! Named v2 artifacts keep preprocessing coupled to the model, outside the global cache.
pub(super) mod mixed;
use super::{Artifact, Payload, Res};
use crate::{model::ModelRegistry, train::table_fn::train_in_registry};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Training {
    columns: Vec<String>,
    rows: Vec<Vec<f64>>,
    #[serde(default)]
    target: Vec<serde_json::Value>,
    #[serde(default)]
    params: HashMap<String, f64>,
    #[serde(default)]
    standardize: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Batch {
    columns: Vec<String>,
    rows: Vec<Vec<f64>>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Named {
    version: u32,
    columns: Vec<String>,
    preprocessing: Transform,
    model: Payload,
}
#[derive(Serialize, Deserialize)]
#[serde(tag = "method", rename_all = "snake_case", deny_unknown_fields)]
enum Transform {
    Identity {},
    SampleZscore { mean: Vec<f64>, sd: Vec<f64> },
}

fn schema(columns: &[String]) -> Res<HashMap<&str, usize>> {
    if columns.is_empty() {
        return Err("empty feature schema".into());
    }
    let mut names = HashMap::new();
    for (i, name) in columns.iter().enumerate() {
        if name.trim().is_empty() {
            return Err("blank feature name".into());
        }
        if names.insert(name.as_str(), i).is_some() {
            return Err(format!("duplicate feature: {name}").into());
        }
    }
    Ok(names)
}
fn check_rows(rows: &[Vec<f64>], width: usize) -> Res<()> {
    if rows
        .iter()
        .any(|r| r.len() != width || r.iter().any(|v| !v.is_finite()))
    {
        return Err("feature width mismatch or non-finite value".into());
    }
    Ok(())
}
impl Transform {
    fn fit(rows: &[Vec<f64>], names: &[String]) -> Res<Self> {
        if rows.len() < 2 {
            return Err("standardization requires at least two rows".into());
        }
        let mut mean = vec![0.; names.len()];
        let mut sd = vec![0.; names.len()];
        for (i, row) in rows.iter().enumerate() {
            for (j, &v) in row.iter().enumerate() {
                let delta = v - mean[j];
                mean[j] += delta / (i + 1) as f64;
                sd[j] += delta * (v - mean[j]);
            }
        }
        for (i, s) in sd.iter_mut().enumerate() {
            *s = (*s / (rows.len() - 1) as f64).sqrt();
            if !s.is_finite() || *s <= 0.0 {
                return Err(format!("zero or invalid variance: {}", names[i]).into());
            }
        }
        Ok(Self::SampleZscore { mean, sd })
    }
    fn apply(&self, rows: &mut [Vec<f64>], width: usize) -> Res<()> {
        if let Self::SampleZscore { mean, sd } = self {
            if mean.len() != width
                || sd.len() != width
                || mean.iter().any(|x| !x.is_finite())
                || sd.iter().any(|x| !x.is_finite() || *x <= 0.)
            {
                return Err("invalid saved standardization".into());
            }
            for r in rows.iter_mut() {
                for j in 0..width {
                    r[j] = (r[j] - mean[j]) / sd[j];
                }
            }
        }
        check_rows(rows, width)
    }
}

pub(super) fn train_named(algo: &str, input: &str) -> Res<String> {
    Ok(serde_json::to_string(&fit(
        algo,
        serde_json::from_str(input)?,
    )?)?)
}

fn validate_params(algo: &str, params: &HashMap<String, f64>) -> Res<()> {
    let allowed: &[&str] = match algo {
        "decision_tree" | "tree_classifier" => {
            &["max_depth", "min_samples_leaf", "min_samples_split"]
        }
        "multilogistic" => &["lr", "max_epochs"],
        "xgboost_multiclass" => &["max_depth", "n_estimators", "learning_rate"],
        "random_forest" | "rf_classifier" | "rf_multiclass" => &[
            "max_depth",
            "min_samples_leaf",
            "min_samples_split",
            "n_estimators",
        ],
        "xgboost_binary" | "xgboost_regression" => {
            &["max_depth", "n_estimators", "learning_rate", "subsample"]
        }
        "pca" => &["k", "n_components"],
        "linear_regression" => &[],
        "ridge_regression" => &["lambda"],
        "polynomial_regression" => &["degree", "lambda"],
        "logistic_regression" => &["epochs", "lr"],
        "lasso_regression" => &["lambda", "tol", "max_iter"],
        "elastic_net" => &["alpha", "l1_ratio", "max_iter"],
        "robust" => &["c", "max_iters"],
        _ => return Err("unsupported named model".into()),
    };
    for (key, &v) in params {
        if !allowed.contains(&key.as_str()) {
            return Err(format!("unsupported parameter: {key}").into());
        }
        let valid = match key.as_str() {
            "degree" => v.fract() == 0. && (1.0..=32.0).contains(&v),
            "epochs" | "max_epochs" | "max_iter" | "max_iters" => {
                v.fract() == 0. && (1.0..=1_000_000.0).contains(&v)
            }
            "lambda" | "alpha" => v >= 0.,
            "l1_ratio" => (0.0..=1.0).contains(&v),
            _ => super::trees::valid_param(key, v),
        };
        if !valid {
            return Err(format!("invalid parameter: {key}").into());
        }
    }
    if algo == "ridge_regression" && !params.get("lambda").is_some_and(|v| *v > 0.) {
        return Err("ridge requires positive lambda".into());
    }
    Ok(())
}
fn fit(algo: &str, training: Training) -> Res<Named> {
    let Training {
        columns,
        mut rows,
        target,
        params,
        standardize,
    } = training;
    schema(&columns)?;
    check_rows(&rows, columns.len())?;
    validate_params(algo, &params)?;
    if algo == "pca" && !target.is_empty() {
        return Err("PCA takes no target".into());
    }
    if !matches!(
        algo,
        "multilogistic"
            | "rf_multiclass"
            | "xgboost_multiclass"
            | "logistic_regression"
            | "tree_classifier"
            | "rf_classifier"
            | "xgboost_binary"
    ) && target.iter().any(|v| !v.is_number())
    {
        return Err("numeric target required".into());
    }
    let preprocessing = if standardize {
        Transform::fit(&rows, &columns)?
    } else {
        Transform::Identity {}
    };
    preprocessing.apply(&mut rows, columns.len())?;
    if super::multi::supported(algo) {
        let classifier = super::multi::Classifier::fit(algo, &rows, &target, &params)?;
        return Ok(Named {
            version: 2,
            columns,
            preprocessing,
            model: Payload::Multiclass { classifier },
        });
    }
    let registry = ModelRegistry::new(1);
    train_in_registry(
        &registry,
        "named",
        algo,
        &serde_json::to_string(&target)?,
        &serde_json::to_string(&rows)?,
        &serde_json::to_string(&params)?,
    )?;
    let artifact = Artifact::capture_in(&registry, "named")?;
    artifact.validate()?;
    Ok(Named {
        version: 2,
        columns,
        preprocessing,
        model: artifact.model,
    })
}

pub(super) fn predict_named(json: &str, input: &str) -> Res<String> {
    predict(serde_json::from_str(json)?, serde_json::from_str(input)?)
}
fn predict(named: Named, batch: Batch) -> Res<String> {
    let Named {
        version,
        columns,
        preprocessing,
        model,
    } = named;
    if version != 2 {
        return Err("unsupported named model version".into());
    }

    let width = columns.len();
    schema(&columns)?;
    let names = schema(&batch.columns)?;
    let expected = match &model {
        Payload::Multiclass { classifier } => classifier.n_features,
        Payload::Trees { ensemble } => ensemble.n_features,
        Payload::Pca { projection } => projection.n_features(),
        Payload::Regression { n_features, .. } => *n_features,
    };
    if width != expected {
        return Err("saved feature count mismatch".into());
    }
    let order = columns
        .iter()
        .map(|c| {
            names
                .get(c.as_str())
                .copied()
                .ok_or_else(|| format!("missing feature: {c}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if names.len() != width {
        return Err("unexpected extra feature".into());
    }
    check_rows(&batch.rows, width)?;
    let mut rows: Vec<Vec<f64>> = batch
        .rows
        .iter()
        .map(|r| order.iter().map(|&j| r[j]).collect())
        .collect();
    preprocessing.apply(&mut rows, width)?;
    Artifact { version: 1, model }.score_rows(rows, false)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reorder_and_validate() {
        let a=train_named("linear_regression",r#"{"columns":["x","y"],"rows":[[1,2],[2,1],[3,3]],"target":[8,7,15],"standardize":true}"#).unwrap();
        let mut v: serde_json::Value = serde_json::from_str(&a).unwrap();
        assert_eq!(v["preprocessing"]["sd"], serde_json::json!([1., 1.]));
        let x = r#"{"columns":["y","x"],"rows":[[7,5]]}"#;
        let out: serde_json::Value = serde_json::from_str(&predict_named(&a, x).unwrap()).unwrap();
        assert!((out["predictions"][0].as_f64().unwrap() - 31.).abs() < 1e-10);
        for columns in ["x", "x,x", "x,z", "x,y,z", "x, "] {
            let input =
                serde_json::json!({"columns":columns.split(',').collect::<Vec<_>>(),"rows":[]});
            assert!(predict_named(&a, &input.to_string()).is_err());
        }
        v["preprocessing"]["sd"] = serde_json::json!([1., 0.]);
        assert!(predict_named(&v.to_string(), x).is_err());
    }
    #[test]
    fn no_constant_scaling() {
        assert!(train_named(
            "pca",
            r#"{"columns":["x"],"rows":[[1],[1]],"standardize":true}"#
        )
        .unwrap_err()
        .to_string()
        .contains("variance"));
    }
}
