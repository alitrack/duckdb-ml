//! ml_train table function — end-to-end: SQL data → train model → store → register → predict
//!
//! SQL: SELECT * FROM ml_train('name', 'algo', 'target_json', 'features_json', 'params_json')
//!
//! Parameters (all VARCHAR):
//!   0: model_name
//!   1: algorithm
//!   2: target  — JSON array of f64, e.g. "[10.0, 20.0, 30.0]"
//!   3: features — JSON array of arrays, e.g. "[[1.0,2.0],[3.0,4.0],[5.0,6.0]]"
//!   4: params_json (optional) — JSON object, e.g. '{"lr": 0.01}'

use crate::model::{global_registry, Algorithm};
use duckdb::{
    core::{DataChunkHandle, LogicalTypeHandle, LogicalTypeId},
    vtab::{arrow::record_batch_to_duckdb_data_chunk, BindInfo, InitInfo, TableFunctionInfo, VTab},
    Result,
};
use std::collections::HashMap;
use std::error::Error;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[repr(C)]
pub struct TInitData {
    done: AtomicBool,
}

#[repr(C)]
pub struct TBindData {
    model_name: String,
    algorithm: String,
    r_squared: Option<f64>,
    mse: Option<f64>,
    n_samples: usize,
    n_features: usize,
}

pub struct TrainFn;

impl VTab for TrainFn {
    type BindData = TBindData;
    type InitData = TInitData;

    fn bind(bind: &BindInfo) -> Result<Self::BindData, Box<dyn Error>> {
        let n_params = bind.get_parameter_count();
        if n_params < 4 {
            return Err("ml_train requires: model_name, algorithm, target_json, features_json [, params_json]".into());
        }

        let model_name: String = bind.get_parameter(0).to_string();
        let algorithm_str: String = bind.get_parameter(1).to_string();
        let target_json: String = bind.get_parameter(2).to_string();
        let features_json: String = bind.get_parameter(3).to_string();
        let params_json: String = if n_params >= 5 {
            bind.get_parameter(4).to_string()
        } else {
            "{}".into()
        };

        let (model_name, algorithm_str, r_squared, mse, n_samples, n_feat) = train_and_register(
            &model_name,
            &algorithm_str,
            &target_json,
            &features_json,
            &params_json,
        )?;

        bind.add_result_column(
            "model_name",
            LogicalTypeHandle::from(LogicalTypeId::Varchar),
        );
        bind.add_result_column("algorithm", LogicalTypeHandle::from(LogicalTypeId::Varchar));
        bind.add_result_column("r_squared", LogicalTypeHandle::from(LogicalTypeId::Double));
        bind.add_result_column("mse", LogicalTypeHandle::from(LogicalTypeId::Double));
        bind.add_result_column("n_samples", LogicalTypeHandle::from(LogicalTypeId::Integer));
        bind.add_result_column(
            "n_features",
            LogicalTypeHandle::from(LogicalTypeId::Integer),
        );

        Ok(TBindData {
            model_name,
            algorithm: algorithm_str,
            r_squared,
            mse,
            n_samples,
            n_features: n_feat,
        })
    }

    fn init(_: &InitInfo) -> Result<Self::InitData, Box<dyn Error>> {
        Ok(TInitData {
            done: AtomicBool::new(false),
        })
    }

    fn func(
        func: &TableFunctionInfo<Self>,
        output: &mut DataChunkHandle,
    ) -> Result<(), Box<dyn Error>> {
        let init = func.get_init_data();
        if init.done.load(Ordering::Relaxed) {
            output.set_len(0);
            return Ok(());
        }
        let bind = func.get_bind_data();

        use arrow::array::{Float64Array, Int32Array, StringArray};
        use arrow::datatypes::{DataType, Field, Schema};
        use arrow::record_batch::RecordBatch;

        let schema = Arc::new(Schema::new(vec![
            Field::new("model_name", DataType::Utf8, false),
            Field::new("algorithm", DataType::Utf8, false),
            Field::new("r_squared", DataType::Float64, true),
            Field::new("mse", DataType::Float64, true),
            Field::new("n_samples", DataType::Int32, false),
            Field::new("n_features", DataType::Int32, false),
        ]));

        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(vec![bind.model_name.as_str()])),
                Arc::new(StringArray::from(vec![bind.algorithm.as_str()])),
                Arc::new(Float64Array::from(vec![bind.r_squared])),
                Arc::new(Float64Array::from(vec![bind.mse])),
                Arc::new(Int32Array::from(vec![Some(bind.n_samples as i32)])),
                Arc::new(Int32Array::from(vec![Some(bind.n_features as i32)])),
            ],
        )?;
        record_batch_to_duckdb_data_chunk(&batch, output)?;
        init.done.store(true, Ordering::Relaxed);
        Ok(())
    }

    fn parameters() -> Option<Vec<LogicalTypeHandle>> {
        Some(vec![
            LogicalTypeHandle::from(LogicalTypeId::Varchar),
            LogicalTypeHandle::from(LogicalTypeId::Varchar),
            LogicalTypeHandle::from(LogicalTypeId::Varchar),
            LogicalTypeHandle::from(LogicalTypeId::Varchar),
            LogicalTypeHandle::from(LogicalTypeId::Varchar),
        ])
    }
}

pub type RegistrationResult =
    Result<(String, String, Option<f64>, Option<f64>, usize, usize), Box<dyn Error>>;

/// Shared training pipeline used by both the ml_train table function and the
/// ml_train_model scalar function (DuckFlow pipeline SQL).
/// Returns (model_name, algorithm, r_squared, mse, n_samples, n_features).
pub fn train_and_register(
    model_name: &str,
    algorithm_str: &str,
    target_json: &str,
    features_json: &str,
    params_json: &str,
) -> RegistrationResult {
    train_in_registry(
        global_registry(),
        model_name,
        algorithm_str,
        target_json,
        features_json,
        params_json,
    )
}

pub(crate) fn train_in_registry(
    registry: &crate::model::ModelRegistry,
    model_name: &str,
    algorithm_str: &str,
    target_json: &str,
    features_json: &str,
    params_json: &str,
) -> RegistrationResult {
    use crate::train;

    let algorithm = Algorithm::parse_algorithm(algorithm_str).ok_or_else(|| {
        format!("Unknown algorithm: '{algorithm_str}'. Available: linear_regression, ridge_regression, logistic_regression, decision_tree, random_forest, kmeans, knn_regressor, knn_classifier, naive_bayes, pca, lda, polynomial_regression, fuzzy_cmeans, adaboost")
    })?;

    let mut label_map = None;
    let y: Vec<f64> = match serde_json::from_str::<Vec<f64>>(target_json) {
        Ok(v) => v,
        Err(_) => {
            // String class labels → ordinal encoding, mapping stored on the model
            // so predictions can be decoded back to the original labels.
            let labels: Vec<String> = serde_json::from_str(target_json)
                .map_err(|e| format!("Invalid target JSON (numeric or string array): {e}"))?;
            if labels.is_empty() {
                return Err("Training data is empty".into());
            }
            let mut unique = labels.clone();
            unique.sort();
            unique.dedup();
            label_map = Some(unique.clone());
            labels
                .iter()
                .map(|l| unique.iter().position(|u| u == l).unwrap() as f64)
                .collect()
        }
    };
    // Unsupervised algorithms (kmeans, fuzzy_cmeans, dbscan, agglomerative,
    // pca) do not use a target vector — an empty target is valid for them.
    let unsupervised = matches!(
        algorithm,
        Algorithm::KMeans
            | Algorithm::FuzzyCMeans
            | Algorithm::DBSCAN
            | Algorithm::Agglomerative
            | Algorithm::PCA
    );

    let x: Vec<Vec<f64>> =
        serde_json::from_str(features_json).map_err(|e| format!("Invalid features JSON: {e}"))?;

    if x.is_empty() {
        return Err("Training data is empty".into());
    }
    if !unsupervised && y.is_empty() {
        return Err("Training data is empty".into());
    }
    if !unsupervised && x.len() != y.len() {
        return Err(format!(
            "Sample count mismatch: {} features rows vs {} target values",
            x.len(),
            y.len()
        )
        .into());
    }
    let n_features = x[0].len();
    if !x.iter().all(|row| row.len() == n_features) {
        return Err("Features rows have inconsistent column counts".into());
    }

    let params: HashMap<String, f64> = if params_json.trim().is_empty() || params_json == "{}" {
        HashMap::new()
    } else {
        serde_json::from_str(params_json).map_err(|e| format!("Invalid params JSON: {e}"))?
    };

    let n_samples = x.len();
    let n_feat = n_features;
    if n_features == 0
        && matches!(
            algorithm,
            Algorithm::DecisionTreeClassifier
                | Algorithm::RandomForestClassifier
                | Algorithm::DecisionTreeRegressor
                | Algorithm::RandomForestRegressor
                | Algorithm::XGBoostBinary
                | Algorithm::XGBoostRegression
        )
    {
        return Err("tree training requires features".into());
    }
    if algorithm == Algorithm::LogisticRegression
        && (!y.contains(&0.0) || !y.contains(&1.0) || y.iter().any(|&v| v != 0.0 && v != 1.0))
    {
        return Err(
            "binary logistic regression requires both 0 and 1 or two string classes".into(),
        );
    }
    let binary = y.contains(&0.) && y.contains(&1.) && y.iter().all(|v| *v == 0. || *v == 1.);
    if (algorithm == Algorithm::DecisionTreeClassifier
        || (algorithm == Algorithm::XGBoostBinary
            && !params.get("num_class").is_some_and(|v| *v >= 3.)))
        && !binary
    {
        return Err("binary tree needs both 0 and 1 or two string classes".into());
    }
    if algorithm == Algorithm::DecisionTreeClassifier
        && params.iter().any(|(k, v)| {
            !crate::portable::trees::valid_param(k, *v)
                || !matches!(
                    k.as_str(),
                    "max_depth" | "min_samples_split" | "min_samples_leaf"
                )
        })
    {
        return Err("invalid tree parameter".into());
    }
    let result = train::train(algorithm, &x, &y, &params)?;

    if let Some(ref blob) = result.model_blob {
        let registered: Arc<dyn crate::model::MlModel> =
            if algorithm == Algorithm::RandomForestClassifier && binary {
                use crate::model::{tree::ForestClassifierModel, MlModel};
                let mut forest = ForestClassifierModel::deserialize(blob)?;
                forest.metadata.hyperparameters_json =
                serde_json::json!({"binary_votes":true,"n_estimators":forest.forest.trees.len()})
                    .to_string();
                Arc::new(forest)
            } else {
                register_from_blob(algorithm, n_feat, n_samples, &params, blob)?
            };
        registry.insert_labeled(model_name.to_string(), registered, label_map);
    } else {
        use crate::model::{
            fcm::FcmModel, lasso::LassoModel, linear::LinearModel, logistic::LogisticModel,
            poly::PolyModel,
        };
        let lambda = params.get("lambda").copied().unwrap_or(0.0);
        let model: Arc<dyn crate::model::MlModel> = match algorithm {
            Algorithm::LinearRegression | Algorithm::RidgeRegression => Arc::new(LinearModel::new(
                result.coefficients,
                n_samples,
                result.r_squared,
                result.mse,
                lambda,
            )),
            Algorithm::PolynomialRegression => {
                let degree = params.get("degree").copied().unwrap_or(2.0) as usize;
                Arc::new(PolyModel::new(
                    result.coefficients,
                    degree,
                    n_samples,
                    result.r_squared,
                    result.mse,
                    lambda,
                ))
            }
            Algorithm::FuzzyCMeans => {
                let k = params.get("k").copied().unwrap_or(3.0) as usize;
                let m = params.get("fuzziness").copied().unwrap_or(2.0);
                let max_iters = params.get("max_iters").copied().unwrap_or(100.0) as usize;
                // coefficients = flattened k × n_features centroids
                let nf = if n_samples > 0 && result.coefficients.len() >= k {
                    result.coefficients.len() / k
                } else {
                    0
                };
                let mut centroids = Vec::with_capacity(k);
                for j in 0..k {
                    let start = j * nf;
                    centroids.push(result.coefficients[start..start + nf].to_vec());
                }
                Arc::new(FcmModel::new(centroids, nf, n_samples, k, m, max_iters))
            }
            Algorithm::RobustRegression => {
                let mut m = LinearModel::new(
                    result.coefficients,
                    n_samples,
                    result.r_squared,
                    result.mse,
                    0.0,
                );
                m.metadata.algorithm = Algorithm::RobustRegression;
                m.metadata.hyperparameters_json = serde_json::json!({
                    "c": params.get("c").copied().unwrap_or(1.345),
                    "method": "huber-irls"
                })
                .to_string();
                Arc::new(m)
            }
            Algorithm::ElasticNetRegression => {
                let mut m = LinearModel::new(
                    result.coefficients,
                    n_samples,
                    result.r_squared,
                    result.mse,
                    0.0,
                );
                m.metadata.algorithm = Algorithm::ElasticNetRegression;
                m.metadata.hyperparameters_json = serde_json::json!({
                    "alpha": params.get("alpha").copied().unwrap_or(1.0),
                    "l1_ratio": params.get("l1_ratio").copied().unwrap_or(0.5)
                })
                .to_string();
                Arc::new(m)
            }
            Algorithm::LogisticRegression => Arc::new(LogisticModel::new(
                result.coefficients,
                n_samples,
                result.r_squared,
            )),
            Algorithm::LassoRegression => {
                let l = params.get("lambda").copied().unwrap_or(0.1);
                Arc::new(LassoModel::new(
                    result.coefficients,
                    n_samples,
                    result.r_squared,
                    result.mse,
                    l,
                ))
            }
            _ => {
                return Err("Linear training result for non-linear algorithm".into());
            }
        };
        registry.insert_labeled(model_name.to_string(), model, label_map);
    }

    registry.cache_dataset(model_name, x);

    Ok((
        model_name.to_string(),
        algorithm_str.to_string(),
        result.r_squared,
        result.mse,
        n_samples,
        n_feat,
    ))
}

/// Train a Cox proportional hazards model with separate time/event arrays and
/// register it under `model_name`. Returns the model name on success.
pub fn cox_train_and_register(
    model_name: &str,
    time_json: &str,
    event_json: &str,
    features_json: &str,
    params_json: &str,
) -> Result<String, Box<dyn Error>> {
    use crate::model::cox::CoxMlModel;
    use crate::train::cox;

    let x: Vec<Vec<f64>> =
        serde_json::from_str(features_json).map_err(|e| format!("Invalid features JSON: {e}"))?;
    let time: Vec<f64> =
        serde_json::from_str(time_json).map_err(|e| format!("Invalid time JSON: {e}"))?;
    let event: Vec<f64> =
        serde_json::from_str(event_json).map_err(|e| format!("Invalid event JSON: {e}"))?;
    if x.is_empty() || time.is_empty() {
        return Err("Training data is empty".into());
    }
    #[derive(Default, serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Params {
        lr: Option<f64>,
        max_epochs: Option<f64>,
        #[serde(default)]
        ties: cox::Ties,
    }
    let params: Params = if params_json.trim().is_empty() {
        Params::default()
    } else {
        serde_json::from_str(params_json)?
    };
    let lr = params.lr.unwrap_or(0.05);
    let max_epochs = params.max_epochs.unwrap_or(2000.) as usize;
    let m = cox::train_with_ties(&x, &time, &event, lr, max_epochs, params.ties)
        .map_err(|e| -> Box<dyn Error> { format!("cox: {e}").into() })?;
    global_registry().insert(model_name.to_string(), Arc::new(CoxMlModel::new(m)));
    Ok(model_name.to_string())
}

/// Train a Kaplan-Meier survival model (feature-less) and register it.
/// `predict()` returns the median survival time; the full curve is available
/// via metadata (curve_points) and the serialized model.
pub fn km_train_and_register(
    model_name: &str,
    time_json: &str,
    event_json: &str,
) -> Result<String, Box<dyn Error>> {
    use crate::model::km::KmMlModel;
    use crate::train::km;

    let time: Vec<f64> =
        serde_json::from_str(time_json).map_err(|e| format!("Invalid time JSON: {e}"))?;
    let event: Vec<f64> =
        serde_json::from_str(event_json).map_err(|e| format!("Invalid event JSON: {e}"))?;
    if time.is_empty() {
        return Err("Training data is empty".into());
    }
    km::validate(&time, &event)?;
    let result = km::train(&time, &event);
    global_registry().insert(model_name.to_string(), Arc::new(KmMlModel::new(&result)));
    Ok(model_name.to_string())
}

/// Deserialize a blob into an MlModel and return as Arc
/// Restore a fitted model without registering it or caching training data.
/// Shared with cross-validation, whose fold models must stay local.
pub(crate) fn register_from_blob(
    algorithm: Algorithm,
    _n_features: usize,
    n_samples: usize,
    _params: &HashMap<String, f64>,
    blob: &[u8],
) -> Result<Arc<dyn crate::model::MlModel>, Box<dyn Error>> {
    use crate::model::{
        adaboost::AdaBoostModel,
        agglomerative::AgglomerativeModel,
        arima::ArimaMlModel,
        cox::CoxMlModel,
        dbscan::DbscanModel,
        km::KmMlModel,
        kmeans::KMeansModel,
        knn::KnnMlModel,
        lda::LdaMlModel,
        linear::LinearModel,
        logistic::LogisticModel,
        multilogistic::MultilogisticModel,
        naive_bayes::NbMlModel,
        ordinal::OrdinalMlModel,
        pca::PcaMlModel,
        poly::PolyModel,
        svm::SvmModel,
        tree::{ForestClassifierModel, ForestModel, TreeModel},
        tsne::TsneModel,
        MlModel,
    };

    #[cfg(feature = "onnx")]
    use crate::model::onnx::OnnxModel;

    #[cfg(feature = "onnx")]
    {
        if matches!(algorithm, Algorithm::Onnx) {
            let model = OnnxModel::deserialize(blob)?;
            return Ok(Arc::new(model));
        }
    }

    let model: Arc<dyn MlModel> = match algorithm {
        Algorithm::LinearRegression | Algorithm::RidgeRegression => {
            Arc::new(LinearModel::deserialize(blob)?)
        }
        Algorithm::RobustRegression => {
            let mut m = LinearModel::deserialize(blob)?;
            m.metadata.algorithm = Algorithm::RobustRegression;
            Arc::new(m)
        }
        Algorithm::ElasticNetRegression => {
            let mut m = LinearModel::deserialize(blob)?;
            m.metadata.algorithm = Algorithm::ElasticNetRegression;
            Arc::new(m)
        }
        Algorithm::LogisticRegression => Arc::new(LogisticModel::deserialize(blob)?),
        Algorithm::DecisionTreeRegressor | Algorithm::DecisionTreeClassifier => {
            let mut tree = TreeModel::deserialize(blob)?;
            tree.metadata.algorithm = algorithm;
            Arc::new(tree)
        }
        Algorithm::RandomForestRegressor => Arc::new(ForestModel::deserialize(blob)?),
        Algorithm::RandomForestClassifier => Arc::new(ForestClassifierModel::deserialize(blob)?),
        Algorithm::KMeans => Arc::new(KMeansModel::deserialize(blob)?),
        Algorithm::DBSCAN => Arc::new(DbscanModel::deserialize(blob)?),
        Algorithm::MultinomialLogisticRegression => {
            Arc::new(MultilogisticModel::deserialize(blob)?)
        }
        Algorithm::SVM => Arc::new(SvmModel::deserialize(blob)?),
        Algorithm::SVR => {
            let data = crate::train::svr::deserialize(blob)?;
            Arc::new(crate::model::svr::SvrModel::new(data, n_samples))
        }
        Algorithm::OrdinalLogisticRegression => Arc::new(OrdinalMlModel::deserialize(blob)?),
        Algorithm::CoxProportionalHazards => Arc::new(CoxMlModel::deserialize(blob)?),
        Algorithm::Arima => Arc::new(ArimaMlModel::deserialize(blob)?),
        Algorithm::KNNRegressor | Algorithm::KNNClassifier => {
            Arc::new(KnnMlModel::deserialize(blob)?)
        }
        Algorithm::XGBoostRegression | Algorithm::XGBoostBinary => {
            // GBDT models are serialized as XGBoost JSON
            use crate::model::xgboost::XgbModelWrapper;
            let mut model = XgbModelWrapper::new(blob.to_vec())
                .map_err(|e| format!("GBDT deserialize: {e:?}"))?;
            model.metadata.algorithm = algorithm;
            return Ok(Arc::new(model));
        }
        Algorithm::MlpRegressor => {
            use crate::model::mlp::MlpModel;
            Arc::new(MlpModel::deserialize(blob)?)
        }
        Algorithm::NaiveBayes => Arc::new(NbMlModel::deserialize(blob)?),
        Algorithm::PCA => Arc::new(PcaMlModel::deserialize(blob)?),
        Algorithm::LDA => Arc::new(LdaMlModel::deserialize(blob)?),
        Algorithm::AdaBoost => Arc::new(AdaBoostModel::deserialize(blob)?),
        Algorithm::KaplanMeier => Arc::new(KmMlModel::deserialize(blob)?),
        Algorithm::Agglomerative => Arc::new(AgglomerativeModel::deserialize(blob)?),
        Algorithm::TSNE => Arc::new(TsneModel::deserialize(blob)?),
        Algorithm::LassoRegression
        | Algorithm::PolynomialRegression
        | Algorithm::FuzzyCMeans
        | Algorithm::XGBoostRegressor
        | Algorithm::XGBoostClassifier
        | Algorithm::Onnx => {
            return Err(
                "Lasso/polynomial models register via ml_train_model; XGBoost/ONNX must be loaded via ml_load_xgboost/ml_load_onnx".into(),
            );
        }
    };
    Ok(model)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verify train + register_from_blob produces a working MlModel
    fn roundtrip(algo: Algorithm, x: &[Vec<f64>], y: &[f64], params: &HashMap<String, f64>) {
        let result = crate::train::train(algo, x, y, params).unwrap();

        let blob = if let Some(ref b) = result.model_blob {
            b.clone()
        } else {
            result
                .coefficients
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .chain(result.intercept.to_le_bytes())
                .collect()
        };

        let model = register_from_blob(algo, x[0].len(), x.len(), params, &blob).unwrap();
        let pred = model.predict(&x[0]).unwrap();
        assert!(pred.is_finite(), "prediction should be finite: {pred}");
    }

    #[test]
    fn test_ml_train_linear() {
        // Linear models use direct construction (bincode, not blob). Test via registry.
        use crate::model::linear::LinearModel;
        let x = vec![
            vec![1.0, 2.0],
            vec![2.0, 1.0],
            vec![3.0, 4.0],
            vec![4.0, 3.0],
        ];
        let y = vec![8.0, 7.0, 18.0, 17.0];
        let result =
            crate::train::train(Algorithm::LinearRegression, &x, &y, &HashMap::new()).unwrap();
        let model = LinearModel::new(result.coefficients, 4, result.r_squared, result.mse, 0.0);
        global_registry().insert("test_linear".into(), Arc::new(model));
        let m = global_registry().get("test_linear").unwrap();
        let pred = m.predict(&[3.0, 4.0]).unwrap();
        assert!(pred.is_finite(), "pred={pred}");
        assert!((pred - 18.0).abs() < 5.0, "linear pred={pred}");
    }

    #[test]
    fn test_ml_train_knn() {
        let x = vec![
            vec![1.0, 2.0],
            vec![2.0, 4.0],
            vec![3.0, 6.0],
            vec![4.0, 8.0],
        ];
        let y = vec![10.0, 20.0, 30.0, 40.0];
        let mut params = HashMap::new();
        params.insert("k".into(), 1.0);
        roundtrip(Algorithm::KNNRegressor, &x, &y, &params);
    }

    #[test]
    fn test_ml_train_kmeans() {
        let x = vec![
            vec![1.0, 1.0],
            vec![1.1, 1.1],
            vec![5.0, 5.0],
            vec![5.1, 5.1],
        ];
        let y = vec![0.0, 0.0, 1.0, 1.0];
        let mut params = HashMap::new();
        params.insert("k".into(), 2.0);
        roundtrip(Algorithm::KMeans, &x, &y, &params);
    }

    #[test]
    fn test_ml_train_naive_bayes() {
        let x = vec![
            vec![1.0, 1.0],
            vec![1.2, 1.2],
            vec![5.0, 5.0],
            vec![4.8, 4.8],
        ];
        let y = vec![0.0, 0.0, 1.0, 1.0];
        roundtrip(Algorithm::NaiveBayes, &x, &y, &HashMap::new());
    }

    #[test]
    fn test_ml_train_pca() {
        let x = vec![
            vec![1.0, 2.0],
            vec![2.0, 4.0],
            vec![3.0, 6.0],
            vec![4.0, 8.0],
        ];
        let y = vec![0.0, 0.0, 0.0, 0.0];
        let mut params = HashMap::new();
        params.insert("k".into(), 2.0);
        roundtrip(Algorithm::PCA, &x, &y, &params);
    }
}
