pub mod assoc_rules;
pub mod automl;
pub mod cross_validate;
pub mod deploy;
pub mod embed;
pub mod leiden;
pub mod load;
pub mod metrics;
pub mod model;
pub mod predict;
pub mod scalar;
pub mod snapshot;
pub mod storage;
pub mod train;

mod api;
mod pca_output;
mod portable;

use duckdb::{duckdb_entrypoint_c_api, Connection, Result};
use std::error::Error;

#[duckdb_entrypoint_c_api(ext_name = "ml")]
pub unsafe fn ml_init(con: Connection) -> Result<(), Box<dyn Error>> {
    log::info!("duckdb_ml v{} initializing", env!("CARGO_PKG_VERSION"));

    // Scoring saved artifacts needs no management tables or write access.
    let readonly: bool = con.query_row(
        "SELECT readonly FROM duckdb_databases() WHERE database_name = current_database()",
        [],
        |row| row.get(0),
    )?;
    if !readonly {
        storage::ensure_tables(&con)?;
    }

    // v0.9 functions
    con.register_table_function::<predict::PredictFn>("ml_predict")?;
    con.register_table_function::<predict::batch::PredictBatchFn>("ml_predict_batch")?;
    con.register_table_function::<train::table_fn::TrainFn>("ml_train")?;
    con.register_table_function::<load::LoadXgbFn>("ml_load_xgboost")?;
    #[cfg(feature = "onnx")]
    con.register_table_function::<load::LoadOnnxFn>("ml_load_onnx")?;
    #[cfg(feature = "onnx")]
    con.register_table_function::<model::sentence::LoadSentenceFn>("ml_load_sentence")?;
    con.register_table_function::<api::ListModelsFn>("ml_list_models")?;

    // v0.10: version management + AutoML
    con.register_table_function::<deploy::DeployFn>("ml_deploy")?;
    con.register_table_function::<automl::CompareFn>("ml_compare")?;

    // v0.13: data version tracking
    con.register_table_function::<snapshot::SnapshotFn>("ml_snapshot")?;
    con.register_table_function::<snapshot::ListSnapshotsFn>("ml_list_snapshots")?;

    // Scalar variants — subquery-friendly params for pipeline SQL (DuckFlow).
    // Table-function params can't contain subqueries; scalar params can.
    con.register_scalar_function::<scalar::TrainModelFn>("ml_train_model")?;
    con.register_scalar_function::<scalar::PredictBatchValueFn>("ml_predict_batch_value")?;
    con.register_scalar_function::<portable::TrainNamed>("ml_train_named")?;
    con.register_scalar_function::<portable::PredictNamed>("ml_predict_named")?;
    con.register_scalar_function::<portable::TrainMixed>("ml_train_mixed")?;
    con.register_scalar_function::<portable::PredictMixed>("ml_predict_mixed")?;
    con.register_scalar_function::<portable::Export>("ml_export_model")?;
    con.register_scalar_function::<portable::Saved>("ml_predict_saved")?;
    con.register_scalar_function::<portable::Coefficients>("ml_coefficients")?;
    con.register_scalar_function::<portable::Probability>("ml_predict_proba")?;
    con.register_scalar_function::<pca_output::PcaOutputFn>("ml_pca_output")?;
    con.register_scalar_function::<scalar::OlsFn>("ml_ols")?;
    con.register_scalar_function::<portable::OlsDiagnostics>("ml_ols_diagnostics")?;
    con.register_scalar_function::<portable::OlsIntervals>("ml_ols_intervals")?;
    con.register_scalar_function::<portable::StepAic>("ml_step_aic")?;
    con.register_scalar_function::<portable::Ses>("ml_ses")?;
    con.register_scalar_function::<portable::TCritical>("ml_t_critical")?;
    con.register_scalar_function::<portable::VarStability>("ml_var_stability")?;
    con.register_scalar_function::<portable::VarWidths>("ml_var_widths")?;
    con.register_scalar_function::<portable::VarDynamics>("ml_var_dynamics")?;
    con.register_scalar_function::<portable::OlsSummary>("ml_ols_summary")?;
    con.register_scalar_function::<portable::CountSummary>("ml_count_summary")?;
    con.register_scalar_function::<portable::LogitSummary>("ml_logit_summary")?;
    con.register_scalar_function::<portable::FitSummary>("ml_fit_summary")?;

    // v0.14: embedding capability (AD-001)
    #[cfg(feature = "onnx")]
    con.register_scalar_function::<embed::EmbedFn>("ml_embed")?;
    // AD-003: in-process sentence embedding (tokenize + ONNX encoder)
    #[cfg(feature = "onnx")]
    con.register_scalar_function::<model::sentence::EmbedSentenceFn>("ml_embed_sentence")?;
    con.register_scalar_function::<embed::SimilarityFn>("ml_similarity_value")?;
    con.register_scalar_function::<assoc_rules::AssocRulesFn>("ml_assoc_rules")?;
    con.register_scalar_function::<portable::PermutationImportance>("ml_permutation_importance")?;
    con.register_scalar_function::<portable::PartialDependence>("ml_partial_dependence")?;
    con.register_scalar_function::<portable::ExplainMixed>("ml_explain_mixed")?;
    con.register_scalar_function::<portable::Tune>("ml_tune")?;
    con.register_scalar_function::<portable::Resample>("ml_resample")?;
    con.register_scalar_function::<portable::MulticlassEval>("ml_multiclass_eval")?;
    con.register_scalar_function::<portable::Compare>("ml_compare")?;
    con.register_scalar_function::<portable::RegressionEval>("ml_regression_eval")?;
    con.register_scalar_function::<portable::BinaryEval>("ml_binary_eval")?;
    con.register_scalar_function::<metrics::MetricsFn>("ml_metrics")?;
    con.register_scalar_function::<cross_validate::CrossValidateFn>("ml_cross_validate")?;
    con.register_scalar_function::<scalar::CoxTrainFn>("ml_cox_train")?;
    con.register_scalar_function::<scalar::KmTrainFn>("ml_km_train")?;
    con.register_scalar_function::<portable::FineGray>("ml_fine_gray")?;
    con.register_scalar_function::<portable::GrayTest>("ml_gray_test")?;
    con.register_scalar_function::<portable::GamGaussian>("ml_gam_gaussian")?;
    con.register_scalar_function::<portable::LogRank>("ml_logrank")?;
    con.register_scalar_function::<portable::KmSummary>("ml_km_summary")?;
    con.register_scalar_function::<portable::CoxSummary>("ml_cox_summary")?;
    con.register_scalar_function::<portable::Concordance>("ml_concordance")?;
    con.register_scalar_function::<portable::CoxZph>("ml_cox_zph")?;
    con.register_scalar_function::<scalar::SmoteFn>("ml_smote")?;
    con.register_scalar_function::<scalar::VotingFn>("ml_voting")?;

    // v0.16: Mendelian Randomization (individual-level 2SLS + summary-data)
    con.register_scalar_function::<scalar::Iv2SlsFn>("ml_iv_2sls")?;
    con.register_scalar_function::<scalar::IvwFn>("ml_ivw")?;
    con.register_scalar_function::<scalar::MrEggerFn>("ml_mr_egger")?;
    con.register_scalar_function::<scalar::WeightedMedianFn>("ml_weighted_median")?;
    con.register_scalar_function::<scalar::MrPressoFn>("ml_mr_presso")?;
    con.register_scalar_function::<scalar::MrLeaveOneOutFn>("ml_mr_leave_one_out")?;
    con.register_scalar_function::<scalar::MrMediationFn>("ml_mr_mediation")?;
    con.register_scalar_function::<scalar::MvResidualFn>("ml_mv_residual")?;
    con.register_scalar_function::<scalar::CochranQFn>("ml_cochran_q")?;
    con.register_scalar_function::<scalar::SteigerFn>("ml_steiger")?;
    con.register_scalar_function::<scalar::RadialMrFn>("ml_radial_mr")?;

    // v0.3.1: Multivariable MR (mirrors R MVMR package)
    con.register_scalar_function::<scalar::MvmrIvwFn>("ml_mvmr_ivw")?;
    con.register_scalar_function::<scalar::MvmrStrengthFn>("ml_mvmr_strength")?;

    // v0.15: graph algorithms — Leiden community detection
    con.register_scalar_function::<leiden::LeidenFn>("ml_leiden")?;

    log::info!("duckdb_ml initialized successfully");
    Ok(())
}

#[cfg(test)]
mod e2e_tests {
    use crate::model::{global_registry, Algorithm, MlModel};
    use crate::train;
    use std::sync::Arc;

    #[test]
    fn e2e_train_predict() {
        let registry = global_registry();
        let x = vec![
            vec![1.0, 2.0],
            vec![2.0, 1.0],
            vec![3.0, 4.0],
            vec![4.0, 3.0],
            vec![5.0, 6.0],
            vec![6.0, 5.0],
        ];
        let y: Vec<f64> = x.iter().map(|xi| 3.0 * xi[0] + 2.0 * xi[1] + 1.0).collect();
        let test = vec![3.0, 3.0];

        let models = [
            (
                "e2e_lin",
                Algorithm::LinearRegression,
                std::collections::HashMap::new(),
            ),
            (
                "e2e_rf",
                Algorithm::RandomForestRegressor,
                std::collections::HashMap::from([
                    ("n_estimators".into(), 5.0),
                    ("max_depth".into(), 2.0),
                ]),
            ),
            (
                "e2e_xgb",
                Algorithm::XGBoostRegression,
                std::collections::HashMap::from([
                    ("n_estimators".into(), 5.0),
                    ("learning_rate".into(), 0.3),
                    ("max_depth".into(), 2.0),
                ]),
            ),
        ];

        eprintln!("starting loop");
        for (name, algo, params) in &models {
            let result = train::train(*algo, &x, &y, params).unwrap();
            let model: Arc<dyn MlModel> = match *algo {
                Algorithm::LinearRegression => Arc::new(crate::model::linear::LinearModel::new(
                    result.coefficients,
                    result.num_samples,
                    result.r_squared,
                    result.mse,
                    0.0,
                )),
                Algorithm::RandomForestRegressor => Arc::new(
                    crate::model::tree::ForestModel::deserialize(&result.model_blob.unwrap())
                        .unwrap(),
                ),
                Algorithm::XGBoostRegression => Arc::new(
                    crate::model::xgboost::XgbModelWrapper::new(result.model_blob.unwrap())
                        .unwrap(),
                ),
                _ => unreachable!(),
            };
            eprintln!("inserted {name}");
            registry.insert(name.to_string(), model);
        }

        for (name, _, _) in &models {
            eprintln!("getting {name}");
            let model = registry.get(name).unwrap();
            eprintln!("predicting {name}");
            let pred = model.predict(&test).unwrap();
            assert!(pred.is_finite(), "{name}: {pred}");
        }
    }
}
