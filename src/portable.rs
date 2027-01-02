//! Versioned, data-only scoring artifacts. Never deserialize user-provided native blobs.
pub(crate) mod multi;
pub(crate) mod trees;
use crate::model::{
    global_registry, lasso::LassoModel, linear::LinearModel, logistic::LogisticModel,
    pca::PcaModel, poly::PolyModel, Algorithm, MlModel,
};
use arrow::{
    array::{Array, ArrayRef, StringArray},
    datatypes::DataType,
    record_batch::RecordBatch,
};
use duckdb::vscalar::arrow::{ArrowFunctionSignature, VArrowScalar};
use serde::{Deserialize, Serialize};
use std::{error::Error, sync::Arc};
type Res<T> = Result<T, Box<dyn Error>>;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Artifact {
    version: u32,
    model: Payload,
}
#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Payload {
    Multiclass {
        classifier: multi::Classifier,
    },
    Trees {
        ensemble: trees::Ensemble,
    },
    Regression {
        algorithm: String,
        n_features: usize,
        coefficients: Vec<f64>,
        intercept: f64,
        degree: usize,
        labels: Option<Vec<String>>,
    },
    Pca {
        projection: PcaModel,
    },
}
impl Artifact {
    fn capture(name: &str) -> Res<Self> {
        Self::capture_in(global_registry(), name)
    }
    fn capture_in(registry: &crate::model::ModelRegistry, name: &str) -> Res<Self> {
        let (m, labels) = registry.get_labeled(name).ok_or("model not loaded")?;
        let algo = m.algorithm();
        if let Some(ensemble) = trees::Ensemble::capture(m.as_ref(), &labels)? {
            return Ok(Self {
                version: 1,
                model: Payload::Trees { ensemble },
            });
        }
        if labels.is_some() && algo != Algorithm::LogisticRegression {
            return Err("string targets supported only for binary logistic export".into());
        }
        // Only registered in-process model bytes are used here.
        let mut degree = 1;
        let mut weights = match algo {
            Algorithm::PCA => {
                let projection =
                    PcaModel::from_bytes(&m.serialize()?).ok_or("invalid PCA model")?;
                return Ok(Self {
                    version: 1,
                    model: Payload::Pca { projection },
                });
            }
            Algorithm::LinearRegression
            | Algorithm::RidgeRegression
            | Algorithm::ElasticNetRegression
            | Algorithm::RobustRegression => {
                <LinearModel as MlModel>::deserialize(&m.serialize()?)?
                    .coefficients()
                    .to_vec()
            }
            Algorithm::LogisticRegression => {
                <LogisticModel as MlModel>::deserialize(&m.serialize()?)?
                    .coefficients()
                    .to_vec()
            }
            Algorithm::PolynomialRegression => {
                let p = <PolyModel as MlModel>::deserialize(&m.serialize()?)?;
                degree = p.degree();
                p.coefficients().to_vec()
            }
            Algorithm::LassoRegression => {
                let l = <LassoModel as MlModel>::deserialize(&m.serialize()?)?.inner;
                let mut w = l.coefficients;
                w.push(l.intercept);
                w
            }
            _ => return Err(format!("unsupported portable model: {algo}").into()),
        };
        let intercept = weights.pop().ok_or("missing intercept")?;
        Ok(Self {
            version: 1,
            model: Payload::Regression {
                algorithm: algo.to_string(),
                n_features: m.metadata().num_features,
                coefficients: weights,
                intercept,
                degree,
                labels,
            },
        })
    }
    fn validate(&self) -> Res<()> {
        if self.version != 1 {
            return Err("unsupported model version".into());
        }
        match &self.model {
            Payload::Multiclass { classifier } => classifier.validate()?,
            Payload::Trees { ensemble } => ensemble.validate()?,
            Payload::Pca { projection } if !projection.valid_shape() => {
                return Err("invalid PCA dimensions or ratios".into())
            }
            Payload::Regression {
                algorithm,
                n_features,
                coefficients,
                degree,
                labels,
                intercept,
            } => {
                if coefficients.is_empty()
                    || *degree == 0
                    || n_features.checked_mul(*degree) != Some(coefficients.len())
                    || !intercept.is_finite()
                    || !coefficients.iter().all(|v| v.is_finite())
                {
                    return Err("invalid coefficients or degree".into());
                }
                match algorithm.as_str() {
                    "linear_regression" | "ridge_regression" | "lasso_regression"
                    | "elastic_net" | "robust"
                        if *degree == 1 && labels.is_none() => {}
                    "polynomial_regression" if labels.is_none() => (),
                    "logistic_regression"
                        if *degree == 1
                            && labels.as_ref().is_none_or(|l| l.len() == 2 && l[0] < l[1]) => {}
                    _ => return Err("incompatible regression algorithm, degree or labels".into()),
                }
            }
            _ => (),
        }
        Ok(())
    }
    fn score(self, input: &str, probability_only: bool) -> Res<String> {
        self.score_rows(serde_json::from_str(input)?, probability_only)
    }
    fn score_rows(self, x: Vec<Vec<f64>>, probability_only: bool) -> Res<String> {
        self.validate()?;
        if let Payload::Multiclass { classifier } = &self.model {
            return classifier.score(&x);
        }
        if let Payload::Trees { ensemble } = &self.model {
            return ensemble.score(&x, probability_only);
        }
        let Payload::Regression {
            algorithm,
            n_features: _,
            mut coefficients,
            intercept,
            degree,
            labels,
        } = self.model
        else {
            if probability_only {
                return Err("binary logistic model required".into());
            }
            let Payload::Pca { projection } = self.model else {
                unreachable!()
            };
            return projection.output(&x);
        };
        coefficients.push(intercept);
        if algorithm == "logistic_regression" {
            let model = LogisticModel::new(coefficients, 0, None);
            let probabilities = x
                .iter()
                .map(|r| model.predict_proba(r))
                .collect::<Result<Vec<_>, _>>()?;
            if !probabilities.iter().all(|v| v.is_finite()) {
                return Err("non-finite probability".into());
            }
            let classes =
                labels.map_or_else(|| serde_json::json!([0, 1]), |l| serde_json::json!(l));
            let predictions: Vec<_> = probabilities
                .iter()
                .map(|&p| &classes[usize::from(p >= 0.5)])
                .collect();
            return Ok(serde_json::json!({"classes":classes,"positive_probability":probabilities,"predictions":predictions}).to_string());
        }
        if probability_only {
            return Err("binary logistic model required".into());
        }
        let model: Box<dyn MlModel> = if algorithm == "polynomial_regression" {
            Box::new(PolyModel::new(coefficients, degree, 0, None, None, 0.0))
        } else {
            Box::new(LinearModel::new(coefficients, 0, None, None, 0.0))
        };
        let predictions = x
            .iter()
            .map(|r| model.predict(r))
            .collect::<Result<Vec<_>, _>>()?;
        if !predictions.iter().all(|v| v.is_finite()) {
            return Err("non-finite prediction".into());
        }
        Ok(serde_json::json!({"predictions":predictions}).to_string())
    }
}

fn export(name: &str, _: &str) -> Res<String> {
    let a = Artifact::capture(name)?;
    a.validate()?;
    Ok(serde_json::to_string(&a)?)
}
fn coefficients(name: &str, _: &str) -> Res<String> {
    let a = Artifact::capture(name)?;
    a.validate()?;
    if !matches!(a.model, Payload::Regression { .. }) {
        return Err("regression model required".into());
    }
    Ok(serde_json::to_string(&a.model)?)
}
fn probabilities(name: &str, x: &str) -> Res<String> {
    Artifact::capture(name)?.score(x, true)
}
fn saved(json: &str, x: &str) -> Res<String> {
    serde_json::from_str::<Artifact>(json)?.score(x, false)
}

macro_rules! scalar {
    ($ty:ident,$n:literal,$f:ident) => {
        pub struct $ty;
        impl VArrowScalar for $ty {
            type State = ();
            fn invoke(_: &(), input: RecordBatch) -> Res<ArrayRef> {
                let columns = input
                    .columns()
                    .iter()
                    .map(|a| {
                        a.as_any()
                            .downcast_ref::<StringArray>()
                            .ok_or("expected VARCHAR")
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let mut out = Vec::with_capacity(input.num_rows());
                for i in 0..input.num_rows() {
                    out.push(if columns.iter().any(|c| c.is_null(i)) {
                        None
                    } else {
                        Some($f(
                            columns[0].value(i),
                            columns.get(1).map_or("", |c| c.value(i)),
                        )?)
                    });
                }
                Ok(Arc::new(StringArray::from(out)))
            }
            fn signatures() -> Vec<ArrowFunctionSignature> {
                vec![ArrowFunctionSignature::exact(
                    vec![DataType::Utf8; $n],
                    DataType::Utf8,
                )]
            }
        }
    };
}
mod concordance;
use concordance::concordance;
scalar!(Concordance, 1, concordance);
mod fine_gray;
use fine_gray::fine_gray;
scalar!(FineGray, 1, fine_gray);
mod gray;
use gray::gray_test;
scalar!(GrayTest, 1, gray_test);
mod gam;
use gam::gam_gaussian;
scalar!(GamGaussian, 1, gam_gaussian);
mod logrank;
use logrank::logrank;
scalar!(LogRank, 1, logrank);
mod survival;
use survival::{km_summary, cox_summary};
scalar!(KmSummary, 1, km_summary);
scalar!(CoxSummary, 1, cox_summary);
use survival::cox_zph;
scalar!(CoxZph, 1, cox_zph);
scalar!(Export, 1, export);
scalar!(Coefficients, 1, coefficients);
scalar!(Probability, 2, probabilities);
scalar!(Saved, 2, saved);
mod binary;
use binary::comparison::compare;
scalar!(Compare, 1, compare);
use binary::diagnostics::regression;
scalar!(RegressionEval, 1, regression);
use binary::evaluate;
scalar!(BinaryEval, 1, evaluate);
use multi::evaluation::evaluate_multi;
scalar!(MulticlassEval, 1, evaluate_multi);
mod named;
mod stepwise;
use stepwise::step_aic;
scalar!(StepAic, 1, step_aic);
mod ses;
use ses::ses;
scalar!(Ses, 1, ses);

// Save two-sided critical values at fit time for offline interval forecasts.
fn t_critical(raw: &str, _: &str) -> Res<String> {
    use statrs::distribution::{ContinuousCDF, StudentsT};
    let df: u32 = raw.parse()?;
    let t = StudentsT::new(0., 1., f64::from(df))?;
    Ok(serde_json::to_string(&[
        t.inverse_cdf(0.9),
        t.inverse_cdf(0.975),
    ])?)
}
scalar!(TCritical, 1, t_critical);

#[test]
fn student_critical_values() {
    let q: [f64; 2] = serde_json::from_str(&t_critical("1", "").unwrap()).unwrap();
    assert!((q[0] - 3.07768353717525).abs() < 1e-10);
    assert!((q[1] - 12.7062047361747).abs() < 1e-10);
    assert!(t_critical("0", "").is_err());
    assert!(t_critical("1.5", "").is_err());
}
mod var;
use var::stability;
scalar!(VarStability, 1, stability);
use var::widths;
scalar!(VarWidths, 1, widths);
use var::dynamics;
scalar!(VarDynamics, 1, dynamics);
use named::mixed::resampling::resample;
scalar!(Resample, 2, resample);
use named::mixed::resampling::tuning::tune;
scalar!(Tune, 1, tune);
use named::mixed::explain::{dependence, explain, importance};
scalar!(PermutationImportance, 2, importance);
scalar!(PartialDependence, 2, dependence);
scalar!(ExplainMixed, 2, explain);
use named::mixed::unified::fit_summary;
scalar!(FitSummary, 2, fit_summary);
use named::mixed::count::count_summary;
scalar!(CountSummary, 2, count_summary);
use named::mixed::logit::logit_summary;
scalar!(LogitSummary, 1, logit_summary);
use named::mixed::diagnostics::{diagnostics, intervals};
use named::mixed::ols::ols_summary;
scalar!(OlsDiagnostics, 1, diagnostics);
scalar!(OlsIntervals, 2, intervals);
scalar!(OlsSummary, 1, ols_summary);
use named::mixed::{predict_mixed, train_mixed};
scalar!(TrainMixed, 2, train_mixed);
scalar!(PredictMixed, 2, predict_mixed);
scalar!(TrainNamed, 2, train_named);
scalar!(PredictNamed, 2, predict_named);
use named::{predict_named, train_named};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::train::table_fn::train_and_register;
    #[test]
    fn label_order_and_failed_replacement() {
        let name = "portable_label_order";
        train_and_register(
            name,
            "logistic_regression",
            r#"["乙","A"]"#,
            "[[1],[-1]]",
            "{}",
        )
        .unwrap();
        let payload = export(name, "").unwrap();
        assert!(train_and_register(
            name,
            "logistic_regression",
            r#"["a","b","c"]"#,
            "[[1],[-1],[2]]",
            "{}"
        )
        .is_err());
        assert_eq!(export(name, "").unwrap(), payload);
        train_and_register(name, "linear_regression", "[0,1]", "[[0],[1]]", "{}").unwrap();
        assert!(global_registry().label_map_for(name).is_none());
        let y: serde_json::Value =
            serde_json::from_str(&saved(&payload, "[[1],[-1]]").unwrap()).unwrap();
        assert_eq!(y["predictions"], serde_json::json!(["乙", "A"]));
        assert_eq!(y["classes"], serde_json::json!(["A", "乙"]));
        assert!(probabilities(name, "[[1]]").is_err());
    }
    #[test]
    fn reject_bad_artifacts() {
        let artifact = r#"{"version":1,"model":{"kind":"regression","algorithm":"linear_regression","n_features":1,"coefficients":[2.0],"intercept":1.0,"degree":1,"labels":null}}"#;
        assert_eq!(
            saved(artifact, "[[3]]").unwrap(),
            r#"{"predictions":[7.0]}"#
        );
        for bad in [
            artifact.replace("version\":1", "version\":2"),
            artifact.replace("degree\":1", "degree\":0"),
            artifact.replace("linear_regression", "unknown"),
            artifact.replace("[2.0]", "[]"),
            artifact.replace("[2.0]", "[2.0,3.0]"),
        ] {
            assert!(saved(&bad, "[[3]]").is_err());
        }
        assert!(saved(artifact, "[[1,2]]").is_err());
        assert!(saved(r#"{"version":1,"model":{"kind":"pca","projection":{"mean":[0.0],"components":[[0.0,1.0]],"explained_variance_ratio":[1.0]}}}"#,"[[1]]").is_err());
    }
}
