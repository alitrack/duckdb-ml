//! Export the inference solver's own coefficients. Never invoke the prediction trainer.
use super::super::{Payload, Transform};
use super::{logit::fit_logit, ols::fit_ols, score_mixed, Mixed, Named, Raw, Res, Rule, Unknown};
use serde::Deserialize;
use serde_json::{json, Value};

pub(super) struct Fit {
    pub report: Value,
    pub columns: Vec<String>,
    pub rules: Vec<Rule>,
    pub terms: Vec<String>,
    pub intercept: f64,
    pub slopes: Vec<f64>,
}

// The full request was validated by design(). Only reread the raw rows for
// replay so summary-only callers need not keep the input matrix during SVD.
#[derive(Deserialize)]
struct Replay {
    rows: Vec<Vec<Value>>,
}

fn check(fitted: &Value, scored: &Value, logistic: bool) -> Res<()> {
    let expected = fitted.as_array().ok_or("missing fitted values")?;
    let actual = scored.as_array().ok_or("missing replay values")?;
    if actual.len() != expected.len() || actual.is_empty() {
        return Err("replay row count mismatch".into());
    }
    for (i, (a, b)) in expected.iter().zip(actual).enumerate() {
        let a = a.as_f64().ok_or("invalid fitted value")?;
        let b = b.as_f64().ok_or("invalid prediction")?;
        let tolerance = if logistic {
            1e-12
        } else {
            1e-10 * a.abs().max(1.)
        };
        if (a - b).abs() > tolerance || (logistic && (a >= 0.5) != (b >= 0.5)) {
            return Err(format!("unstable model replay at row {}", i + 1).into());
        }
    }
    Ok(())
}

pub(in crate::portable) fn fit_summary(algorithm: &str, input: &str) -> Res<String> {
    let fit = match algorithm {
        "linear_regression" => fit_ols(input)?,
        "logistic_regression" => fit_logit(input)?,
        _ => return Err("ml_fit_summary requires linear_regression or logistic_regression".into()),
    };
    let (artifact, report) = export(fit, algorithm, input)?;
    Ok(json!({"artifact":artifact,"report":report}).to_string())
}

pub(super) fn export(fit: Fit, algorithm: &str, input: &str) -> Res<(Value, Value)> {
    let logistic = algorithm == "logistic_regression";
    // Both solvers already undid centering/scaling. Applying it again here
    // would change the meaning of the reported slopes and intercept.
    let model = Mixed {
        version: 3,
        columns: fit.columns,
        rules: fit.rules,
        unknown: Unknown::Error,
        inner: Named {
            version: 2,
            columns: fit.terms,
            preprocessing: Transform::Identity {},
            model: Payload::Regression {
                algorithm: algorithm.to_owned(),
                n_features: fit.slopes.len(),
                coefficients: fit.slopes,
                intercept: fit.intercept,
                degree: 1,
                labels: None,
            },
        },
    };
    let artifact = serde_json::to_value(&model)?;
    let rows = serde_json::from_str::<Replay>(input)?.rows;
    let raw = Raw {
        columns: model.columns,
        rows,
    };
    // Check the serialized representation, including the encoder and label direction.
    let saved = serde_json::from_slice(&serde_json::to_vec(&artifact)?)?;
    let replay: Value = serde_json::from_str(&score_mixed(saved, raw)?)?;
    let field = if logistic {
        "positive_probability"
    } else {
        "predictions"
    };
    check(&fit.report["fitted"], &replay[field], logistic)?;
    Ok((artifact, fit.report))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_wrong_orientation_or_length() {
        assert!(check(&json!([0.2]), &json!([0.8]), true).is_err());
        assert!(check(&json!([0.5]), &json!([0.49999999999999]), true).is_err());
        assert!(check(&json!([1., 2.]), &json!([1.]), false).is_err());
        assert!(check(&json!([1.]), &json!([1.1]), false).is_err());
    }
    #[test]
    fn exact_raw_weights() -> Res<()> {
        let input = r#"{"columns":["x"],"rows":[[1],[2],[3],[4],[5]],"target":[2,5,5,8,11]}"#;
        let bundle: Value = serde_json::from_str(&fit_summary("linear_regression", input)?)?;
        let terms = &bundle["report"]["coefficients"];
        let model = &bundle["artifact"]["inner"]["model"];
        assert_eq!(model["intercept"], terms[0]["estimate"]);
        assert_eq!(model["coefficients"][0], terms[1]["estimate"]);
        Ok(())
    }
}
