//! Classical OLS inference on raw units. No registry or saved-model mutations.
use super::{prepare, Category, Input, Numeric, Res, Unknown};
use crate::train::iv::t_two_sided;
use nalgebra::{DMatrix, DVector};
use serde::Deserialize;
use serde_json::{json, Value};
use statrs::{
    distribution::{ContinuousCDF, StudentsT},
    function::beta::beta_reg,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    columns: Vec<String>,
    rows: Vec<Vec<Value>>,
    target: Vec<f64>,
    #[serde(default)]
    categorical: Vec<String>,
    numeric_fill: Option<Numeric>,
    category_fill: Option<Category>,
}

// Center differences from an observed value first, to retain small variations.
fn center(v: &mut DVector<f64>) -> Res<f64> {
    let offset = v[0];
    v.add_scalar_mut(-offset);
    let delta = v.mean();
    v.add_scalar_mut(-delta);
    let mean = offset + delta;
    if !mean.is_finite() || !v.norm_squared().is_normal() {
        return Err("constant or out-of-range column".into());
    }
    Ok(mean)
}

pub(in crate::portable) fn ols_summary(json: &str, _: &str) -> Res<String> {
    let r: Request = serde_json::from_str(json)?;
    let n = r.rows.len();
    if n != r.target.len() {
        return Err("target length mismatch".into());
    }
    let mut missing = 0usize;
    let categories: std::collections::HashSet<_> = r.categorical.iter().collect();
    for row in &r.rows {
        if row.len() != r.columns.len() {
            return Err("invalid training rows".into());
        }
        for (name, v) in r.columns.iter().zip(row) {
            if v.is_null() {
                missing += 1;
                let absent = if categories.contains(name) {
                    r.category_fill.is_none()
                } else {
                    r.numeric_fill.is_none()
                };
                if absent {
                    return Err(format!("explicit fill policy required: {name}").into());
                }
            }
        }
    }
    // Defaults can only affect columns without missing values.
    let input = Input {
        columns: r.columns,
        rows: r.rows,
        categorical: r.categorical,
        numeric_fill: r.numeric_fill.unwrap_or(Numeric::Mean),
        category_fill: r.category_fill.unwrap_or(Category::Mode),
        unknown: Unknown::Error,
        target: vec![],
        params: Default::default(),
        standardize: false,
    };
    let (rules, batch) = prepare("linear_regression", &input)?;
    let p = batch.columns.len();
    if n <= p + 1 {
        return Err("positive residual degrees of freedom required".into());
    }
    let df = n - p - 1;
    let mut y = DVector::from_vec(r.target);
    let y_mean = center(&mut y)?;
    let total = y.norm_squared();
    let mut x = DMatrix::zeros(n, p);
    let mut means = DVector::zeros(p);
    let mut scales = DVector::zeros(p);
    for j in 0..p {
        let mut col = DVector::from_iterator(n, batch.rows.iter().map(|row| row[j]));
        means[j] = center(&mut col)?;
        scales[j] = col.norm();
        x.set_column(j, &(col / scales[j]));
    }
    // Thin SVD of centered unit-norm predictors. Reject unstable fits rather
    // than dropping terms or interpreting a minimum-norm solution as full rank.
    let svd = nalgebra::linalg::SVD::try_new(x.clone(), true, true, 5. * f64::EPSILON, 10000)
        .ok_or("OLS SVD did not converge")?;
    let s = &svd.singular_values;
    let condition = s.max() / s.min();
    if !condition.is_finite() || condition >= 1e8 {
        return Err("rank deficient or ill-conditioned design".into());
    }
    let b = svd.solve(&y, 0.)?;
    let fitted = x * &b;
    let residual = &y - &fitted;
    let rss = residual.norm_squared();
    if !rss.is_normal() || rss / total <= 1e-24 {
        return Err("perfect or numerically perfect fit".into());
    }
    let sigma = (rss / df as f64).sqrt();
    let f = (fitted.norm_squared() / p as f64) / (rss / df as f64);
    // Direct upper tail avoids losing small probabilities to 1 - cdf.
    if !f.is_finite() {
        return Err("non-finite F statistic".into());
    }
    let fp = beta_reg(
        df as f64 / 2.,
        p as f64 / 2.,
        1. / (1. + f * p as f64 / df as f64),
    );
    let critical = StudentsT::new(0., 1., df as f64)?.inverse_cdf(0.975);
    let slopes = b.component_div(&scales);
    let intercept = y_mean - means.dot(&slopes);
    // Rows of V diag(1/s) give covariance factors on the normalized scale.
    let mut factors = svd.v_t.ok_or("missing right singular vectors")?.transpose();
    for j in 0..p {
        factors.column_mut(j).unscale_mut(s[j]);
    }
    let shift = factors.transpose() * means.component_div(&scales);
    let mut terms = Vec::new();
    let mut term = |name: Value, estimate: f64, se: f64, vif: Option<f64>| -> Res<()> {
        let t = estimate / se;
        let prob = t_two_sided(t, df);
        let low = estimate - critical * se;
        let high = estimate + critical * se;
        if se <= 0.
            || ![estimate, se, t, prob, low, high]
                .iter()
                .all(|v| v.is_finite())
            || !(0.0..=1.).contains(&prob)
        {
            return Err("invalid coefficient inference".into());
        }
        terms.push(json!({
            "term": name,
            "estimate": estimate,
            "std_error": se,
            "t_statistic": t,
            "p_value": prob,
            "conf_low": low,
            "conf_high": high,
            "vif": vif
        }));
        Ok(())
    };
    term(
        json!([]),
        intercept,
        sigma * (1. / n as f64 + shift.norm_squared()).sqrt(),
        None,
    )?;
    for j in 0..p {
        let vif = factors.row(j).norm_squared();
        term(
            serde_json::from_str(&batch.columns[j])?,
            slopes[j],
            sigma * vif.sqrt() / scales[j],
            Some(vif.max(1.0)),
        )?;
    }
    let fitted_values = fitted.add_scalar(y_mean);
    let adjusted = 1. - (rss / total) * ((n - 1) as f64 / df as f64);
    if !adjusted.is_finite()
        || !(0.0..=1.).contains(&fp)
        || !fitted_values.iter().all(|v| v.is_finite())
    {
        return Err("invalid OLS diagnostics".into());
    }
    Ok(serde_json::to_string(&json!({
        "n": n,
        "df_model": p,
        "df_residual": df,
        "confidence": 0.95,
        "coefficients": terms,
        "r_squared": 1.-rss/total,
        "adj_r_squared": adjusted,
        "sigma": sigma,
        "f_statistic": f,
        "f_p_value": fp,
        "condition_number": condition,
        "fitted": fitted_values.as_slice(),
        "residuals": residual.as_slice(),
        "columns": input.columns,
        "rules": rules,
        "missing_cells": missing
    }))?)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn simple_fit() -> Res<()> {
        let report: Value = serde_json::from_str(&ols_summary(
            r#"{"columns":["x"],"rows":[[1],[2],[3],[4],[5]],"target":[2,5,5,8,11]}"#,
            "",
        )?)?;
        let x = &report["coefficients"][1];
        for (field, want) in [
            ("estimate", 2.1),
            ("std_error", 0.3),
            ("t_statistic", 7.),
            ("p_value", 0.005986255697707055),
            ("vif", 1.),
        ] {
            assert!((x[field].as_f64().unwrap() - want).abs() < 1e-11)
        }
        assert!((report["f_statistic"].as_f64().unwrap() - 49.).abs() < 1e-10);
        Ok(())
    }
    #[test]
    fn reject_singular() {
        let j = json!({"columns":["x","z"],"rows":[[1,3],[2,5],[3,7],[4,9]],"target":[1,3,2,4]});
        assert!(ols_summary(&j.to_string(), "")
            .unwrap_err()
            .to_string()
            .contains("rank deficient"));
    }
}
