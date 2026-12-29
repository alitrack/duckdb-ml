//! Optional OLS diagnostics. Reuse the thin SVD; never construct the n by n hat matrix.
use super::{encode, ols, predict, unified, Mixed, Raw, Res, Unknown};
use crate::portable::{named::Transform, Payload};
use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use statrs::distribution::{ContinuousCDF, StudentsT};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Geometry {
    pub n: usize,
    pub sigma: f64,
    pub means: Vec<f64>,
    pub scales: Vec<f64>,
    // Column-major V diag(1/s) for centered, unit norm predictors.
    pub factors: Vec<f64>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct IntervalModel {
    version: u32,
    artifact: Mixed,
    geometry: Geometry,
}

pub(super) fn influence(
    u: &DMatrix<f64>,
    factors: &DMatrix<f64>,
    means: &DVector<f64>,
    scales: &DVector<f64>,
    residual: &DVector<f64>,
    sigma: f64,
) -> Res<Value> {
    let (n, p) = u.shape();
    let k = p + 1;
    let df = (n - k) as f64;
    if df <= 1. {
        return Err("deletion diagnostics require at least two residual degrees of freedom".into());
    }
    let base = 1. / n as f64;
    let mut se = vec![[0.0_f64; 4]; k];
    let mut rows = Vec::with_capacity(n);
    for (i, &e) in residual.iter().enumerate() {
        let ui = u.row(i);
        let h = base + ui.norm_squared();
        let rem = 1. - h;
        if rem <= 1e-12 {
            return Err(format!("unit leverage at row {}", i + 1).into());
        }
        let r = e / sigma / rem.sqrt();
        let deleted = df - r * r;
        if deleted <= 1e-12 * df {
            return Err(format!("unstable deleted variance at row {}", i + 1).into());
        }
        let t = r * ((df - 1.) / deleted).sqrt();
        let cook = r * r * h / rem / k as f64;
        let dffits = t * (h / rem).sqrt();
        if ![h, r, t, cook, dffits].iter().all(|x| x.is_finite()) {
            return Err("invalid influence statistic".into());
        }
        rows.push(
            json!({"leverage":h,"rstandard":r,"rstudent":t,"cooks_distance":cook,"dffits":dffits}),
        );
        // Column i of the raw-design pseudoinverse, including its intercept.
        let slopes = (factors * ui.transpose()).component_div(scales);
        let intercept = base - means.dot(&slopes);
        for (acc, a) in se
            .iter_mut()
            .zip(std::iter::once(intercept).chain(slopes.iter().copied()))
        {
            let w = e * a;
            for (v, z) in
                acc.iter_mut()
                    .zip([w, w * (n as f64 / df).sqrt(), w / rem.sqrt(), w / rem])
            {
                *v = v.hypot(z);
            }
        }
    }
    if !se.iter().flatten().all(|x| x.is_finite()) {
        return Err("invalid robust standard error".into());
    }
    let hc = |j: usize| se.iter().map(|a| a[j]).collect::<Vec<_>>();
    Ok(json!({"rows":rows,"robust_se":{"HC0":hc(0),"HC1":hc(1),"HC2":hc(2),"HC3":hc(3)}}))
}

pub(in crate::portable) fn diagnostics(input: &str, _: &str) -> Res<String> {
    let (fit, geometry) = ols::solve(input, true)?;
    let (artifact, report) = unified::export(fit, "linear_regression", input)?;
    Ok(json!({"report":report,"interval_model":{"version":1,"artifact":artifact,"geometry":geometry.ok_or("missing OLS geometry")?}}).to_string())
}

pub(in crate::portable) fn intervals(model: &str, input: &str) -> Res<String> {
    let IntervalModel {
        version,
        artifact: m,
        geometry: g,
    } = serde_json::from_str(model)?;
    let raw: Raw = serde_json::from_str(input)?;
    if version != 1
        || m.version != 3
        || !matches!(m.unknown, Unknown::Error)
        || !matches!(m.inner.preprocessing, Transform::Identity {})
        || !matches!(&m.inner.model,Payload::Regression{algorithm,degree:1,labels:None,..} if algorithm=="linear_regression")
    {
        return Err("OLS interval model required".into());
    }
    let batch = encode(&m.columns, &m.rules, m.unknown, &raw.columns, &raw.rows)?;
    let p = batch.columns.len();
    if p == 0
        || batch.columns != m.inner.columns
        || g.n <= p + 2
        || g.means.len() != p
        || g.scales.len() != p
        || p.checked_mul(p) != Some(g.factors.len())
        || g.sigma <= 0.
        || g.scales.iter().any(|&s| s <= 0.)
    {
        return Err("invalid interval geometry".into());
    }
    let f = DMatrix::from_column_slice(p, p, &g.factors);
    // Unit-norm training columns imply diag((F F')^-1) = 1.
    let inverse = f
        .clone()
        .try_inverse()
        .ok_or("singular interval geometry")?;
    if inverse
        .column_iter()
        .any(|c| !(0.0..=1e-6).contains(&(c.norm() - 1.).abs()))
    {
        return Err("inconsistent interval geometry".into());
    }
    let critical = StudentsT::new(0., 1., (g.n - p - 1) as f64)?.inverse_cdf(0.975);
    let ft = f.transpose();
    let mut widths = Vec::with_capacity(batch.rows.len());
    for row in &batch.rows {
        let z = DVector::from_iterator(p, (0..p).map(|j| (row[j] - g.means[j]) / g.scales[j]));
        let v = 1. / g.n as f64 + (&ft * z).norm_squared();
        widths.push((
            critical * g.sigma * v.sqrt(),
            critical * g.sigma * (1. + v).sqrt(),
        ));
    }
    let result: Value = serde_json::from_str(&predict(m.inner, batch)?)?;
    let values = result["predictions"]
        .as_array()
        .ok_or("missing OLS predictions")?;
    if values.len() != widths.len() {
        return Err("prediction count mismatch".into());
    }
    let mut rows = Vec::with_capacity(values.len());
    for (value, (c, d)) in values.iter().zip(widths) {
        let y = value.as_f64().ok_or("invalid OLS prediction")?;
        let bounds = [y - c, y + c, y - d, y + d];
        if !bounds.iter().all(|x| x.is_finite())
            || !(bounds[2] < bounds[0] && bounds[0] < y && y < bounds[1] && bounds[1] < bounds[3])
        {
            return Err("unstable prediction interval".into());
        }
        rows.push(json!({"fit":y,"conf_low":bounds[0],"conf_high":bounds[1],"pred_low":bounds[2],"pred_high":bounds[3]}));
    }
    Ok(json!({"confidence":0.95,"rows":rows}).to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn leverage_trace_and_width() -> Res<()> {
        let s = diagnostics(
            r#"{"columns":["x"],"rows":[[1],[2],[3],[4],[5]],"target":[2,5,5,8,11]}"#,
            "",
        )?;
        let out: Value = serde_json::from_str(&s)?;
        let rows = out["report"]["diagnostics"]["rows"]
            .as_array()
            .ok_or("rows")?;
        let sum: f64 = rows.iter().filter_map(|r| r["leverage"].as_f64()).sum();
        assert!((sum - 2.).abs() < 1e-12);
        let scored: Value = serde_json::from_str(&intervals(
            &out["interval_model"].to_string(),
            r#"{"columns":["x"],"rows":[[3],[9]]}"#,
        )?)?;
        let width = |i: usize| -> Res<f64> {
            let r = &scored["rows"][i];
            Ok(r["conf_high"].as_f64().ok_or("high")? - r["conf_low"].as_f64().ok_or("low")?)
        };
        assert!(width(0)? < width(1)?);
        Ok(())
    }
    #[test]
    fn rejects_singleton() {
        assert!(diagnostics(
            r#"{"columns":["x"],"rows":[[0],[0],[0],[0],[1]],"target":[1,2,3,2,4]}"#,
            ""
        )
        .err()
        .is_some_and(|e| e.to_string().contains("unit leverage")));
    }
}
