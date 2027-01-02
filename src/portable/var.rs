//! Companion roots of a saved intercept VAR. No refitting or registry access.
use super::Res;
use nalgebra::{linalg::Schur, DMatrix};
use serde::Deserialize;
use serde_json::json;
use std::collections::HashSet;

#[derive(Deserialize)]
struct Model {
    kind: String,
    series: Vec<String>,
    lag_order: usize,
    weights: Vec<Vec<f64>>,
    history: Vec<f64>,
}

pub(super) fn stability(raw: &str, _: &str) -> Res<String> {
    let v: Model = serde_json::from_str(raw)?;
    let m = v.series.len();
    let n = m.checked_mul(v.lag_order).ok_or("VAR dimension overflow")?;
    if v.kind != "var-intercept-v1"
        || m < 2
        || !(1..=32).contains(&v.lag_order)
        || n > 64
        || v.series.iter().any(|s| s.trim().is_empty())
        || v.series.iter().collect::<HashSet<_>>().len() != m
        || v.history.len() != n
        || v.weights.len() != m
        || v.weights.iter().any(|row| row.len() != n + 1)
        || v.history
            .iter()
            .chain(v.weights.iter().flatten())
            .any(|x| !x.is_finite())
    {
        return Err("invalid VAR model".into());
    }
    // First block [A1 ... Ap] skips the intercept. Lower rows shift lag blocks.
    let companion = DMatrix::from_fn(n, n, |i, j| {
        if i < m {
            v.weights[i][j + 1]
        } else {
            f64::from(i - m == j)
        }
    });
    let schur = Schur::try_new(companion, f64::EPSILON, 10000)
        .ok_or("VAR Schur decomposition did not converge")?;
    let mut roots = Vec::with_capacity(n);
    for z in schur.complex_eigenvalues().iter() {
        let modulus = z.re.hypot(z.im);
        if !modulus.is_finite() {
            return Err("non-finite VAR root".into());
        }
        roots.push((modulus, z.re, z.im));
    }
    roots.sort_by(|a, b| b.0.total_cmp(&a.0));
    let radius = roots[0].0;
    let margin = 1.0 - radius;
    let values: Vec<_> = roots
        .into_iter()
        .map(|(r, x, y)| json!({"real":x,"imag":y,"modulus":r}))
        .collect();
    Ok(
        json!({"spectral_radius":radius,"margin":margin,"stable":margin>0.0,
        "near_boundary":margin.abs()<=1e-8,"roots":values})
        .to_string(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    fn check(w: serde_json::Value, p: usize) -> Res<serde_json::Value> {
        let model = json!({"kind":"var-intercept-v1","series":["a","b"],"history":vec![0;2*p],"lag_order":p,"weights":w});
        Ok(serde_json::from_str(&stability(&model.to_string(), "")?)?)
    }
    #[test]
    fn companion_roots() {
        let z = check(json!([[9, 0, -0.8], [5, 0.8, 0]]), 1).unwrap();
        assert_eq!(z["stable"], true);
        assert!((z["roots"][0]["imag"].as_f64().unwrap().abs() - 0.8).abs() < 1e-12);
        let v = check(json!([[9, 0, 0, 1.44, 0], [1, 0, 0, 0, -0.25]]), 2).unwrap();
        assert_eq!(v["stable"], false);
        assert_eq!(v["roots"].as_array().unwrap().len(), 4);
        assert!((v["spectral_radius"].as_f64().unwrap() - 1.2).abs() < 1e-12);
        assert!(check(json!([[0, 1], [0, 1]]), 1).is_err());
    }
}
