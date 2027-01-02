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

fn companion_matrix(v: &Model) -> Res<DMatrix<f64>> {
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
    Ok(companion)
}

pub(super) fn stability(raw: &str, _: &str) -> Res<String> {
    let companion = companion_matrix(&serde_json::from_str(raw)?)?;
    let n = companion.nrows();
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

#[derive(Deserialize)]
struct System {
    model: Model,
    covariance: Vec<Vec<f64>>,
    horizon: usize,
}

#[derive(Deserialize)]
struct ForecastRequest {
    #[serde(flatten)]
    system: System,
    level: f64,
}

// The first m rows of F^j [B; 0] equal Phi_j B. B is L for intervals,
// or [L | I] for orthogonal and reduced-form responses in one pass.
fn propagate(
    req: System,
    include_unit: bool,
    mut visit: impl FnMut(&DMatrix<f64>) -> Res<()>,
) -> Res<()> {
    let f = companion_matrix(&req.model)?;
    let m = req.model.series.len();
    let s = req.covariance;
    if !(1..=10000).contains(&req.horizon) || s.len() != m || s.iter().any(|row| row.len() != m) {
        return Err("VAR intervals: invalid horizon, level or covariance dimensions".into());
    }
    let sigma = DMatrix::from_fn(m, m, |i, j| s[i][j]);
    if sigma != sigma.transpose() {
        return Err("VAR covariance must be symmetric".into());
    }
    let l = sigma
        .cholesky()
        .ok_or("VAR covariance must be positive definite")?
        .l();
    let mut shock = DMatrix::zeros(f.nrows(), if include_unit { 2 * m } else { m });
    shock.view_mut((0, 0), (m, m)).copy_from(&l);
    if include_unit {
        for i in 0..m {
            shock[(i, i + m)] = 1.;
        }
    }
    for step in 0..req.horizon {
        if step > 0 {
            shock = &f * shock;
        }
        visit(&shock)?;
    }
    Ok(())
}

pub(super) fn widths(raw: &str, _: &str) -> Res<String> {
    use statrs::distribution::{ContinuousCDF, Normal};
    let req: ForecastRequest = serde_json::from_str(raw)?;
    let m = req.system.model.series.len();
    if !(req.level > 0.0 && req.level < 1.0) {
        return Err("VAR intervals: invalid level".into());
    }
    let z = -Normal::new(0., 1.)?.inverse_cdf((1.0 - req.level) / 2.0);
    if !z.is_finite() || z <= 0.0 {
        return Err("VAR level outside numerical range".into());
    }
    let mut variance = vec![0.; m];
    let mut result = Vec::new();
    propagate(req.system, false, |shock| {
        let mut row = Vec::with_capacity(m);
        for (i, v) in variance.iter_mut().enumerate() {
            *v += shock.row(i).norm_squared();
            let se = v.sqrt();
            let half = z * se;
            if !half.is_finite() || half <= 0.0 {
                return Err("VAR interval outside numerical range".into());
            }
            row.push([se, half]);
        }
        result.push(row);
        Ok(())
    })?;
    Ok(serde_json::to_string(&result)?)
}

pub(super) fn dynamics(raw: &str, _: &str) -> Res<String> {
    let req: System = serde_json::from_str(raw)?;
    let m = req.model.series.len();
    if !(2..=64).contains(&m) || req.horizon > 1_000_000 / (m * m) {
        return Err(
            "VAR dynamics: expected 2..64 series and at most 1000000 response cells".into(),
        );
    }
    let mut squares = DMatrix::<f64>::zeros(m, m);
    let mut result = Vec::new();
    propagate(req, true, |shock| {
        for i in 0..m {
            for j in 0..m {
                squares[(i, j)] += shock[(i, j)].powi(2);
            }
            let total = squares.row(i).sum();
            if !total.is_finite() || total <= 0.0 {
                return Err("VAR forecast variance outside numerical range".into());
            }
            for j in 0..m {
                let unit = shock[(i, m + j)];
                if !unit.is_finite() {
                    return Err("non-finite VAR impulse response".into());
                }
                result.push([unit, shock[(i, j)], squares[(i, j)] / total]);
            }
        }
        Ok(())
    })?;
    Ok(serde_json::to_string(&result)?)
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
    #[test]
    fn correlated_innovations() {
        let mut req = json!({"model":{"kind":"var-intercept-v1","series":["a","b"],"history":[0,0],"lag_order":1,"weights":[[9,1,1],[2,0,0]]},"covariance":[[4,1],[1,1]],"level":0.95,"horizon":2});
        let out: Vec<Vec<[f64; 2]>> =
            serde_json::from_str(&widths(&req.to_string(), "").unwrap()).unwrap();
        assert!((out[0][0][1] - 3.91992796908).abs() < 1e-9);
        assert!((out[1][0][0] - 11_f64.sqrt()).abs() < 1e-12);
        for bad in [
            json!([[1, 2], [2, 1]]),
            json!([[1, 0], [1, 1]]),
            json!([[1], [1]]),
        ] {
            req["covariance"] = bad;
            assert!(widths(&req.to_string(), "").is_err());
        }
    }
    #[test]
    fn response_order_and_shares() {
        let mut req = json!({"model":{"kind":"var-intercept-v1","series":["a","b"],"history":[9,8],"lag_order":1,"weights":[[9,0,-1],[2,0,0]]},"covariance":[[4,2],[2,2]],"horizon":2});
        let rows: Vec<[f64; 3]> =
            serde_json::from_str(&dynamics(&req.to_string(), "").unwrap()).unwrap();
        assert_eq!(rows.len(), 8);
        assert_eq!(rows[2], [0., 1., 0.5]);
        assert_eq!(rows[4], [0., -1., 5. / 6.]);
        assert_eq!(rows[5], [-1., -1., 1. / 6.]);
        req["horizon"] = json!(0);
        assert!(dynamics(&req.to_string(), "").is_err());
    }
}
