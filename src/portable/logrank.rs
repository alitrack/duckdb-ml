use super::Res;
use crate::train::km;
use nalgebra::{DMatrix, DVector};
use serde::Deserialize;
use serde_json::json;
use statrs::distribution::{ChiSquared, ContinuousCDF};
use std::collections::BTreeSet;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Data {
    time: Vec<f64>,
    event: Vec<f64>,
    group: Vec<String>,
    #[serde(default)]
    rho: u8,
}

pub(super) fn logrank(s: &str, _: &str) -> Res<String> {
    if !s.trim_start().starts_with('{') {
        return Err("expected a logrank JSON object".into());
    }
    let Data {
        time,
        event,
        group,
        rho,
    } = serde_json::from_str(s)?;
    km::validate(&time, &event)?;
    if rho > 1 || group.len() != time.len() || group.iter().any(|s| s.trim().is_empty()) {
        return Err("expected one nonblank group per row and rho 0 or 1".into());
    }
    let labels: Vec<_> = group.iter().collect::<BTreeSet<_>>().into_iter().collect();
    let k = labels.len();
    if !(2..=64).contains(&k) {
        return Err("logrank requires 2 to 64 groups".into());
    }
    let mut risk = vec![0usize; k];
    let mut rows = Vec::with_capacity(time.len());
    for ((t, e), g) in time.into_iter().zip(event).zip(&group) {
        let j = labels.binary_search(&g).map_err(|_| "unknown group")?;
        risk[j] += 1;
        rows.push((t, e, j));
    }
    rows.sort_by(|a, b| a.0.total_cmp(&b.0));
    let sizes = risk.clone();
    let mut n = rows.len();
    let mut pooled = 1.;
    let mut obs = vec![0.; k];
    let mut exp = vec![0.; k];
    let mut cov = DMatrix::<f64>::zeros(k, k);
    for block in rows.chunk_by(|a, b| a.0 == b.0) {
        // All tied events use the pooled survival just before this time.
        let w = if rho == 0 { 1. } else { pooled };
        let mut d = 0usize;
        for &(_, e, j) in block {
            if e == 1. {
                obs[j] += w;
                d += 1
            }
        }
        if d > 0 {
            let factor = if n > 1 {
                w * w * d as f64 * (n - d) as f64 / (n - 1) as f64
            } else {
                0.
            };
            for i in 0..k {
                let pi = risk[i] as f64 / n as f64;
                exp[i] += w * d as f64 * pi;
                // Hypergeometric covariance as pairwise contributions, with zero row sums.
                for j in 0..i {
                    let v = factor * pi * (risk[j] as f64 / n as f64);
                    cov[(i, i)] += v;
                    cov[(j, j)] += v;
                    cov[(i, j)] -= v;
                    cov[(j, i)] -= v;
                }
            }
            pooled *= (n - d) as f64 / n as f64;
        }
        for &(_, _, j) in block {
            risk[j] -= 1
        }
        n -= block.len();
    }
    if cov.diagonal().iter().any(|&v| v <= 0.) {
        return Err("no informative risk-set overlap for all groups".into());
    }
    // Drop one redundant contrast. Require the entire remaining system to be estimable.
    let df = k - 1;
    let delta = DVector::from_iterator(df, (0..df).map(|j| obs[j] - exp[j]));
    let chol = cov
        .view((0, 0), (df, df))
        .into_owned()
        .cholesky()
        .ok_or("singular logrank covariance")?;
    let chisq = chol
        .l()
        .solve_lower_triangular(&delta)
        .ok_or("unstable logrank covariance")?
        .norm_squared();
    let p = ChiSquared::new(df as f64)?.sf(chisq);
    if !chisq.is_finite() || !p.is_finite() {
        return Err("nonfinite logrank result".into());
    }
    let groups: Vec<_> = (0..k)
        .map(|i| json!({"group":labels[i],"n":sizes[i],"observed":obs[i],"expected":exp[i]}))
        .collect();
    let covariance: Vec<Vec<_>> = (0..k)
        .map(|i| cov.row(i).iter().copied().collect())
        .collect();
    Ok(
        json!({"rho":rho,"groups":groups,"covariance":covariance,"chisq":chisq,"df":df,"p":p})
            .to_string(),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tied_censor_in_risk_set() {
        let a = logrank(
            r#"{"time":[1,1,1,2],"event":[1,1,0,0],"group":["a","a","b","b"]}"#,
            "",
        )
        .unwrap();
        let v: serde_json::Value = serde_json::from_str(&a).unwrap();
        assert!((v["chisq"].as_f64().unwrap() - 3.).abs() < 1e-12);
    }
    #[test]
    fn reject_undefined() {
        for s in [
            r#"{"time":[1,1],"event":[1,1],"group":["a","b"]}"#,
            r#"{"time":[1,2],"event":[0,1],"group":["a","b"]}"#,
            r#"{"time":[1,2],"event":[0,0],"group":["a","b"]}"#,
            r#"{"time":[1,2],"event":[1,0],"group":["a","a"]}"#,
            r#"{"time":[1,2],"event":[1,0],"group":["a"]}"#,
        ] {
            assert!(logrank(s, "").is_err())
        }
    }
}
