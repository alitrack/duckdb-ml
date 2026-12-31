//! Unweighted Gaussian GAM with one order-two thin plate smooth.
use super::Res;
use nalgebra::{DMatrix as Mat, DVector as VecD, SymmetricEigen};
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    x: Vec<f64>,
    y: Vec<f64>,
    k: Option<usize>,
}

// Minimize GCV over a log grid and refine the best cell. Compare both limits.
fn choose(d: &VecD<f64>, z: &VecD<f64>, rss: f64, n: f64) -> (VecD<f64>, f64, f64) {
    let score = |t: f64| {
        let h = d.map(|v| v / (v + t));
        let edf = 2. + h.sum();
        let loss = rss + (z - z.component_mul(&h)).norm_squared();
        (h, edf, loss * n / (n - edf).powi(2))
    };
    let mut best = score(f64::INFINITY);
    if score(0.).2 < best.2 {
        best = score(0.);
    }
    let mut mid = 0.;
    for j in -160..=160 {
        let a = j as f64 / 4.;
        let v = score(a.exp());
        if v.2 < best.2 {
            best = v;
            mid = a;
        }
    }
    let (mut lo, mut hi) = (mid - 0.25, mid + 0.25);
    for _ in 0..60 {
        let a = (2. * lo + hi) / 3.;
        let b = (lo + 2. * hi) / 3.;
        if score(a.exp()).2 < score(b.exp()).2 {
            hi = b;
        } else {
            lo = a;
        }
    }
    for v in [score(lo.exp()), score(f64::INFINITY)] {
        if v.2 < best.2 {
            best = v;
        }
    }
    best
}

pub(super) fn gam_gaussian(s: &str, _: &str) -> Res<String> {
    let Input { x, y, k } = serde_json::from_str(s)?;
    let n = x.len();
    let k = k.unwrap_or(10);
    if n != y.len()
        || n > 20000
        || !(3..=64).contains(&k)
        || n <= k
        || x.iter().chain(&y).any(|v| !v.is_finite())
    {
        return Err("gam: require finite aligned x,y with 3 <= k <= 64 and k < n <= 20000".into());
    }
    let mut knots = x.clone();
    knots.sort_by(f64::total_cmp);
    knots.dedup();
    let m = knots.len();
    if m < k || m > 512 {
        return Err("gam: require k through 512 distinct x values".into());
    }
    let origin = knots[0];
    let span = knots[m - 1] - origin;
    if !span.is_finite() {
        return Err("gam: range overflow".into());
    }
    let idx: Vec<_> = x.iter().map(|v| knots.partition_point(|w| w < v)).collect();
    for v in &mut knots {
        *v = (*v - origin) / span;
    }
    if knots.windows(2).any(|p| p[0] >= p[1]) {
        return Err("gam: unresolved input spacing".into());
    }
    let kernel = Mat::from_fn(m, m, |i, j| (knots[i] - knots[j]).abs().powi(3));
    // Keep the k largest absolute eigenvalues, then enforce zero mass and first moment.
    let eig = SymmetricEigen::try_new(kernel.clone(), f64::EPSILON, 100000)
        .ok_or("gam: eigensolver failed")?;
    let mut order: Vec<_> = (0..m).collect();
    order.sort_by(|&i, &j| {
        eig.eigenvalues[j]
            .abs()
            .total_cmp(&eig.eigenvalues[i].abs())
    });
    let u = eig.eigenvectors.select_columns(&order[..k]);
    let c = u.transpose() * Mat::from_fn(m, 2, |i, j| if j == 0 { 1. } else { knots[i] });
    let inv = (c.transpose() * &c)
        .try_inverse()
        .ok_or("gam: singular constraints")?;
    let p = Mat::identity(k, k) - &c * inv * c.transpose();
    let r = u * p;
    let pen = SymmetricEigen::try_new(r.transpose() * &kernel * &r, f64::EPSILON, 100000)
        .ok_or("gam: penalty decomposition failed")?;
    let keep: Vec<_> = (0..k)
        .filter(|&j| pen.eigenvalues[j] > pen.eigenvalues.max() * 1e-12)
        .collect();
    if keep.len() != k - 2 {
        return Err("gam: deficient penalty rank".into());
    }
    let mut w = r * pen.eigenvectors.select_columns(&keep);
    for (j, &col) in keep.iter().enumerate() {
        w.column_mut(j).scale_mut(1. / pen.eigenvalues[col].sqrt());
    }
    let basis = kernel * &w;
    let mut b = Mat::from_fn(n, k - 2, |i, j| basis[(idx[i], j)]);
    // Remove the unpenalized intercept and linear trend before SVD.
    let x = VecD::from_fn(n, |i, _| knots[idx[i]]);
    let xm = x.mean();
    let xc = x.add_scalar(-xm);
    let y = VecD::from_vec(y);
    let ym = y.mean();
    let yc = y.add_scalar(-ym);
    if !yc.norm_squared().is_finite() {
        return Err("gam: response overflow".into());
    }
    let xx = xc.norm_squared();
    let slope = xc.dot(&yc) / xx;
    let variation = yc.norm_squared();
    let target = yc - &xc * slope;
    let affine = target.norm_squared() <= 1e-26 * variation;
    let mut means = VecD::zeros(k - 2);
    let mut slopes = VecD::zeros(k - 2);
    for (j, mut v) in b.column_iter_mut().enumerate() {
        means[j] = v.mean();
        slopes[j] = xc.dot(&v) / xx;
        v.add_scalar_mut(-means[j]);
        v.axpy(-slopes[j], &xc, 1.);
    }
    let svd = b
        .try_svd(true, true, f64::EPSILON, 100000)
        .ok_or("gam: design decomposition failed")?;
    let q = svd.u.ok_or("gam: missing left vectors")?;
    let vt = svd.v_t.ok_or("gam: missing right vectors")?;
    let d = svd.singular_values;
    if d.min() <= d.max() * 1e-10 {
        return Err("gam: deficient design rank".into());
    }
    let z = q.transpose() * &target;
    let rss = (target - &q * &z).norm_squared();
    let (h, edf, gcv) = if affine {
        (
            VecD::zeros(k - 2),
            2.0,
            (rss + z.norm_squared()) * (n as f64) / ((n - 2) as f64).powi(2),
        )
    } else {
        choose(&d.map(|v| v * v), &z, rss, n as f64)
    };
    let coef = vt.transpose() * h.component_mul(&z).component_div(&d);
    let linear = slope - slopes.dot(&coef);
    let intercept = ym - means.dot(&coef) - linear * xm;
    let weights = w * coef;
    if ![linear, intercept, edf, gcv]
        .iter()
        .chain(weights.iter())
        .all(|v| v.is_finite())
    {
        return Err("gam: nonfinite result".into());
    }
    Ok(serde_json::json!({"n":n,"k":k,"edf":edf,"gcv":gcv,"model":{"kind":"gaussian-tp-v1","origin":origin,"span":span,"knots":knots,"weights":weights.as_slice(),"intercept":intercept,"linear":linear}}).to_string())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_invalid() {
        for s in [
            r#"{"x":[1,2],"y":[1]}"#,
            r#"{"x":[1,1,2,2],"y":[1,2,3,4],"k":3}"#,
            r#"{"x":[1,2,3,4],"y":[1,2,3,4],"k":3,"bs":"ps"}"#,
        ] {
            assert!(gam_gaussian(s, "").is_err());
        }
    }
    #[test]
    fn affine_limit() {
        for y in [[2., 2., 2., 2., 2.], [2., 4., 6., 8., 10.]] {
            let output = gam_gaussian(
                &serde_json::json!({"x":[1,2,3,4,5],"y":y,"k":4}).to_string(),
                "",
            )
            .unwrap();
            let r: serde_json::Value = serde_json::from_str(&output).unwrap();
            assert_eq!(r["edf"], 2.0);
            assert!(r["gcv"].as_f64().unwrap() < 1e-24);
        }
    }
    #[test]
    fn reference() {
        let x: Vec<_> = (1..=64).map(|i| i as f64 / 64.).collect();
        let y: Vec<_> = x
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let j = (i + 1) as f64;
                (7. * v).sin() + 0.22 * (2.1 * j).cos() + 0.15 * (0.7 * j).sin()
            })
            .collect();
        let fit = gam_gaussian(&serde_json::json!({"x":x,"y":y}).to_string(), "").unwrap();
        let r: serde_json::Value = serde_json::from_str(&fit).unwrap();
        assert!(
            (r["edf"].as_f64().unwrap() - 6.51298814).abs() < 0.001,
            "{fit}"
        );
        assert!((r["gcv"].as_f64().unwrap() - 0.043849197093).abs() < 1e-8);
    }
}
