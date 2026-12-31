//! Gaussian GAM with one order-two thin plate smooth.
use super::Res;
use nalgebra::{DMatrix as Mat, DVector as VecD, SymmetricEigen};
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    x: Vec<f64>,
    y: Vec<f64>,
    k: Option<usize>,
    at: Option<Vec<f64>>,
    weights: Option<Vec<f64>>,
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
    let Input {
        x,
        y,
        k,
        at,
        weights: prior,
    } = serde_json::from_str(s)?;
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
    if prior.is_some() && at.is_some() {
        return Err("gam: weighted inference is unsupported".into());
    }
    let weighted = prior.is_some();
    let prior = VecD::from_vec(prior.unwrap_or_else(|| vec![1.; n]));
    let total = prior.sum();
    if prior.len() != n || !total.is_finite() || prior.iter().any(|&v| !v.is_finite() || v <= 0.) {
        return Err("gam: require one finite positive weight per row and finite weight sum".into());
    }
    let root = prior.map(f64::sqrt);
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
    let xm = if weighted {
        prior.dot(&x) / total
    } else {
        x.mean()
    };
    let xc = x.add_scalar(-xm).component_mul(&root);
    let y = VecD::from_vec(y);
    let constant = y.iter().all(|v| *v == y[0]);
    let ym = if !weighted {
        y.mean()
    } else if constant {
        y[0]
    } else {
        prior.dot(&y) / total
    };
    let yc = y.add_scalar(-ym).component_mul(&root);
    if !yc.norm_squared().is_finite() {
        return Err("gam: response overflow".into());
    }
    let xx = xc.norm_squared();
    let slope = xc.dot(&yc) / xx;
    let variation = yc.norm_squared();
    let target = &yc - &xc * slope;
    let affine = target.norm_squared() <= 1e-26 * variation;
    let mut means = VecD::zeros(k - 2);
    let mut slopes = VecD::zeros(k - 2);
    for (j, mut v) in b.column_iter_mut().enumerate() {
        // Transform the design and response by sqrt(prior) before projection.
        means[j] = if weighted {
            prior.dot(&v) / total
        } else {
            v.mean()
        };
        v.component_mul_assign(&root);
        slopes[j] = xc.dot(&v) / xx;
        v.axpy(-means[j], &root, 1.);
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
    let rss = (&target - &q * &z).norm_squared();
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
    let weights = &w * coef;
    if ![linear, intercept, edf, gcv]
        .iter()
        .chain(weights.iter())
        .all(|v| v.is_finite())
    {
        return Err("gam: nonfinite result".into());
    }
    let mut out = serde_json::json!({"n":n,"k":k,"edf":edf,"gcv":gcv,"model":{"kind":"gaussian-tp-v1","origin":origin,"span":span,"knots":knots,"weights":weights.as_slice(),"intercept":intercept,"linear":linear}});
    if weighted {
        let rdf = n as f64 - edf;
        let scale = gcv * (rdf / n as f64);
        out["scale_est"] = scale.into();
        // summary.gam centers the square-root-weighted deviations again for R².
        if !constant {
            let residual = target - &q * h.component_mul(&z);
            let ratio = residual.variance() / yc.variance();
            let adj = 1. - ratio * ((n - 1) as f64 / rdf);
            let dev = 1. - residual.norm_squared() / variation;
            if !adj.is_finite() || !dev.is_finite() {
                return Err("gam: unresolved weighted variance".into());
            }
            out["adjusted_r_squared"] = adj.into();
            out["deviance_explained"] = dev.into();
        }
    }
    if let Some(grid) = at {
        use statrs::distribution::{ContinuousCDF, FisherSnedecor, StudentsT};
        if grid.is_empty() || grid.len() > 4096 {
            return Err("gam: expected 1 to 4096 evaluation points".into());
        }
        let nf = n as f64;
        let rdf = nf - edf;
        let scale = gcv * (rdf / nf);
        if affine || scale <= 0. || rss <= 1e-26 * variation {
            return Err(
                "gam: inference requires positive residual variation in the full basis".into(),
            );
        }
        let se0 = (scale / nf).sqrt();
        let t = ym / se0;
        let p = 2. * StudentsT::new(0., 1., rdf)?.sf(t.abs());
        // Nested least-squares comparison on the fixed basis before penalization.
        let df1 = (k - 1) as f64;
        let df2 = (n - k) as f64;
        let f = ((slope * slope * xx + z.norm_squared()) / df1) / (rss / df2);
        let fp = FisherSnedecor::new(df1, df2)?.sf(f);
        let ref_df = (1. + 2. * h.sum() - h.norm_squared()).clamp(1., df1);
        let mut scores = vec![slope * xx.sqrt() / scale.sqrt()];
        scores.extend(
            h.iter()
                .zip(z.iter())
                .map(|(s, y)| s.sqrt() * y / scale.sqrt()),
        );
        let smooth_p = smooth_test(&scores, ref_df, rdf)?;
        let crit = 1.959963984540054;
        let bounds = |mu: f64, se: f64| -> Res<serde_json::Value> {
            let lo = mu - crit * se;
            let hi = mu + crit * se;
            if !lo.is_finite() || !hi.is_finite() {
                return Err("gam: interval overflow".into());
            }
            Ok(serde_json::json!({"estimate":mu,"se":se,"lower":lo,"upper":hi}))
        };
        if ![t, p, f, fp].iter().all(|v| v.is_finite()) {
            return Err("gam: nonfinite inference".into());
        }
        let mut points = Vec::with_capacity(grid.len());
        for value in grid {
            let u = (value - origin) / span;
            let radial = VecD::from_iterator(
                m,
                knots.iter().map(|&a| {
                    if u < 0. {
                        a * a * (a - 3. * u)
                    } else if u > 1. {
                        (1. - a).powi(2) * (1. - a + 3. * (u - 1.))
                    } else {
                        (u - a).abs().powi(3)
                    }
                }),
            );
            let mu = intercept + linear * u + weights.dot(&radial);
            // Conditional posterior covariance in the orthogonalized design.
            let row = w.transpose() * radial - &means - &slopes * (u - xm);
            let v = (&vt * row).component_div(&d);
            let leverage = 1. / nf + (u - xm).powi(2) / xx + h.dot(&v.component_mul(&v));
            let mut interval = bounds(mu, (scale * leverage).sqrt())?;
            interval["x"] = value.into();
            points.push(interval);
        }
        out["inference"] = serde_json::json!({"intercept":bounds(ym,se0)?,"t":t,"p":p,"smooth_p":smooth_p,"smooth_ref_df":ref_df,"basis_f":f,"basis_p":fp,"df1":df1,"df2":df2,"points":points});
    }
    Ok(out.to_string())
}
// Fractional-rank test for a centered smooth. Average the two orientations
// of the last eigendirections, so eigenvector sign choices cannot change p.
fn smooth_test(scores: &[f64], rank: f64, rdf: f64) -> Res<f64> {
    use statrs::distribution::{ContinuousCDF, FisherSnedecor};
    let k = rank.floor() as usize;
    let nu = rank - k as f64;
    if k == 0 || rank > scores.len() as f64 {
        return Err("gam: invalid smooth rank".into());
    }
    let base = scores[..k].iter().map(|x| x * x).sum::<f64>();
    if nu == 0. {
        return Ok(FisherSnedecor::new(rank, rdf)?.sf(base / rank));
    }
    let extra = scores[k];
    let center = base + nu * extra * extra;
    let cross = (2. * nu * (1. - nu)).sqrt() * scores[k - 1] * extra;
    let a = (1. + nu + (1. - nu * nu).sqrt()) / 2.;
    let b = 1. + nu - a;
    let df = rdf.round_ties_even().max(1.);
    // Gil-Pelaez inversion at zero for the difference of independent
    // weighted chi-squares. Log frequency absorbs the 1/t factor.
    let tail = |d: f64, steps: usize| {
        if d <= 0. {
            return 1.;
        }
        let weights = [(1., (k - 1) as f64), (a, 1.), (b, 1.), (-d / df, df)];
        let start = -36. - d.max(1.).ln();
        let end = 36.;
        let step = (end - start) / steps as f64;
        let mut sum = 0.;
        for i in 0..=steps {
            let t = (start + i as f64 * step).exp();
            let mut phase = 0.;
            let mut decay = 0.;
            for (w, mult) in weights {
                // Characteristic function (1 - 2 i w t)^(-mult/2).
                let u = 2. * w * t;
                phase += 0.5 * mult * u.atan();
                decay += mult * (u * u).ln_1p();
            }
            let factor = if i == 0 || i == steps {
                1.
            } else if i % 2 == 0 {
                2.
            } else {
                4.
            };
            sum += factor * phase.sin() * (-0.25 * decay).exp();
        }
        0.5 + sum * step / (3. * std::f64::consts::PI)
    };
    let mut p = 0.;
    for d in [center - cross, center + cross] {
        let v = tail(d, 4096);
        if !(0. - 1e-9..=1. + 1e-9).contains(&v) || (v - tail(d, 2048)).abs() > 1e-8 {
            return Err("gam: smooth tail integration failed".into());
        }
        p += 0.5 * v.clamp(0., 1.);
    }
    Ok(p)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn smooth_orientation() {
        let p = smooth_test(&[1., 2., 0.5], 2.4, 30.).unwrap();
        assert_eq!(p, smooth_test(&[1., -2., 0.5], 2.4, 30.).unwrap());
        // mgcv 1.9-1 testStat(c(3,4,.5),diag(3),diag(c(9,4,1)),rank=2.4,res.df=30)
        assert!((p - 0.1317061871777757).abs() < 1e-5);
    }
    #[test]
    fn prior_weights() {
        let run = |weights: Vec<f64>| {
            gam_gaussian(
                &serde_json::json!({"x":[1,2,3,4,5,6],"y":[2,5,3,6,7,8],"k":4,"weights":weights})
                    .to_string(),
                "",
            )
        };
        for bad in [
            vec![],
            vec![1.; 5],
            vec![1., 2., 3., 4., 5., 0.],
            vec![-1.; 6],
        ] {
            assert!(run(bad).is_err());
        }
        let parse = |v| serde_json::from_str::<serde_json::Value>(&run(v).unwrap()).unwrap();
        let a = parse(vec![1., 2., 3., 1., 2., 3.]);
        let b = parse(vec![2., 4., 6., 2., 4., 6.]);
        assert!((a["edf"].as_f64().unwrap() - b["edf"].as_f64().unwrap()).abs() < 1e-5);
        assert!((2. * a["gcv"].as_f64().unwrap() - b["gcv"].as_f64().unwrap()).abs() < 1e-6);
        assert!(gam_gaussian(
            r#"{"x":[1,2,3,4],"y":[1,2,3,4],"k":3,"weights":[1,2,3,4],"at":[1]}"#,
            ""
        )
        .is_err());
    }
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
        assert!(r.get("inference").is_none());
        let run =
            |at: Vec<f64>| gam_gaussian(&serde_json::json!({"x":x,"y":y,"at":at}).to_string(), "");
        assert!(run(vec![]).is_err());
        assert!(run(vec![0.; 4097]).is_err());
        let report: serde_json::Value = serde_json::from_str(&run(vec![0., 1.]).unwrap()).unwrap();
        assert_eq!(r["model"], report["model"]);
        let a = &report["inference"];
        assert!((a["p"].as_f64().unwrap() - 0.1149693159054919).abs() < 1e-7);
        assert!((a["basis_f"].as_f64().unwrap() - 80.69056192284667).abs() < 1e-6);
        assert!((a["basis_p"].as_f64().unwrap() / 4.413970439910806e-28 - 1.).abs() < 1e-6);
    }
}
