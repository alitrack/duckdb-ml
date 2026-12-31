//! Gaussian GAM with order-two thin plate smooths.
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
    covariates: Option<Vec<Vec<f64>>>,
    names: Option<Vec<String>>,
    evaluate: Option<Evaluation>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Evaluation {
    x: Vec<f64>,
    rows: Vec<Vec<f64>>,
    names: Vec<String>,
}
fn radial_terms(knots: &[f64], u: f64) -> VecD<f64> {
    VecD::from_iterator(
        knots.len(),
        knots.iter().map(|&a| {
            if u < 0. {
                a * a * (a - 3. * u)
            } else if u > 1. {
                (1. - a).powi(2) * (1. - a + 3. * (u - 1.))
            } else {
                (u - a).abs().powi(3)
            }
        }),
    )
}
fn bounds(mu: f64, se: f64) -> Res<serde_json::Value> {
    let crit = 1.959963984540054;

    let lo = mu - crit * se;
    let hi = mu + crit * se;
    if !lo.is_finite() || !hi.is_finite() {
        return Err("gam: interval overflow".into());
    }
    Ok(serde_json::json!({"estimate":mu,"se":se,"lower":lo,"upper":hi}))
}

// Minimize GCV over a log grid and refine the best cell. Compare both limits.
fn choose(d: &VecD<f64>, z: &VecD<f64>, rss: f64, n: f64, fixed: usize) -> (VecD<f64>, f64, f64) {
    let score = |t: f64| {
        let h = d.map(|v| v / (v + t));
        let edf = fixed as f64 + h.sum();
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

struct Basis {
    origin: f64,
    span: f64,
    knots: Vec<f64>,
    idx: Vec<usize>,
    w: Mat<f64>,
    basis: Mat<f64>,
}
fn thin_plate(x: &[f64], k: usize) -> Res<Basis> {
    let mut knots = x.to_vec();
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
    let projector = Mat::identity(k, k) - &c * inv * c.transpose();
    let r = u * projector;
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
    Ok(Basis {
        origin,
        span,
        knots,
        idx,
        w,
        basis,
    })
}
mod multi;
pub(super) fn gam_gaussian(s: &str, _: &str) -> Res<String> {
    let Input {
        x,
        y,
        k,
        at,
        weights: prior,
        covariates,
        names,
        evaluate,
    } = match serde_json::from_str(s) {
        Ok(input) => input,
        Err(err) => {
            if let Ok(input) = serde_json::from_str::<multi::Request>(s) {
                return multi::fit(input);
            }
            return Err(err.into());
        }
    };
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
    let p = names.as_ref().map_or(0, Vec::len);
    match (&covariates, &names) {
        (None, None) => (),
        (Some(rows), Some(labels))
            if (1..=32).contains(&p)
                && n > k + p
                && rows.len() == n
                && labels
                    .iter()
                    .enumerate()
                    .all(|(j, s)| !s.trim().is_empty() && !labels[..j].contains(s))
                && rows
                    .iter()
                    .all(|row| row.len() == p && row.iter().all(|x| x.is_finite())) => {}
        _ => return Err(
            "gam: require 1 to 32 uniquely named finite covariates, one row per x and n > k + p"
                .into(),
        ),
    }
    if p > 0 && at.is_some() {
        return Err("gam: adjusted inference is unsupported".into());
    }
    if let Some(grid) = &evaluate {
        if p == 0
            || names.as_ref() != Some(&grid.names)
            || grid.names.iter().any(|s| s == "(Intercept)")
            || !(1..=4096).contains(&grid.x.len())
            || grid.rows.len() != grid.x.len()
            || grid.x.iter().any(|v| !v.is_finite())
            || grid
                .rows
                .iter()
                .any(|r| r.len() != p || r.iter().any(|v| !v.is_finite()))
        {
            return Err("gam: require 1 to 4096 aligned evaluation rows with matching column names excluding (Intercept)".into());
        }
    }
    let weighted = prior.is_some();
    let prior = VecD::from_vec(prior.unwrap_or_else(|| vec![1.; n]));
    let total = prior.sum();
    if prior.len() != n || !total.is_finite() || prior.iter().any(|&v| !v.is_finite() || v <= 0.) {
        return Err("gam: require one finite positive weight per row and finite weight sum".into());
    }
    let root = prior.map(f64::sqrt);
    let Basis {
        origin,
        span,
        knots,
        idx,
        w,
        basis,
    } = thin_plate(&x, k)?;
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
    let mut target = &yc - &xc * slope;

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
    // Partial out ordinary terms from both the response and penalized basis.
    // Keep the projections to recover coefficients after GCV selection.
    let basis_scale = if p > 0 { b.norm() } else { 0. };
    let mut adjustment = None;
    if let (Some(rows), Some(labels)) = (covariates, names) {
        let mut design = Mat::from_fn(n, p, |i, j| rows[i][j]);
        let raw_mean = VecD::from_fn(p, |j, _| design.column(j).mean());
        let mut centers = VecD::zeros(p);
        let mut trend = VecD::zeros(p);
        let mut norms = VecD::zeros(p);
        for (j, mut v) in design.column_iter_mut().enumerate() {
            centers[j] = prior.dot(&v) / total;
            v.add_scalar_mut(-centers[j]);
            v.component_mul_assign(&root);
            let original = v.norm();
            trend[j] = xc.dot(&v) / xx;
            v.axpy(-trend[j], &xc, 1.);
            norms[j] = v.norm();
            if !norms[j].is_finite()
                || norms[j] <= original * 1e-10
                || rows.iter().all(|row| row[j] == rows[0][j])
            {
                return Err("gam: covariate collinear with intercept or trend".into());
            }
            v.unscale_mut(norms[j]);
        }
        let dec = design
            .clone()
            .try_svd(true, true, f64::EPSILON, 100000)
            .ok_or("gam: covariate decomposition failed")?;
        let tol = dec.singular_values.max() * 1e-10;
        if dec.singular_values.min() <= tol {
            return Err("gam: collinear covariates".into());
        }
        let inverse = dec.pseudo_inverse(tol)?;
        let response = &inverse * &target;
        let projection = &inverse * &b;
        target -= &design * &response;
        b -= &design * &projection;
        adjustment = Some((
            labels, raw_mean, centers, trend, norms, response, projection, inverse,
        ));
    }
    let fixed = 2 + p;
    let affine = target.norm_squared() <= 1e-26 * variation;
    let svd = b
        .try_svd(true, true, f64::EPSILON, 100000)
        .ok_or("gam: design decomposition failed")?;
    let q = svd.u.ok_or("gam: missing left vectors")?;
    let vt = svd.v_t.ok_or("gam: missing right vectors")?;
    let d = svd.singular_values;
    if d.min() <= d.max().max(basis_scale) * 1e-10 {
        return Err("gam: deficient design rank".into());
    }
    let z = q.transpose() * &target;
    let rss = (&target - &q * &z).norm_squared();
    let (h, edf, gcv) = if affine {
        (
            VecD::zeros(k - 2),
            fixed as f64,
            (rss + z.norm_squared()) * (n as f64) / ((n - fixed) as f64).powi(2),
        )
    } else {
        choose(&d.map(|v| v * v), &z, rss, n as f64, fixed)
    };
    let coef = vt.transpose() * h.component_mul(&z).component_div(&d);
    let mut linear = slope - slopes.dot(&coef);
    let mut offset = ym - means.dot(&coef);
    let mut terms = None;
    let mut report = None;
    if let Some((labels, raw_mean, centers, trend, norms, response, projection, inverse)) =
        adjustment
    {
        let beta = (response - &projection * &coef).component_div(&norms);
        linear -= trend.dot(&beta);
        offset -= centers.dot(&beta);
        // Center the smooth over training rows, including for nonuniform prior weights.
        let residual = &target - &q * h.component_mul(&z);
        let centered = (0..n).map(|i| y[i] - residual[i] / root[i]).sum::<f64>() / n as f64;
        let parametric = centered - raw_mean.dot(&beta);
        if !parametric.is_finite() || !beta.iter().all(|v| v.is_finite()) {
            return Err("gam: nonfinite coefficients".into());
        }
        if let Some(grid) = evaluate {
            use statrs::distribution::{ContinuousCDF, StudentsT};
            let rdf = n as f64 - edf;
            let scale = gcv * (rdf / n as f64);
            if affine || scale <= 0. || rss <= 1e-26 * variation {
                return Err(
                    "gam: adjusted inference requires positive full-basis residual variation"
                        .into(),
                );
            }
            let dist = StudentsT::new(0., 1., rdf)?;
            // The design was residualized in three steps. Apply the same transforms
            // to any contrast, then sum variance across the orthogonal blocks.
            let gram = &inverse * inverse.transpose();
            let projected = projection.transpose();
            let radial_map = w.transpose();
            let se = |mass: f64, dx: f64, cov: &VecD<f64>, basis_row: &VecD<f64>| {
                let ordinary = (cov - &centers * mass - &trend * dx).component_div(&norms);
                let row = basis_row - &means * mass - &slopes * dx - &projected * &ordinary;
                let v = (&vt * row).component_div(&d);
                let variance = mass * mass / total
                    + dx * dx / xx
                    + ordinary.dot(&(&gram * &ordinary))
                    + h.dot(&v.component_mul(&v));
                (scale * variance).sqrt()
            };
            let mut params = Vec::with_capacity(p + 1);
            // The centered smooth has zero unweighted mean on training rows.
            // basis is m by (k - 2). idx selects a row per observation.
            let avg = VecD::from_fn(basis.ncols(), |j, _| {
                idx.iter().map(|&i| basis[(i, j)]).sum::<f64>() / n as f64
            });
            for j in 0..=p {
                let mut unit = VecD::zeros(p);
                let (label, mu, sd) = if j == 0 {
                    (
                        "(Intercept)",
                        parametric,
                        se(1., x.mean() - xm, &unit, &avg),
                    )
                } else {
                    unit[j - 1] = 1.;
                    (
                        labels[j - 1].as_str(),
                        beta[j - 1],
                        se(0., 0., &unit, &VecD::zeros(k - 2)),
                    )
                };
                let t = mu / sd;
                let prob = 2. * dist.sf(t.abs());
                if !t.is_finite() || !prob.is_finite() {
                    return Err("gam: nonfinite adjusted test".into());
                }
                let mut value = bounds(mu, sd)?;
                value["term"] = label.into();
                value["t"] = t.into();
                value["p"] = prob.into();
                params.push(value);
            }
            let mut points = Vec::with_capacity(grid.x.len());
            for (value, row) in grid.x.into_iter().zip(grid.rows) {
                let u = (value - origin) / span;
                let basis_row = &radial_map * radial_terms(&knots, u);
                let cov = VecD::from_vec(row);
                let mu = offset + linear * (u - xm) + basis_row.dot(&coef) + cov.dot(&beta);
                let mut point = bounds(mu, se(1., u - xm, &cov, &basis_row))?;
                point["x"] = value.into();
                points.push(point);
            }
            // Restrict the posterior to the centered smooth, including its linear
            // trend. The ordinary coefficients affect the trend covariance.
            let dim = k - 1;
            let center_x = x.mean();
            let design = Mat::from_fn(n, dim, |i, j| {
                root[i]
                    * if j == 0 {
                        x[i] - center_x
                    } else {
                        basis[(idx[i], j - 1)] - avg[j - 1]
                    }
            });
            let r = design.qr().r();
            let partial = trend.component_div(&norms);
            let trend_var = 1. / xx + partial.dot(&(&gram * &partial));
            let trend_load = &projected * &partial - &slopes;
            let mut transform = Mat::identity(dim, dim);
            transform[(0, 0)] = trend_var.sqrt();
            for j in 0..k - 2 {
                let col = vt.row(j).transpose() * (h[j].sqrt() / d[j]);
                transform[(0, j + 1)] = trend_load.dot(&col);
                transform.view_mut((1, j + 1), (k - 2, 1)).copy_from(&col);
            }
            let mut theta = VecD::zeros(dim);
            theta[0] = linear;
            theta.rows_mut(1, k - 2).copy_from(&coef);
            let rank = (1. + 2. * h.sum() - h.norm_squared()).clamp(1., dim as f64);
            let test = adjusted_smooth(&r * transform, &r * theta, scale, rank, rdf)?;
            report = Some((params, points, test));
        }
        terms = Some((labels, beta, parametric));
    }
    let intercept = offset - linear * xm;
    let weights = &w * coef;
    if ![linear, intercept, edf, gcv]
        .iter()
        .chain(weights.iter())
        .all(|v| v.is_finite())
    {
        return Err("gam: nonfinite result".into());
    }
    let mut out = serde_json::json!({"n":n,"k":k,"edf":edf,"gcv":gcv,"model":{"kind":"gaussian-tp-v1","origin":origin,"span":span,"knots":knots,"weights":weights.as_slice(),"intercept":intercept,"linear":linear}});
    if let Some((labels, beta, parametric)) = terms {
        out["model"] = serde_json::json!({"kind":"gaussian-adjusted-v1","smooth":out["model"],"names":labels,"coefficients":beta.as_slice()});
        out["parametric_intercept"] = parametric.into();
    }
    if let Some((params, points, (rank, lo, hi, prob))) = report {
        out["smooth_ref_df"] = rank.into();
        out["smooth_f_low"] = lo.into();
        out["smooth_f_high"] = hi.into();
        out["smooth_p"] = prob.into();
        out["parameters"] = params.into();
        out["points"] = points.into();
    }
    if weighted || p > 0 {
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
        let (_, _, smooth_p) = smooth_test(&scores, ref_df, rdf)?;
        if ![t, p, f, fp].iter().all(|v| v.is_finite()) {
            return Err("gam: nonfinite inference".into());
        }
        let mut points = Vec::with_capacity(grid.len());
        for value in grid {
            let u = (value - origin) / span;
            let radial = radial_terms(&knots, u);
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
// Work on the small QR factor, avoiding an n by n covariance matrix.
fn adjusted_smooth(
    factor: Mat<f64>,
    fitted: VecD<f64>,
    scale: f64,
    rank: f64,
    rdf: f64,
) -> Res<(f64, f64, f64, f64)> {
    if !factor.iter().chain(fitted.iter()).all(|v| v.is_finite()) {
        return Err("gam: nonfinite smooth contrast".into());
    }
    let dec = factor
        .try_svd(true, false, f64::EPSILON, 100000)
        .ok_or("gam: smooth covariance decomposition failed")?;
    let s = dec.singular_values;
    let cutoff = s.max() * f64::EPSILON.powf(0.45);
    let active = s.iter().filter(|&&v| v > cutoff).count();
    let rank = rank.min(active as f64);
    let rotated = dec.u.ok_or("gam: missing smooth vectors")?.transpose() * fitted;
    let scores: Vec<_> = (0..active)
        .map(|i| rotated[i] / s[i] / scale.sqrt())
        .collect();
    let (lo, hi, p) = smooth_test(&scores, rank, rdf)?;
    Ok((rank, lo, hi, p))
}
// Fractional-rank test for a centered smooth. Average the two orientations
// of the last eigendirections, so eigenvector sign choices cannot change p.
fn smooth_test(scores: &[f64], rank: f64, rdf: f64) -> Res<(f64, f64, f64)> {
    use statrs::distribution::{ContinuousCDF, FisherSnedecor};
    let k = rank.floor() as usize;
    let nu = rank - k as f64;
    if k == 0 || rank > scores.len() as f64 {
        return Err("gam: invalid smooth rank".into());
    }
    let base = scores[..k].iter().map(|x| x * x).sum::<f64>();
    if nu == 0. {
        let f = base / rank;
        if !f.is_finite() {
            return Err("gam: nonfinite smooth statistic".into());
        }
        return Ok((f, f, FisherSnedecor::new(rank, rdf)?.sf(f)));
    }
    let extra = *scores
        .get(k)
        .ok_or("gam: missing fractional smooth score")?;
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
    Ok((
        (center - cross.abs()) / rank,
        (center + cross.abs()) / rank,
        p,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn smooth_rank_reduction() {
        let mut factor = Mat::zeros(3, 3);
        factor[(0, 0)] = 2.;
        let fitted = VecD::from_vec(vec![4., 0., 0.]);
        let (df, lo, hi, p) =
            adjusted_smooth(factor.clone(), fitted.clone(), 1., 2.4, 30.).unwrap();
        assert_eq!((df, lo, hi), (1., 4., 4.));
        assert!((0.0..1.0).contains(&p));
        factor[(0, 0)] = 0.;
        assert!(adjusted_smooth(factor, fitted, 1., 2.4, 30.).is_err());
        assert!(smooth_test(&[2.], 1.2, 30.).is_err());
    }
    #[test]
    fn smooth_orientation() {
        let p = smooth_test(&[1., 2., 0.5], 2.4, 30.).unwrap();
        assert_eq!(p, smooth_test(&[1., -2., 0.5], 2.4, 30.).unwrap());
        // mgcv 1.9-1 testStat(c(3,4,.5),diag(3),diag(c(9,4,1)),rank=2.4,res.df=30)
        assert!((p.2 - 0.1317061871777757).abs() < 1e-5);
    }
    #[test]
    fn adjusted_inference() {
        let input = serde_json::json!({"x":[1,2,3,4,5,6],"y":[1,4,3,8,1,5],"k":3,"names":["a"],"covariates":[[0],[1],[0],[1],[0],[1]]});
        let fit = |s: &serde_json::Value| gam_gaussian(&s.to_string(), "");
        let mut bare = input.clone();
        bare.as_object_mut().unwrap().remove("covariates");
        bare.as_object_mut().unwrap().remove("names");
        bare["evaluate"] = serde_json::json!({"names":[],"x":[1],"rows":[[]]});
        assert!(fit(&bare).is_err());
        let mut req = input.clone();
        req["evaluate"] = serde_json::json!({"names":["a"],"x":[0,7],"rows":[[0],[1]]});
        let result: serde_json::Value = serde_json::from_str(&fit(&req).unwrap()).unwrap();
        let plain: serde_json::Value = serde_json::from_str(&fit(&input).unwrap()).unwrap();
        assert_eq!(result["model"], plain["model"]);
        assert!(plain.get("smooth_p").is_none());
        let prob = result["smooth_p"].as_f64().unwrap();
        assert!((0.0..=1.0).contains(&prob));
        assert!(
            result["smooth_f_low"].as_f64().unwrap() <= result["smooth_f_high"].as_f64().unwrap()
        );
        assert_eq!(result["parameters"].as_array().unwrap().len(), 2);
        assert!(result["points"][1]["se"].as_f64().unwrap() > 0.);
        req["evaluate"]["names"] = serde_json::json!(["wrong"]);
        assert!(fit(&req).is_err());
        req["evaluate"]["names"] = serde_json::json!(["a"]);
        req["evaluate"]["rows"] = serde_json::json!([[0]]);
        assert!(fit(&req).is_err());
    }
    #[test]
    fn covariate_validation() {
        let run = |v: Vec<f64>| {
            gam_gaussian(&serde_json::json!({"x":[1,2,3,4,5,6],"y":[1,4,3,8,1,5],"k":3,"names":["a"],"covariates":v.into_iter().map(|x|vec![x]).collect::<Vec<_>>()}).to_string(),"")
        };
        assert!(run(vec![0., 1., 0., 1., 0., 1.]).is_ok());
        for v in [vec![1.; 6], vec![1., 2., 3., 4., 5., 6.], vec![0., 1.]] {
            assert!(run(v).is_err());
        }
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
