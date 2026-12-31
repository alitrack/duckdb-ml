//! Joint Gaussian additive fit. Each smooth has its own roughness penalty.
use super::{thin_plate, Deserialize, Mat, Res, VecD};
use serde_json::json;
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Request {
    rows: Vec<Vec<f64>>,
    names: Vec<String>,
    smooths: Vec<usize>,
    y: Vec<f64>,
    weights: Option<Vec<f64>>,
}

struct System {
    gram: Mat<f64>,
    rhs: VecD<f64>,
    blocks: Vec<std::ops::Range<usize>>,
    n: f64,
    rss: f64,
    full: VecD<f64>,
}
struct Fit {
    beta: VecD<f64>,
    edf: f64,
    gcv: f64,
    term_df: Vec<f64>,
}
impl System {
    fn solve(&self, penalties: &[f64]) -> Res<Fit> {
        let mut a = self.gram.clone();
        for (block, lambda) in self.blocks.iter().zip(penalties) {
            for j in block.clone() {
                a[(j, j)] += lambda;
            }
        }
        let chol = a.cholesky().ok_or("gam: singular joint design")?;
        let beta = chol.solve(&self.rhs);
        let inv = chol.inverse();
        // trace(A^-1 X'WX) = dimension - trace(A^-1 S).
        let term_df: Vec<_> = self
            .blocks
            .iter()
            .zip(penalties)
            .map(|(block, lambda)| {
                1. + block
                    .clone()
                    .map(|j| 1. - lambda * inv[(j, j)])
                    .sum::<f64>()
            })
            .collect();
        let edf = (beta.len() - self.blocks.iter().map(|b| b.len() + 1).sum::<usize>()) as f64
            + term_df.iter().sum::<f64>();
        let diff = &beta - &self.full;
        let loss = self.rss + diff.dot(&(&self.gram * &diff));
        let gcv = loss * self.n / (self.n - edf).powi(2);
        if !gcv.is_finite() || gcv < 0. || !edf.is_finite() || !beta.iter().all(|v| v.is_finite()) {
            return Err("gam: unstable joint solution".into());
        }
        Ok(Fit {
            beta,
            edf,
            gcv,
            term_df,
        })
    }
    // Conditional grid search followed by local refinement, always comparing
    // the unpenalized and effectively linear limits for each term.
    fn optimize(&self) -> Res<Fit> {
        // Start at the linear limit so exact ties favor the simpler fit.
        let mut lambda = vec![32f64.exp(); self.blocks.len()];
        let mut best = self.solve(&lambda)?;
        for _ in 0..50 {
            let old = best.gcv;
            for j in 0..lambda.len() {
                let mut chosen = lambda[j];
                let mut probe = |v: f64| -> Res<f64> {
                    lambda[j] = v;
                    let fit = self.solve(&lambda)?;
                    let score = fit.gcv;
                    if score < best.gcv {
                        best = fit;
                        chosen = v;
                    }
                    Ok(score)
                };
                probe(0.)?;
                let mut mid = 0.;
                let mut grid = f64::INFINITY;
                for i in -32..=32 {
                    let x = i as f64;
                    let score = probe(x.exp())?;
                    if score < grid {
                        grid = score;
                        mid = x;
                    }
                }
                let (mut lo, mut hi) = (mid - 1., mid + 1.);
                for _ in 0..40 {
                    let step = (hi - lo) / 3.;
                    if probe((lo + step).exp())? < probe((hi - step).exp())? {
                        hi -= step;
                    } else {
                        lo += step;
                    }
                }
                lambda[j] = chosen;
            }
            if old - best.gcv <= old * 1e-13 {
                return Ok(best);
            }
        }
        Err("gam: joint GCV did not converge".into())
    }
}
pub(super) fn fit(req: Request) -> Res<String> {
    let Request {
        rows,
        names,
        smooths,
        y,
        weights,
    } = req;
    let n = y.len();
    let q = smooths.len();
    let p = names.len();
    if !(2..=6).contains(&q)
        || p < q
        || p > q + 32
        || smooths.iter().any(|k| !(3..=64).contains(k))
        || names
            .iter()
            .enumerate()
            .any(|(i, s)| s.trim().is_empty() || names[..i].contains(s))
        || n > 20000
        || rows.len() != n
        || rows
            .iter()
            .any(|r| r.len() != p || r.iter().any(|v| !v.is_finite()))
        || y.iter().any(|v| !v.is_finite())
    {
        return Err("gam: invalid joint rows, names or smooth dimensions".into());
    }
    let cols = 1 + p + smooths.iter().map(|k| k - 2).sum::<usize>();
    if cols > 64 || n <= cols {
        return Err(
            "gam: joint design must have at most 64 columns and fewer columns than observations"
                .into(),
        );
    }
    let weights = VecD::from_vec(weights.unwrap_or_else(|| vec![1.; n]));
    let total = weights.sum();
    if weights.len() != n
        || !total.is_finite()
        || weights.iter().any(|w| *w <= 0. || !w.is_finite())
    {
        return Err("gam: invalid joint weights".into());
    }
    let root = weights.map(f64::sqrt);
    let mut design = Mat::from_element(n, cols, 1.);
    let mut blocks = Vec::new();
    let mut bases = Vec::new();
    let mut start = p + 1;
    for (j, &k) in smooths.iter().enumerate() {
        let xs: Vec<_> = rows.iter().map(|r| r[j]).collect();
        let b = thin_plate(&xs, k)?;
        let block = start..start + k - 2;
        for (i, &id) in b.idx.iter().enumerate() {
            design[(i, 1 + j)] = b.knots[id];
            for (a, h) in block.clone().enumerate() {
                design[(i, h)] = b.basis[(id, a)];
            }
        }
        start = block.end;
        blocks.push(block);
        bases.push(b);
    }
    for j in q..p {
        for i in 0..n {
            design[(i, j + 1)] = rows[i][j];
        }
    }
    let means = design.row_mean();
    for j in 1..cols {
        design.column_mut(j).add_scalar_mut(-means[j]);
    }
    for mut col in design.column_iter_mut() {
        col.component_mul_assign(&root);
    }
    // A common scale per penalized block preserves its isotropic penalty.
    let mut scales = VecD::from_fn(cols, |j, _| design.column(j).norm());
    for block in &blocks {
        let scale = scales.rows(block.start, block.len()).max();
        scales.rows_mut(block.start, block.len()).fill(scale);
    }
    if scales.iter().any(|s| !s.is_finite() || *s <= 0.) {
        return Err("gam: degenerate joint column".into());
    }
    for (j, mut col) in design.column_iter_mut().enumerate() {
        col.unscale_mut(scales[j]);
    }
    let y = VecD::from_vec(y);
    let center = y.mean();
    let target = y.add_scalar(-center).component_mul(&root);
    if !target.norm_squared().is_finite() {
        return Err("gam: response overflow".into());
    }
    let gram = design.transpose() * &design;
    let rhs = design.transpose() * &target;
    let sv = design
        .clone()
        .try_svd(true, true, f64::EPSILON, 100000)
        .ok_or("gam: joint SVD failed")?;
    if sv.singular_values.min() <= sv.singular_values.max() * 1e-7 {
        return Err("gam: rank deficient joint design".into());
    }
    let full = sv.solve(&target, 0.)?;
    let rss = (&design * &full - &target).norm_squared();
    let sys = System {
        gram,
        rhs,
        blocks,
        n: n as f64,
        rss,
        full,
    };
    let fit = sys.optimize()?;
    let beta = fit.beta.component_div(&scales);
    let intercept = center + beta[0] - (q..p).map(|j| beta[j + 1] * means[j + 1]).sum::<f64>();
    if !intercept.is_finite() || beta.iter().any(|v| !v.is_finite()) {
        return Err("gam: coefficient overflow".into());
    }
    let mut terms = Vec::new();
    for (j, b) in bases.iter().enumerate() {
        let block = &sys.blocks[j];
        let radial = &b.w * beta.rows(block.start, block.len());
        let linear = beta[j + 1];
        let offset =
            -linear * means[j + 1] - block.clone().map(|h| beta[h] * means[h]).sum::<f64>();
        if !offset.is_finite() || radial.iter().any(|v| !v.is_finite()) {
            return Err("gam: smooth overflow".into());
        }
        terms.push(json!({"kind":"gaussian-tp-v1","origin":b.origin,"span":b.span,"knots":b.knots,"weights":radial.as_slice(),"linear":linear,"intercept":offset}));
    }
    Ok(json!({"n":n,"edf":fit.edf,"gcv":fit.gcv,"smooth_edf":fit.term_df,"model":{"kind":"gaussian-additive-v1","names":names,"intercept":intercept,"terms":terms,"coefficients":beta.rows(q+1,p-q).as_slice()}}).to_string())
}

#[cfg(test)]
mod multi_tests {
    use super::super::gam_gaussian;
    #[test]
    fn joint_fit() {
        let rows: Vec<_> = (1..=96)
            .map(|i| [i as f64 / 96., (i * 37 % 97) as f64 / 97.])
            .collect();
        let y: Vec<_> = rows
            .iter()
            .enumerate()
            .map(|(j, [x, z])| {
                let i = (j + 1) as f64;
                (7. * x).sin()
                    + 0.6 * (5. * z).cos()
                    + 0.14 * (i * 2.1).sin()
                    + 0.1 * (0.61 * i).cos()
            })
            .collect();
        let mut req = serde_json::json!({"smooths":[8,6],"names":["x","z"],"rows":rows,"y":y});
        let fit = |v: &serde_json::Value| gam_gaussian(&v.to_string(), "");
        let r: serde_json::Value = serde_json::from_str(&fit(&req).unwrap()).unwrap();
        assert!(
            (r["edf"].as_f64().unwrap() - 11.04302574028566).abs() < 1e-5,
            "{r}"
        );
        assert!((r["gcv"].as_f64().unwrap() - 0.0185282977098934).abs() < 1e-8);
        req["y"] = serde_json::json!(vec![2.; 96]);
        let constant: serde_json::Value = serde_json::from_str(&fit(&req).unwrap()).unwrap();
        assert!((constant["edf"].as_f64().unwrap() - 3.).abs() < 1e-8);
        assert_eq!(constant["gcv"], 0.0);
        req["names"][1] = "x".into();
        assert!(fit(&req).is_err());
        req["names"][1] = "z".into();
        req["weights"] = serde_json::json!([0]);
        assert!(fit(&req).is_err());
        req["weights"] = serde_json::Value::Null;
        for row in req["rows"].as_array_mut().unwrap() {
            row[1] = row[0].clone();
        }
        assert!(fit(&req).is_err());
    }
}
