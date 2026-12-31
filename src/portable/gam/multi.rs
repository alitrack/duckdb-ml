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
    evaluate: Option<Grid>,
    groups: Option<Vec<String>>,
    #[serde(default)]
    by_level: bool,
    #[serde(default)]
    compare_first_two: bool,
    #[serde(default)]
    all_bands: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Grid {
    names: Vec<String>,
    rows: Vec<Vec<f64>>,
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
    inverse: Mat<f64>,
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
            inverse: inv,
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
// Group ordinary design columns by their original variable. Both coefficients
// and covariance are in the same scaled coordinates, so the Wald form is invariant.
fn wald(
    beta: &VecD<f64>,
    inverse: &Mat<f64>,
    q: usize,
    groups: &[String],
    scale: f64,
    rdf: f64,
) -> Res<Vec<serde_json::Value>> {
    use statrs::distribution::{ContinuousCDF, FisherSnedecor};
    let mut tests = Vec::new();
    for (i, name) in groups.iter().enumerate() {
        if groups[..i].contains(name) {
            continue;
        }
        let ix: Vec<_> = groups
            .iter()
            .enumerate()
            .filter(|(_, v)| *v == name)
            .map(|(j, _)| 1 + q + j)
            .collect();
        let df = ix.len();
        let b = beta.select_rows(&ix);
        let cov = inverse.select_rows(&ix).select_columns(&ix);
        let chol = cov
            .cholesky()
            .ok_or("gam: singular ordinary term covariance")?;
        let f = b.dot(&chol.solve(&b)) / scale / df as f64;
        if !f.is_finite() || f < 0. {
            return Err("gam: unstable ordinary term statistic".into());
        }
        let p = FisherSnedecor::new(df as f64, rdf)?.sf(f);
        if !p.is_finite() {
            return Err("gam: invalid ordinary term probability".into());
        }
        tests.push(json!({"term":name,"df":df,"f":f,"p":p}));
    }
    Ok(tests)
}
fn inactive(blocks: &[std::ops::Range<usize>], level: usize) -> impl Iterator<Item = usize> + '_ {
    blocks
        .iter()
        .enumerate()
        .filter(move |(j, _)| j + 1 != level)
        .flat_map(|(j, b)| std::iter::once(j + 1).chain(b.clone()))
}

// Full-basis partial F test of equal centered functions. Leave offsets
// and all other groups unrestricted. For X = U S V', C V S^-1 is a
// covariance factor for the unpenalized contrast in scaled coordinates.
fn shape_test(
    sys: &System,
    scales: &VecD<f64>,
    vt: &Mat<f64>,
    singular: &VecD<f64>,
    pair: [usize; 2],
) -> Res<serde_json::Value> {
    use statrs::distribution::{ContinuousCDF, FisherSnedecor};
    let df = sys.blocks[0].len() + 1;
    let residual = sys.n - scales.len() as f64;
    let mut c = Mat::zeros(df, scales.len());
    for (j, sign) in [(pair[0], 1.), (pair[1], -1.)] {
        for (i, h) in std::iter::once(j + 1)
            .chain(sys.blocks[j].clone())
            .enumerate()
        {
            c[(i, h)] = sign / scales[h];
        }
    }
    let delta = &c * &sys.full;
    let mut factor = c * vt.transpose();
    for (mut col, s) in factor.column_iter_mut().zip(singular.iter()) {
        col.unscale_mut(*s);
    }
    let cov = &factor * factor.transpose();
    let chol = cov.cholesky().ok_or("gam: singular shape covariance")?;
    let f = delta.dot(&chol.solve(&delta)) / df as f64 / (sys.rss / residual);
    if !f.is_finite() || f < 0. {
        return Err("gam: invalid shape F".into());
    }
    let p = FisherSnedecor::new(df as f64, residual)?.sf(f);
    if !p.is_finite() {
        return Err("gam: invalid shape probability".into());
    }
    Ok(json!({"df1":df,"df2":residual,"f":f,"p":p}))
}

pub(super) fn fit(req: Request) -> Res<String> {
    let Request {
        rows,
        names,
        smooths,
        y,
        weights,
        evaluate,
        mut groups,
        by_level,
        compare_first_two,
        all_bands,
    } = req;
    let n = y.len();
    let q = smooths.len();
    // A by-level input row contains x and a one-based level index. Fit q
    // masked smooths plus q-1 treatment indicators under a single GCV criterion.
    if by_level {
        if !(2..=6).contains(&q) || names.len() != q || groups.is_some() || evaluate.is_none() {
            return Err("gam: invalid by-level specification".into());
        }
        groups = Some(vec!["group".into(); q - 1]);
    }
    if all_bands && (!by_level || compare_first_two || smooths.iter().any(|v| *v != smooths[0])) {
        return Err("gam: simultaneous bands require a common by-level basis".into());
    }
    if compare_first_two && (!by_level || smooths[0] != smooths[1]) {
        return Err("gam: comparison needs two group smooths with a common basis".into());
    }
    let p = if by_level { 2 * q - 1 } else { names.len() };
    let invalid = |r: &Vec<f64>| {
        r.iter().any(|v| !v.is_finite())
            || if by_level {
                r.len() != 2 || r[1].fract() != 0. || !(1.0..=q as f64).contains(&r[1])
            } else {
                r.len() != p
            }
    };

    if !(1..=6).contains(&q)
        || (q == 1 && groups.is_none())
        || p < q
        || p > q + 32
        || smooths.iter().any(|k| !(3..=64).contains(k))
        || names
            .iter()
            .enumerate()
            .any(|(i, s)| s.trim().is_empty() || names[..i].contains(s))
        || n > 20000
        || rows.len() != n
        || rows.iter().any(invalid)
        || y.iter().any(|v| !v.is_finite())
    {
        return Err("gam: invalid joint rows, names or smooth dimensions".into());
    }
    if let Some(labels) = &groups {
        if evaluate.is_none()
            || labels.is_empty()
            || labels.len() != p - q
            || labels.iter().any(|s| s.trim().is_empty())
        {
            return Err(
                "gam: expected one group per ordinary column and an evaluation grid".into(),
            );
        }
    }
    if let Some(grid) = &evaluate {
        if grid.names != names
            || !(1..=4096).contains(&grid.rows.len())
            || grid.rows.iter().any(invalid)
        {
            return Err(
                "gam: require 1 to 4096 finite joint evaluation rows with matching column order"
                    .into(),
            );
        }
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
        let xs: Vec<_> = rows
            .iter()
            .map(|r| r[if by_level { 0 } else { j }])
            .collect();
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
            design[(i, j + 1)] = if by_level {
                u8::from(rows[i][1] as usize == j - q + 2) as f64
            } else {
                rows[i][j]
            };
        }
    }
    let means = design.row_mean();
    for j in 1..cols {
        design.column_mut(j).add_scalar_mut(-means[j]);
    }
    // Center the common basis on all training x values before masking.
    if by_level {
        for (i, row) in rows.iter().enumerate() {
            for h in inactive(&blocks, row[1] as usize) {
                design[(i, h)] = 0.;
            }
        }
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
    let design_row = |row: &[f64]| {
        let mut v = VecD::zeros(cols);
        v[0] = 1.;
        for (j, b) in bases.iter().enumerate() {
            let z = (row[if by_level { 0 } else { j }] - b.origin) / b.span;
            v[j + 1] = z;
            let h = &sys.blocks[j];
            let basis = b.w.tr_mul(&super::radial_terms(&b.knots, z));
            v.rows_mut(h.start, h.len()).copy_from(&basis);
        }
        for j in q..p {
            v[j + 1] = if by_level {
                u8::from(row[1] as usize == j - q + 2) as f64
            } else {
                row[j]
            };
        }
        for j in 1..cols {
            v[j] -= means[j];
        }
        if by_level {
            for h in inactive(&sys.blocks, row[1] as usize) {
                v[h] = 0.;
            }
        }
        v.component_div_assign(&scales);
        v
    };
    if all_bands {
        use statrs::distribution::{ContinuousCDF, FisherSnedecor};
        let grid = evaluate.as_ref().ok_or("gam: missing band grid")?;
        if !rss.is_finite() || rss <= 1e-26 * target.norm_squared() {
            return Err("gam: bands require positive full-basis residual variation".into());
        }
        let m = q * (q - 1) / 2;
        let k = smooths[0] as f64;
        let df = sys.n - cols as f64;
        // For one pair all mean differences lie in the same k-dimensional
        // contrast space (offset plus k-1 smooth coefficients).
        let dist = FisherSnedecor::new(k, df)?;
        let tail = 0.05 / m as f64;
        let quantile = dist.inverse_cdf(1. - tail);
        let critical = (k * quantile).sqrt();
        if !critical.is_finite()
            || critical <= 0.
            || !(0.0..=1e-8).contains(&(dist.sf(quantile) - tail).abs())
        {
            return Err("gam: unstable simultaneous critical value".into());
        }
        let vt = sv.v_t.as_ref().ok_or("gam: missing singular vectors")?;
        let rows: Vec<Vec<_>> = grid
            .rows
            .iter()
            .map(|row| {
                (1..=q)
                    .map(|level| design_row(&[row[0], level as f64]))
                    .collect()
            })
            .collect();
        let mut pairs = Vec::with_capacity(m);
        for a in 0..q {
            for b in a + 1..q {
                let test = shape_test(&sys, &scales, vt, &sv.singular_values, [a, b])?;
                let mut band = Vec::with_capacity(grid.rows.len());
                for (row, levels) in grid.rows.iter().zip(&rows) {
                    let x = row[0];
                    let delta = &levels[a] - &levels[b];
                    let estimate = delta.dot(&sys.full);
                    let se = (sys.rss / df).sqrt()
                        * (vt * &delta).component_div(&sv.singular_values).norm();
                    let lower = estimate - critical * se;
                    let upper = estimate + critical * se;
                    if !lower.is_finite() || !upper.is_finite() {
                        return Err("gam: simultaneous band overflow".into());
                    }
                    band.push(
                        json!({"x":x,"estimate":estimate,"se":se,"lower":lower,"upper":upper}),
                    );
                }
                pairs.push(json!({"left_group":names[a],"right_group":names[b],"shape_test":test,"band":band}));
            }
        }
        super::super::binary::comparison::adjust(&mut pairs, "shape_test");
        return Ok(json!({"n":n,"critical":critical,"pairs":pairs}).to_string());
    }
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
    let mut report = json!({"n":n,"edf":fit.edf,"gcv":fit.gcv,"smooth_edf":fit.term_df,"model":{"kind":"gaussian-additive-v1","names":names,"intercept":intercept,"terms":terms,"coefficients":beta.rows(q+1,p-q).as_slice()}});
    if by_level {
        report["model"]["kind"] = "gaussian-by-v1".into();
    }
    if let Some(grid) = evaluate {
        let rdf = n as f64 - fit.edf;
        let scale = fit.gcv * rdf / n as f64;
        if !scale.is_finite() || scale <= 0. || sys.rss <= 1e-26 * target.norm_squared() {
            return Err(
                "gam: joint inference requires positive full-basis residual variation".into(),
            );
        }
        // F maps unpenalized least-squares coefficients to penalized ones.
        // Keep cross-block products when computing the diagonal of 2F-F².
        let f = &fit.inverse * &sys.gram;
        let reference = 2. * &f - &f * &f;
        let mut tests = Vec::with_capacity(q);
        for (j, block) in sys.blocks.iter().enumerate() {
            let ix: Vec<_> = std::iter::once(j + 1).chain(block.clone()).collect();
            let rank = ix.iter().map(|&i| reference[(i, i)]).sum::<f64>();
            if !rank.is_finite() {
                return Err("gam: unstable smooth rank".into());
            }
            let r = design.select_columns(&ix).qr().r();
            let cov = fit.inverse.select_rows(&ix).select_columns(&ix);
            let l = cov.cholesky().ok_or("gam: singular smooth covariance")?.l();
            let (df, lo, hi, prob) = super::adjusted_smooth(
                &r * l,
                &r * fit.beta.select_rows(&ix),
                scale,
                rank.clamp(1., ix.len() as f64),
                rdf,
            )?;
            tests.push(json!({"term":names[j],"edf":fit.term_df[j],"ref_df":df,"f_low":lo,"f_high":hi,"p":prob}));
        }
        // Use unweighted new rows with training centering and scaling. The
        // full quadratic form includes intercept and between-term covariance.
        let mut points = Vec::with_capacity(grid.rows.len());
        let interval = |v: &VecD<f64>, offset: f64| -> Res<serde_json::Value> {
            let variance = scale * v.dot(&(&fit.inverse * v));
            if !variance.is_finite() || variance < 0. {
                return Err("gam: invalid joint variance".into());
            }
            super::bounds(offset + v.dot(&fit.beta), variance.sqrt())
        };
        let mut differences = Vec::new();
        for row in grid.rows {
            let v = design_row(&row);
            points.push(interval(&v, center)?);
            if compare_first_two {
                let delta = design_row(&[row[0], 1.]) - design_row(&[row[0], 2.]);
                differences.push(interval(&delta, 0.)?);
            }
        }
        if compare_first_two {
            report["shape_test"] = shape_test(
                &sys,
                &scales,
                sv.v_t.as_ref().ok_or("gam: missing singular vectors")?,
                &sv.singular_values,
                [0, 1],
            )?;
            report["differences"] = differences.into();
        }
        if let Some(labels) = groups {
            report["ordinary_tests"] =
                wald(&fit.beta, &fit.inverse, q, &labels, scale, rdf)?.into();
        }
        report["tests"] = tests.into();
        report["points"] = points.into();
        report["scale_est"] = scale.into();
        report["residual_df"] = rdf.into();
    }
    Ok(report.to_string())
}

#[cfg(test)]
mod multi_tests {
    use super::super::gam_gaussian;
    #[test]
    fn parallel_curves() {
        let mut v = serde_json::json!({"names":["A","B"],"smooths":[5,5],"by_level":true,"compare_first_two":true,
        "rows":(0..60).map(|i|[i/2,1+i%2]).collect::<Vec<_>>(),
        "y":(0..60).map(|i|((i/2) as f64*0.2).sin()+2.*(i%2) as f64+0.1*((i/2) as f64).cos()).collect::<Vec<_>>(),
        "evaluate":{"rows":[[10,1],[11,1]],"names":["A","B"]}});
        let fit = |v: &serde_json::Value| gam_gaussian(&v.to_string(), "");
        let r: serde_json::Value = serde_json::from_str(&fit(&v).unwrap()).unwrap();
        assert!(r["shape_test"]["p"].as_f64().unwrap() > 0.99999);
        assert!((r["differences"][0]["estimate"].as_f64().unwrap() + 2.).abs() < 1e-6);
        let mut all = v.clone();
        all["compare_first_two"] = false.into();
        all["all_bands"] = true.into();
        let bands: serde_json::Value = serde_json::from_str(&fit(&all).unwrap()).unwrap();
        let pair = &bands["pairs"][0];
        assert_eq!(pair["shape_test"]["p"], pair["shape_test"]["holm"]);
        assert!((pair["band"][0]["estimate"].as_f64().unwrap() + 2.).abs() < 1e-9);
        assert!(pair["band"][0]["upper"].as_f64().unwrap() < 0.);
        all["smooths"][1] = 4.into();
        assert!(fit(&all).is_err());
        v["smooths"][1] = 4.into();
        assert!(fit(&v).is_err());
        v["smooths"][1] = 5.into();
        v["by_level"] = false.into();
        assert!(fit(&v).is_err());
    }
    #[test]
    fn by_group() {
        let mut v = serde_json::json!({"names":["A","B"],"smooths":[4,4],"by_level":true,
        "rows":(0..48).map(|i|[i/2,1+i%2]).collect::<Vec<_>>(),
        "y":(0..48).map(|i|(i as f64*0.24).sin()+3.*(i%2) as f64+0.1*(i as f64).cos()).collect::<Vec<_>>(),
        "evaluate":{"rows":[[10,1],[10,2]],"names":["A","B"]}});
        let fit = |v: &serde_json::Value| gam_gaussian(&v.to_string(), "");
        let r: serde_json::Value = serde_json::from_str(&fit(&v).unwrap()).unwrap();
        assert_eq!(r["model"]["kind"], "gaussian-by-v1");
        assert!(
            (r["points"][1]["estimate"].as_f64().unwrap()
                - r["points"][0]["estimate"].as_f64().unwrap()
                - 3.)
                .abs()
                < 0.5
        );
        for bad in [0., 1.5, 3.] {
            v["evaluate"]["rows"][0][1] = bad.into();
            assert!(fit(&v).is_err());
        }
    }
    #[test]
    fn grouped_wald() {
        let beta = super::VecD::from_vec(vec![0., 0., 1., 2.]);
        let mut cov = super::Mat::identity(4, 4);
        cov[(2, 3)] = 0.5;
        cov[(3, 2)] = 0.5;
        let tests = super::wald(&beta, &cov, 1, &["arm".into(), "arm".into()], 1., 30.).unwrap();
        assert_eq!(tests.len(), 1);
        assert_eq!(tests[0]["df"], 2);
        assert!((tests[0]["f"].as_f64().unwrap() - 2.).abs() < 1e-12);
        assert!((tests[0]["p"].as_f64().unwrap() - (30f64 / 34.).powi(15)).abs() < 1e-12);
    }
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
        let mut request = req.clone();
        request["evaluate"] = serde_json::json!({"rows":[[-0.1,0.6]],"names":["x","z"]});
        let report: serde_json::Value = serde_json::from_str(&fit(&request).unwrap()).unwrap();
        assert_eq!(r["model"], report["model"]);
        assert!(r.get("tests").is_none());
        assert!((report["points"][0]["se"].as_f64().unwrap() - 0.1411963489144136).abs() < 1e-6);
        assert!((report["tests"][1]["ref_df"].as_f64().unwrap() - 4.608467535549551).abs() < 1e-5);
        for bad in [
            serde_json::json!({"rows":[[1,2]],"names":["z","x"]}),
            serde_json::json!({"rows":[[1]],"names":["x","z"]}),
            serde_json::json!({"rows":[],"names":["x","z"]}),
        ] {
            request["evaluate"] = bad;
            assert!(fit(&request).is_err());
        }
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
