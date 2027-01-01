//! Cox proportional hazards regression — MADlib `cox_prop_hazards`
//! counterpart (partial likelihood, Breslow or Efron ties).
//!
//! h(t|x) = h0(t)·exp(w·x); negative log partial likelihood
//! Breslow NLL = −Σ_{i:e_i=1} [w·x_i − log Σ_{j∈R(t_i)} exp(w·x_j)]
//! optimized by full-batch gradient ascent on the partial log-likelihood.
//! `predict` returns the relative risk exp(w·x) (MADlib `cox_predict`).
//!
//! Blob layout: u32 d · d×f64 weights

#[derive(Clone, Copy, Default, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Ties {
    #[default]
    Breslow,
    Efron,
}

/// Trained Cox model.
pub struct CoxModel {
    pub weights: Vec<f64>,
    pub n_features: usize,
}

/// `time` > 0 event times; `event` ∈ {0,1} censoring flags.
pub fn train(
    x: &[Vec<f64>],
    time: &[f64],
    event: &[f64],
    lr: f64,
    max_epochs: usize,
) -> Result<CoxModel, String> {
    train_with_ties(x, time, event, lr, max_epochs, Ties::Breslow)
}
pub fn train_with_ties(
    x: &[Vec<f64>],
    time: &[f64],
    event: &[f64],
    lr: f64,
    max_epochs: usize,
    ties: Ties,
) -> Result<CoxModel, String> {
    if x.is_empty() || x.len() != time.len() || time.len() != event.len() {
        return Err("empty or mismatched data".into());
    }
    let n = x.len();
    let d = x[0].len();
    if d == 0 {
        return Err("zero features".into());
    }
    if !lr.is_finite() || lr <= 0. || max_epochs == 0 {
        return Err("invalid learning rate or iteration count".into());
    }
    let order = validate(x, time, event)?;
    let mut w = vec![0.; d];
    let mut prev = f64::INFINITY;
    // Keep the historical stopping rule when the likelihood is unchanged.
    let tied = ties == Ties::Efron
        && order
            .chunk_by(|&i, &j| time[i] == time[j])
            .any(|group| group.iter().filter(|&&i| event[i] == 1.).nth(1).is_some());
    let tolerance = if tied { 1e-13 } else { 1e-6 };
    for _ in 0..max_epochs {
        let (ll, g, _) = evaluate(x, time, event, &order, &w, ties, false)?;
        for j in 0..d {
            w[j] += lr * (g[j] / n as f64);
            if !w[j].is_finite() {
                return Err("nonfinite Cox weights".into());
            }
        }
        if (ll - prev).abs() < tolerance {
            break;
        }
        prev = ll;
    }
    Ok(CoxModel {
        weights: w,
        n_features: d,
    })
}

use nalgebra::{DMatrix, DVector};
fn validate(x: &[Vec<f64>], time: &[f64], event: &[f64]) -> Result<Vec<usize>, String> {
    super::km::validate(time, event)?;
    if x.len() != time.len()
        || x[0].is_empty()
        || x.iter()
            .any(|r| r.len() != x[0].len() || r.iter().any(|v| !v.is_finite()))
        || time.contains(&0.)
    {
        return Err("expected rectangular finite features and positive times".into());
    }
    let mut order: Vec<_> = (0..time.len()).collect();
    order.sort_by(|&i, &j| time[j].total_cmp(&time[i]));
    Ok(order)
}

// Scale risk weights by the running maximum. Use weighted online covariance
// to avoid subtracting nearly equal second moments for offset covariates.
pub mod zph;
fn evaluate(
    x: &[Vec<f64>],
    time: &[f64],
    event: &[f64],
    order: &[usize],
    w: &[f64],
    ties: Ties,
    info: bool,
) -> Result<(f64, DVector<f64>, DMatrix<f64>), String> {
    scan(x, time, event, order, w, ties, info, |_, _, _| {})
}
#[allow(clippy::too_many_arguments)]
fn scan(
    x: &[Vec<f64>],
    time: &[f64],
    event: &[f64],
    order: &[usize],
    w: &[f64],
    ties: Ties,
    info: bool,
    mut at_event: impl FnMut(usize, &[f64], &DMatrix<f64>),
) -> Result<(f64, DVector<f64>, DMatrix<f64>), String> {
    let p = w.len();
    let k = if info { p } else { 0 };
    let mut sum = 0.;
    let mut peak = f64::NEG_INFINITY;
    let mut mean = vec![0.; p];
    let mut delta = vec![0.; p];
    let mut cov = DMatrix::<f64>::zeros(k, k);
    let mut h = cov.clone();
    let mut g = DVector::<f64>::zeros(p);
    let mut ll = 0.;
    let dot = |i: usize| w.iter().zip(&x[i]).map(|(a, b)| a * b).sum::<f64>();
    for group in order.chunk_by(|&i, &j| time[i] == time[j]) {
        for &i in group {
            let z = dot(i);
            if !z.is_finite() {
                return Err("nonfinite predictor".into());
            }
            if z > peak {
                let scale = (peak - z).exp();
                sum *= scale;
                cov *= scale;
                peak = z;
            }
            let r = (z - peak).exp();
            if r == 0. {
                continue;
            }
            let factor = sum * r / (sum + r);
            sum += r;
            for j in 0..p {
                delta[j] = x[i][j] - mean[j];
                mean[j] += r / sum * delta[j];
            }
            for j in 0..k {
                for l in 0..k {
                    cov[(j, l)] += factor * delta[j] * delta[l];
                }
            }
        }
        // Center the tied deaths on the full risk mean. Censors stay at full weight.
        // All deaths at this time share the average expected covariate for Schoenfeld
        // residuals. Average the step covariances separately for the information.
        if ties == Ties::Efron {
            let d = group.iter().filter(|&&i| event[i] == 1.).count();
            if d > 1 {
                let mut mass = 0.;
                let mut first = DVector::<f64>::zeros(p);
                let mut second = DMatrix::<f64>::zeros(k, k);
                for &i in group.iter().filter(|&&i| event[i] == 1.) {
                    let r = (dot(i) - peak).exp();
                    if r == 0. {
                        continue;
                    }
                    for j in 0..p {
                        delta[j] = x[i][j] - mean[j];
                        first[j] += r * delta[j];
                    }
                    mass += r;
                    for j in 0..k {
                        for l in 0..k {
                            second[(j, l)] += r * delta[j] * delta[l];
                        }
                    }
                }
                let mut expected = DVector::<f64>::zeros(p);
                let mut variance = DMatrix::<f64>::zeros(k, k);
                let count = d as f64;
                for step in 0..d {
                    let fraction = step as f64 / count;
                    let denom = sum - fraction * mass;
                    ll -= denom.ln();
                    let shift = &first * (-fraction / denom);
                    expected += &shift;
                    if info {
                        variance +=
                            (&cov - &second * fraction) / denom - &shift * shift.transpose();
                    }
                }
                expected /= count;
                for j in 0..p {
                    expected[j] += mean[j];
                }
                h += &variance;
                variance /= count;
                for &i in group.iter().filter(|&&i| event[i] == 1.) {
                    ll += dot(i) - peak;
                    for j in 0..p {
                        g[j] += x[i][j] - expected[j];
                    }
                    if info {
                        at_event(i, expected.as_slice(), &variance);
                    }
                }
                continue;
            }
        }
        for &i in group {
            if event[i] == 1. {
                ll += (dot(i) - peak) - sum.ln();
                for j in 0..p {
                    g[j] += x[i][j] - mean[j];
                }
                if info {
                    let variance = &cov / sum;
                    h += &variance;
                    at_event(i, &mean, &variance);
                }
            }
        }
    }
    if !ll.is_finite() || g.iter().chain(h.iter()).any(|v| !v.is_finite()) {
        return Err("nonfinite Cox fit".into());
    }
    Ok((ll, g, h))
}

pub(crate) fn null_loglik(
    x: &[Vec<f64>],
    time: &[f64],
    event: &[f64],
    ties: Ties,
) -> Result<f64, String> {
    let order = validate(x, time, event)?;
    Ok(evaluate(x, time, event, &order, &[], ties, false)?.0)
}

pub fn summary(x: &[Vec<f64>], time: &[f64], event: &[f64]) -> Result<serde_json::Value, String> {
    summary_with_ties(x, time, event, Ties::Breslow)
}
pub fn summary_with_ties(
    x: &[Vec<f64>],
    time: &[f64],
    event: &[f64],
    ties: Ties,
) -> Result<serde_json::Value, String> {
    summary_cov(x, time, event, ties, false)
}
pub fn summary_cov(
    x: &[Vec<f64>],
    time: &[f64],
    event: &[f64],
    ties: Ties,
    cov: bool,
) -> Result<serde_json::Value, String> {
    fit(x, time, event, ties)?.into_report(cov)
}
/// Test the final k coefficients jointly, retaining the leading adjustment columns.
pub fn summary_with_lr(
    x: &[Vec<f64>],
    time: &[f64],
    event: &[f64],
    ties: Ties,
    k: usize,
) -> Result<serde_json::Value, String> {
    summary_with_lr_cov(x, time, event, ties, k, false)
}
pub(crate) fn summary_with_lr_cov(
    x: &[Vec<f64>],
    time: &[f64],
    event: &[f64],
    ties: Ties,
    k: usize,
    cov: bool,
) -> Result<serde_json::Value, String> {
    use statrs::distribution::{ChiSquared, ContinuousCDF};
    let p = x.first().map_or(0, Vec::len);
    if k == 0 || k > p {
        return Err("lr_last must be between one and the number of predictors".into());
    }
    let mut full = fit(x, time, event, ties)?;
    let reduced = if k == p {
        evaluate(x, time, event, &full.order, &vec![0.; p], ties, false)?.0
    } else {
        let prefix: Vec<_> = x.iter().map(|row| row[..p - k].to_vec()).collect();
        fit(&prefix, time, event, ties)?.loglik
    };
    let lr = 2. * (full.loglik - reduced);
    if !lr.is_finite() || lr < -1e-10 * (1. + reduced.abs()) {
        return Err("unstable Cox likelihood ratio".into());
    }
    let chisq = lr.max(0.);
    let prob = ChiSquared::new(k as f64)
        .map_err(|e| e.to_string())?
        .sf(chisq);
    if !(0.0..=1.0).contains(&prob) {
        return Err("invalid Cox likelihood ratio probability".into());
    }
    full.report["lr_test"] = serde_json::json!({
        "df": k, "reduced_loglik": reduced, "chisq": chisq, "p": prob
    });
    full.into_report(cov)
}
impl Fit {
    fn into_report(mut self, cov: bool) -> Result<serde_json::Value, String> {
        if cov {
            if !self.variance.iter().all(|a| a.is_finite()) {
                return Err("unstable Cox covariance".into());
            }
            self.report["slope_cov"] = serde_json::json!(self.variance.as_slice());
        }
        Ok(self.report)
    }
}
struct Fit {
    variance: DMatrix<f64>,
    loglik: f64,
    report: serde_json::Value,
    beta: DVector<f64>,
    order: Vec<usize>,
}
fn fit(x: &[Vec<f64>], time: &[f64], event: &[f64], ties: Ties) -> Result<Fit, String> {
    use serde_json::json;
    use statrs::distribution::{ContinuousCDF, Normal};
    let order = validate(x, time, event)?;
    let p = x[0].len();
    if p >= x.len() || p > 256 || !event.contains(&1.) {
        return Err("need events and 1..256 predictors fewer than rows".into());
    }
    let mut w = DVector::zeros(p);
    for _ in 0..50 {
        let (ll, g, h) = evaluate(x, time, event, &order, w.as_slice(), ties, true)?;
        let scale_h = h.diagonal();
        let chol = h.cholesky().ok_or("singular Cox information")?;
        if chol
            .l()
            .diagonal()
            .iter()
            .zip(scale_h.iter())
            .any(|(&v, &d)| v * v <= 1e-12 * d)
        {
            return Err("collinear Cox features".into());
        }
        let step = chol.solve(&g);
        if !step.amax().is_finite() {
            return Err("unstable Cox step".into());
        }
        if step.amax() < 1e-9 && g.dot(&step).abs() < 1e-14 {
            let variance = chol.inverse();
            let normal = Normal::new(0., 1.).map_err(|e| e.to_string())?;
            let mut terms = vec![];
            for j in 0..p {
                let beta = w[j];
                let se = variance[(j, j)].sqrt();
                let z = beta / se;
                let hr = beta.exp();
                let lo = (beta - 1.959963984540054 * se).exp();
                let hi = (beta + 1.959963984540054 * se).exp();
                if !(se > 0. && lo > 0.) || [se, z, hr, lo, hi].iter().any(|a| !a.is_finite()) {
                    return Err("unstable Cox interval".into());
                }
                terms.push(json!({"column":j+1,"beta":beta,"se":se,"hr":hr,"lower":lo,"upper":hi,"p":2.*normal.sf(z.abs())}));
            }
            return Ok(Fit {
                variance,
                loglik: ll,
                report: json!({"ties":ties,"loglik":ll,"terms":terms,"n":x.len(),"events":event.iter().sum::<f64>()}),
                beta: w,
                order,
            });
        }
        let mut scale = 1.;
        let mut accepted = false;
        for _ in 0..24 {
            let trial = &w + &step * scale;
            if let Ok((value, _, _)) =
                evaluate(x, time, event, &order, trial.as_slice(), ties, false)
            {
                if value >= ll - 1e-12 * (1. + ll.abs()) {
                    w = trial;
                    accepted = true;
                    break;
                }
            }
            scale *= 0.5;
        }
        if !accepted {
            break;
        }
    }
    Err("Cox fit did not converge".into())
}

/// Relative risk exp(w·x).
pub fn predict_one(m: &CoxModel, features: &[f64]) -> f64 {
    let dot = m
        .weights
        .iter()
        .zip(features)
        .map(|(a, b)| a * b)
        .sum::<f64>();
    dot.exp()
}

pub fn serialize(m: &CoxModel) -> Vec<u8> {
    let d = m.n_features;
    let mut out = Vec::with_capacity(4 + d * 8);
    out.extend_from_slice(&(d as u32).to_le_bytes());
    for w in &m.weights {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

pub fn deserialize(blob: &[u8]) -> Result<CoxModel, String> {
    if blob.len() < 4 {
        return Err("truncated blob".into());
    }
    let d = u32::from_le_bytes(blob[0..4].try_into().unwrap()) as usize;
    if d == 0 || blob.len() < 4 + d * 8 {
        return Err("truncated blob".into());
    }
    let mut weights = Vec::with_capacity(d);
    for i in 0..d {
        let mut b = [0u8; 8];
        b.copy_from_slice(&blob[4 + i * 8..4 + i * 8 + 8]);
        weights.push(f64::from_le_bytes(b));
    }
    Ok(CoxModel {
        weights,
        n_features: d,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn breslow_tied_events_share_risk_sets() {
        for v in [[1., 0., 1., 0.], [0., 1., 1., 0.]] {
            let x = v.map(|a| vec![a]);
            let m = train(&x, &[1., 1., 2., 2.], &[1., 1., 1., 1.], 0.05, 2000).unwrap();
            assert!(m.weights[0].abs() < 1e-12, "{:?}", m.weights);
        }
    }
    #[test]
    fn treatment_effect_sign() {
        // treated (x=1) has higher hazard → positive coefficient
        let x = vec![
            vec![1.0],
            vec![1.0],
            vec![1.0],
            vec![1.0],
            vec![1.0],
            vec![0.0],
            vec![0.0],
            vec![0.0],
            vec![0.0],
            vec![0.0],
        ];
        let time = vec![3.0, 5.0, 6.0, 7.0, 9.0, 4.0, 8.0, 9.0, 10.0, 11.0];
        let event = vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        let m = train(&x, &time, &event, 0.05, 3000).unwrap();
        // treated mostly die earlier → w > 0
        assert!(m.weights[0] > 0.05, "w = {}", m.weights[0]);
        // relative risk ordering
        assert!(predict_one(&m, &[1.0]) > predict_one(&m, &[0.0]));
    }

    #[test]
    fn censoring_ignored_events() {
        // all censored → no gradient signal → weights stay ~0
        let x = vec![vec![1.0], vec![0.0]];
        let time = vec![5.0, 6.0];
        let event = vec![0.0, 0.0];
        let m = train(&x, &time, &event, 0.1, 200).unwrap();
        assert!(m.weights[0].abs() < 1e-9);
    }

    #[test]
    fn validation_errors() {
        assert!(train(&[], &[], &[], 0.1, 100).is_err());
        assert!(train(&[vec![1.0]], &[-1.0], &[1.0], 0.1, 100).is_err()); // time ≤ 0
        assert!(train(&[vec![1.0]], &[1.0], &[2.0], 0.1, 100).is_err()); // event = 2
        assert!(train(&[vec![1.0]], &[1.0], &[1.0], -0.1, 100).is_err());
        assert!(deserialize(&[0u8; 3]).is_err());
    }

    // Rebuild each denominator from individual rows, with no running moments.
    #[test]
    fn efron_matches_direct_risk_sets() {
        let t = [1., 1., 1., 2., 2., 3., 3., 4., 4., 5., 5., 6.];
        let e = [1., 1., 0., 1., 1., 1., 0., 1., 1., 1., 0., 1.];
        let x = [0., 1., 0., 1., 1., 0., 1., 0., 0., 1., 0., 0.].map(|v| vec![v]);
        let order = validate(&x, &t, &e).unwrap();
        for beta in [-1.5_f64, 0., 0.69, 2.] {
            let (ll, g, h) = evaluate(&x, &t, &e, &order, &[beta], Ties::Efron, true).unwrap();
            let (mut value, mut score, mut info) = (0., 0., 0.);
            for time in 1..=6 {
                let deaths: Vec<_> = (0..t.len())
                    .filter(|&i| t[i] == time as f64 && e[i] == 1.)
                    .collect();
                for (j, &i) in deaths.iter().enumerate() {
                    let (mut s0, mut s1, mut s2) = (0., 0., 0.);
                    for k in 0..t.len() {
                        if t[k] < time as f64 {
                            continue;
                        }
                        let v = x[k][0];
                        let mut w = (beta * v).exp();
                        if deaths.contains(&k) {
                            w *= 1. - j as f64 / deaths.len() as f64;
                        }
                        s0 += w;
                        s1 += w * v;
                        s2 += w * v * v;
                    }
                    value += beta * x[i][0] - s0.ln();
                    score += x[i][0] - s1 / s0;
                    info += s2 / s0 - (s1 / s0).powi(2);
                }
            }
            assert!(
                (value - ll).abs() < 1e-12
                    && (score - g[0]).abs() < 1e-12
                    && (info - h[(0, 0)]).abs() < 1e-12
            );
        }
    }

    #[test]
    fn roundtrip() {
        let x = vec![vec![1.0], vec![0.0]];
        let time = vec![2.0, 3.0];
        let event = vec![1.0, 1.0];
        let m1 = train(&x, &time, &event, 0.05, 500).unwrap();
        let m2 = deserialize(&serialize(&m1)).unwrap();
        assert_eq!(serialize(&m1), serialize(&m2));
        assert_eq!(predict_one(&m2, &[1.0]), predict_one(&m1, &[1.0]));
    }
}
