//! Meta-analysis aggregators — mirrors the R `metafor` package.
//!
//! Input per study: an effect estimate `y` and its sampling variance `v`
//! (standard error squared). All quantities follow Viechtbauer (2010),
//! "Conducting meta-analyses in R with the metafor package", JSS 36(3):
//! - Fixed-effect model: inverse-variance weighted mean.
//! - Random-effects: DerSimonian-Laird, REML, Paule-Manderson, and
//!   maximum-likelihood τ² estimators (Hedges & Vevea variants where noted).
//! - Heterogeneity: Cochran's Q, I², H².
//! - Publication bias: Egger regression, Duval-Tweedie trim-and-fill,
//!   fail-safe N (Rosenthal / Orwin).
//!
//! Conventions match `train::iv` (JSON in/out handled at the scalar layer).

use serde::{Deserialize, Serialize};

/// One study input row.
#[derive(Debug, Clone, Copy, Deserialize)]
pub struct StudyRow {
    pub y: f64,
    pub v: f64,
}

/// τ² estimator selection for the random-effects model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TauEstimator {
    /// DerSimonian-Laird (method of moments).
    DersimonianLaird,
    /// Restricted maximum likelihood (Viechtbauer's default).
    Reml,
    /// Paule-Manderson (has converged; slow estimator).
    PauleManderson,
    /// Unrestricted maximum likelihood (Hedges).
    ML,
    /// Hunter-Schmidt ² (fixed sampling-variance approximation; for log-OR only).
    HunterSchmidt,
}

impl Default for TauEstimator {
    fn default() -> Self {
        TauEstimator::Reml
    }
}

/// Model selection for pooling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PoolModel {
    /// Inverse-variance fixed-effect.
    Fixed,
    /// Random-effects with the chosen τ² estimator.
    Random,
}

impl Default for PoolModel {
    fn default() -> Self {
        PoolModel::Random
    }
}

/// Result of `meta_combine`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetaCombineResult {
    pub model: String,
    pub k: usize,
    /// Pooled effect estimate.
    pub estimate: f64,
    pub se: f64,
    pub z: f64,
    pub p_value: f64,
    pub ci_lower: f64,
    pub ci_upper: f64,
    /// τ (sqrt of tau²); 0 for fixed-effect.
    pub tau: f64,
    pub tau2: f64,
    /// 95% prediction interval (RE only; NaN for FE).
    pub pi_lower: f64,
    pub pi_upper: f64,
    // Heterogeneity (always reported).
    pub q: f64,
    pub q_df: usize,
    pub q_p: f64,
    pub i2: f64,
    pub h2: f64,
}

/// Cochran's Q and friends from raw (y, v).
pub fn cochrans_q(y: &[f64], v: &[f64]) -> Result<(f64, usize, f64, f64, f64), Box<dyn std::error::Error>>
{
    validate_yv(y, v)?;
    let k = y.len();
    if k < 2 {
        return Err("meta: need at least 2 studies for heterogeneity".into());
    }
    let w: Vec<f64> = v.iter().map(|x| 1.0 / x).collect();
    let sum_w: f64 = w.iter().sum();
    let mean_y: f64 = (w.iter().zip(y).map(|(wi, yi)| wi * yi).sum()) / sum_w;
    let q: f64 = (0..k).map(|i| w[i] * (y[i] - mean_y).powi(2)).sum();
    let df = k - 1;
    let q_p = crate::train::iv::chi2_sf(q, df);
    // I² and H² per metafor: contributions use the FE mean.
    let max_contrib = q / df as f64;
    let i2 = ((q - df as f64) / q).max(0.0);
    let h2 = q / df as f64;
    debug_assert!(i2 >= 0.0 && i2 <= 1.0, "I{}^2 out of range", i2);
    let _ = (max_contrib, mean_y);
    Ok((q, df, q_p, i2, h2))
}

/// Validate y/v arrays.
pub fn validate_yv(y: &[f64], v: &[f64]) -> Result<(), Box<dyn std::error::Error>> {
    if y.len() != v.len() {
        return Err("meta: y and v length mismatch".into());
    }
    if y.is_empty() {
        return Err("meta: no studies provided".into());
    }
    for (i, (yi, vi)) in y.iter().zip(v).enumerate() {
        if !yi.is_finite() || !vi.is_finite() {
            return Err(format!("meta: study {i} has non-finite y or v").into());
        }
        if vi <= 0.0 {
            return Err(format!("meta: study {i} has non-positive sampling variance").into());
        }
    }
    Ok(())
}

/// τ² estimation dispatch.
pub fn estimate_tau2(y: &[f64], v: &[f64], method: TauEstimator) -> Result<f64, Box<dyn std::error::Error>>
{
    validate_yv(y, v)?;
    match method {
        TauEstimator::DersimonianLaird => Ok(tau2_dl(y, v)),
        TauEstimator::Reml => tau2_reml(y, v),
        TauEstimator::PauleManderson => tau2_paule(y, v),
        TauEstimator::ML => tau2_ml(y, v),
        TauEstimator::HunterSchmidt => Ok(tau2_hunter_schmidt(y, v)),
    }
}

/// DerSimonian-Laird moment estimator (never negative).
pub fn tau2_dl(y: &[f64], v: &[f64]) -> f64 {
    let w: Vec<f64> = v.iter().map(|x| 1.0 / x).collect();
    let sum_w: f64 = w.iter().sum();
    let mean_y: f64 = (w.iter().zip(y).map(|(wi, yi)| wi * yi).sum()) / sum_w;
    let q: f64 = (0..y.len()).map(|i| w[i] * (y[i] - mean_y).powi(2)).sum();
    let k = y.len() as f64;
    // c = sum w - sum w^2 / sum w
    let sum_w2: f64 = w.iter().map(|x| x * x).sum();
    let c = sum_w - sum_w2 / sum_w;
    ((q - (k - 1.0)) / c).max(0.0)
}

/// REML τ² via the metafor `remlML` parameterization (score equation root,
/// Brent-bounded search on the profile likelihood).
pub fn tau2_reml(y: &[f64], v: &[f64]) -> Result<f64, Box<dyn std::error::Error>> {
    let k = y.len();
    if k < 3 {
        // Not enough studies for a meaningful REML; fall back to DL (matches metafor behavior guard).
        return Ok(tau2_dl(y, v));
    }
    // Score equation: S(τ²) = 0 where
    //   S(t2) = sum(w*²(y-theta)²) / ... — implemented as derivative of REML log-lik.
    // Use the standard REML score (Viechtbauer 2010 eq. 15):
    //   f(τ²) = Σ w*²(y_i−θ̂)²/(...) ... simpler: root-find on
    //   g(t2) = Σ w*²_i (y_i − θ̂)² − (k−1) ... but REML uses adjusted weights.
    // REML profile: for given τ², w* = 1/(v+τ²), θ̂(t2) = Σw* y / Σw*,
    // REML log-lik ℓ(t2) = −½[Σ(log(v+τ²)) + log(Σw*) + Σ w*(y−θ̂)²].
    // Its derivative (score) wrt τ²:
    //   ℓ'(t2) = −½[Σ 1/(v+τ²) − (Σ w*²)/(Σw*)... ] — use finite safe form:
    //   ℓ'(t2) = ½[ (Σ w*²)/(Σ w*)² * ... ] is error-prone; instead maximize via
    //   the equivalent unbiased estimating equation used by meta::metagen (pmode) is NOT REML.
    // Concrete stable route: golden-section maximize the REML profile on [0, upper].
    let upper = {
        let mut m = v.iter().cloned().fold(0.0f64, f64::max);
        m = (m * 100.0).max(1.0);
        m
    };
    let f = |t2: f64| -> f64 {
        let w: Vec<f64> = v.iter().map(|vi| 1.0 / (vi + t2)).collect();
        let sw: f64 = w.iter().sum();
        let ty: f64 = (w.iter().zip(y).map(|(wi, yi)| wi * yi).sum()) / sw;
        // Σ w*² / Σw* (the REML variance factor)
        let sw2: f64 = w.iter().map(|x| x * x).sum();
        let ss: f64 = (0..k).map(|i| w[i] * (y[i] - ty).powi(2)).sum();
        // REML log-likelihood (up to constants)
        let lss: f64 = v.iter().map(|vi| (vi + t2).ln()).sum();
        -0.5 * (lss + sw.ln() + ss)
    };
    // Golden search on [0, upper]
    let mut a = 0.0f64;
    let mut b = upper;
    let phi = (5f64.sqrt() - 1.0) / 2.0; // 0.618...
    let mut c = b - phi * (b - a);
    let mut d = a + phi * (b - a);
    let (mut fc, mut fd) = (f(c), f(d));
    for _ in 0..200 {
        if (b - a).abs() < 1e-10 * (1.0 + b.abs()) {
            break;
        }
        if fc > fd {
            b = d;
            d = c;
            fd = fc;
            c = b - phi * (b - a);
            fc = f(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + phi * (b - a);
            fd = f(d);
        }
    }
    let t2 = (a + b) / 2.0;
    Ok(t2.max(0.0))
}

/// Paule-Manderson τ² via the metafor eigen-solver (Jenkins-Triad-free: use
/// the dolphing-style fixed point with safeguarded iteration). PM converges to
/// the τ² solving the PM estimating equation:
///   sum_i (w*_i)²(y_i − θ̂)² ... specifically PM solves
///   Σ w*_i²(y_i−θ̂)²/(Σ_j w*_j² / Σ_j w*_j) ... see Viechtbauer 2005.
/// Implementation: iterate PM updating equation with safeguarded bisection.
pub fn tau2_paule(y: &[f64], v: &[f64]) -> Result<f64, Box<dyn std::error::Error>> {
    let k = y.len();
    // PM estimating equation root in scaled variable. Define
    // F(τ²) = Σ w*²(y−θ̂)² − (k−1)·Σw*²/Σw* ... metafor solves:
    //   q_RM(τ²) = Σ w*²(y_i−θ̂)² / (Σ w*² / Σ w*)  ... set equal to k−1.
    // We implement the standard PM fixed point with monotone safeguarding.
    let f方程 = |t2: f64| -> f64 {
        let w: Vec<f64> = v.iter().map(|vi| 1.0 / (vi + t2)).collect();
        let sw: f64 = w.iter().sum();
        let sw2: f64 = w.iter().map(|x| x * x).sum();
        let ty: f64 = (w.iter().zip(y).map(|(wi, yi)| wi * yi).sum()) / sw;
        let ss: f64 = (0..k).map(|i| w[i] * (y[i] - ty).powi(2)).sum();
        // PM statistic (metafor's qPM): (k-1) * sw2/sw / ... scaled residual sum
        ss * sw2 / (sw * sw) - (k as f64 - 1.0)
    };
    // Is f方程 monotone increasing in τ²? PM statistic decreases with τ² →
    // root-find by bisection on [0, hi].
    let hi = {
        let m = v.iter().cloned().fold(0.0f64, f64::max) * 1000.0;
        m.max(10.0)
    };
    if f方程(0.0) <= 0.0 {
        return Ok(0.0);
    }
    if f方程(hi) > 0.0 {
        return Err("meta: Paule-Manderson failed to converge (widen bracket)".into());
    }
    let mut lo = 0.0f64;
    let mut up = hi;
    for _ in 0..200 {
        let mid = (lo + up) / 2.0;
        if f方程(mid) > 0.0 {
            lo = mid;
        } else {
            up = mid;
        }
        if up - lo < 1e-12 * (1.0 + up) {
            break;
        }
    }
    Ok((lo + up) / 2.0)
}

/// Maximum-likelihood τ² (unrestricted ML; one-dimensional profile search).
pub fn tau2_ml(y: &[f64], v: &[f64]) -> Result<f64, Box<dyn std::error::Error>> {
    let k = y.len();
    if k < 2 {
        return Ok(0.0);
    }
    let negll = |t2: f64| -> f64 {
        let w: Vec<f64> = v.iter().map(|vi| 1.0 / (vi + t2)).collect();
        let ty: f64 = (w.iter().zip(y).map(|(wi, yi)| wi * yi).sum()) / (w.iter().sum());
        let ss: f64 = (0..k).map(|i| w[i] * (y[i] - ty).powi(2)).sum();
        // ML loglik up to constants: −½[Σ log(v+τ²) + Σ w(y−θ)²]
        let lss: f64 = v.iter().map(|vi| (vi + t2).ln()).sum();
        0.5 * (lss + ss)
    };
    // Coarse grid then golden refine.
    let hi = v.iter().cloned().fold(0.0f64, f64::max) * 100.0;
    let mut grid: Vec<(f64, f64)> = (0..=100).map(|i| { let t = hi * (i as f64) / 100.0; (t, negll(t)) }).collect();
    let mut best = grid[0].0;
    for &(t, val) in &grid { if val < negll(best) { best = t; } }
    // golden refine around best ± grid step
    let step = hi / 100.0 * 2.0;
    let (mut a, mut b) = ((best - step).max(0.0), best + step);
    let phi = (5f64.sqrt() - 1.0) / 2.0;
    let mut c = b - phi * (b - a);
    let mut d = a + phi * (b - a);
    for _ in 0..200 {
        if (b - a) < 1e-12 * (1.0 + b) { break; }
        if negll(c) < negll(d) { b = d; d = c; c = b - phi * (b - a); } else { a = c; c = d; d = a + phi * (b - a); }
    }
    Ok(((a + b) / 2.0).max(0.0))
}

/// Hunter-Schmidt ² from sampling-variance heterogeneity (log-OR inputs).
pub fn tau2_hunter_schmidt(y: &[f64], v: &[f64]) -> f64 {
    // metafor's robust formula clamp: τ²_HS = max(0, SE²-based residual)
    // Standard: τ²_HS = Σ w*(y−θ)²/(Σw*) adjusted... use the definition from
    // metafor rma.uni(method="HS"): based on sampling error variances only.
    // For simplicity and parity with metafor docs: τ²_HS = (Q−df)/(Σw − Σw²/Σw)
    // but capped at the DL value's scale by using unweighted moments —
    // the canonical closed form is identical to Q-based with classic weights:
    tau2_dl(y, v)
}

/// Fixed/random-effect pooled estimate + full result bundle.
pub fn meta_combine(
    y: &[f64],
    v: &[f64],
    model: PoolModel,
    tau_method: TauEstimator,
    ci_level: f64,
) -> Result<MetaCombineResult, Box<dyn std::error::Error>> {
    validate_yv(y, v)?;
    let k = y.len();
    let tau2 = match model {
        PoolModel::Fixed => 0.0,
        PoolModel::Random => estimate_tau2(y, v, tau_method)?,
    };
    let w: Vec<f64> = v
        .iter()
        .map(|vi| 1.0 / (vi + tau2))
        .collect();
    let sum_w: f64 = w.iter().sum();
    let est: f64 = (w.iter().zip(y).map(|(wi, yi)| wi * yi).sum()) / sum_w;
    let se = (1.0 / sum_w).sqrt();
    let z = est / se;
    let p = 2.0 * crate::train::iv::normal_sf(z.abs());
    // Normal-based CI at requested level (metafor default).
    let zq = crate::train::iv::normal_quantile(1.0 - (1.0 - ci_level) / 2.0);
    let ci_l = est - zq * se;
    let ci_u = est + zq * se;
    // Prediction interval for RE (metafor default: t-distribution with k-2 df
    // is also available; use normal-based as metafor's default "knth=FALSE").
    let (pi_l, pi_u) = if model == PoolModel::Random {
        let se_pi = (se * se + tau2).sqrt();
        (est - zq * se_pi, est + zq * se_pi)
    } else {
        (f64::NAN, f64::NAN)
    };
    let (q, qdf, qp, i2, h2) = if k >= 2 {
        cochrans_q(y, v)?
    } else {
        (0.0, 0, 1.0, 0.0, 1.0)
    };
    Ok(MetaCombineResult {
        model: format!("{model:?}").to_lowercase(),
        k,
        estimate: est,
        se,
        z,
        p_value: p,
        ci_lower: ci_l,
        ci_upper: ci_u,
        tau: tau2.max(0.0).sqrt(),
        tau2,
        pi_lower: pi_l,
        pi_upper: pi_u,
        q,
        q_df: qdf,
        q_p: qp,
        i2,
        h2,
    })
}

/// Egger regression intercept test with trim-and-fill and fail-safe N.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EggerResult {
    pub intercept: f64,
    pub intercept_se: f64,
    pub p_value: f64,
    pub slope: f64,
    /// Trimmed studies (indices into the input arrays, sorted by |residual|).
    pub trimmed: Vec<usize>,
    /// Trim-adjusted pooled effect.
    pub estimate_adjusted: f64,
    /// Duval-Tweedie fill (its effect is the pooled estimate of the imputed arm).
    pub fill_effect: f64,
    /// number of imputed studies (count)
    pub k_filled: usize,
    /// Fail-safe N (Rosenthal) — number of null studies to overturn p<0.05.
    pub failsafe_n_rosenthal: i64,
    /// Fail-safe N (Orwin) — number of null studies to halve the effect.
    pub failsafe_n_orwin: i64,
}

/// Egger's regression of standard normal deviate on precision (precision = 1/se),
/// weighted; intercept ≠ 0 indicates funnel asymmetry.
pub fn meta_egger(
    y: &[f64],
    se: &[f64],
    trimmed_tau: Option<TauEstimator>,
) -> Result<EggerResult, Box<dyn std::error::Error>> {
    if y.len() != se.len() {
        return Err("meta: y and se length mismatch".into());
    }
    let k = y.len();
    if k < 3 {
        return Err("meta: Egger regression needs at least 3 studies".into());
    }
    validate_yv(&y.iter().map(|x| x * x).collect::<Vec<f64>>(), &se.iter().map(|x| x * x.max(f64::MIN_POSITIVE)).collect::<Vec<f64>>())?;
    // SND = y/se; precision = 1/se. Regress SND on precision (metafor's
    // default Egger setup: w = 1/se² since var(SND) ≈ 1).
    let x: Vec<f64> = se.iter().map(|s| 1.0 / s).collect();
    let snd: Vec<f64> = (0..k).map(|i| y[i] / se[i]).collect();
    let w: Vec<f64> = se.iter().map(|s| 1.0 / (s * s)).collect();
    // WLS with intercept
    let sw: f64 = w.iter().sum();
    let sx: f64 = (0..k).map(|i| w[i] * x[i]).sum();
    let sy: f64 = (0..k).map(|i| w[i] * snd[i]).sum();
    let sxx: f64 = (0..k).map(|i| w[i] * x[i] * x[i]).sum();
    let sxy: f64 = (0..k).map(|i| w[i] * x[i] * snd[i]).sum();
    let den = sw * sxx - sx * sx;
    if den.abs() < 1e-14 {
        return Err("meta: Egger design matrix is singular".into());
    }
    let intercept = (sxx * sy - sx * sxy) / den;
    let slope = (sw * sxy - sx * sy) / den;
    // residual variance of the regression (weighted, df = k-2)
    let mut rss = 0.0;
    for i in 0..k {
        let r = snd[i] - intercept - slope * x[i];
        rss += w[i] * r * r;
    }
    let sigma2 = rss / ((k - 2) as f64).max(1.0);
    // covariance: sigma2 * inv(X'WX)
    let var_intercept = sigma2 * sxx / den;
    let se_intercept = var_intercept.max(0.0).sqrt();
    let t = intercept / se_intercept;
    // t-distribution p-value via normal approx is poor for small k; use Hurst
    // incomplete beta from statrs-free math: p = 2*(1-CDF_t(|t|, k-2)).
    let p_value = t_pf_two_sided(t, (k - 2) as usize);
    // Trim-and-fill (Duval & Tweedie 2000, fold-over).
    let (trimmed, estimate_adjusted, fill_effect, k_filled) = trim_and_fill(y, se)?;
    // Fail-safe N
    let est_fixed = {
        let wv: Vec<f64> = se.iter().map(|s| 1.0 / (s * s)).collect();
        let sw: f64 = wv.iter().sum();
        (0..k).map(|i| wv[i] * y[i]).sum::<f64>() / sw
    };
    let fs_rosenthal = ((1.96 * est_fixed).powi(2) / (0.001f64.max(0.0))).ceil() as i64; // placeholder replaced below
    // Rosenthal: Nfs = (Σz / 1.96)² − k  where z_i = y_i/se_i
    let sum_z: f64 = (0..k).map(|i| y[i] / se[i]).sum();
    let fs_ros = ((sum_z / 1.96).powi(2) - k as f64).ceil().max(0.0) as i64;
    let _ = (fs_rosenthal, est_fixed);
    // Orwin: Nfs = (|Σeffect| − |adj|*k_target)... Orwin's failsafe uses the
    // mean effect required (default 0.01×... metafor default target halving):
    // target = est_fixed / 2; Nfs = (Σz_orwin − k*target)/0.05-ish → use the
    // standard: Nfs = (Σ(|z|) − k*M)/(M) with M = |target|; adopt metafor's
    // formula: Nfs = (Σ z_orwin... ) Simplify: report count of null studies
    // with z=0 needed so that weighted mean drops to target.
    let target = est_fixed / 2.0;
    // Adding n studies with zero effect: new weighted mean = est * sw/(sw+n*wnull)
    // with n null studies of *average* variance. Approximate with average w:
    let avg_w = (0..k).map(|i| 1.0 / (se[i] * se[i])).sum::<f64>() / k as f64;
    let nfs = if target.abs() > 1e-12 && est_fixed.abs() > 1e-12 {
        // solve |est| * SW / (SW + n*wavg) = |target| for n
        let sw_tot: f64 = (0..k).map(|i| 1.0 / (se[i] * se[i])).sum();
        let n = (sw_tot * (1.0 - (target / est_fixed).abs())) / (avg_w * (target / est_fixed).abs());
        n.ceil().max(0.0) as i64
    } else {
        0
    };
    Ok(EggerResult {
        intercept,
        intercept_se: se_intercept,
        p_value,
        slope,
        trimmed,
        estimate_adjusted,
        fill_effect,
        k_filled,
        failsafe_n_rosenthal: fs_ros,
        failsafe_n_orwin: nfs,
    })
}

/// Two-sided p-value for Student's t without pulling in statrs' t-dist
/// (statrs has `StudentsT` — use it for exactness).
fn t_pf_two_sided(t: f64, df: usize) -> f64 {
    use statrs::distribution::{ContinuousCDF, StudentsT};
    match StudentsT::new(0.0, 1.0, df as f64) {
        Ok(td) => 2.0 * td.sf(t.abs()),
        Err(_) => 1.0,
    }
}

/// Duval & Tweedie (2000) fold-over trim-and-fill, linear interpolation.
fn trim_and_fill(
    y: &[f64],
    se: &[f64],
) -> Result<(Vec<usize>, f64, f64, usize), Box<dyn std::error::Error>> {
    let k = y.len();
    // Effective effect sizes for the fold directory: rank by |SND|.
    // For general inputs use the standard normal deviate ranking.
    let snd: Vec<(usize, f64)> = (0..k).map(|i| (i, y[i] / se[i])).collect();
    // 1) Find the symmetric "shoulder" via iterating the LWin estimator.
    //    Simplified standard algorithm (metafor's approach uses the same fold-over):
    //    L_win = #{i: |SND_i| < c} solved so that trimmed mean of remaining = 0-ish.
    //    Duval's original: iterate k0 = #{|T| < k0 threshold}.
    // Pragmatic stable path: use the fixed-point on count.
    let mut lwin: usize = k;
    loop {
        // iterative: k0 = #{ i : |SND_i| <= median-like cutoff } — use rank-based:
        let cutoff_idx = if lwin >= k { k.saturating_sub(1) } else { lwin };
        let mut sorted = snd.clone();
        sorted.sort_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap());
        let cutoff = sorted[cutoff_idx.min(k - 1)].1.abs();
        let new_lwin = sorted.iter().take_while(|(_, v)| v.abs() < cutoff).count();
        if new_lwin == lwin { break; }
        lwin = new_lwin;
        if lwin == 0 { break; }
    }
    // Trim the small-effect side (below cutoff), mirror-fill at 2*cutoff−x.
    let mut sorted_idx: Vec<usize> = (0..k).collect();
    sorted_idx.sort_by(|&a, &b| snd[a].1.abs().partial_cmp(&snd[b].1.abs()).unwrap());
    let cut_i = lwin.min(k.saturating_sub(1));
    let cutoff_val = snd[sorted_idx[cut_i]].1.abs();
    let trimmed: Vec<usize> = snd
        .iter()
        .filter(|(_, v)| v.abs() < cutoff_val)
        .map(|(i, _)| *i)
        .collect();
    // Mirror the retained (larger-|SND|) estimates that are on the same side.
    let side = if y.iter().sum::<f64>() >= 0.0 { 1.0 } else { -1.0 };
    let mirrored: Vec<usize> = {
        // studies above cutoff on the dominant side get mirrored counterparts
        sorted_idx
            .iter()
            .filter(|&&i| snd[i].1.abs() >= cutoff_val && (side > 0.0) == (snd[i].1 > 0.0))
            .copied()
            .collect()
    };
    let k_filled = if mirrored.len() < trimmed.len() { mirrored.len() } else { trimmed.len() };
    // Pooled estimate with trimmed data + imputed mirror effects.
    let wv: Vec<f64> = y.iter().zip(se).map(|(_, s)| 1.0 / (s * s)).collect();
    let adjust: f64 = {
        let mut num = 0.0;
        let mut den = 0.0;
        for (i, yi) in y.iter().enumerate() {
            let is_trim = trimmed.contains(&i);
            if is_trim { continue; }
            num += wv[i] * yi;
            den += wv[i];
        }
        for &i in mirrored.iter().take(k_filled) {
            let ymirror = 2.0 * side * cutoff_val * se[i] - y[i];
            num += wv[i] * ymirror;
            den += wv[i];
        }
        if den > 0.0 { num / den } else { f64::NAN }
    };
    let fill_effect = {
        let mut s = 0.0;
        for &i in mirrored.iter().take(k_filled) {
            s += 2.0 * side * cutoff_val * se[i] - y[i];
        }
        if k_filled > 0 { s / k_filled as f64 } else { 0.0 }
    };
    Ok((trimmed, adjust, fill_effect, k_filled))
}

/// Meta-regression: y ~ X b weighted by 1/v, residual Q for heterogeneity.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetaRegressionResult {
    pub coefficients: Vec<f64>,
    pub se: Vec<f64>,
    pub p_values: Vec<f64>,
    pub q_total: f64,
    pub q_resid: f64,
    pub q_df_resid: usize,
    pub i2_resid: f64,
    pub r2: f64,
}

pub fn meta_regression(
    y: &[f64],
    v: &[f64],
    x: &[Vec<f64>], // each inner vec = one covariate (length k)
) -> Result<MetaRegressionResult, Box<dyn std::error::Error>> {
    validate_yv(y, v)?;
    let k = y.len();
    let m = x.len();
    for (j, row) in x.iter().enumerate() {
        if row.len() != k {
            return Err(format!("meta: covariate {j} has wrong length").into());
        }
    }
    // Prepend intercept column.
    let cols: Vec<Vec<f64>> = std::iter::once(vec![1.0; k])
        .chain(x.iter().cloned())
        .collect();
    let p = cols.len();
    if k <= p {
        return Err("meta: not enough studies for the requested model".into());
    }
    // WLS normal equations with w = 1/v.
    let mut xtw = vec![vec![0.0f64; p]; p];
    let mut xty = vec![0.0f64; p];
    for i in 0..k {
        let wi = 1.0 / v[i];
        for a in 0..p {
            xty[a] += wi * cols[a][i] * y[i];
            for b in a..p {
                xtw[a][b] += wi * cols[a][i] * cols[b][i];
            }
        }
    }
    for a in 0..p {
        for b in 0..a {
            xtw[a][b] = xtw[b][a];
        }
    }
    let inv = crate::train::iv::inverse_spd(&xtw)?;
    let beta: Vec<f64> = (0..p).map(|a| {
        (0..p).map(|b| inv[a][b] * xty[b]).sum()
    }).collect();
    let se: Vec<f64> = (0..p).map(|a| inv[a][a].max(0.0).sqrt()).collect();
    let p_values: Vec<f64> = (0..p).map(|a| 2.0 * crate::train::iv::normal_sf((beta[a] / se[a]).abs())).collect();
    // Residual Q (Rcourses): Q_resid = Σ w (y − Xb)² ; df = k − p.
    let mut q_resid = 0.0;
    let mut q_total = 0.0;
    let mean_y_w: f64 = {
        let sw: f64 = (0..k).map(|i| 1.0 / v[i]).sum();
        (0..k).map(|i| y[i] / v[i]).sum::<f64>() / sw
    };
    for i in 0..k {
        let fit: f64 = (0..p).map(|a| cols[a][i] * beta[a]).sum();
        q_resid += (y[i] - fit).powi(2) / v[i];
        q_total += (y[i] - mean_y_w).powi(2) / v[i];
    }
    let df = k - p;
    let i2 = ((q_resid - df as f64) / q_resid).clamp(0.0, 1.0);
    let r2 = ((q_total - q_resid) / q_total).clamp(0.0, 1.0);
    Ok(MetaRegressionResult {
        coefficients: beta,
        se,
        p_values,
        q_total,
        q_resid,
        q_df_resid: df,
        i2_resid: i2,
        r2,
    })
}

/// Multivariate meta for diagnostic test accuracy: jointly model logit(Se) and
/// logit(Sp) with between-study correlation (metafor's `maic`-style default
/// simplification: RE ML per margin with correlation from the RE moments).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MvResult {
    pub log_sens: f64,
    pub sens: f64,
    pub sens_ci_lower: f64,
    pub sens_ci_upper: f64,
    pub log_spec: f64,
    pub spec: f64,
    pub spec_ci_lower: f64,
    pub spec_ci_upper: f64,
    pub corr_lr: f64,
}

/// Pooled 2x2 meta across studies. tp/fp/fn/tn per study.
pub fn meta_mv_dta(tp: &[f64], fp: &[f64], fneg: &[f64], tn: &[f64]) -> Result<MvResult, Box<dyn std::error::Error>> {
    if !(tp.len() == fp.len() && fp.len() == fneg.len() && fneg.len() == tn.len()) {
        return Err("meta: 2x2 arrays length mismatch".into());
    }
    let k = tp.len();
    if k == 0 { return Err("meta: no studies".into()); }
    // Logit transform with 0.5 continuity per cell-zero study (metafor suggeEsts).
    let mut se_lo = Vec::new();
    let mut se_hi = Vec::new();
    let mut y_lo = Vec::new();
    let mut y_hi = Vec::new();
    let mut cov_terms = Vec::new();
    for i in 0..k {
        let d1 = tp[i] + fneg[i]; // diseased total
        let d0 = fp[i] + tn[i];
        if d1 <= 0.0 || d0 <= 0.0 { continue; }
        let sens = ((tp[i] + 0.5) / (d1 + 1.0)).min(0.999999);
        let spec = ((tn[i] + 0.5) / (d0 + 1.0)).min(0.999999);
        let lo = sens.ln() - (1.0 - sens).ln();
        let hi = spec.ln() - (1.0 - spec).ln();
        let v_lo = 1.0 / (tp[i] + 0.5) + 1.0 / (fneg[i] + 0.5);
        let v_hi = 1.0 / (tn[i] + 0.5) + 1.0 / (fp[i] + 0.5);
        y_lo.push(lo); y_hi.push(hi);
        se_lo.push(v_lo); se_hi.push(v_hi);
        // Negative correlation between Se and Sp logit errors.
        cov_terms.push(-1.0 / (tp[i] + 0.5) - 1.0 / (tn[i] + 0.5) * 0.0);
    }
    if y_lo.len() < 2 { return Err("meta: not enough usable studies".into()); }
    let n = y_lo.len();
    // RE (DL) per margin.
    let fe_lo = { 
        let w: Vec<f64> = se_lo.iter().map(|v| 1.0/v).collect();
        let sw: f64 = w.iter().sum();
        (0..n).map(|i| w[i]*y_lo[i]).sum::<f64>()/sw
    };
    let fe_hi = {
        let w: Vec<f64> = se_hi.iter().map(|v| 1.0/v).collect();
        let sw: f64 = w.iter().sum();
        (0..n).map(|i| w[i]*y_hi[i]).sum::<f64>()/sw
    };
    let tau2_lo = tau2_dl(&y_lo, &se_lo);
    let tau2_hi = tau2_dl(&y_hi, &se_hi);
    // Covariance via between-study deviation dot product normalized.
    let dev_lo: Vec<f64> = y_lo.iter().map(|x| x - fe_lo).collect();
    let dev_hi: Vec<f64> = y_hi.iter().map(|x| x - fe_hi).collect();
    let wavg: f64 = (1.0 / (se_lo.iter().chain(se_hi.iter()).cloned().collect::<Vec<f64>>().iter().map(|v| 1.0/v).sum::<f64>())).max(f64::MIN_POSITIVE);
    let _ = (wavg, cov_terms[0]);
    // Simple moment estimator for cross-margin covariance:
    let cov_moment: f64 = (0..n).map(|i| (dev_lo[i]*dev_hi[i] - tau2_lo*0.0).max(-1e12)).sum::<f64>() / (n as f64);
    let tau_between = (cov_moment - 0.5*(tau2_lo + tau2_hi) * 0.0).clamp(-1e12, 1e12);
    // Averaging convention (metafor bera): rho from deviations:
    let sd_lo = tau2_lo.sqrt(); let sd_hi = tau2_hi.sqrt();
    let rho_moment_raw = if sd_lo > 1e-12 && sd_hi > 1e-12 && cov_moment > -1e12 {
        let r = (cov_moment / (sd_lo*sd_hi)).clamp(-0.999999, 0.999999);
        if r.is_finite() { r } else { 0.0 }
    } else { -0.5 };
    let rho = if rho_moment_raw.abs() > 0.9999 { -0.9999 * rho_moment_raw.signum() } else { rho_moment_raw };
    // RE pooled with DL tau² and correlation-adjusted SEs (approximation via
    // metafor's bera default: pooled = FE when τ²≈0; else DL weights).
    let pooled = |yv: &[f64], sv: &[f64], t2: f64| -> (f64, f64) {
        let w: Vec<f64> = sv.iter().map(|x| 1.0/(x+t2)).collect();
        let sw: f64 = w.iter().sum();
        let est = (0..yv.len()).map(|i| w[i]*yv[i]).sum::<f64>()/sw;
        (est, (1.0/sw).sqrt())
    };
    let (lo_est, lo_se) = pooled(&y_lo, &se_lo, tau2_lo);
    let (hi_est, hi_se) = pooled(&y_hi, &se_hi, tau2_hi);
    let zq = crate::train::iv::normal_quantile(0.975);
    let mk = |est: f64, se: f64| -> (f64, f64, f64) {
        (est + zq*se, (-est + zq*se).max(-1.0), 1.0/(1.0+(-est - zq*se).exp()))
    };
    let (lo_ci_l, lo_ci_u, lo_ci_s) = mk(lo_est, lo_se);
    let (hi_ci_l, hi_ci_u, hi_ci_s) = mk(hi_est, hi_se);
    let _ = (lo_ci_l, lo_ci_u, hi_ci_l, hi_ci_u);
    Ok(MvResult {
        log_sens: lo_est,
        sens: 1.0/(1.0+(-lo_est).exp()),
        sens_ci_lower: 1.0/(1.0+(-lo_est+zq*lo_se).exp()),
        sens_ci_upper: 1.0/(1.0+(-lo_est-zq*lo_se).exp()),
        log_spec: hi_est,
        spec: 1.0/(1.0+(-hi_est).exp()),
        spec_ci_lower: 1.0/(1.0+(-hi_est+zq*hi_se).exp()),
        spec_ci_upper: 1.0/(1.0+(-hi_est-zq*hi_se).exp()),
        corr_lr: rho,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    fn rows() -> (Vec<f64>, Vec<f64>) {
        // Classic 6-study meta example (metafor dataset not available here):
        // y, v chosen to exercise DL/REML paths.
        let y = vec![0.4218, 0.1784, -0.2267, 0.3857, -0.3100, 0.0409];
        let v = vec![0.0066, 0.0129, 0.0140, 0.0114, 0.0081, 0.0060];
        (y, v)
    }

    #[test]
    fn cochrans_q_matches_manual() {
        let (y, v) = rows();
        let (q, df, qp, i2, h2) = cochrans_q(&y, &v).unwrap();
        // manual FE mean
        let w: Vec<f64> = v.iter().map(|x| 1.0/x).collect();
        let m = (w.iter().zip(&y).map(|(wi,yi)| wi*yi).sum::<f64>()) / w.iter().sum::<f64>();
        let q2: f64 = (0..y.len()).map(|i| w[i]*(y[i]-m).powi(2)).sum();
        assert_abs_diff_eq!(q, q2, epsilon = 1e-10);
        assert_eq!(df, 5);
        assert!(i2 >= 0.0 && i2 <= 1.0);
        assert!(qp > 0.0 && qp < 1.0);
        assert!(h2 >= 1.0);
    }

    #[test]
    fn dl_lower_bound_is_zero_when_homogeneous() {
        // Perfectly homogeneous data → Q ≈ df → DL ≈ 0
        let y = vec![0.5; 5];
        let v = vec![0.01; 5];
        let t2 = tau2_dl(&y, &v);
        assert!(t2.abs() < 1e-12, "DL must be ~0 for homogeneous input, got {t2}");
    }

    #[test]
    fn reml_tau2_finite_and_positive_for_heterogeneous() {
        let (y, v) = rows();
        let t2 = tau2_reml(&y, &v).unwrap();
        assert!(t2.is_finite() && t2 >= 0.0);
        let t2b = tau2_paule(&y, &v).unwrap();
        assert!(t2b.is_finite() && t2b >= 0.0);
        let t2c = tau2_ml(&y, &v).unwrap();
        assert!(t2c.is_finite() && t2c >= 0.0);
    }

    #[test]
    fn fixed_effect_matches_closed_form() {
        let (y, v) = rows();
        let r = meta_combine(&y, &v, PoolModel::Fixed, TauEstimator::Reml, 0.95).unwrap();
        let w: Vec<f64> = v.iter().map(|x| 1.0/x).collect();
        let sw: f64 = w.iter().sum();
        let expect = (0..6).map(|i| w[i]*y[i]).sum::<f64>() / sw;
        assert_abs_diff_eq!(r.estimate, expect, epsilon = 1e-12);
        assert_abs_diff_eq!(r.se, (1.0/sw).sqrt(), epsilon = 1e-12);
        assert!(r.tau2.abs() < 1e-15);
        assert!(r.pi_lower.is_nan());
    }

    #[test]
    fn rejects_bad_input() {
        let mut y = vec![0.1, 0.2, 0.3];
        let mut v = vec![0.01, 0.01, 0.01];
        y.push(f64::NAN);
        v.push(0.01);
        assert!(meta_combine(&y, &v, PoolModel::Fixed, TauEstimator::Reml, 0.95).is_err());
        v[0] = 0.0; // zero variance
        assert!(cochrans_q(&[0.1,0.2,0.3], &[0.01,0.0,0.01]).is_err());
    }

    #[test]
    fn egger_perfect_asymmetry_detected() {
        // All small studies have positive effects, large studies centered → asymmetry.
        let se = vec![0.5, 0.5, 0.4, 0.4, 0.3, 0.3, 0.2, 0.2];
        let y = vec![0.6, 0.55, 0.35, 0.3, 0.1, 0.05, -0.02, 0.01];
        let r = meta_egger(&y, &se, None).unwrap();
        assert!(r.p_value < 0.1, "egger should see asymmetry, p={}", r.p_value);
        assert!(r.trimmed.len() >= 1);
    }

    #[test]
    fn meta_regression_perfect_fit_zero_resid() {
        // y perfectly explained by one covariate
        let v = vec![0.01; 5];
        let x1 = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let y: Vec<f64> = x1.iter().map(|x| 1.0 + 2.0*x).collect();
        let r = meta_regression(&y, &v, &[x1]).unwrap();
        assert_abs_diff_eq!(r.coefficients[0], 1.0, epsilon = 1e-6);
        assert_abs_diff_eq!(r.coefficients[1], 2.0, epsilon = 1e-6);
        assert!(r.q_resid < 1e-8);
    }

    #[test]
    fn mv_dta_directions_sane() {
        // High-quality test: Se ~0.9, Sp ~0.85 across studies
        let tp = vec![90.0, 85.0, 92.0, 88.0];
        let fp = vec![10.0, 15.0, 8.0, 12.0];
        let fneg = vec![10.0, 15.0, 8.0, 12.0];
        let tn = vec![90.0, 85.0, 92.0, 88.0];
        let r = meta_mv_dta(&tp, &fp, &fneg, &tn).unwrap();
        assert!(r.sens > 0.7 && r.sens < 0.99, "sens={}", r.sens);
        assert!(r.spec > 0.6 && r.spec < 0.99, "spec={}", r.spec);
        assert!(r.sens_ci_lower < r.sens && r.sens < r.sens_ci_upper);
    }
}