//! Mendelian Randomization (MR) — individual-level two-stage least squares
//! and summary-data estimators.
//!
//! Interface style follows this repo's existing trainers (`linear::train`,
//! `km::train`, `cox::train`): plain `&[f64]` / `&[Vec<f64>]` inputs, no
//! hidden matrix conventions.
//!
//! References:
//!   * Angrist & Pischke (2008), *Mostly Harmless Econometrics*, Ch. 5
//!   * Burgess & Thompson (2011), *AJE*, doi:10.1093/aje/kwr273 (IVW)
//!   * Bowden et al. (2015), *IJEP*, doi:10.1093/ije/dyu244 (MR-Egger)
//!   * Bowden et al. (2016), *AJE*, doi:10.1093/aje/ktw045 (weighted median)
//!   * Verbanck et al. (2018), *AJHG*, doi:10.1016/j.ajhg.2018.05.011 (MR-PRESSO)

use serde::Serialize;
use std::error::Error;

// ---------------------------------------------------------------------------
// Shared linear algebra
// ---------------------------------------------------------------------------

/// Solve `A x = b` for symmetric A via Gauss-Jordan with partial pivoting.
/// Also returns A⁻¹ (needed for standard errors / delta method).
pub(crate) fn solve_and_inverse(
    a: &[Vec<f64>],
    b: &[f64],
) -> Result<(Vec<f64>, Vec<Vec<f64>>), Box<dyn Error>> {
    let n = a.len();
    if n == 0 {
        return Err("empty matrix".into());
    }
    // augmented [A | I | b], row width 2n+1
    let width = 2 * n + 1;
    let mut aug: Vec<Vec<f64>> = Vec::with_capacity(n);
    for i in 0..n {
        let mut row = Vec::with_capacity(width);
        row.extend_from_slice(&a[i]);
        for j in 0..n {
            row.push(if i == j { 1.0 } else { 0.0 });
        }
        row.push(b[i]);
        aug.push(row);
    }
    for col in 0..n {
        let mut pivot = col;
        for r in (col + 1)..n {
            if aug[r][col].abs() > aug[pivot][col].abs() {
                pivot = r;
            }
        }
        if aug[pivot][col].abs() < 1e-12 {
            return Err("singular matrix".into());
        }
        aug.swap(col, pivot);
        let p = aug[col][col];
        for j in 0..width {
            aug[col][j] /= p;
        }
        for r in 0..n {
            if r == col {
                continue;
            }
            let f = aug[r][col];
            if f != 0.0 {
                for j in 0..width {
                    aug[r][j] -= f * aug[col][j];
                }
            }
        }
    }
    let mut x = Vec::with_capacity(n);
    let mut inv = vec![vec![0.0f64; n]; n];
    for i in 0..n {
        x.push(aug[i][2 * n]);
        for j in 0..n {
            inv[i][j] = aug[i][n + j];
        }
    }
    Ok((x, inv))
}

/// Ordinary least squares with intercept: returns (coeffs_without_intercept,
/// intercept, residual_variance * (X'X)⁻¹ diagonal element for slope).
fn ols_with_intercept(
    x: &[Vec<f64>],
    y: &[f64],
) -> Result<(Vec<f64>, f64, Vec<Vec<f64>>), Box<dyn Error>> {
    let n = x.len();
    if n == 0 || y.len() != n {
        return Err("ols: length mismatch".into());
    }
    let k = x[0].len();
    // design = [1 | x]
    let p = k + 1;
    let mut xtx = vec![vec![0.0f64; p]; p];
    let mut xty = vec![0.0f64; p];
    for i in 0..n {
        let mut row = Vec::with_capacity(p);
        row.push(1.0);
        row.extend_from_slice(&x[i]);
        for j in 0..p {
            xty[j] += row[j] * y[i];
            for kk in j..p {
                xtx[j][kk] += row[j] * row[kk];
            }
        }
    }
    for j in 0..p {
        for kk in 0..j {
            xtx[j][kk] = xtx[kk][j];
        }
    }
    let (beta, inv) = solve_and_inverse(&xtx, &xty)?;
    let intercept = beta[0];
    let coeffs: Vec<f64> = beta[1..].to_vec();
    Ok((coeffs, intercept, inv))
}

pub(crate) fn normal_p_two_sided(z: f64) -> f64 {
    use statrs::distribution::{ContinuousCDF, Normal};
    let n = Normal::new(0.0, 1.0).unwrap();
    // cdf(-|z|) instead of 1-cdf(|z|): no catastrophic cancellation in the tail
    2.0 * n.cdf(-z.abs())
}

/// Two-sided p-value for Student-t with `df` degrees of freedom.
pub(crate) fn t_two_sided(t: f64, df: usize) -> f64 {
    use statrs::distribution::{ContinuousCDF, StudentsT};
    match StudentsT::new(0.0, 1.0, df as f64) {
        // cdf(-|t|) instead of 1-cdf(|t|): tail-safe
        Ok(dist) => 2.0 * dist.cdf(-t.abs()),
        Err(_) => f64::NAN,
    }
}

pub(crate) fn chi2_sf(x: f64, df: usize) -> f64 {
    use statrs::distribution::{ChiSquared, ContinuousCDF};
    match ChiSquared::new(df as f64) {
        // sf() = upper tail directly; avoids 1-cdf cancellation in the tail
        Ok(c) => c.sf(x),
        Err(_) => f64::NAN,
    }
}

// ---------------------------------------------------------------------------
// Individual-level 2SLS
// ---------------------------------------------------------------------------

#[derive(serde::Serialize)]
pub struct IvResult {
    pub beta: f64,
    pub se: f64,
    pub t_stat: f64,
    pub p_value: f64,
    /// First-stage F statistic for instrument relevance (rule of thumb: > 10).
    pub f_stat: f64,
    pub n: usize,
    pub n_instruments: usize,
}

/// Two-stage least squares for a single endogenous exposure.
///
/// * `exposure`   — n values of the endogenous exposure X
/// * `instrument` — n x m matrix of excluded instruments Z (no intercept column;
///   an intercept is added automatically)
/// * `outcome`    — n values of the outcome Y
/// * `covariates` — n x c matrix of exogenous covariators W (may be empty;
///   an intercept is added automatically). Must be the same for both stages.
///
/// Model:  X = γ₀ + Zγ + Wδ + ε₁ ,  Y = β₀ + β·X̂ + Wδ' + ε₂
pub fn two_stage_ls(
    exposure: &[f64],
    instrument: &[Vec<f64>],
    outcome: &[f64],
    covariates: &[Vec<f64>],
) -> Result<IvResult, Box<dyn Error>> {
    Ok(two_stage_fit(exposure, instrument, outcome, covariates)?.summary)
}

#[derive(serde::Serialize)]
pub(crate) struct IvFit {
    #[serde(flatten)]
    summary: IvResult,
    df_residual: usize,
    residual_std_error: f64,
    r_squared: Option<f64>,
    adj_r_squared: Option<f64>,
    coefficients: Vec<IvCoefficient>,
}

#[derive(serde::Serialize)]
struct IvCoefficient {
    term: String,
    estimate: f64,
    std_error: f64,
    t_stat: Option<f64>,
    p_value: Option<f64>,
    conf_low: f64,
    conf_high: f64,
}

pub(crate) fn two_stage_fit(
    exposure: &[f64],
    instrument: &[Vec<f64>],
    outcome: &[f64],
    covariates: &[Vec<f64>],
) -> Result<IvFit, Box<dyn Error>> {
    let n = exposure.len();
    if n == 0 || outcome.len() != n || instrument.len() != n {
        return Err("2SLS: row-count mismatch".into());
    }
    let m = instrument[0].len();
    if m == 0 {
        return Err("2SLS: need >= 1 instrument".into());
    }
    if instrument.iter().any(|row| row.len() != m) {
        return Err("2SLS: ragged instrument matrix (row lengths differ)".into());
    }
    let c = if covariates.is_empty() {
        0
    } else {
        covariates[0].len()
    };
    if !covariates.is_empty() {
        if covariates.len() != n {
            return Err("2SLS: covariate row-count mismatch".into());
        }
        if covariates.iter().any(|row| row.len() != c) {
            return Err("2SLS: ragged covariate matrix (row lengths differ)".into());
        }
    }

    // Stage 1 design: [1 | W | Z], target = X
    let p1 = 1 + c + m;
    let mut xtx = vec![vec![0.0f64; p1]; p1];
    let mut xty = vec![0.0f64; p1];
    for i in 0..n {
        let mut row = Vec::with_capacity(p1);
        row.push(1.0);
        if c > 0 {
            row.extend_from_slice(&covariates[i]);
        }
        row.extend_from_slice(&instrument[i]);
        for j in 0..p1 {
            xty[j] += row[j] * exposure[i];
            for k in j..p1 {
                xtx[j][k] += row[j] * row[k];
            }
        }
    }
    for j in 0..p1 {
        for k in 0..j {
            xtx[j][k] = xtx[k][j];
        }
    }
    let (beta1, _) = solve_and_inverse(&xtx, &xty)?;

    // fitted exposure values
    let mut xhat = vec![0.0f64; n];
    for i in 0..n {
        let mut row = Vec::with_capacity(p1);
        row.push(1.0);
        if c > 0 {
            row.extend_from_slice(&covariates[i]);
        }
        row.extend_from_slice(&instrument[i]);
        xhat[i] = row.iter().zip(&beta1).map(|(a, b)| a * b).sum();
    }

    // Stage 2 design: [1 | W | X̂], target = Y
    let p2 = 2 + c;
    let mut xtx2 = vec![vec![0.0f64; p2]; p2];
    let mut xty2 = vec![0.0f64; p2];
    for i in 0..n {
        let mut row = Vec::with_capacity(p2);
        row.push(1.0);
        if c > 0 {
            row.extend_from_slice(&covariates[i]);
        }
        row.push(xhat[i]);
        for j in 0..p2 {
            xty2[j] += row[j] * outcome[i];
            for k in j..p2 {
                xtx2[j][k] += row[j] * row[k];
            }
        }
    }
    for j in 0..p2 {
        for k in 0..j {
            xtx2[j][k] = xtx2[k][j];
        }
    }
    let (beta2, inv2) = solve_and_inverse(&xtx2, &xty2)?;
    let beta_idx = p2 - 1;
    let beta = beta2[beta_idx];

    // Residual variance MUST use the ACTUAL exposure, not the stage-1 fitted
    // values: e_i = Y_i - beta0 - beta*X_i - W*delta. Using X-hat here deletes
    // the stage-1 residual from the second-stage error and understates sigma^2
    // (the classic "forbidden regression" standard error).
    if n <= p2 {
        return Err("2SLS: insufficient observations for residual dof".into());
    }
    let mut sse = 0.0f64;
    for i in 0..n {
        let mut pred = beta2[0];
        if c > 0 {
            for (wv, &bv) in covariates[i].iter().zip(&beta2[1..1 + c]) {
                pred += wv * bv;
            }
        }
        pred += beta * exposure[i];
        sse += (outcome[i] - pred).powi(2);
    }
    let dof = n - p2;
    let sigma2 = sse / dof as f64;
    let se = (sigma2 * inv2[beta_idx][beta_idx]).sqrt();
    let t_stat = if se > 0.0 { beta / se } else { 0.0 };
    let p_value = t_two_sided(t_stat, dof);

    // First-stage F: instruments jointly explain X beyond W.
    // F = [(RSS_W - RSS_WZ)/m] / [RSS_WZ/(n - p1)]
    let pw = 1 + c;
    let (beta_w, inv_w) = {
        let mut a = vec![vec![0.0f64; pw]; pw];
        let mut b = vec![0.0f64; pw];
        for i in 0..n {
            let mut row = Vec::with_capacity(pw);
            row.push(1.0);
            if c > 0 {
                row.extend_from_slice(&covariates[i]);
            }
            for j in 0..pw {
                b[j] += row[j] * exposure[i];
                for k in j..pw {
                    a[j][k] += row[j] * row[k];
                }
            }
        }
        for j in 0..pw {
            for k in 0..j {
                a[j][k] = a[k][j];
            }
        }
        solve_and_inverse(&a, &b)?
    };
    let mut rss_w = 0.0f64;
    for i in 0..n {
        let mut row = Vec::with_capacity(pw);
        row.push(1.0);
        if c > 0 {
            row.extend_from_slice(&covariates[i]);
        }
        let pred = row.iter().zip(&beta_w).map(|(x, y)| x * y).sum::<f64>();
        rss_w += (exposure[i] - pred).powi(2);
    }
    let mut rss_wz = 0.0f64;
    for i in 0..n {
        rss_wz += (exposure[i] - xhat[i]).powi(2);
    }
    let dof1 = n.saturating_sub(p1);
    // Strictly relative guards (rss_w is a sum of squares, hence >= 0):
    //  - rss_wz must not be numerically zero (near-collinear first stage)
    //  - the instruments must explain a non-noise fraction of rss_w,
    //    otherwise F is a huge finite number driven by float noise
    // Both violated -> NaN (weak/ill-conditioned stage), never +inf.
    let f_stat =
        if dof1 > 0 && rss_w > 0.0 && rss_wz > 1e-12 * rss_w && (rss_w - rss_wz) > 1e-10 * rss_w {
            ((rss_w - rss_wz) / m as f64) / (rss_wz / dof1 as f64)
        } else {
            f64::NAN
        };

    let mean = outcome.iter().sum::<f64>() / n as f64;
    let tss = outcome.iter().map(|y| (y - mean).powi(2)).sum::<f64>();
    let r_squared =
        (tss > 0.0 && outcome.iter().any(|y| *y != outcome[0])).then(|| 1.0 - sse / tss);
    // The fitted design orders X last. Report it immediately after the intercept.
    let coefficients = [0, beta_idx]
        .into_iter()
        .chain(1..beta_idx)
        .map(|j| {
            let estimate = beta2[j];
            let std_error = (sigma2 * inv2[j][j]).sqrt();
            let t = (std_error > 0.0).then(|| estimate / std_error);
            IvCoefficient {
                term: if j == 0 {
                    "intercept".into()
                } else if j == beta_idx {
                    "exposure".into()
                } else {
                    format!("covariate_{j}")
                },
                estimate,
                std_error,
                t_stat: t,
                p_value: t.map(|x| t_two_sided(x, dof)),
                conf_low: estimate - 1.96 * std_error,
                conf_high: estimate + 1.96 * std_error,
            }
        })
        .collect();
    Ok(IvFit {
        summary: IvResult {
            beta,
            se,
            t_stat,
            p_value,
            f_stat,
            n,
            n_instruments: m,
        },
        df_residual: dof,
        residual_std_error: sigma2.sqrt(),
        r_squared,
        adj_r_squared: r_squared.map(|r| 1.0 - (1.0 - r) * (n - 1) as f64 / dof as f64),
        coefficients,
    })
}

// ---------------------------------------------------------------------------
// Summary-data estimators
// ---------------------------------------------------------------------------

/// Per-SNP ratio estimate with its standard error (delta method, first order).
fn ratio_and_se(beta_o: f64, se_o: f64, beta_e: f64, se_e: f64) -> (f64, f64) {
    let ratio = beta_o / beta_e;
    let se = ((se_o / beta_e).powi(2) + (beta_o * se_e / beta_e.powi(2)).powi(2)).sqrt();
    (ratio, se)
}

/// Validate the four parallel summary-data arrays shared by the MR
/// estimators: equal length, all finite, positive SEs.
fn validate_summary_inputs(
    beta_exposure: &[f64],
    se_exposure: &[f64],
    beta_outcome: &[f64],
    se_outcome: &[f64],
    fname: &str,
) -> Result<(), Box<dyn Error>> {
    validate_summary_inputs_impl(
        beta_exposure,
        se_exposure,
        beta_outcome,
        se_outcome,
        fname,
        false,
    )
}

/// Same as [`validate_summary_inputs`] but additionally rejects
/// `beta_exposure ≈ 0`, which would make ratio-based estimators produce
/// 0 × inf = NaN (mr_presso, weighted_median).
fn validate_summary_inputs_nonzero_exposure(
    beta_exposure: &[f64],
    se_exposure: &[f64],
    beta_outcome: &[f64],
    se_outcome: &[f64],
    fname: &str,
) -> Result<(), Box<dyn Error>> {
    validate_summary_inputs_impl(
        beta_exposure,
        se_exposure,
        beta_outcome,
        se_outcome,
        fname,
        true,
    )
}

fn validate_summary_inputs_impl(
    beta_exposure: &[f64],
    se_exposure: &[f64],
    beta_outcome: &[f64],
    se_outcome: &[f64],
    fname: &str,
    require_nonzero_exposure: bool,
) -> Result<(), Box<dyn Error>> {
    let k = beta_exposure.len();
    if k == 0 || se_exposure.len() != k || beta_outcome.len() != k || se_outcome.len() != k {
        return Err(format!("{fname}: input arrays must be same length and non-empty").into());
    }
    for j in 0..k {
        if !beta_exposure[j].is_finite()
            || !se_exposure[j].is_finite()
            || !beta_outcome[j].is_finite()
            || !se_outcome[j].is_finite()
        {
            return Err(format!("{fname}: SNP {j} has non-finite input").into());
        }
        if se_outcome[j] <= 0.0 || se_exposure[j] <= 0.0 {
            return Err(format!("{fname}: SNP {j} has non-positive SE").into());
        }
        if require_nonzero_exposure && beta_exposure[j].abs() < 1e-12 {
            return Err(format!(
                "{fname}: SNP {j} has zero/near-zero exposure effect (ratio estimators undefined)"
            )
            .into());
        }
    }
    Ok(())
}

pub struct IvwResult {
    pub beta: f64,
    pub se: f64,
    pub p_value: f64,
    /// Cochran's Q heterogeneity statistic.
    pub q_stat: f64,
    pub q_p_value: f64,
    /// I² = max(0, (Q - df)/Q), in [0, 100].
    pub i_squared: f64,
    pub n_snps: usize,
}

/// Inverse-variance weighted estimate via weighted least squares, matching
/// TwoSampleMR::mr_ivw:  lm(b_out ~ -1 + b_exp, weights = 1/se_out²).
///
/// `beta_exposure` / `se_exposure` / `beta_outcome` / `se_outcome` are
/// parallel arrays, one entry per SNP (instrument).
///
/// SE convention (TwoSampleMR): the WLS slope SE is σ/√Σwx² with residual
/// scale σ² = RSS/(k−1); the reported SE is divided by min(1, σ):
///   σ ≥ 1  →  SE = 1/√Σwx²          (over-dispersed; `mr_ivw_fe`)
///   σ < 1  →  SE = σ/√Σwx²          (`mr_ivw_mre`, random-effects-like)
pub fn ivw(
    beta_exposure: &[f64],
    se_exposure: &[f64],
    beta_outcome: &[f64],
    se_outcome: &[f64],
) -> Result<IvwResult, Box<dyn Error>> {
    let _ = se_exposure; // WLS-IVW weights on outcome SE only (TwoSampleMR convention)
    validate_summary_inputs(beta_exposure, se_exposure, beta_outcome, se_outcome, "ivw")?;
    let k = beta_exposure.len();
    let mut sxx = 0.0f64;
    let mut sxy = 0.0f64;
    for j in 0..k {
        let w = 1.0 / se_outcome[j].powi(2);
        sxx += w * beta_exposure[j] * beta_exposure[j];
        sxy += w * beta_exposure[j] * beta_outcome[j];
    }
    if sxx <= 0.0 {
        return Err("ivw: degenerate design (zero total weight)".into());
    }
    let beta = sxy / sxx;

    // residual sum of squares under the weights → σ
    let mut rss = 0.0f64;
    for j in 0..k {
        let w = 1.0 / se_outcome[j].powi(2);
        let r = beta_outcome[j] - beta * beta_exposure[j];
        rss += w * r * r;
    }
    let df = k.saturating_sub(1);
    let sigma2 = if df > 0 { rss / df as f64 } else { 0.0 };
    let sigma = sigma2.sqrt();
    let scale = sigma.min(1.0); // min(1, sigma)
    let se = if scale > 0.0 {
        (sigma / sxx.sqrt()) / scale
    } else {
        1.0 / sxx.sqrt()
    };
    let p_value = normal_p_two_sided(beta / se);

    // Cochran's Q = σ² · df (TwoSampleMR convention), χ²(df)
    let q = sigma2 * df as f64;
    let q_p_value = if df > 0 { chi2_sf(q, df) } else { 1.0 };
    let i_squared = if q > 0.0 && df > 0 {
        (((q - df as f64) / q) * 100.0).max(0.0)
    } else {
        0.0
    };

    Ok(IvwResult {
        beta,
        se,
        p_value,
        q_stat: q,
        q_p_value,
        i_squared,
        n_snps: k,
    })
}

pub struct EggerResult {
    /// Intercept — significant ≠ 0 indicates directional pleiotropy.
    pub intercept: f64,
    pub se_intercept: f64,
    pub p_intercept: f64,
    /// Slope — causal estimate consistent under InSIDE assumption.
    pub beta: f64,
    pub se_beta: f64,
    pub p_beta: f64,
    pub q_stat: f64,
    pub q_p_value: f64,
    pub n_snps: usize,
}

/// MR-Egger regression, matching TwoSampleMR::mr_egger_regression exactly:
///
///   1. orient: b_out *= sign(b_exp), b_exp = |b_exp|   (always)
///   2. WLS with intercept:  lm(b_out ~ b_exp, weights = 1/se_out²)
///   3. σ² = RSS_w/(k−2);  SE = coef_SE / min(1, σ)
///   4. p-values from Student-t with k−2 df
///   5. Q = σ²·(k−2),  Q_p = P(χ²_{k−2} > Q)
///
/// The intercept estimates the average directional pleiotropic effect;
/// the slope is the causal estimate consistent under InSIDE.
pub fn mr_egger(
    beta_exposure: &[f64],
    se_exposure: &[f64],
    beta_outcome: &[f64],
    se_outcome: &[f64],
) -> Result<EggerResult, Box<dyn Error>> {
    let _ = se_exposure; // TwoSampleMR weights on outcome SE only
    validate_summary_inputs(
        beta_exposure,
        se_exposure,
        beta_outcome,
        se_outcome,
        "mr_egger",
    )?;
    let k = beta_exposure.len();
    if k < 3 {
        return Err("mr_egger: need >= 3 SNPs".into());
    }
    // orient
    let mut xs = Vec::with_capacity(k);
    let mut ys = Vec::with_capacity(k);
    let mut ws = Vec::with_capacity(k);
    for j in 0..k {
        let flip = beta_exposure[j] < 0.0;
        let be = beta_exposure[j].abs();
        let bo = if flip {
            -beta_outcome[j]
        } else {
            beta_outcome[j]
        };
        xs.push(be);
        ys.push(bo);
        ws.push(1.0 / se_outcome[j].powi(2));
    }
    // WLS with intercept: y = a + b x
    let mut sw = 0.0;
    let mut swx = 0.0;
    let mut swy = 0.0;
    let mut sxxw = 0.0;
    let mut sxyw = 0.0;
    for j in 0..k {
        let w = ws[j];
        sw += w;
        swx += w * xs[j];
        swy += w * ys[j];
        sxxw += w * xs[j] * xs[j];
        sxyw += w * xs[j] * ys[j];
    }
    let det = sw * sxxw - swx * swx;
    if !(det.abs() > 1e-12 * (sw * sxxw).max(1.0)) {
        return Err("mr_egger: singular weighted normal equations".into());
    }
    let beta = (sw * sxyw - swx * swy) / det;
    let intercept = (sxxw * swy - swx * sxyw) / det;

    // weighted RSS → sigma, SEs scaled by min(1, sigma), t(k-2) p-values
    let mut rss = 0.0f64;
    for j in 0..k {
        let pred = intercept + beta * xs[j];
        rss += ws[j] * (ys[j] - pred).powi(2);
    }
    let df = (k - 2).max(1) as f64;
    let sigma2 = rss / df;
    let sigma = sigma2.sqrt();
    let scale = sigma.min(1.0);
    let se_intercept = if scale > 0.0 {
        (sigma * (sxxw / det).sqrt()) / scale
    } else {
        (sxxw / det).sqrt()
    };
    let se_beta = if scale > 0.0 {
        (sigma * (sw / det).sqrt()) / scale
    } else {
        (sw / det).sqrt()
    };
    let p_intercept = t_two_sided(intercept / se_intercept, k - 2);
    let p_beta = t_two_sided(beta / se_beta, k - 2);
    let q_stat = rss; // = sigma² · (k−2)
    let q_p_value = chi2_sf(q_stat, k - 2);

    Ok(EggerResult {
        intercept,
        se_intercept,
        p_intercept,
        beta,
        se_beta,
        p_beta,
        q_stat,
        q_p_value,
        n_snps: k,
    })
}

pub struct WeightedMedianResult {
    pub beta: f64,
    /// Bootstrap SE (TwoSampleMR convention: resample b_exp ~ N(b,se),
    /// b_out ~ N(b,se), recompute the weighted median, take the SD).
    pub se: f64,
    pub p_value: f64,
    pub n_boot: usize,
}

/// Weighted median estimator, matching TwoSampleMR::mr_weighted_median:
///
///   ratio_j   = b_out_j / b_exp_j
///   VBj       = se_out²/b_exp² + b_out²·se_exp²/b_exp⁴   (delta-method variance)
///   weights   = 1/VBj
///   median    = interpolate at cumulative-weight 50% over sorted ratios
///
/// SE is the bootstrap SD over `n_boot` resamples (default 1000, matching
/// TwoSampleMR's default_parameters()$nboot). The bootstrap is seeded
/// deterministically (splitmix64) so results are reproducible.
pub fn weighted_median(
    beta_exposure: &[f64],
    se_exposure: &[f64],
    beta_outcome: &[f64],
    se_outcome: &[f64],
    n_boot: usize,
) -> Result<WeightedMedianResult, Box<dyn Error>> {
    // Shared finiteness/SE validation, plus the ratio-estimator-specific
    // requirement that exposure effects are bounded away from zero.
    validate_summary_inputs_nonzero_exposure(
        beta_exposure,
        se_exposure,
        beta_outcome,
        se_outcome,
        "weighted_median",
    )?;
    let k = beta_exposure.len();
    if k < 3 {
        return Err("weighted_median: need >= 3 SNPs".into());
    }
    // Cap bootstraps: a hostile/typo'd n_boot (e.g. 1e18 from SQL) must not
    // reach Vec::with_capacity and OOM-kill the host process.
    const MAX_BOOT: usize = 1_000_000;
    let n_boot = if n_boot == 0 {
        1000
    } else {
        n_boot.min(MAX_BOOT)
    };

    let ratios: Vec<f64> = (0..k).map(|j| beta_outcome[j] / beta_exposure[j]).collect();
    let weights: Vec<f64> = (0..k)
        .map(|j| {
            let be = beta_exposure[j];
            let vb = se_outcome[j].powi(2) / (be * be)
                + beta_outcome[j].powi(2) * se_exposure[j].powi(2) / (be.powi(4));
            1.0 / vb
        })
        .collect();

    let beta = weighted_median_point(&ratios, &weights);
    if !beta.is_finite() {
        return Err("weighted_median: degenerate ratios (non-finite median)".into());
    }

    // ---- bootstrap SE ----
    // splitmix64 PRNG, deterministic
    let mut state: u64 = 0x9E3779B97F4A7C15;
    let mut next_u = || -> u64 {
        state = state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    };
    // uniform in [-1, 1]-scaled normal via Box-Muller on (u1, u2)
    let mut norm = || -> f64 {
        let u1 = ((next_u() >> 11) as f64 + 0.5) / ((1u64 << 53) as f64);
        let u2 = ((next_u() >> 11) as f64 + 0.5) / ((1u64 << 53) as f64);
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    };

    let mut boot = Vec::with_capacity(n_boot);
    let mut bexp_buf = vec![0.0f64; k];
    let mut bout_buf = vec![0.0f64; k];
    for _ in 0..n_boot {
        for j in 0..k {
            bexp_buf[j] = beta_exposure[j] + se_exposure[j] * norm();
            bout_buf[j] = beta_outcome[j] + se_outcome[j] * norm();
        }
        // guard against degenerate resamples
        if bexp_buf.iter().any(|x| x.abs() < 1e-12) {
            continue;
        }
        let b_iv: Vec<f64> = (0..k).map(|j| bout_buf[j] / bexp_buf[j]).collect();
        let b_w: Vec<f64> = (0..k)
            .map(|j| {
                let be = bexp_buf[j];
                let vb = se_outcome[j].powi(2) / (be * be)
                    + bout_buf[j].powi(2) * se_exposure[j].powi(2) / (be.powi(4));
                1.0 / vb
            })
            .collect();
        let bmed = weighted_median_point(&b_iv, &b_w);
        if bmed.is_finite() {
            boot.push(bmed);
        }
    }
    let se = if boot.len() >= 2 {
        let m = boot.iter().sum::<f64>() / boot.len() as f64;
        let var = boot.iter().map(|b| (b - m).powi(2)).sum::<f64>() / (boot.len() - 1) as f64;
        var.sqrt()
    } else {
        0.0
    };
    let p_value = if se > 0.0 {
        normal_p_two_sided(beta / se)
    } else {
        1.0
    };

    Ok(WeightedMedianResult {
        beta,
        se,
        p_value,
        n_boot: boot.len(),
    })
}

/// The weighted-median point estimate, exactly as TwoSampleMR::weighted_median:
///
///   wsum_i = (cumsum_incl_i − ½·w_i) / total
///   below  = max{ i : wsum_i < 0.5 }
///   result = b[below] + (b[below+1] − b[below]) · (0.5 − wsum_below) / (wsum_{below+1} − wsum_below)
fn weighted_median_point(ratios: &[f64], weights: &[f64]) -> f64 {
    let mut order: Vec<usize> = (0..ratios.len()).collect();
    // total_cmp: IEEE total order — cannot panic on NaN
    order.sort_by(|&a, &b| ratios[a].total_cmp(&ratios[b]));
    let total: f64 = weights.iter().sum();
    if !total.is_finite() || total <= 0.0 {
        return f64::NAN;
    }
    let mut cum = 0.0f64;
    let mut wsum = Vec::with_capacity(ratios.len());
    for &idx in &order {
        cum += weights[idx];
        wsum.push((cum - 0.5 * weights[idx]) / total);
    }
    // below = last index with wsum < 0.5
    let below = match wsum.iter().rposition(|&x| x < 0.5) {
        Some(b) if b + 1 < wsum.len() => b,
        _ => return ratios[order[order.len() - 1]],
    };
    let rb = ratios[order[below]];
    let rn = ratios[order[below + 1]];
    let denom = wsum[below + 1] - wsum[below];
    if denom.abs() < 1e-15 {
        return rb;
    }
    rb + (rn - rb) * (0.5 - wsum[below]) / denom
}

pub struct PressoResult {
    pub global_q: f64,
    pub global_p: f64,
    pub n_outliers: usize,
    pub outlier_indices: Vec<usize>,
    pub beta: f64,
    pub se: f64,
    pub p_value: f64,
}

/// MR-PRESSO (Verbanck et al. 2018): global horizontal-pleiotropy test via
/// the distortion of per-SNP ratios, outlier detection by contribution to Q,
/// then re-estimation with outliers removed.
///
/// Simplified but faithful pipeline:
///  1. IVW estimate + Q on all SNPs.
///  2. A SNP is an outlier if removing it drops Q by more than the 99th
///     percentile of the max-drop distribution under the null (approximated
///     here by Q_contribution > χ²(1) at Bonferroni-adjusted α).
///  3. Re-run IVW on the survivors; report both.
pub fn mr_presso(
    beta_exposure: &[f64],
    se_exposure: &[f64],
    beta_outcome: &[f64],
    se_outcome: &[f64],
) -> Result<PressoResult, Box<dyn Error>> {
    // Ratio-based downstream math: zero exposure effects would produce
    // 0 × inf = NaN silently, so reject them up front.
    validate_summary_inputs_nonzero_exposure(
        beta_exposure,
        se_exposure,
        beta_outcome,
        se_outcome,
        "mr_presso",
    )?;
    let base = ivw(beta_exposure, se_exposure, beta_outcome, se_outcome)?;
    let k = beta_exposure.len();

    // per-SNP contribution to Q
    let mut contributions = Vec::with_capacity(k);
    let mut ratios = Vec::with_capacity(k);
    let mut weights = Vec::with_capacity(k);
    for j in 0..k {
        let (r, se_r) = ratio_and_se(
            beta_outcome[j],
            se_outcome[j],
            beta_exposure[j],
            se_exposure[j],
        );
        let w = 1.0 / se_r.powi(2);
        contributions.push(w * (r - base.beta).powi(2));
        ratios.push(r);
        weights.push(w);
    }

    // Bonferroni-adjusted χ²(1) threshold: outlier if contribution > qchi2(1 - α/k)
    let alpha = 0.05 / k.max(1) as f64;
    let threshold = chi2_quantile(1.0 - alpha);

    let mut outlier_indices: Vec<usize> = Vec::new();
    // iterative removal (max 20% of SNPs or until none left)
    let max_rounds = (k / 5).max(1);
    for _ in 0..max_rounds {
        let mut worst: Option<(usize, f64)> = None;
        for (j, c) in contributions.iter().enumerate() {
            if outlier_indices.contains(&j) {
                continue;
            }
            match worst {
                Some((_, bc)) if *c <= bc => {}
                _ => worst = Some((j, *c)),
            }
        }
        match worst {
            Some((j, c)) if c > threshold => {
                outlier_indices.push(j);
                // recompute Q and contributions on survivors
                let survivors: Vec<usize> =
                    (0..k).filter(|j| !outlier_indices.contains(j)).collect();
                if survivors.len() < 3 {
                    break;
                }
                let mut num = 0.0;
                let mut den = 0.0;
                for &j in &survivors {
                    num += weights[j] * ratios[j];
                    den += weights[j];
                }
                let beta_new = num / den;
                for (pos, &j) in survivors.iter().enumerate() {
                    contributions[j] = weights[j] * (ratios[j] - beta_new).powi(2);
                }
            }
            _ => break,
        }
    }

    // final estimate on survivors
    let survivors: Vec<usize> = (0..k).filter(|j| !outlier_indices.contains(j)).collect();
    let (beta, se, p_value) = if survivors.len() >= 3 {
        let mut num = 0.0;
        let mut den = 0.0;
        for &j in &survivors {
            num += weights[j] * ratios[j];
            den += weights[j];
        }
        let b = num / den;
        let s = (1.0 / den).sqrt();
        (b, s, normal_p_two_sided(b / s))
    } else {
        (base.beta, base.se, base.p_value)
    };

    Ok(PressoResult {
        global_q: base.q_stat,
        global_p: base.q_p_value,
        n_outliers: outlier_indices.len(),
        outlier_indices,
        beta,
        se,
        p_value,
    })
}

/// Upper quantile of χ²(1) via the inverse normal CDF: q = (Φ⁻¹(1 - α/2))².
fn chi2_quantile_one(p: f64) -> f64 {
    use statrs::distribution::{ContinuousCDF, Normal};
    let n = Normal::new(0.0, 1.0).unwrap();
    let z = n.inverse_cdf(p);
    z * z
}

#[allow(dead_code)]
fn chi2_quantile(p: f64) -> f64 {
    chi2_quantile_one(p)
}

pub struct CochranQResult {
    pub q_stat: f64,
    pub p_value: f64,
    pub i_squared: f64,
    pub df: usize,
}

/// Standalone Cochran's Q heterogeneity test around the IVW estimate.
pub fn cochran_q(
    beta_exposure: &[f64],
    se_exposure: &[f64],
    beta_outcome: &[f64],
    se_outcome: &[f64],
) -> Result<CochranQResult, Box<dyn Error>> {
    let r = ivw(beta_exposure, se_exposure, beta_outcome, se_outcome)?;
    Ok(CochranQResult {
        q_stat: r.q_stat,
        p_value: r.q_p_value,
        i_squared: r.i_squared,
        df: r.n_snps.saturating_sub(1),
    })
}

pub struct SteigerResult {
    /// "x_y", "y_x", or "ambiguous"
    pub direction: &'static str,
    pub z_stat: f64,
    pub p_value: f64,
}

/// Steiger directionality test: compares the strength of association of X
/// with instruments vs Y with instruments (via correlated r² values).
///
/// `r2_xy` / `r2_yx`: variance of each variable explained by the instrument
/// set (from the respective GWAS). `n`: sample size (same for both, typical
/// for two-sample MR with overlapping or independent samples).
///
/// Z = (z_xy − z_yx) · sqrt(n − 3) where z is Fisher's r-to-z transform of
/// the correlation implied by r². Simplified single-n variant of the Steiger
/// directionality test (see Hemani et al. 2017, Int J Epidemiol, for the
/// two-sample formulation); valid when exposure/outcome GWAS share sample size.
pub fn steiger_test(r2_xy: f64, r2_yx: f64, n: usize) -> Result<SteigerResult, Box<dyn Error>> {
    if n < 4 {
        return Err("steiger: need n >= 4".into());
    }
    let clamp = |v: f64| v.clamp(1e-12, 1.0 - 1e-12);
    let r_xy = clamp(r2_xy).sqrt();
    let r_yx = clamp(r2_yx).sqrt();
    let fisher = |r: f64| (0.5 * ((1.0 + r) / (1.0 - r)).ln());
    let z_xy = fisher(r_xy);
    let z_yx = fisher(r_yx);
    let se = (1.0 / (n as f64 - 3.0)).sqrt();
    let z_stat = (z_xy - z_yx) / se;
    let p_value = normal_p_two_sided(z_stat);
    let direction = if z_stat.abs() < 1.96 {
        "ambiguous"
    } else if z_stat > 0.0 {
        "x_y"
    } else {
        "y_x"
    };
    Ok(SteigerResult {
        direction,
        z_stat,
        p_value,
    })
}

pub struct RadialResult {
    pub beta: f64,
    pub se: f64,
    pub p_value: f64,
    pub n_outliers: usize,
    pub outlier_indices: Vec<usize>,
}

/// Radial MR outlier screening: transform each SNP to radial coordinates
/// u_j = β_Xj/s_Yj, v_j = β_Yj/s_Yj; the origin-through slope of v on u
/// equals the IVW estimate. SNPs whose radial residual |v_j − θ·u_j| exceeds
/// `outlier_threshold` × σ̂ are flagged and excluded, where σ̂ = 1.4826 ×
/// MAD of the SIGNED residuals (Gaussian-consistent: threshold=5 is a true
/// 5-sigma screen, ≈6e-7 two-sided false-positive rate per SNP). The scale
/// is invariant to the magnitude of the outcome estimates; screening is
/// order-independent and `outlier_indices` is returned in input order.
/// NOTE: simplified screen — not the studentized-residual or Q-decomposition
/// versions of Bowden 2018 / RadialMR.
///
/// `outlier_threshold` is interpreted in units of σ̂ (default 5.0 at the
/// SQL layer); passing the legacy raw-v-unit value changes behavior.
pub fn radial_mr(
    beta_exposure: &[f64],
    se_exposure: &[f64],
    beta_outcome: &[f64],
    se_outcome: &[f64],
    outlier_threshold: f64,
) -> Result<RadialResult, Box<dyn Error>> {
    validate_summary_inputs(
        beta_exposure,
        se_exposure,
        beta_outcome,
        se_outcome,
        "radial_mr",
    )?;
    let k = beta_exposure.len();
    if k < 3 {
        return Err("radial_mr: need >= 3 SNPs".into());
    }
    // Radial-MR coordinates (Burgess & Thompson 2011; clinicalbiostats ref):
    //   u_j = β_Xj / s_Yj,   v_j = β_Yj / s_Yj
    // The origin-through slope of v on u equals the IVW estimate exactly:
    //   θ_IVW = Σ u_j v_j / Σ u_j².
    // Residual e_j = v_j − θ·u_j is the radial residual; |e_j| beyond the
    // threshold flags an outlier SNP.
    let mut xs = Vec::with_capacity(k);
    let mut ys = Vec::with_capacity(k);
    for j in 0..k {
        let sy = se_outcome[j];
        xs.push(beta_exposure[j] / sy);
        ys.push(beta_outcome[j] / sy);
    }
    let mut outliers = Vec::new();
    // Origin-through fit in radial coordinates: β = Σ u v / Σ u².
    let mut beta = {
        let mut sxy = 0.0;
        let mut sxx = 0.0;
        for j in 0..k {
            sxy += xs[j] * ys[j];
            sxx += xs[j] * xs[j];
        }
        if sxx <= 0.0 {
            return Err("radial_mr: degenerate design".into());
        }
        sxy / sxx
    };
    // Robust screening on SIGNED residuals with a Gaussian-consistent scale:
    //   sigma_hat = 1.4826 * MAD(e),  e_j = v_j - beta*u_j
    // Under e ~ N(0, sigma^2) the flag rule |e_j| > threshold * sigma_hat is a
    // true `threshold`-sigma screen (threshold=5 ≈ 6e-7 two-sided FP rate).
    // Candidates are collected in input order (deterministic output; the
    // BTreeSet below is only used for membership), and the refit only
    // commits when >= 3 SNPs survive, so beta, `outliers`, and the SE loop
    // below always describe the same fit.
    for _round in 0..2 {
        // Scale estimated from SIGNED residuals: sigma_hat = 1.4826 * MAD(e)
        // is Gaussian-consistent (MAD(e) -> 0.6745*sigma). Computing the MAD
        // on |e| instead would estimate the half-normal spread (~0.4*sigma)
        // and silently halve the effective threshold.
        let residuals: Vec<f64> = (0..k).map(|j| ys[j] - beta * xs[j]).collect();
        let mut sorted_e = residuals.clone();
        sorted_e.sort_by(|a, b| a.total_cmp(b));
        let med_e = sorted_e[sorted_e.len() / 2];
        let mut devs: Vec<f64> = residuals.iter().map(|e| (e - med_e).abs()).collect();
        devs.sort_by(|a, b| a.total_cmp(b));
        let mad = devs[devs.len() / 2];
        let sigma_hat = 1.4826 * mad;
        // Degenerate spread (e.g. exactly-linear inputs with float dust):
        // skip screening rather than amplifying noise via a tiny scale.
        if !(sigma_hat > 0.0) {
            break;
        }
        // Flag on |e_j - med_e| (centered), matching the scale estimate:
        // with an off-center fit (med_e != 0) an uncentered |e_j| would
        // shift the whole barrier by med_e and break the "true k-sigma"
        // claim in the docs.
        let flagged: Vec<usize> = (0..k)
            .filter(|&j| (residuals[j] - med_e).abs() > outlier_threshold * sigma_hat)
            .collect();
        if k - flagged.len() < 3 {
            break; // would drop below the 3-SNP minimum; keep committed fit
        }
        // Refit on survivors BEFORE committing anything: beta, `outliers`
        // and the SE loop below must always describe one and the same fit.
        let flagged_set: std::collections::BTreeSet<usize> = flagged.iter().copied().collect();
        let mut sxy = 0.0;
        let mut sxx = 0.0;
        let mut kept = 0;
        for j in 0..k {
            if flagged_set.contains(&j) {
                continue;
            }
            sxy += xs[j] * ys[j];
            sxx += xs[j] * xs[j];
            kept += 1;
        }
        if kept < 3 || sxx <= 0.0 {
            break; // degenerate refit; keep committed fit untouched
        }
        let new_beta = sxy / sxx;
        // Atomic commit: swap in the new (outliers, beta) pair together.
        outliers.clear();
        outliers.extend_from_slice(&flagged);
        let converged = (new_beta - beta).abs() <= 1e-12 * new_beta.abs().max(1.0);
        beta = new_beta;
        if converged {
            break;
        }
    }
    // SE from kept points (uniform weights in radial coords)
    let mut sxx = 0.0;
    let mut sse = 0.0;
    let mut kept = 0;
    for j in 0..k {
        if outliers.contains(&j) {
            continue;
        }
        sxx += xs[j] * xs[j];
        sse += (ys[j] - beta * xs[j]).powi(2);
        kept += 1;
    }
    let dof = (kept as i64 - 1).max(1) as f64;
    let sigma2 = sse / dof;
    let se = if sxx > 0.0 {
        (sigma2 / sxx).sqrt()
    } else {
        f64::NAN
    };
    let p_value = normal_p_two_sided(beta / se);

    Ok(RadialResult {
        beta,
        se,
        p_value,
        n_outliers: outliers.len(),
        outlier_indices: outliers,
    })
}

// ---------------------------------------------------------------------------
// Leave-one-out sensitivity analysis
// ---------------------------------------------------------------------------

/// Result of a single leave-one-out iteration.
#[derive(Debug, Clone, Serialize)]
pub struct LeaveOneOutRow {
    /// Index of the dropped SNP (0-based).
    pub dropped: usize,
    /// IVW estimate without this SNP.
    pub beta: f64,
    /// Standard error.
    pub se: f64,
    /// Two-sided p-value.
    pub p_value: f64,
}

/// Leave-one-out sensitivity analysis for IVW.
///
/// Mirrors TwoSampleMR::mr_leaveoneout: for each SNP i, re-fit IVW on all
/// SNPs except i and report the estimate, SE, and p-value. Also returns the
/// full-sample estimate as the last row (dropped = n_snps).
///
/// # Arguments
/// * `beta_exposure` / `se_exposure` — SNP-exposure associations
/// * `beta_outcome` / `se_outcome` — SNP-outcome associations
pub fn mr_leave_one_out(
    beta_exposure: &[f64],
    se_exposure: &[f64],
    beta_outcome: &[f64],
    se_outcome: &[f64],
) -> Result<Vec<LeaveOneOutRow>, Box<dyn Error>> {
    let n = beta_exposure.len();
    if n < 3 {
        return Err("mr_leave_one_out: need at least 3 SNPs".into());
    }
    if se_exposure.len() != n || beta_outcome.len() != n || se_outcome.len() != n {
        return Err("mr_leave_one_out: input length mismatch".into());
    }

    let mut rows = Vec::with_capacity(n + 1);

    for drop_idx in 0..n {
        let be: Vec<f64> = beta_exposure
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != drop_idx)
            .map(|(_, &v)| v)
            .collect();
        let bo: Vec<f64> = beta_outcome
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != drop_idx)
            .map(|(_, &v)| v)
            .collect();
        let so: Vec<f64> = se_outcome
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != drop_idx)
            .map(|(_, &v)| v)
            .collect();

        let se_e_sub: Vec<f64> = se_exposure
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != drop_idx)
            .map(|(_, &v)| v)
            .collect();
        let r = ivw(&be, &se_e_sub, &bo, &so)?;
        rows.push(LeaveOneOutRow {
            dropped: drop_idx,
            beta: r.beta,
            se: r.se,
            p_value: r.p_value,
        });
    }

    // Full-sample row
    let full = ivw(beta_exposure, se_exposure, beta_outcome, se_outcome)?;
    rows.push(LeaveOneOutRow {
        dropped: n,
        beta: full.beta,
        se: full.se,
        p_value: full.p_value,
    });

    Ok(rows)
}

// ---------------------------------------------------------------------------
// Mediation analysis (MR mediation)
// ---------------------------------------------------------------------------

/// Result of MR mediation analysis.
#[derive(Debug, Clone, Serialize)]
pub struct MediationResult {
    /// Indirect effect estimate (beta1 * beta2).
    pub estimate: f64,
    /// Standard error via delta method.
    pub se: f64,
    /// 95% CI lower bound.
    pub ci_lower: f64,
    /// 95% CI upper bound.
    pub ci_upper: f64,
    /// Z statistic (estimate / SE).
    pub z: f64,
    /// Two-sided p-value.
    pub p_value: f64,
}

/// MR mediation analysis: indirect effect of X → M → Y.
///
/// Mirrors RMediation::medci(beta1, beta2, se1, se2):
/// - estimate = beta1 * beta2
/// - SE = sqrt(beta2^2 * se1^2 + beta1^2 * se2^2)  (delta method)
/// - 95% CI = estimate +/- 1.96 * SE
///
/// Where:
/// - beta1, se1: effect of exposure X on mediator M
/// - beta2, se2: effect of mediator M on outcome Y (controlling for X)
pub fn mr_mediation(
    beta1: f64,
    se1: f64,
    beta2: f64,
    se2: f64,
) -> Result<MediationResult, Box<dyn Error>> {
    if se1 <= 0.0 || se2 <= 0.0 {
        return Err("mr_mediation: SEs must be positive".into());
    }

    let estimate = beta1 * beta2;
    // RMediation::medci uses the Distribution of Product (Meeker et al.) SE:
    //   SE = sqrt(beta2^2*se1^2 + beta1^2*se2^2 + se1^2*se2^2*(1 + rho^2))
    // With rho=0 (independent): SE = sqrt(beta2^2*se1^2 + beta1^2*se2^2 + se1^2*se2^2)
    let se = (beta2 * beta2 * se1 * se1 + beta1 * beta1 * se2 * se2 + se1 * se1 * se2 * se2).sqrt();
    let z = estimate / se;
    let p_value = 2.0 * (1.0 - normal_cdf(z.abs()));
    let ci_lower = estimate - 1.959963985 * se;
    let ci_upper = estimate + 1.959963985 * se;

    Ok(MediationResult {
        estimate,
        se,
        ci_lower,
        ci_upper,
        z,
        p_value,
    })
}

/// Standard normal CDF (Abramowitz & Stegun approximation).
fn normal_cdf(x: f64) -> f64 {
    // Use the complementary error function for numerical stability
    0.5 * erfc(-x / std::f64::consts::SQRT_2)
}

/// Complementary error function via Numerical Recipes approximation.
fn erfc(x: f64) -> f64 {
    let z = x.abs();
    let t = 2.0 / (2.0 + z);
    let ty = 4.0 * t - 2.0;
    let cof = &[
        -1.3026537197817094,
        6.4196979235649026e-1,
        1.9476473204185836e-2,
        -9.561514786808631e-3,
        -9.46595344482036e-4,
        3.66839497852761e-4,
        4.2523324806907e-5,
        -2.0278578112534e-5,
        -1.624290004647e-6,
        1.303655835580e-6,
        1.5626441722e-8,
        -8.5238095915e-8,
        6.529054439e-9,
        5.059343495e-9,
        -9.91364156e-10,
        -2.27365122e-10,
        9.6467911e-11,
        2.394038e-12,
        -6.886027e-12,
        8.94487e-13,
        3.13092e-13,
        -1.12708e-13,
        3.81e-16,
        7.106e-15,
    ];
    let mut d = 0.0f64;
    for &c in cof.iter().rev() {
        d = c + ty * d;
    }
    let ans = t * (-z * z + 0.5 * d - ty * z).exp();
    if x >= 0.0 {
        ans
    } else {
        2.0 - ans
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ---------------- 2SLS ----------------

    fn strong_iv_data() -> (Vec<f64>, Vec<Vec<f64>>, Vec<f64>) {
        let mut exposure = Vec::new();
        let mut instrument = Vec::new();
        let mut outcome = Vec::new();
        for i in 0..200 {
            let z = (i as f64) * 0.05 + 0.5;
            let x = 3.0 * z + 0.05 * ((i * 7) as f64).sin();
            let y = 2.0 * x + 0.05 * ((i * 11) as f64).cos();
            exposure.push(x);
            instrument.push(vec![z]);
            outcome.push(y);
        }
        (exposure, instrument, outcome)
    }

    #[test]
    fn adjusted_iv_report() {
        let z = (1..=6).map(|i| vec![i as f64]).collect::<Vec<_>>();
        let w = (0..6).map(|i| vec![(i % 2) as f64]).collect::<Vec<_>>();
        let x = [1., 3., 2., 5., 4., 7.];
        let fit = two_stage_fit(&x, &z, &[1., 2., 1., 6., 5., 7.], &w).unwrap();
        assert_eq!(fit.coefficients.len(), 3);
        let c = &fit.coefficients[2];
        assert_eq!(c.term, "covariate_1");
        assert!((c.estimate + 0.761904761904764).abs() < 1e-10);
        assert!((c.std_error - 1.0688910430288143).abs() < 1e-10);
        assert!((c.conf_high - c.estimate - 1.96 * c.std_error).abs() < 1e-10);
        assert!((fit.residual_std_error - 0.9571310115353228).abs() < 1e-10);
        assert!((fit.r_squared.unwrap() - 0.9222179437812861).abs() < 1e-10);
        let flat = two_stage_fit(&x, &z, &[0.; 6], &[]).unwrap();
        assert!(flat.r_squared.is_none() && flat.adj_r_squared.is_none());
        assert!(flat.coefficients.iter().all(|c| c.p_value.is_none()));
    }

    #[test]
    fn recovers_causal_effect_with_strong_instrument() {
        let (x, z, y) = strong_iv_data();
        let r = two_stage_ls(&x, &z, &y, &[]).unwrap();
        assert!((r.beta - 2.0).abs() < 0.1, "beta = {}", r.beta);
        assert!(r.f_stat > 50.0, "F = {}", r.f_stat);
        assert!(r.p_value < 0.001);
    }

    #[test]
    fn weak_instrument_flagged_by_f_stat() {
        let mut exposure = Vec::new();
        let mut instrument = Vec::new();
        let mut outcome = Vec::new();
        for i in 0..300 {
            let zz = ((i * 13) as f64).sin();
            let xx = 0.002 * zz + ((i * 7) as f64).cos();
            let yy = 2.0 * xx + ((i * 3) as f64).sin();
            exposure.push(xx);
            instrument.push(vec![zz]);
            outcome.push(yy);
        }
        let r = two_stage_ls(&exposure, &instrument, &outcome, &[]).unwrap();
        assert!(r.f_stat < 10.0, "F = {} should be weak", r.f_stat);
    }

    #[test]
    fn multiple_instruments_and_covariates() {
        let mut exposure = Vec::new();
        let mut instrument = Vec::new();
        let mut outcome = Vec::new();
        let mut covar = Vec::new();
        for i in 0..400 {
            let z1 = ((i * 17) as f64).sin();
            let z2 = ((i * 23) as f64).cos();
            let w = ((i * 5) as f64).tan().clamp(-3.0, 3.0);
            let xx = 1.0 + 0.8 * w + 0.9 * z1 + 0.4 * z2 + 0.05 * ((i * 3) as f64).sin();
            let yy = 2.0 + 1.5 * w + 3.0 * xx + 0.05 * ((i * 11) as f64).cos();
            exposure.push(xx);
            instrument.push(vec![z1, z2]);
            outcome.push(yy);
            covar.push(vec![w]);
        }
        let r = two_stage_ls(&exposure, &instrument, &outcome, &covar).unwrap();
        assert!((r.beta - 3.0).abs() < 0.2, "beta = {}", r.beta);
        assert_eq!(r.n_instruments, 2);
    }

    #[test]
    fn no_instrument_errors() {
        let x = vec![1.0, 2.0];
        let z: Vec<Vec<f64>> = vec![];
        let y = vec![1.0, 2.0];
        assert!(two_stage_ls(&x, &z, &y, &[]).is_err());
    }

    // ---------------- IVW ----------------

    /// Deterministic uniform in [-1, 1] from an integer seed (no RNG deps).
    fn det_uniform(j: usize, salt: usize) -> f64 {
        let h = (j * 2654435761 + salt * 40503) as u64;
        ((h >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
    }

    /// Clean homogeneous summary data: every SNP has causal effect `true_beta`,
    /// instrument strength varies across SNPs (needed for well-conditioned
    /// Egger/radial regressions), noise is small and deterministic.
    fn homogeneous_summary(
        k: usize,
        true_beta: f64,
        _seed_noise: f64,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut be = Vec::new();
        let mut se_e = Vec::new();
        let mut bo = Vec::new();
        let mut se_o = Vec::new();
        for j in 0..k {
            // Instrument strength spans a wide range → varied γ̂/σ for Egger
            let strength = 0.1 + 0.4 * ((j as f64) * 0.6180339887 % 1.0); // golden-ratio spacing
            let e_noise = 0.002 * det_uniform(j, 2);
            let o_noise = 0.003 * det_uniform(j, 3);
            be.push(strength + e_noise);
            se_e.push(0.01 + 0.004 * det_uniform(j, 4).abs());
            bo.push(true_beta * strength + o_noise);
            se_o.push(0.015 + 0.004 * det_uniform(j, 5).abs());
        }
        (be, se_e, bo, se_o)
    }

    #[test]
    fn ivw_recovers_true_effect() {
        let (be, se_e, bo, se_o) = homogeneous_summary(50, 1.5, 1.0);
        let r = ivw(&be, &se_e, &bo, &se_o).unwrap();
        assert!((r.beta - 1.5).abs() < 0.15, "beta = {}", r.beta);
        assert!(r.n_snps == 50);
    }

    #[test]
    fn ivw_q_detects_heterogeneity() {
        // half the SNPs follow beta=1.5, half follow beta=0.2
        let (mut be, mut se_e, mut bo, mut se_o) = homogeneous_summary(40, 1.5, 1.0);
        for j in 20..40 {
            bo[j] = 0.2 * be[j];
        }
        let r = ivw(&be, &se_e, &bo, &se_o).unwrap();
        assert!(r.q_p_value < 0.01, "Q p = {} should be tiny", r.q_p_value);
        assert!(r.i_squared > 50.0, "I² = {}", r.i_squared);
    }

    #[test]
    fn ivw_rejects_mismatched_lengths() {
        let be = vec![0.3, 0.4];
        let se_e = vec![0.01];
        let bo = vec![0.5, 0.6];
        let se_o = vec![0.02, 0.02];
        assert!(ivw(&be, &se_e, &bo, &se_o).is_err());
    }

    // ---------------- MR-Egger ----------------

    #[test]
    fn egger_no_pleiotropy_intercept_near_zero() {
        let (be, se_e, bo, se_o) = homogeneous_summary(30, 2.0, 0.5);
        let r = mr_egger(&be, &se_e, &bo, &se_o).unwrap();
        assert!(
            r.p_intercept > 0.05,
            "intercept p = {} should be ns",
            r.p_intercept
        );
        assert!((r.beta - 2.0).abs() < 0.5, "beta = {}", r.beta);
    }

    #[test]
    fn egger_directional_pleiotropy_detected() {
        let mut be = Vec::new();
        let mut se_e = Vec::new();
        let mut bo = Vec::new();
        let mut se_o = Vec::new();
        for j in 0..40 {
            let exposure_effect = 0.3 + 0.05 * ((j * 13) as f64).sin();
            be.push(exposure_effect);
            se_e.push(0.01);
            // true effect 1.0 PLUS constant directional pleiotropy 0.8
            bo.push(1.0 * exposure_effect + 0.08);
            se_o.push(0.01);
        }
        let r = mr_egger(&be, &se_e, &bo, &se_o).unwrap();
        assert!(
            r.p_intercept < 0.05,
            "intercept p = {} should sig",
            r.p_intercept
        );
        assert!(
            (r.beta - 1.0).abs() < 0.3,
            "slope beta = {} (should stay ~1.0)",
            r.beta
        );
    }

    // ---------------- Weighted median ----------------

    #[test]
    fn weighted_median_recovers_effect() {
        let (be, se_e, bo, se_o) = homogeneous_summary(40, 1.2, 1.0);
        let r = weighted_median(&be, &se_e, &bo, &se_o, 200).unwrap();
        assert!((r.beta - 1.2).abs() < 0.3, "beta = {}", r.beta);
        assert!(r.se.is_finite() && r.se > 0.0, "se = {}", r.se);
    }

    // ---------------- MR-PRESSO ----------------

    #[test]
    fn pressedo_detects_and_removes_outliers() {
        let (mut be, mut se_e, mut bo, mut se_o) = homogeneous_summary(30, 1.0, 0.5);
        // inject 3 gross outliers
        for &j in &[3, 11, 22] {
            bo[j] = 8.0 * be[j]; // 8x the true effect
            se_o[j] = 0.005; // tiny SE → huge weight → big Q contribution
        }
        let r = mr_presso(&be, &se_e, &bo, &se_o).unwrap();
        assert!(r.global_p < 0.01, "global Q p = {}", r.global_p);
        assert!(
            r.n_outliers >= 1,
            "should flag >= 1 outlier, got {}",
            r.n_outliers
        );
        assert!((r.beta - 1.0).abs() < 0.4, "post-removal beta = {}", r.beta);
    }

    // ---------------- Cochran Q ----------------

    #[test]
    fn cochran_q_homogeneous_data_not_significant() {
        let (be, se_e, bo, se_o) = homogeneous_summary(30, 1.0, 0.3);
        let r = cochran_q(&be, &se_e, &bo, &se_o).unwrap();
        assert!(r.p_value > 0.01, "Q p = {} should be ns", r.p_value);
        assert!(r.df == 29);
    }

    // ---------------- Steiger ----------------

    #[test]
    fn steiger_prefers_stronger_association_direction() {
        // X explains much more of instruments than Y does → X → Y
        let r = steiger_test(0.30, 0.05, 10_000).unwrap();
        assert_eq!(r.direction, "x_y");
        assert!(r.p_value < 0.05);
        // symmetric → ambiguous
        let r2 = steiger_test(0.10, 0.10, 10_000).unwrap();
        assert_eq!(r2.direction, "ambiguous");
    }

    // ---------------- Radial MR ----------------

    #[test]
    fn radial_mr_flags_and_excludes_outliers() {
        let (mut be, mut se_e, mut bo, mut se_o) = homogeneous_summary(30, 1.0, 0.5);
        for &j in &[5, 17] {
            bo[j] = 6.0 * be[j];
            se_o[j] = 0.004;
        }
        let r = radial_mr(&be, &se_e, &bo, &se_o, 5.0).unwrap();
        assert!(
            r.n_outliers >= 1,
            "should flag outliers, got {}",
            r.n_outliers
        );
        assert!((r.beta - 1.0).abs() < 0.4, "beta = {}", r.beta);
    }

    // ---------------- round-3 regression tests (2026-12-09) ----------------

    #[test]
    fn radial_mr_clean_data_zero_false_positives() {
        // Homogeneous data, no outliers: the 5-sigma screen must not flag
        // anything (regression guard for the half-normal MAD bug).
        let (be, se_e, bo, se_o) = homogeneous_summary(40, 1.5, 1.0);
        let r = radial_mr(&be, &se_e, &bo, &se_o, 5.0).unwrap();
        assert_eq!(
            r.n_outliers, 0,
            "clean data must yield 0 outliers, got {}",
            r.n_outliers
        );
        assert!((r.beta - 1.5).abs() < 0.2, "beta = {}", r.beta);
    }

    #[test]
    fn radial_mr_outlier_indices_deterministic_order() {
        // outlier_indices must be in input order (BTreeSet/deterministic),
        // stable across calls.
        let (mut be, mut se_e, mut bo, mut se_o) = homogeneous_summary(30, 1.0, 0.5);
        for &j in &[5, 17, 22] {
            bo[j] = 3.0 * be[j]; // moderate outliers — realistic pleiotropy scale
            se_o[j] = 0.006;
        }
        let r1 = radial_mr(&be, &se_e, &bo, &se_o, 5.0).unwrap();
        let r2 = radial_mr(&be, &se_e, &bo, &se_o, 5.0).unwrap();
        assert_eq!(
            r1.outlier_indices, r2.outlier_indices,
            "must be deterministic"
        );
        let mut sorted = r1.outlier_indices.clone();
        sorted.sort();
        assert_eq!(r1.outlier_indices, sorted, "must be in input order");
        assert!(
            r1.n_outliers >= 2,
            "should catch injected outliers, got {}",
            r1.n_outliers
        );
        assert!(
            (r1.beta - 1.0).abs() < 0.3,
            "beta after removal = {}",
            r1.beta
        );
    }

    #[test]
    fn radial_mr_sigma_calibration() {
        // The screen must behave as a true k-sigma barrier. Data built so
        // radial residuals are ~unit-scale by construction: outcome noise
        // proportional to se_out. sigma_hat is recomputed in-test with the
        // same estimator the screen uses (1.4826 * MAD of signed residuals),
        // then one SNP is displaced by 4.5 / 5.5 sigma_hat.
        //
        // Guards against the half-normal MAD miscalibration that made the
        // effective threshold ~2.5-3 sigma instead of 5.
        let k = 40;
        // Properly mixed deterministic hash: the shared det_uniform() helper
        // collapses to ~-1 for small j (its multiply-shift lacks mixing),
        // which would make this test's "noise" constant. splitmix64 mixes.
        let mix = |j: usize, salt: usize| -> f64 {
            let mut z = (j as u64).wrapping_mul(0x9E3779B97F4A7C15)
                ^ (salt as u64).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            z ^= z >> 31;
            ((z >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
        };
        let mut be = Vec::new();
        let mut se_e = Vec::new();
        let mut bo = Vec::new();
        let mut se_o = Vec::new();
        for j in 0..k {
            let strength = 0.1 + 0.4 * ((j as f64) * 0.6180339887 % 1.0);
            be.push(strength);
            se_e.push(0.01 + 0.004 * mix(j, 4).abs());
            let so = 0.015 + 0.005 * mix(j, 5).abs();
            se_o.push(so);
            // unit-scale radial noise: (bo - 1.5*be)/se_o ~ U(-3.4, 3.4)
            bo.push(1.5 * strength + so * 3.4 * mix(j, 9));
        }

        // sigma_hat with the screen's own estimator on the clean fit
        let residuals: Vec<f64> = (0..k).map(|j| (bo[j] - 1.5 * be[j]) / se_o[j]).collect();
        let mut sorted_e = residuals.clone();
        sorted_e.sort_by(|a, b| a.total_cmp(b));
        let med_e = sorted_e[k / 2];
        let mut devs: Vec<f64> = residuals.iter().map(|e| (e - med_e).abs()).collect();
        devs.sort_by(|a, b| a.total_cmp(b));
        let sigma_hat = 1.4826 * devs[k / 2];
        // Noise is U(-3.4, 3.4) in radial units, so E[sigma_hat] ~ 0.74*3.4
        // ~ 2.5; the range just catches a degenerate (collapsed) estimator.
        assert!(
            sigma_hat > 1.0 && sigma_hat < 5.0,
            "sanity: sigma_hat = {sigma_hat}"
        );

        let mk = |disp_sigma: f64| {
            let mut bo2 = bo.clone();
            bo2[7] += disp_sigma * sigma_hat * se_o[7]; // radial residual += disp_sigma*sigma_hat
            radial_mr(&be, &se_e, &bo2, &se_o, 5.0).unwrap()
        };

        let at_4_5 = mk(4.5);
        assert_eq!(
            at_4_5.n_outliers, 0,
            "4.5-sigma displacement must survive a 5-sigma screen"
        );

        let at_5_5 = mk(5.5);
        assert!(
            at_5_5.outlier_indices.contains(&7),
            "5.5-sigma displacement must be excluded, got {:?}",
            at_5_5.outlier_indices
        );
        assert_eq!(
            at_5_5.n_outliers, 1,
            "with 0.5-sigma margins no clean SNP should also trip"
        );

        // Negative-direction displacements (screen is symmetric in sign).
        let neg_4_5 = {
            let mut bo2 = bo.clone();
            bo2[7] -= 4.5 * sigma_hat * se_o[7];
            radial_mr(&be, &se_e, &bo2, &se_o, 5.0).unwrap()
        };
        assert_eq!(
            neg_4_5.n_outliers, 0,
            "-4.5-sigma displacement must survive a 5-sigma screen"
        );
        let neg_5_5 = {
            let mut bo2 = bo.clone();
            bo2[7] -= 5.5 * sigma_hat * se_o[7];
            radial_mr(&be, &se_e, &bo2, &se_o, 5.0).unwrap()
        };
        assert!(
            neg_5_5.outlier_indices.contains(&7),
            "-5.5-sigma displacement must be excluded, got {:?}",
            neg_5_5.outlier_indices
        );
        // NOTE: the 4.5/5.5 probes rely on the 0.5-sigma margin to the
        // 5.0 barrier; if the noise scale or k changes, re-check this
        // coupling (see the sigma_hat sanity range above).
    }

    #[test]
    fn mr_presso_rejects_zero_exposure() {
        // 0 × inf = NaN must be caught at the door, not silently propagating
        let be = vec![0.0, 0.3, 0.4, 0.5];
        let se_e = vec![0.01, 0.01, 0.01, 0.01];
        let bo = vec![0.0, 0.6, 0.8, 1.0];
        let se_o = vec![0.02, 0.02, 0.02, 0.02];
        assert!(mr_presso(&be, &se_e, &bo, &se_o).is_err());
    }

    #[test]
    fn weighted_median_rejects_zero_exposure_via_shared_validator() {
        let be = vec![0.0, 0.3, 0.4, 0.5];
        let se_e = vec![0.01, 0.01, 0.01, 0.01];
        let bo = vec![0.6, 0.7, 0.8, 0.9];
        let se_o = vec![0.02, 0.02, 0.02, 0.02];
        assert!(weighted_median(&be, &se_e, &bo, &se_o, 10).is_err());
    }

    // ---------------- review-fix regression tests (2026-12-09) ----------------

    #[test]
    fn weighted_median_rejects_zero_exposure() {
        // beta_exposure = 0 must be a clean error, not NaN/panic
        let be = vec![0.0, 0.3, 0.4, 0.5];
        let se_e = vec![0.01, 0.01, 0.01, 0.01];
        let bo = vec![0.6, 0.7, 0.8, 0.9];
        let se_o = vec![0.02, 0.02, 0.02, 0.02];
        assert!(weighted_median(&be, &se_e, &bo, &se_o, 10).is_err());
    }

    #[test]
    fn weighted_median_rejects_nonfinite() {
        let be = vec![f64::NAN, 0.3, 0.4, 0.5];
        let se_e = vec![0.01, 0.01, 0.01, 0.01];
        let bo = vec![0.6, 0.7, 0.8, 0.9];
        let se_o = vec![0.02, 0.02, 0.02, 0.02];
        assert!(weighted_median(&be, &se_e, &bo, &se_o, 10).is_err());
    }

    #[test]
    fn two_stage_ls_rejects_ragged_instruments() {
        let exposure = vec![1.0, 2.0, 3.0, 4.0];
        let instrument = vec![vec![1.0], vec![], vec![2.0], vec![3.0]]; // ragged
        let outcome = vec![1.0, 2.0, 3.0, 4.0];
        assert!(two_stage_ls(&exposure, &instrument, &outcome, &[]).is_err());
    }

    #[test]
    fn two_stage_ls_rejects_insufficient_dof() {
        // n == p2 → no residual dof → must error, not report se=0/p=1
        let exposure = vec![1.0, 2.0];
        let instrument = vec![vec![1.0], vec![2.0]];
        let outcome = vec![2.0, 4.0];
        assert!(two_stage_ls(&exposure, &instrument, &outcome, &[]).is_err());
    }

    #[test]
    fn two_stage_ls_forbidden_se_guard() {
        // Residual variance must use ACTUAL X: with a perfect instrument the
        // X-hat-based SSE would be ~0 (over-fit), giving se≈0. With actual X
        // and nonzero structural noise the se must be > 0.
        let mut exposure = Vec::new();
        let mut instrument = Vec::new();
        let mut outcome = Vec::new();
        for i in 0..50 {
            let z = (i as f64) * 0.1 + 0.5;
            let x = 3.0 * z + 0.05 * ((i * 7) as f64).sin();
            let y = 2.0 * x + 0.05 * ((i * 11) as f64).cos();
            exposure.push(x);
            instrument.push(vec![z]);
            outcome.push(y);
        }
        let r = two_stage_ls(&exposure, &instrument, &outcome, &[]).unwrap();
        assert!(
            r.se > 1e-6,
            "se must be positive with actual-X residuals, got {}",
            r.se
        );
    }
}
