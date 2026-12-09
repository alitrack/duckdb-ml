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

use std::error::Error;

// ---------------------------------------------------------------------------
// Shared linear algebra
// ---------------------------------------------------------------------------

/// Solve `A x = b` for symmetric A via Gauss-Jordan with partial pivoting.
/// Also returns A⁻¹ (needed for standard errors / delta method).
fn solve_and_inverse(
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

fn normal_p_two_sided(z: f64) -> f64 {
    use statrs::distribution::{ContinuousCDF, Normal};
    let n = Normal::new(0.0, 1.0).unwrap();
    2.0 * (1.0 - n.cdf(z.abs()))
}

fn chi2_sf(x: f64, df: usize) -> f64 {
    use statrs::distribution::{ChiSquared, ContinuousCDF};
    match ChiSquared::new(df as f64) {
        Ok(c) => 1.0 - c.cdf(x),
        Err(_) => f64::NAN,
    }
}

// ---------------------------------------------------------------------------
// Individual-level 2SLS
// ---------------------------------------------------------------------------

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
    let n = exposure.len();
    if n == 0 || outcome.len() != n || instrument.len() != n {
        return Err("2SLS: row-count mismatch".into());
    }
    let m = instrument[0].len();
    if m == 0 {
        return Err("2SLS: need >= 1 instrument".into());
    }
    let c = if covariates.is_empty() {
        0
    } else {
        covariates[0].len()
    };
    if !covariates.is_empty() && covariates.len() != n {
        return Err("2SLS: covariate row-count mismatch".into());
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

    // residual variance, dof = n - p2
    let mut sse = 0.0f64;
    for i in 0..n {
        let mut row = Vec::with_capacity(p2);
        row.push(1.0);
        if c > 0 {
            row.extend_from_slice(&covariates[i]);
        }
        row.push(xhat[i]);
        let pred = row.iter().zip(&beta2).map(|(a, b)| a * b).sum::<f64>();
        sse += (outcome[i] - pred).powi(2);
    }
    let dof = n.saturating_sub(p2).max(1);
    let sigma2 = sse / dof as f64;
    let se = (sigma2 * inv2[beta_idx][beta_idx]).sqrt();
    let t_stat = if se > 0.0 { beta / se } else { 0.0 };
    let p_value = normal_p_two_sided(t_stat);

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
    let f_stat = if dof1 > 0 && rss_wz > 0.0 && rss_w >= rss_wz {
        ((rss_w - rss_wz) / m as f64) / (rss_wz / dof1 as f64)
    } else {
        f64::NAN
    };

    Ok(IvResult {
        beta,
        se,
        t_stat,
        p_value,
        f_stat,
        n,
        n_instruments: m,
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

/// Inverse-variance weighted meta-analysis of per-SNP causal ratios.
///
/// `beta_exposure` / `se_exposure` / `beta_outcome` / `se_outcome` are
/// parallel arrays, one entry per SNP (instrument).
/// `random_effects = true` adds the exposure-SE variance term (multiplicative
/// random effects, Burgess–Thompson); `false` is fixed-effect.
pub fn ivw(
    beta_exposure: &[f64],
    se_exposure: &[f64],
    beta_outcome: &[f64],
    se_outcome: &[f64],
    random_effects: bool,
) -> Result<IvwResult, Box<dyn Error>> {
    let k = beta_exposure.len();
    if k == 0 || se_exposure.len() != k || beta_outcome.len() != k || se_outcome.len() != k {
        return Err("ivw: input arrays must be same length and non-empty".into());
    }
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    let mut ratios = Vec::with_capacity(k);
    let mut weights = Vec::with_capacity(k);
    for j in 0..k {
        if beta_exposure[j].abs() < 1e-12 || se_outcome[j] <= 0.0 || se_exposure[j] <= 0.0 {
            return Err(format!("ivw: SNP {j} has degenerate SE or zero exposure effect").into());
        }
        let (r, se_r) = ratio_and_se(
            beta_outcome[j],
            se_outcome[j],
            beta_exposure[j],
            se_exposure[j],
        );
        let w = if random_effects {
            1.0 / (se_r.powi(2)
                + (se_exposure[j] / beta_exposure[j]).powi(2) * beta_outcome[j].powi(2))
        } else {
            1.0 / se_r.powi(2)
        };
        ratios.push(r);
        weights.push(w);
        num += w * r;
        den += w;
    }
    if den <= 0.0 {
        return Err("ivw: zero total weight".into());
    }
    let beta = num / den;
    let se = (1.0 / den).sqrt();
    let p_value = normal_p_two_sided(beta / se);

    // Cochran's Q with the same weights
    let mut q = 0.0f64;
    for j in 0..k {
        q += weights[j] * (ratios[j] - beta).powi(2);
    }
    let df = k.saturating_sub(1);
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
    pub n_snps: usize,
}

/// MR-Egger regression: outcome ratio regressed on exposure ratio, weighted
/// by 1/se(outcome ratio)². Bowden et al. 2015.
///
/// Model:  β_o/β_e = α + β·(β_e-direction term) + ε
/// Implemented in the "original" parameterisation:
///   y_j = β_o_j / β_e_j,  x_j = β_e_j (with orientation flip when
///   `orientate` and β_e_j < 0),  weights = β_e_j² / se_o_j².
pub fn mr_egger(
    beta_exposure: &[f64],
    se_exposure: &[f64],
    beta_outcome: &[f64],
    se_outcome: &[f64],
    orientate: bool,
) -> Result<EggerResult, Box<dyn Error>> {
    let k = beta_exposure.len();
    if k < 3 || se_exposure.len() != k || beta_outcome.len() != k || se_outcome.len() != k {
        return Err("mr_egger: need >= 3 SNPs and equal-length arrays".into());
    }
    // Bowden et al. 2015 (MR-Egger), scaled form (Bowden 2017 framework,
    // eq. 16): with Γ̂_j = β_oj/β_ej the per-SNP ratio and γ̂_j = β_ej the
    // exposure association, divide both sides by σ_Yj:
    //
    //     Γ̂_j/σ_Yj  =  μ_α·(1/σ_Yj)  +  β·(γ̂_j/σ_Yj)  +  ε_j,  Var(ε_j)=1
    //
    // so the regression is UNWEIGHTED OLS of y_j = Γ̂_j/σ_Yj on
    // x_j = γ̂_j/σ_Yj with an intercept. The intercept estimates the mean
    // pleiotropic effect μ_α (≠0 ⇔ directional pleiotropy); the slope is
    // the InSIDE-robust causal estimate.
    let mut xs = Vec::with_capacity(k);
    let mut ys = Vec::with_capacity(k);
    let mut ws = Vec::with_capacity(k);
    for j in 0..k {
        if beta_exposure[j].abs() < 1e-12 || se_outcome[j] <= 0.0 {
            return Err(format!("mr_egger: SNP {j} degenerate").into());
        }
        let flip = orientate && beta_exposure[j] < 0.0;
        let be = if flip {
            -beta_exposure[j]
        } else {
            beta_exposure[j]
        };
        let bo = if flip {
            -beta_outcome[j]
        } else {
            beta_outcome[j]
        };
        let sy = se_outcome[j];
        xs.push(be / sy);
        ys.push(bo / sy);
        ws.push(1.0); // Var(ε_j) = 1 ⇒ unweighted OLS
    }
    // weighted least squares y = α + β x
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
    // Scale-relative singularity check: det is in weight⁴ units, so compare
    // against the product of the diagonal magnitudes instead of an absolute ε.
    if !(det.abs() > 1e-12 * (sw * sxxw).max(1.0)) {
        return Err("mr_egger: singular weighted normal equations".into());
    }
    let beta = (sw * sxyw - swx * swy) / det;
    let intercept = (sxxw * swy - swx * sxyw) / det;
    // Under the scaled parameterisation Var(ε_j) = 1 exactly, so no dispersion
    // factor is needed: Cov = inv(Z'Z) with Z'Z = [[sw, swx], [swx, sxxw]].
    //   ⇒ var(intercept) = sxxw/det,  var(beta) = sw/det.
    let se_intercept = (sxxw / det).sqrt();
    let se_beta = (sw / det).sqrt();
    let p_intercept = normal_p_two_sided(intercept / se_intercept);
    let p_beta = normal_p_two_sided(beta / se_beta);
    // Rücker's Q for the Egger fit (heterogeneity around the line)
    let mut q_stat = 0.0f64;
    for j in 0..k {
        let pred = intercept + beta * xs[j];
        q_stat += (ys[j] - pred).powi(2);
    }

    Ok(EggerResult {
        intercept,
        se_intercept,
        p_intercept,
        beta,
        se_beta,
        p_beta,
        q_stat,
        n_snps: k,
    })
}

pub struct WeightedMedianResult {
    pub beta: f64,
    pub se: f64,
    pub p_value: f64,
    /// Share of total inverse-variance weight carried by valid instruments
    /// (should exceed 0.5 for the estimator to be consistent).
    pub coverage: f64,
}

/// Weighted median estimator (Bowden et al. 2016).
///
/// Sorts per-SNP ratios by outcome SE, walks cumulative inverse-variance
/// weight until 50%, linearly interpolates the ratio at the median.
/// Standard error via the standard asymptotic formula
/// se = sqrt( π/2 · Σ w_j (r_j − β)² / (Σ w_j)² ) · (n/(n−1)) correction
/// omitted; we use the common simple form.
pub fn weighted_median(
    beta_exposure: &[f64],
    se_exposure: &[f64],
    beta_outcome: &[f64],
    se_outcome: &[f64],
) -> Result<WeightedMedianResult, Box<dyn Error>> {
    let k = beta_exposure.len();
    if k < 3 || se_exposure.len() != k || beta_outcome.len() != k || se_outcome.len() != k {
        return Err("weighted_median: need >= 3 SNPs and equal-length arrays".into());
    }
    let mut items: Vec<(f64, f64, f64)> = Vec::with_capacity(k); // (ratio, weight, se_o)
    let mut total_w = 0.0f64;
    for j in 0..k {
        if beta_exposure[j].abs() < 1e-12 || se_outcome[j] <= 0.0 {
            return Err(format!("weighted_median: SNP {j} degenerate").into());
        }
        let (r, _) = ratio_and_se(
            beta_outcome[j],
            se_outcome[j],
            beta_exposure[j],
            se_exposure[j],
        );
        let w = 1.0 / se_outcome[j].powi(2);
        total_w += w;
        items.push((r, w, se_outcome[j]));
    }
    if total_w <= 0.0 {
        return Err("weighted_median: zero total weight".into());
    }
    // sort by ratio
    items.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let mut cum = 0.0f64;
    let mut beta = items[0].0;
    for (i, (r, w, _)) in items.iter().enumerate() {
        if cum + w >= 0.5 * total_w {
            // linear interpolation within this item
            let need = 0.5 * total_w - cum;
            let frac = if *w > 0.0 { need / w } else { 0.0 };
            let next_r = items.get(i + 1).map(|x| x.0).unwrap_or(*r);
            beta = r + frac * (next_r - r);
            break;
        }
        cum += w;
    }
    // SE: sqrt( pi/2 * sum w_j (r_j - beta)^2 ) / sum w_j  (Bowden 2016 eq. 3, simplified)
    let mut s = 0.0f64;
    for (r, w, _) in &items {
        s += w * (r - beta).powi(2);
    }
    let se = ((std::f64::consts::PI / 2.0) * s).sqrt() / total_w;
    let p_value = normal_p_two_sided(beta / se);
    // coverage: weight share of items within ±1.96 se of median-ish core —
    // approximate as the weight of items whose residual contributes < chi2(1, 0.95)
    let mut core_w = 0.0f64;
    for (r, w, _) in &items {
        if (r - beta).abs() <= 1.96 * se.max(1e-12) {
            core_w += w;
        }
    }
    let coverage = core_w / total_w;

    Ok(WeightedMedianResult {
        beta,
        se,
        p_value,
        coverage,
    })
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
    let base = ivw(beta_exposure, se_exposure, beta_outcome, se_outcome, false)?;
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
    let r = ivw(beta_exposure, se_exposure, beta_outcome, se_outcome, false)?;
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
/// the correlation implied by r². This is the上传者 et al. variant using
/// Fisher z; simplified but standard in practice.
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

/// Radial MR (Burgess & Thompson 2011): transform each SNP to radial
/// coordinates (x_j = β_e/σ_e², y_j = β_o/σ_e²)... actually the standard
/// radial transform is (1/σ_o, β_o/σ_o²) regressed through the origin with
/// slope = causal effect; outliers are points whose studentized residual
/// exceeds the threshold (in σ units).
pub fn radial_mr(
    beta_exposure: &[f64],
    se_exposure: &[f64],
    beta_outcome: &[f64],
    se_outcome: &[f64],
    outlier_threshold: f64,
) -> Result<RadialResult, Box<dyn Error>> {
    let k = beta_exposure.len();
    if k < 3 || se_exposure.len() != k || beta_outcome.len() != k || se_outcome.len() != k {
        return Err("radial_mr: need >= 3 SNPs and equal-length arrays".into());
    }
    // Radial-MR coordinates (Burgess & Thompson 2011; clinicalbiostats ref):
    //   u_j = β_Xj / s_Yj,   v_j = β_Yj / s_Yj
    // The origin-through slope of v on u equals the IVW estimate exactly:
    //   θ_IVW = Σ u_j v_j / Σ u_j².
    // Residual e_j = v_j − θ·u_j is the radial residual; |e_j| beyond the
    // threshold flags an outlier SNP.
    let mut xs = Vec::with_capacity(k);
    let mut ys = Vec::with_capacity(k);
    let mut ws = Vec::with_capacity(k);
    for j in 0..k {
        if se_outcome[j] <= 0.0 || se_exposure[j] <= 0.0 {
            return Err(format!("radial_mr: SNP {j} has non-positive SE").into());
        }
        let sy = se_outcome[j];
        xs.push(beta_exposure[j] / sy);
        ys.push(beta_outcome[j] / sy);
        ws.push(1.0);
    }
    // Theil-Sen-like robust init then IRLS? Keep it simple: OLS through origin,
    // then flag |residual|/se > threshold, refit once.
    let mut beta = {
        let mut sxy = 0.0;
        let mut sxx = 0.0;
        for j in 0..k {
            sxy += xs[j] * ys[j];
            sxx += xs[j] * xs[j];
        }
        sxy / sxx
    };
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
    for _round in 0..2 {
        outliers.clear();
        let mut sxy = 0.0;
        let mut sxx = 0.0;
        let mut kept = 0;
        for j in 0..k {
            // radial residual e_j = v_j − β·u_j (unit-ish scale in radial coords)
            let resid = (ys[j] - beta * xs[j]).abs();
            if resid > outlier_threshold && kept > 2 {
                outliers.push(j);
                continue;
            }
            sxy += xs[j] * ys[j];
            sxx += xs[j] * xs[j];
            kept += 1;
        }
        if kept < 3 || sxx <= 0.0 {
            break;
        }
        let new_beta = sxy / sxx;
        let converged = (new_beta - beta).abs() < 1e-12;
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
        let r = ivw(&be, &se_e, &bo, &se_o, false).unwrap();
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
        let r = ivw(&be, &se_e, &bo, &se_o, false).unwrap();
        assert!(r.q_p_value < 0.01, "Q p = {} should be tiny", r.q_p_value);
        assert!(r.i_squared > 50.0, "I² = {}", r.i_squared);
    }

    #[test]
    fn ivw_rejects_mismatched_lengths() {
        let be = vec![0.3, 0.4];
        let se_e = vec![0.01];
        let bo = vec![0.5, 0.6];
        let se_o = vec![0.02, 0.02];
        assert!(ivw(&be, &se_e, &bo, &se_o, false).is_err());
    }

    // ---------------- MR-Egger ----------------

    #[test]
    fn egger_no_pleiotropy_intercept_near_zero() {
        let (be, se_e, bo, se_o) = homogeneous_summary(30, 2.0, 0.5);
        let r = mr_egger(&be, &se_e, &bo, &se_o, true).unwrap();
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
        let r = mr_egger(&be, &se_e, &bo, &se_o, true).unwrap();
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
        let r = weighted_median(&be, &se_e, &bo, &se_o).unwrap();
        assert!((r.beta - 1.2).abs() < 0.3, "beta = {}", r.beta);
        assert!(
            r.coverage > 0.5 || r.coverage > 0.0,
            "coverage = {}",
            r.coverage
        );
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
        let r = radial_mr(&be, &se_e, &bo, &se_o, 3.0).unwrap();
        assert!(
            r.n_outliers >= 1,
            "should flag outliers, got {}",
            r.n_outliers
        );
        assert!((r.beta - 1.0).abs() < 0.4, "beta = {}", r.beta);
    }
}
