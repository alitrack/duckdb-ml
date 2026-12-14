//! Fractional polynomial and piecewise linear MR (nlmr port).
//!
//! Implements `fracpoly_mr` and `piecewise_mr` from the R `nlmr` package:
//! non-linear Mendelian Randomization using fractional polynomial basis
//! functions with LACE (Local Average Causal Effect) estimation.
//!
//! # Algorithm
//!
//! 1. **iv_free**: Regress exposure x on instrument g (OLS), take residuals x0.
//! 2. **Bin**: Split x0 into q quantile bins.
//! 3. **LACE**: Within each bin, regress y on g and x on g separately.
//!    The ratio coef_y / coef_x gives the local causal effect.
//! 4. **Power selection**: For each candidate power p in {0, -3, -2, -1.5, -1, -0.5, 1, 2},
//!    fit WLS meta-regression of local effects on (p+1)*x_mean^p (or log for p=-1).
//!    Select the power with maximum log-likelihood.
//! 5. **Final model**: Refit WLS with the selected power(s) to get beta, SE, CI.

use serde::Serialize;

/// Result of fractional polynomial MR analysis.
#[derive(Debug, Clone, Serialize)]
pub struct FracPolyResult {
    /// Selected power index into POWERS.
    pub best_power_idx: usize,
    /// The selected power value.
    pub best_power: f64,
    /// Fitted coefficient (causal effect at reference).
    pub beta: f64,
    /// Standard error of beta.
    pub se: f64,
    /// 95% CI lower.
    pub ci_lower: f64,
    /// 95% CI upper.
    pub ci_upper: f64,
    /// Two-sided p-value.
    pub p_value: f64,
    /// LACE estimates per quantile bin (coef_y / coef_x).
    pub lace_effects: Vec<f64>,
    /// LACE SEs per quantile bin.
    pub lace_se: Vec<f64>,
    /// Mean x per quantile bin.
    pub x_means: Vec<f64>,
    /// Per-bin x~g regression coefficients.
    pub xcoef: Vec<f64>,
    /// Per-bin x~g regression SEs.
    pub xcoef_se: Vec<f64>,
    /// Log-likelihood of the best model.
    pub loglik: f64,
    /// Heterogeneity Q p-value.
    pub p_heterogeneity: f64,
    /// Number of quantile bins.
    pub q: usize,
}

/// Candidate powers for fractional polynomials (matching nlmr).
const POWERS: &[f64] = &[0.0, -3.0, -2.0, -1.5, -1.0, -0.5, 1.0, 2.0];

/// Simple OLS: y = a + b*x. Returns (intercept, slope, se_slope).
fn ols_simple(x: &[f64], y: &[f64]) -> Option<(f64, f64, f64)> {
    let n = x.len();
    if n < 3 {
        return None;
    }
    let mx: f64 = x.iter().sum::<f64>() / n as f64;
    let my: f64 = y.iter().sum::<f64>() / n as f64;
    let mut sxx = 0.0;
    let mut sxy = 0.0;
    for i in 0..n {
        let dx = x[i] - mx;
        sxx += dx * dx;
        sxy += dx * (y[i] - my);
    }
    if sxx.abs() < 1e-15 {
        return None;
    }
    let b = sxy / sxx;
    let a = my - b * mx;
    // Residual variance
    let mut ssr = 0.0;
    for i in 0..n {
        let r = y[i] - a - b * x[i];
        ssr += r * r;
    }
    let sigma2 = ssr / (n - 2) as f64;
    let se_b = (sigma2 / sxx).sqrt();
    Some((a, b, se_b))
}

/// WLS meta-regression: coef ~ x1 (no intercept), returns (beta, se, loglik).
fn wls_no_intercept(x: &[f64], y: &[f64], w: &[f64]) -> Option<(f64, f64, f64)> {
    let n = x.len();
    if n == 0 {
        return None;
    }
    let mut swx = 0.0;
    let mut swx2 = 0.0;
    let mut swxy = 0.0;
    for i in 0..n {
        swx += w[i] * x[i];
        swx2 += w[i] * x[i] * x[i];
        swxy += w[i] * x[i] * y[i];
    }
    if swx2.abs() < 1e-15 {
        return None;
    }
    let beta = swxy / swx2;
    // Residual sum of squares for log-likelihood
    let mut ssr = 0.0;
    for i in 0..n {
        let r = y[i] - beta * x[i];
        ssr += w[i] * r * r;
    }
    let sigma2 = ssr / n as f64;
    let se = (sigma2 / swx2).sqrt();
    // Gaussian log-likelihood (up to constants)
    let loglik = -0.5 * n as f64 * (1.0 + (2.0 * std::f64::consts::PI * sigma2).max(1e-300).ln());
    Some((beta, se, loglik))
}

/// Chi-square survival function approximation (for p-values).
fn chi2_sf(x: f64, df: usize) -> f64 {
    if x <= 0.0 {
        return 1.0;
    }
    // Wilson-Hilferty approximation
    let z = ((x / df as f64).powf(1.0 / 3.0) - (1.0 - 2.0 / (9.0 * df as f64)))
        / (2.0 / (9.0 * df as f64)).sqrt();
    0.5 * erfc(z / std::f64::consts::SQRT_2)
}

fn erfc(x: f64) -> f64 {
    let z = x.abs();
    let t = 2.0 / (2.0 + z);
    let ty = 4.0 * t - 2.0;
    let cof = [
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
    let ans = t * (-z * z + 0.5 * d - ty).exp();
    if x >= 0.0 {
        ans
    } else {
        2.0 - ans
    }
}

/// Standard normal CDF.
fn normal_cdf(x: f64) -> f64 {
    0.5 * (1.0 + erf(x / std::f64::consts::SQRT_2))
}

fn erf(x: f64) -> f64 {
    1.0 - erfc(x)
}

/// Fractional polynomial MR (nlmr::fracpoly_mr port).
///
/// # Arguments
/// * `y` — outcome vector
/// * `x` — exposure vector (must be > 1)
/// * `g` — instrument/genetic score vector
/// * `q` — number of quantile bins (default 5 in nlmr)
/// * `d_max` — maximum polynomial degree (1 = linear FP, 2 = quadratic FP)
pub fn fracpoly_mr(
    y: &[f64],
    x: &[f64],
    g: &[f64],
    q: usize,
    d_max: u8,
) -> Result<FracPolyResult, String> {
    let n = y.len();
    if n != x.len() || n != g.len() {
        return Err("fracpoly_mr: y, x, g must have equal length".into());
    }
    if n < q * 3 {
        return Err(format!("fracpoly_mr: need at least {} observations", q * 3));
    }
    if x.iter().any(|&v| v <= 1.0) {
        return Err("fracpoly_mr: all x values must be > 1".into());
    }

    // Step 1: iv_free — regress x on g, get residuals
    let (_, xcoef_full, _) = ols_simple(g, x).ok_or("iv_free: singular regression")?;
    let x_resid: Vec<f64> = x
        .iter()
        .zip(g.iter())
        .map(|(&xi, &gi)| xi - xcoef_full * gi) // simplified: no intercept for now
        .collect();

    // Actually need proper OLS with intercept for iv_free
    let (x_intercept, x_slope, _) = ols_with_intercept(g, x).ok_or("iv_free failed")?;
    let x0: Vec<f64> = x
        .iter()
        .zip(g.iter())
        .map(|(&xi, &gi)| xi - x_intercept - x_slope * gi)
        .collect();

    // Step 2: Quantile bins
    let mut sorted_x0 = x0.clone();
    sorted_x0.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let quantile_bounds: Vec<f64> = (1..q)
        .map(|i| {
            let pos = i as f64 / q as f64 * (n - 1) as f64;
            let lo = pos.floor() as usize;
            let hi = pos.ceil() as usize;
            if lo == hi {
                sorted_x0[lo]
            } else {
                let frac = pos - lo as f64;
                sorted_x0[lo] * (1.0 - frac) + sorted_x0[hi] * frac
            }
        })
        .collect();

    // Assign bins
    let mut bins: Vec<Vec<usize>> = vec![Vec::new(); q];
    for (i, &val) in x0.iter().enumerate() {
        let bin = quantile_bounds.partition_point(|&b| val > b);
        bins[bin.min(q - 1)].push(i);
    }

    // Step 3: LACE — per-bin regressions
    let mut lace_coef = Vec::with_capacity(q);
    let mut lace_se = Vec::with_capacity(q);
    let mut x_means = Vec::with_capacity(q);
    let mut xcoef = Vec::with_capacity(q);
    let mut xcoef_se = Vec::with_capacity(q);

    for bin_idx in 0..q {
        let idxs = &bins[bin_idx];
        if idxs.len() < 3 {
            return Err(format!("fracpoly_mr: bin {} has too few observations", bin_idx));
        }

        let y_bin: Vec<f64> = idxs.iter().map(|&i| y[i]).collect();
        let g_bin: Vec<f64> = idxs.iter().map(|&i| g[i]).collect();
        let x_bin: Vec<f64> = idxs.iter().map(|&i| x[i]).collect();

        // y ~ g
        let (_, coef_y, se_y) =
            ols_simple(&g_bin, &y_bin).ok_or(format!("bin {}: y~g failed", bin_idx))?;
        // x ~ g
        let (_, coef_x, se_x) =
            ols_simple(&g_bin, &x_bin).ok_or(format!("bin {}: x~g failed", bin_idx))?;

        lace_coef.push(coef_y);
        lace_se.push(se_y);
        x_means.push(x_bin.iter().sum::<f64>() / x_bin.len() as f64);
        xcoef.push(coef_x);
        xcoef_se.push(se_x);
    }

    // The LACE effect estimates are coef_y / coef_x, but nlmr stores them
    // as coef_y directly and divides by xcoef later in fracpoly_best.
    // For our port, we work with the raw coef_y and select power on coef_y ~ basis(x_mean).

    // Step 4: Power selection via WLS meta-regression
    let weights: Vec<f64> = lace_se.iter().map(|s| 1.0 / (s * s)).collect();

    let mut best_loglik = f64::NEG_INFINITY;
    let mut best_power_idx = 0usize;
    let mut best_beta = 0.0f64;
    let mut best_se = 0.0f64;

    for (pi, &p) in POWERS.iter().enumerate() {
        // Build basis function values
        let basis: Vec<f64> = x_means
            .iter()
            .map(|&xm| {
                if (p + 1.0).abs() < 1e-10 {
                    // p = -1 case: use log(x)
                    xm.ln()
                } else {
                    (p + 1.0) * xm.powf(p)
                }
            })
            .collect();

        if let Some((beta, se, loglik)) = wls_no_intercept(&basis, &lace_coef, &weights) {
            if loglik > best_loglik {
                best_loglik = loglik;
                best_power_idx = pi;
                best_beta = beta;
                best_se = se;
            }
        }
    }

    // Heterogeneity Q test using WLS residuals
    let basis_sel: Vec<f64> = x_means
        .iter()
        .map(|&xm| {
            let p = POWERS[best_power_idx];
            if (p + 1.0).abs() < 1e-10 { xm.ln() } else { (p + 1.0) * xm.powf(p) }
        })
        .collect();
    let q_het: f64 = (0..q)
        .map(|i| weights[i] * (lace_coef[i] - best_beta * basis_sel[i]).powi(2))
        .sum();
    let p_het = chi2_sf(q_het, q.saturating_sub(1));

    let p_value = 2.0 * (1.0 - normal_cdf((best_beta / best_se).abs()));

    Ok(FracPolyResult {
        best_power_idx,
        best_power: POWERS[best_power_idx],
        beta: best_beta,
        se: best_se,
        ci_lower: best_beta - 1.96 * best_se,
        ci_upper: best_beta + 1.96 * best_se,
        p_value,
        lace_effects: lace_coef,
        lace_se,
        x_means,
        xcoef,
        xcoef_se: xcoef_se, // reuse field
        loglik: best_loglik,
        p_heterogeneity: p_het,
        q,
    })
}

fn basis_for_power(p: f64, xm: &[f64]) -> Vec<f64> {
    xm.iter()
        .map(|&x| {
            if (p + 1.0).abs() < 1e-10 {
                x.ln()
            } else {
                (p + 1.0) * x.powf(p)
            }
        })
        .collect()
}

/// OLS with intercept: returns (intercept, slope, se_slope).
fn ols_with_intercept(x: &[f64], y: &[f64]) -> Option<(f64, f64, f64)> {
    let n = x.len();
    if n < 3 {
        return None;
    }
    let mx: f64 = x.iter().sum::<f64>() / n as f64;
    let my: f64 = y.iter().sum::<f64>() / n as f64;
    let mut sxx = 0.0;
    let mut sxy = 0.0;
    for i in 0..n {
        let dx = x[i] - mx;
        sxx += dx * dx;
        sxy += dx * (y[i] - my);
    }
    if sxx.abs() < 1e-15 {
        return None;
    }
    let b = sxy / sxx;
    let a = my - b * mx;
    let mut ssr = 0.0;
    for i in 0..n {
        let r = y[i] - a - b * x[i];
        ssr += r * r;
    }
    let sigma2 = ssr / (n - 2) as f64;
    let se_b = (sigma2 / sxx).sqrt();
    Some((a, b, se_b))
}


/// Piecewise linear MR (nlmr::piecewise_mr port).
///
/// Instead of fractional polynomial basis functions, uses piecewise linear
/// basis: for knot at quantile q_k, the basis is max(0, x - k_k).
/// The model is: beta(x) = b0 + sum_k b_k * max(0, x - k_k)
/// where knots are at quantiles of x.
///
/// # Arguments
/// * `y` — outcome
/// * `x` — exposure (must be > 0)
/// * `g` — instrument
/// * `q` — number of quantile bins for LACE estimation
/// * `n_knots` — number of piecewise linear knots
pub fn piecewise_mr(
    y: &[f64],
    x: &[f64],
    g: &[f64],
    q: usize,
    n_knots: usize,
) -> Result<FracPolyResult, String> {
    let n = y.len();
    if n != x.len() || n != g.len() {
        return Err("piecewise_mr: y, x, g must have equal length".into());
    }
    if n < q * 3 {
        return Err(format!("piecewise_mr: need at least {} obs", q * 3));
    }

    // Step 1: iv_free residuals
    let (intercept, slope, _) = ols_with_intercept(g, x).ok_or("piecewise: iv_free failed")?;
    let x0: Vec<f64> = x.iter().zip(g.iter())
        .map(|(&exposure, &instrument)| exposure - intercept - slope * instrument)
        .collect();

    // Step 2: Quantile bins on x0
    let mut sorted_x0 = x0.clone();
    sorted_x0.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let qbounds: Vec<f64> = (1..q)
        .map(|i| {
            let pos = i as f64 / q as f64 * (n - 1) as f64;
            let lo = pos.floor() as usize;
            let hi = pos.ceil() as usize;
            if lo == hi { sorted_x0[lo] } else {
                sorted_x0[lo] * (1.0 - (pos - lo as f64)) + sorted_x0[hi] * (pos - lo as f64)
            }
        })
        .collect();

    let mut bins: Vec<Vec<usize>> = vec![Vec::new(); q];
    for (i, &val) in x0.iter().enumerate() {
        let bin = qbounds.partition_point(|&b| val > b);
        bins[bin.min(q - 1)].push(i);
    }

    // Step 3: LACE per bin
    let mut lace_coef = Vec::with_capacity(q);
    let mut lace_se = Vec::with_capacity(q);
    let mut x_means = Vec::with_capacity(q);

    for bi in 0..q {
        let idxs = &bins[bi];
        if idxs.len() < 3 {
            return Err(format!("piecewise_mr: bin {} too small", bi));
        }
        let y_b: Vec<f64> = idxs.iter().map(|&i| y[i]).collect();
        let g_b: Vec<f64> = idxs.iter().map(|&i| g[i]).collect();
        let x_b: Vec<f64> = idxs.iter().map(|&i| x[i]).collect();

        let (_, cy, sy) = ols_simple(&g_b, &y_b).ok_or(format!("bin {}: y~g fail", bi))?;
        let (_, cx, _) = ols_simple(&g_b, &x_b).ok_or(format!("bin {}: x~g fail", bi))?;
        lace_coef.push(cy);
        lace_se.push(sy);
        x_means.push(x_b.iter().sum::<f64>() / x_b.len() as f64);
    }

    let weights: Vec<f64> = lace_se.iter().map(|s| 1.0 / (s * s)).collect();

    // Step 4: Fit piecewise linear model using ridge-regularized least squares
    // beta(x) = b0 + sum_k b_k * max(0, x - k_k)
    // Knots at quantiles of x_means
    let mut knot_vals = x_means.clone();
    knot_vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let step = (knot_vals.len() as f64 / (n_knots + 1) as f64).max(1.0);
    let knots: Vec<f64> = (1..=n_knots)
        .map(|k| knot_vals[((k as f64 * step) as usize).min(knot_vals.len() - 1)])
        .collect();

    // Build design matrix: [1, max(0,x-k1), max(0,x-k2), ...]
    let p = n_knots + 1; // intercept + n_knots basis functions
    let mut design = vec![vec![0.0f64; p]; q];
    for i in 0..q {
        design[i][0] = 1.0; // intercept
        for j in 0..n_knots {
            design[i][j + 1] = (x_means[i] - knots[j]).max(0.0);
        }
    }

    // Solve via WLS (normal equations with weights)
   // (X'WX) beta = X'Wy
    let mut xtwx = vec![vec![0.0f64; p]; p];
    let mut xtwy = vec![0.0f64; p];
    for i in 0..q {
        for j in 0..p {
            xtwy[j] += weights[i] * design[i][j] * lace_coef[i];
            for k in 0..p {
                xtwx[j][k] += weights[i] * design[i][j] * design[i][k];
            }
        }
    }

    // Add small ridge for stability
    for j in 0..p {
        xtwx[j][j] += 1e-8;
    }

    let beta_coeffs = solve_spd(&xtwx, &xtwy)?;
    let beta0 = beta_coeffs[0];
    let beta_se = 1.0 / xtwx[0][0].sqrt(); // approximate SE for intercept

    // Compute fitted values for heterogeneity
    let mut ssr = 0.0;
    for i in 0..q {
        let pred: f64 = (0..p).map(|j| design[i][j] * beta_coeffs[j]).sum();
        ssr += weights[i] * (lace_coef[i] - pred).powi(2);
    }
    let q_het = ssr;
    let df_het = q.saturating_sub(p);
    let p_het = chi2_sf(q_het, df_het);

    let p_value = 2.0 * (1.0 - normal_cdf((beta0 / beta_se).abs()));

    Ok(FracPolyResult {
        best_power_idx: 0,
        best_power: 1.0, // piecewise linear = power 1 reference
        beta: beta0,
        se: beta_se,
        ci_lower: beta0 - 1.96 * beta_se,
        ci_upper: beta0 + 1.96 * beta_se,
        p_value,
        lace_effects: lace_coef,
        lace_se,
        x_means,
        xcoef: vec![0.0; q], // not used in piecewise
        xcoef_se: vec![0.0; q],
        loglik: -0.5 * ssr,
        p_heterogeneity: p_het,
        q,
    })
}

/// Solve a small SPD system Ax = b via Cholesky decomposition.
fn solve_spd(a: &[Vec<f64>], b: &[f64]) -> Result<Vec<f64>, String> {
    let n = a.len();
    let mut cholesky = vec![vec![0.0f64; n]; n];

    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i][j];
            for k in 0..j {
                sum -= cholesky[i][k] * cholesky[j][k];
            }
            if i == j {
                if sum <= 0.0 {
                    return Err("solve_spd: matrix not positive definite".into());
                }
                cholesky[i][j] = sum.sqrt();
            } else {
                cholesky[i][j] = sum / cholesky[j][j];
            }
        }
    }

    // Forward substitution: L*y = b
    let mut y = vec![0.0f64; n];
    for i in 0..n {
        let mut sum = b[i];
        for k in 0..i {
            sum -= cholesky[i][k] * y[k];
        }
        y[i] = sum / cholesky[i][i];
    }

    // Back substitution: L'*x = y
    let mut x = vec![0.0f64; n];
    for i in (0..n).rev() {
        let mut sum = y[i];
        for k in (i + 1)..n {
            sum -= cholesky[k][i] * x[k];
        }
        x[i] = sum / cholesky[i][i];
    }

    Ok(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fracpoly_mr_runs_and_selects_power() {
        // Seed-42 data matching R golden
        // n=200, g=rnorm, x=abs(0.5+0.3*g+rnorm)+1.5, y=1+0.8*x+0.2*x^2+rnorm
        // We can't reproduce exact R random numbers, but we can verify
        // the algorithm runs and produces sane output.
        let n = 200;
        let mut g = vec![0.0f64; n];
        let mut x = vec![0.0f64; n];
        let mut y = vec![0.0f64; n];

        // Simple deterministic PRNG (LCG) -> uniform -> Box-Muller
        let mut seed = 42u64;
        let mut uniforms = Vec::with_capacity(n * 3);
        for _ in 0..(n * 3) {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((seed >> 33) as f64 + 1.0) / (1u64 << 32) as f64;
            uniforms.push(u.clamp(1e-10, 1.0 - 1e-10));
        }
        let mut ui = 0;
        for i in 0..n {
            // Box-Muller pairs
            let u1 = uniforms[ui]; ui += 1;
            let u2 = uniforms[ui]; ui += 1;
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * std::f64::consts::PI * u2;
            g[i] = r * theta.cos();
            let noise = r * theta.sin();

            x[i] = (0.5 + 0.3 * g[i] + 0.5 * noise).abs() + 1.5;
            y[i] = 1.0 + 0.8 * x[i] + 0.2 * x[i] * x[i] + 0.3 * noise;
        }

        let result = fracpoly_mr(&y, &x, &g, 5, 1).unwrap();

        // Basic sanity checks
        assert!(result.beta.is_finite(), "beta should be finite");
        assert!(result.se > 0.0, "SE should be positive");
        assert!(result.p_value >= 0.0 && result.p_value <= 1.0, "p in [0,1]");
        assert!(result.best_power_idx < POWERS.len(), "valid power index");
        assert_eq!(result.lace_effects.len(), 5, "5 quantile bins");
        assert_eq!(result.q, 5);

        // The causal effect should be positive (true beta ~ 0.8-1.0 for linear term)
        assert!(result.beta > 0.0, "beta should be positive, got {}", result.beta);
    }

    #[test]
    fn fracpoly_rejects_bad_input() {
        let y = vec![1.0, 2.0];
        let x = vec![2.0, 3.0];
        let g = vec![0.1, 0.2];
        assert!(fracpoly_mr(&y, &x, &g, 5, 1).is_err(), "too few obs");

        let y5: Vec<f64> = (0..20).map(|i| i as f64).collect();
        let x5: Vec<f64> = (0..20).map(|i| (i as f64) * 0.1).collect(); // x <= 1
        let g5: Vec<f64> = (0..20).map(|i| i as f64 * 0.05).collect();
        assert!(fracpoly_mr(&y5, &x5, &g5, 3, 1).is_err(), "x must be > 1");
    }

    #[test]
    fn piecewise_bins_use_exposure_residuals() {
        // Each residual level contains every instrument value. Correct residual
        // bins retain instrument variation; sorting only -slope*g does not.
        let mut x = Vec::new();
        let mut g = Vec::new();
        let mut y = Vec::new();
        for level in 0..20 {
            for instrument in [-1.0, 0.0, 1.0] {
                let exposure = 10.0 + 2.0 * instrument + 0.2 * level as f64;
                g.push(instrument);
                x.push(exposure);
                y.push(1.0 + 0.8 * exposure + 0.02 * level as f64 * instrument);
            }
        }
        let result = piecewise_mr(&y, &x, &g, 5, 3).unwrap();
        for (actual, expected) in result.x_means.iter().zip([10.3, 11.1, 11.9, 12.7, 13.5]) {
            assert!((actual - expected).abs() < 1e-10, "{actual} != {expected}");
        }
    }

    #[test]
    fn piecewise_mr_runs() {
        let n = 200;
        let mut g = vec![0.0f64; n];
        let mut x = vec![0.0f64; n];
        let mut y = vec![0.0f64; n];

        let mut seed = 42u64;
        let mut uniforms = Vec::with_capacity(n * 3);
        for _ in 0..(n * 3) {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((seed >> 33) as f64 + 1.0) / (1u64 << 32) as f64;
            uniforms.push(u.clamp(1e-10, 1.0 - 1e-10));
        }
        let mut ui = 0;
        for i in 0..n {
            let u1 = uniforms[ui]; ui += 1;
            let u2 = uniforms[ui]; ui += 1;
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * std::f64::consts::PI * u2;
            g[i] = r * theta.cos();
            let noise = r * theta.sin();
            x[i] = (0.5 + 0.3 * g[i] + 0.5 * noise).abs() + 1.5;
            y[i] = 1.0 + 0.8 * x[i] + 0.2 * x[i] * x[i] + 0.3 * noise;
        }

        let result = piecewise_mr(&y, &x, &g, 5, 3).unwrap();
        assert!(result.beta.is_finite());
        assert!(result.se > 0.0);
        assert_eq!(result.lace_effects.len(), 5);
    }
}
