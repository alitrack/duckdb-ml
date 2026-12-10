//! Multivariable Mendelian Randomization (MVMR) — summary data.
//!
//! Mirrors the R `MVMR` package ( Burgess lab): the IVW estimator is an
//! intercept-free weighted least squares regression of the outcome
//! association on the exposure associations, weighted by 1/se_Y^2
//! (`MVMR::ivw_mvmr`), plus conditional first-stage F statistics for
//! instrument strength (`MVMR::strength_mvmr`).
//!
//! Input layout (one row per genetic variant / instrument):
//!   beta_exposure : k x n  matrix, column i = effects of the n variants on
//!                   exposure i
//!   se_exposure   : k x n  matrix, column i = standard errors
//!   beta_outcome  : n vector, outcome association per variant
//!   se_outcome    : n vector, outcome SE per variant
//!
//! References:
//!   * Burgess & Thompson (2015), Multivariable MR, Genelab note
//!   * Sanderson et al. (2019), Am J Epidemiol (MVMR methods)

use std::error::Error;

pub struct MvmrIvwResult {
    /// Direct causal effect per exposure (length k).
    pub beta: Vec<f64>,
    pub se: Vec<f64>,
    pub t_stat: Vec<f64>,
    pub p_value: Vec<f64>,
    /// Residual scale sigma of the WLS fit (df = n - k).
    pub sigma: f64,
    pub df: usize,
    pub n_variants: usize,
    pub n_exposures: usize,
}

pub struct MvmrStrengthResult {
    /// Conditional F statistic per exposure (length k). Rule of thumb: > 10.
    pub f_stat: Vec<f64>,
}

/// Shape + finiteness + positivity validation shared by both MVMR entry
/// points. Does NOT enforce the residual-df guard (that is a policy of the
/// IVW estimator, not of the input contract).
fn validate_mvmr_inputs(
    beta_exposure: &[Vec<f64>],
    se_exposure: &[Vec<f64>],
) -> Result<(usize, usize), Box<dyn Error>> {
    let k = beta_exposure.len();
    if k == 0 {
        return Err("mvmr: need at least one exposure".into());
    }
    let n = beta_exposure[0].len();
    if n == 0 {
        return Err("mvmr: need at least one variant".into());
    }
    if se_exposure.len() != k {
        return Err("mvmr: exposure/SE dimension mismatch".into());
    }
    for i in 0..k {
        if beta_exposure[i].len() != n || se_exposure[i].len() != n {
            return Err(format!("mvmr: ragged exposure matrix at exposure {i}").into());
        }
    }
    for j in 0..n {
        for i in 0..k {
            if !beta_exposure[i][j].is_finite() || !se_exposure[i][j].is_finite() {
                return Err(format!("mvmr: variant {j} exposure {i} has non-finite input").into());
            }
            if se_exposure[i][j] <= 0.0 {
                return Err(format!("mvmr: variant {j} exposure {i} has non-positive SE").into());
            }
        }
    }
    Ok((n, k))
}

/// IVW-specific validation: shared input contract plus the outcome arrays
/// and the residual-df requirement (n > k so df = n - k >= 1).
fn validate_mvmr_ivw(
    beta_exposure: &[Vec<f64>],
    se_exposure: &[Vec<f64>],
    beta_outcome: &[f64],
    se_outcome: &[f64],
) -> Result<(usize, usize), Box<dyn Error>> {
    let (n, k) = validate_mvmr_inputs(beta_exposure, se_exposure)?;
    if beta_outcome.len() != n || se_outcome.len() != n {
        return Err("mvmr: outcome arrays must have one entry per variant".into());
    }
    if n <= k {
        return Err(format!(
            "mvmr: need more variants than exposures for residual df (got n={n}, k={k})"
        )
        .into());
    }
    for j in 0..n {
        if !beta_outcome[j].is_finite() || !se_outcome[j].is_finite() || se_outcome[j] <= 0.0 {
            return Err(
                format!("mvmr: variant {j} has non-finite outcome or non-positive SE").into(),
            );
        }
    }
    Ok((n, k))
}

/// Build and solve the intercept-free WLS system for MVMR-IVW.
/// Returns (coefficients, inverse of X'WX).
fn ivw_wls(
    beta_exposure: &[Vec<f64>],
    beta_outcome: &[f64],
    se_outcome: &[f64],
    n: usize,
    k: usize,
) -> Result<(Vec<f64>, Vec<Vec<f64>>), Box<dyn Error>> {
    // X'WX (k x k) and X'Wy (k)
    let mut xtwx = vec![vec![0.0f64; k]; k];
    let mut xtwy = vec![0.0f64; k];
    for j in 0..n {
        let w = 1.0 / (se_outcome[j] * se_outcome[j]);
        for a in 0..k {
            xtwy[a] += w * beta_exposure[a][j] * beta_outcome[j];
            for b in a..k {
                xtwx[a][b] += w * beta_exposure[a][j] * beta_exposure[b][j];
            }
        }
    }
    for a in 0..k {
        for b in 0..a {
            xtwx[a][b] = xtwx[b][a];
        }
    }
    solve_spd(&xtwx, &xtwy)
}

/// Gauss-Jordan solve with partial pivoting; returns (x, A^{-1}).
fn solve_spd(a: &[Vec<f64>], b: &[f64]) -> Result<(Vec<f64>, Vec<Vec<f64>>), Box<dyn Error>> {
    let n = a.len();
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
        // Relative threshold: X'WX entries scale with 1/se^2 and can span
        // many orders of magnitude, so an absolute epsilon is meaningless.
        let scale = aug
            .iter()
            .map(|r| r[col].abs())
            .fold(0.0f64, f64::max)
            .max(1.0);
        if aug[pivot][col].abs() < 1e-12 * scale {
            return Err(
                "mvmr: singular design matrix (collinear or near-collinear exposures)".into(),
            );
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

/// Multivariable IVW: direct effects of each exposure on the outcome.
pub fn mvmr_ivw(
    beta_exposure: &[Vec<f64>],
    se_exposure: &[Vec<f64>],
    beta_outcome: &[f64],
    se_outcome: &[f64],
) -> Result<MvmrIvwResult, Box<dyn Error>> {
    let _ = se_exposure; // R's ivw_mvmr also ignores exposure SEs for the point fit
    let (n, k) = validate_mvmr_ivw(beta_exposure, se_exposure, beta_outcome, se_outcome)?;
    let (beta, inv) = ivw_wls(beta_exposure, beta_outcome, se_outcome, n, k)?;

    // weighted RSS -> sigma;  SE_j = sigma * sqrt(inv[j][j])
    let mut rss = 0.0f64;
    for j in 0..n {
        let mut pred = 0.0f64;
        for i in 0..k {
            pred += beta[i] * beta_exposure[i][j];
        }
        let r = beta_outcome[j] - pred;
        rss += r * r / (se_outcome[j] * se_outcome[j]);
    }
    let df = n - k;
    let sigma2 = rss / df as f64;
    let sigma = sigma2.sqrt();

    let mut se = Vec::with_capacity(k);
    let mut t_stat = Vec::with_capacity(k);
    let mut p_value = Vec::with_capacity(k);
    for i in 0..k {
        // A non-positive diagonal of (X'WX)^-1 means the solve was
        // numerally ill-conditioned; refuse instead of clamping to a tiny
        // SE that would fabricate astronomical t statistics. No
        // MIN_POSITIVE-style floor either: R's lm() would emit Inf/NaN in
        // the same situation and clamping would break bit-parity.
        if !(inv[i][i] > 0.0) {
            return Err(format!(
                "mvmr: ill-conditioned design at coefficient {i}; results unreliable"
            )
            .into());
        }
        let s = sigma * inv[i][i].sqrt();
        let t = if s > 0.0 { beta[i] / s } else { 0.0 };
        se.push(s);
        t_stat.push(t);
        p_value.push(two_sided_t(t, df));
    }

    Ok(MvmrIvwResult {
        beta,
        se,
        t_stat,
        p_value,
        sigma,
        df,
        n_variants: n,
        n_exposures: k,
    })
}

/// Two-sided p-value for Student t (mirrors iv.rs helper).
fn two_sided_t(t: f64, df: usize) -> f64 {
    use statrs::distribution::{ContinuousCDF, StudentsT};
    match StudentsT::new(0.0, 1.0, df as f64) {
        Ok(dist) => 2.0 * dist.cdf(-t.abs()),
        Err(_) => f64::NAN,
    }
}

/// Conditional F statistics for instrument strength, following
/// `MVMR::strength_mvmr` (default gencov = 0):
///
/// For exposure i, regress its variant effects on the OTHER exposures'
/// effects (unweighted) to get delta_i; the residual variance of exposure i
/// is then  sigma2_xi_j = se_i_j^2 + sum_{m != i} delta_im^2 * se_m_j^2;
///   Q_i = sum_j resid_ij^2 / sigma2_xi_j, where resid_ij is the residual
///         of the same no-intercept regression that produced delta_i
///   F_i = Q_i / n
///
/// Assumes gencov = 0 (no correlated pleiotropy between exposures); this
/// matches MVMR's default.
pub fn mvmr_strength(
    beta_exposure: &[Vec<f64>],
    se_exposure: &[Vec<f64>],
) -> Result<MvmrStrengthResult, Box<dyn Error>> {
    // Same positivity/finiteness rules as the IVW path: strength's residual
    // variance divides by se-derived quantities, so a zero/negative exposure
    // SE would silently deflate the denominator and inflate F.
    validate_mvmr_inputs(beta_exposure, se_exposure)?;
    let n = beta_exposure[0].len();
    let k = beta_exposure.len();

    let mut f_stat = vec![0.0f64; k];
    for i in 0..k {
        // regress exposure i on the other k-1 exposures (no intercept)
        let others: Vec<usize> = (0..k).filter(|&m| m != i).collect();
        let ko = others.len();
        // normal equations for delta (ko unknowns)
        let mut xtx = vec![vec![0.0f64; ko]; ko];
        let mut xty = vec![0.0f64; ko];
        for j in 0..n {
            for (a, &ma) in others.iter().enumerate() {
                xty[a] += beta_exposure[ma][j] * beta_exposure[i][j];
                for (b, &mb) in others.iter().enumerate() {
                    xtx[a][b] += beta_exposure[ma][j] * beta_exposure[mb][j];
                }
            }
        }
        let (delta, _) = solve_spd(&xtx, &xty)?;

        // residual variance per variant, then Q
        let mut q = 0.0f64;
        for j in 0..n {
            let mut resid = beta_exposure[i][j];
            for (a, &ma) in others.iter().enumerate() {
                resid -= delta[a] * beta_exposure[ma][j];
            }
            let mut sigma2 = se_exposure[i][j] * se_exposure[i][j];
            for (a, &ma) in others.iter().enumerate() {
                sigma2 += delta[a] * delta[a] * se_exposure[ma][j] * se_exposure[ma][j];
            }
            if sigma2 <= 0.0 {
                return Err(format!("mvmr: degenerate residual variance at variant {j}").into());
            }
            q += resid * resid / sigma2;
        }
        f_stat[i] = q / n as f64;
    }
    Ok(MvmrStrengthResult { f_stat })
}

/// Multivariable MR residual method (TwoSampleMR::mv_residual).
///
/// For each exposure i, residually regresses the outcome on exposure i
/// after removing the linear effect of all other exposures (no-intercept
/// OLS). Returns per-exposure causal estimate, SE, p-value, and SNP count.
///
/// # Arguments
/// * `exposure_beta` — n_snps × n_exposures matrix (row-major flattened)
/// * `n_exposures` — number of exposures
/// * `outcome_beta` — n_snps outcome effects
/// * `outcome_se` — n_snps outcome standard errors (used for weighting if needed;
///   the default mv_residual uses unweighted OLS)
/// * `intercept` — include intercept in the residualizing regression
///
/// # Returns
/// Per-exposure: (beta, se, p_value, n_snps_used)
pub fn mv_residual(
    exposure_beta: &[f64],
    n_exposures: usize,
    outcome_beta: &[f64],
    outcome_se: &[f64],
    intercept: bool,
) -> Result<Vec<(f64, f64, f64, usize)>, Box<dyn std::error::Error>> {
    let n = outcome_beta.len();
    if exposure_beta.len() != n * n_exposures {
        return Err("mv_residual: exposure_beta length mismatch".into());
    }
    if outcome_se.len() != n {
        return Err("mv_residual: outcome_se length mismatch".into());
    }

    let mut results = Vec::with_capacity(n_exposures);

    for i in 0..n_exposures {
        // Build the "other exposures" matrix (all columns except i)
        let other_cols: Vec<usize> = (0..n_exposures).filter(|&j| j != i).collect();

        if other_cols.is_empty() {
            // Only one exposure — just regress outcome on it directly
            let exp_i_col: Vec<f64> = (0..n)
                .map(|row| exposure_beta[row * n_exposures + i])
                .collect();
            let (beta, se) = ols_no_intercept(&exp_i_col, outcome_beta)?;
            let p = 2.0 * normal_sf(beta.abs() / se);
            results.push((beta, se, p, n));
            continue;
        }

        // Step 1: Residualize outcome on other exposures (no-intercept OLS)
        // X_other = n × (k-1) matrix
        let n_other = other_cols.len();
        let mut x_other = vec![vec![0.0f64; n_other]; n];
        for (col_idx, &orig_col) in other_cols.iter().enumerate() {
            for row in 0..n {
                x_other[row][col_idx] = exposure_beta[row * n_exposures + orig_col];
            }
        }

        // Solve (X'X) beta = X'y for residualization coefficients
        let xtx = mat_mul_transpose(&x_other, &x_other);
        let xty = mat_vec_mul_transpose(&x_other, outcome_beta);
        let resid_coeffs = solve_linear(&xtx, &xty)?;

        // Compute residuals: y_resid = y - X_other * resid_coeffs
        let y_resid: Vec<f64> = (0..n)
            .map(|row| {
                let pred: f64 = (0..n_other)
                    .map(|c| x_other[row][c] * resid_coeffs[c])
                    .sum();
                outcome_beta[row] - pred
            })
            .collect();

        // Step 2: Regress residuals on exposure i (no intercept)
        let exp_i: Vec<f64> = (0..n)
            .map(|row| exposure_beta[row * n_exposures + i])
            .collect();
        let (beta_i, se_i) = ols_no_intercept(&exp_i, &y_resid)?;
        let p_i = 2.0 * normal_sf(beta_i.abs() / se_i);

        results.push((beta_i, se_i, p_i, n));
    }

    Ok(results)
}

/// Simple no-intercept OLS: y = x * beta, returns (beta, se).
fn ols_no_intercept(x: &[f64], y: &[f64]) -> Result<(f64, f64), Box<dyn std::error::Error>> {
    let n = x.len();
    if n < 2 {
        return Err("ols_no_intercept: need at least 2 observations".into());
    }
    let sxx: f64 = x.iter().map(|v| v * v).sum();
    if sxx <= 0.0 {
        return Err("ols_no_intercept: zero sum of squares".into());
    }
    let sxy: f64 = x.iter().zip(y.iter()).map(|(&xi, &yi)| xi * yi).sum();
    let beta = sxy / sxx;
    let resid_ss: f64 = x
        .iter()
        .zip(y.iter())
        .map(|(&xi, &yi)| (yi - beta * xi).powi(2))
        .sum();
    let dof = (n - 1) as f64;
    let sigma2 = resid_ss / dof;
    let se = (sigma2 / sxx).sqrt();
    Ok((beta, se))
}

/// Two-sided p-value from normal distribution.
fn normal_sf(z: f64) -> f64 {
    0.5 * erfc(z / std::f64::consts::SQRT_2)
}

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
    let ans = t * (-z * z + 0.5 * d - ty).exp();
    if x >= 0.0 {
        ans
    } else {
        2.0 - ans
    }
}

/// Matrix multiply A' * B where A is n×k, B is n×m → k×m
fn mat_mul_transpose(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = a.len();
    let k = a[0].len();
    let m = b[0].len();
    let mut out = vec![vec![0.0f64; m]; k];
    for i in 0..k {
        for j in 0..m {
            let mut s = 0.0;
            for r in 0..n {
                s += a[r][i] * b[r][j];
            }
            out[i][j] = s;
        }
    }
    out
}

/// Matrix-vector multiply A' * v where A is n×k, v is n → k
fn mat_vec_mul_transpose(a: &[Vec<f64>], v: &[f64]) -> Vec<f64> {
    let n = a.len();
    let k = a[0].len();
    let mut out = vec![0.0f64; k];
    for i in 0..k {
        let mut s = 0.0;
        for r in 0..n {
            s += a[r][i] * v[r];
        }
        out[i] = s;
    }
    out
}

/// Solve Ax = b via Gaussian elimination with partial pivoting.
fn solve_linear(a: &[Vec<f64>], b: &[f64]) -> Result<Vec<f64>, Box<dyn std::error::Error>> {
    let n = a.len();
    let mut aug: Vec<Vec<f64>> = a
        .iter()
        .zip(b.iter())
        .map(|(row, &bi)| {
            let mut r = row.clone();
            r.push(bi);
            r
        })
        .collect();

    for col in 0..n {
        // Partial pivoting
        let mut max_row = col;
        let mut max_val = aug[col][col].abs();
        for row in (col + 1)..n {
            if aug[row][col].abs() > max_val {
                max_val = aug[row][col].abs();
                max_row = row;
            }
        }
        if max_val < 1e-14 {
            return Err(format!("solve_linear: singular at column {}", col).into());
        }
        aug.swap(col, max_row);

        for row in (col + 1)..n {
            let factor = aug[row][col] / aug[col][col];
            for j in col..(n + 1) {
                aug[row][j] -= factor * aug[col][j];
            }
        }
    }

    // Back substitution
    let mut x = vec![0.0f64; n];
    for i in (0..n).rev() {
        let mut s = aug[i][n];
        for j in (i + 1)..n {
            s -= aug[i][j] * x[j];
        }
        x[i] = s / aug[i][i];
    }
    Ok(x)
}

/// LASSO feature selection for multivariable MR (mirrors TwoSampleMR::mv_lasso_feature_selection).
///
/// Uses coordinate descent to solve:
///   min_beta  (1/2n) * sum(w_i * (y_i - X_i beta)^2) + lambda * sum(|beta_j|)
/// where w_i = 1/se_i^2 (inverse-variance weights), no intercept.
///
/// Returns the index of each non-zero coefficient and its value at the
/// given lambda. The caller selects lambda via CV or a fixed threshold.
///
/// # Algorithm
/// Coordinate descent with soft-thresholding. Each coordinate is updated:
///   beta_j <- S(rho_j, lambda) / z_j
/// where rho_j = sum(w_i * x_ij * (y_i - sum_{k!=j} x_ik beta_k)),
///       z_j = sum(w_i * x_ij^2),
///       S(a, t) = sign(a) * max(|a| - t, 0).
pub fn lasso_cd(
    x: &[f64], // n * p, row-major
    y: &[f64], // n
    w: &[f64], // n (weights = 1/se^2)
    p: usize,  // number of predictors
    n: usize,
    lambda: f64,
    max_iter: usize,
    tol: f64,
) -> Result<Vec<f64>, Box<dyn std::error::Error>> {
    let mut beta = vec![0.0f64; p];
    // Precompute z_j = sum(w_i * x_ij^2)
    let mut z = vec![0.0f64; p];
    for j in 0..p {
        for i in 0..n {
            z[j] += w[i] * x[i * p + j] * x[i * p + j];
        }
    }

    // Residual r = y - X*beta (initially just y since beta=0)
    let mut r = y.to_vec();

    for iter in 0..max_iter {
        let mut max_change = 0.0f64;
        for j in 0..p {
            if z[j] <= 1e-14 {
                continue;
            }
            // rho_j = sum(w_i * x_ij * r_i) where r includes current beta except j
            // Actually: rho_j = sum(w_i * x_ij * (y_i - sum_{k!=j} x_ik beta_k))
            //                        = sum(w_i * x_ij * r_i) + w_sum_j * beta_j
            // Simpler: compute partial residual without j
            let mut rho = 0.0f64;
            for i in 0..n {
                let xij = x[i * p + j];
                // r_i currently = y_i - sum_k x_ik beta_k (includes j)
                // We need y_i - sum_{k!=j} x_ik beta_k = r_i + x_ij * beta_j
                rho += w[i] * xij * (r[i] + xij * beta[j]);
            }
            // Coordinate update: beta_j = S(rho, n*lambda) / z_j
            let n_lambda = n as f64 * lambda;
            let s_val = rho.signum() * (rho.abs() - n_lambda).max(0.0);
            let new_b2 = s_val / z[j];

            let change = (new_b2 - beta[j]).abs();
            if change > max_change {
                max_change = change;
            }
            // Update residual
            let diff = new_b2 - beta[j];
            for i in 0..n {
                r[i] -= x[i * p + j] * diff;
            }
            beta[j] = new_b2;
        }
        if max_change < tol {
            break;
        }
    }

    Ok(beta)
}

/// Simple 10-fold CV for LASSO lambda selection.
/// Returns the lambda that minimizes CV error and the corresponding coefficients.
pub fn lasso_cv(
    x: &[f64],
    y: &[f64],
    w: &[f64],
    p: usize,
    n: usize,
    n_folds: usize,
    n_lambda: usize,
    lambda_max: f64,
) -> Result<(f64, Vec<f64>), Box<dyn std::error::Error>> {
    // Generate lambda grid from lambda_max down to lambda_max * 1e-4
    let lambda_min = lambda_max * 1e-4;
    let log_lambda_max = lambda_max.ln();
    let log_lambda_min = lambda_min.ln();

    let mut lambdas = Vec::with_capacity(n_lambda);
    for k in 0..n_lambda {
        let log_l =
            log_lambda_max - (log_lambda_max - log_lambda_min) * k as f64 / (n_lambda - 1) as f64;
        lambdas.push(log_l.exp());
    }

    // Shuffle indices (deterministic with simple stride)
    let mut indices: Vec<usize> = (0..n).collect();
    // Simple deterministic shuffle
    let mut seed = 12345u64;
    for i in (1..n).rev() {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let j = (seed >> 33) as usize % (i + 1);
        indices.swap(i, j);
    }

    let fold_size = n / n_folds;
    let mut cv_error = vec![0.0f64; n_lambda];

    for fold in 0..n_folds {
        let start = fold * fold_size;
        let end = if fold == n_folds - 1 {
            n
        } else {
            start + fold_size
        };
        let test_idx: std::collections::HashSet<usize> =
            indices[start..end].iter().copied().collect();

        // Train on complement
        let train_idx: Vec<usize> = (0..n).filter(|i| !test_idx.contains(i)).collect();
        let n_train = train_idx.len();

        let mut x_train = vec![0.0f64; n_train * p];
        let mut y_train = vec![0.0f64; n_train];
        let mut w_train = vec![0.0f64; n_train];
        for (ti, &orig_i) in train_idx.iter().enumerate() {
            for j in 0..p {
                x_train[ti * p + j] = x[orig_i * p + j];
            }
            y_train[ti] = y[orig_i];
            w_train[ti] = w[orig_i];
        }

        for (li, &lam) in lambdas.iter().enumerate() {
            let beta = lasso_cd(&x_train, &y_train, &w_train, p, n_train, lam, 1000, 1e-8)?;
            // CV error on test fold
            let mut err = 0.0;
            for &orig_i in &indices[start..end] {
                let pred: f64 = (0..p).map(|j| x[orig_i * p + j] * beta[j]).sum();
                err += w[orig_i] * (y[orig_i] - pred).powi(2);
            }
            cv_error[li] += err;
        }
    }

    // Find minimum
    let mut min_idx = 0;
    let mut min_val = f64::INFINITY;
    for (li, &e) in cv_error.iter().enumerate() {
        if e < min_val {
            min_val = e;
            min_idx = li;
        }
    }

    // Refit on full data with best lambda
    let best_lambda = lambdas[min_idx];
    let beta = lasso_cd(x, y, w, p, n, best_lambda, 2000, 1e-9)?;

    Ok((best_lambda, beta))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic uniform in (-1, 1) via splitmix64-style mixing.
    fn det(j: usize, salt: usize) -> f64 {
        let mut z = (j as u64).wrapping_mul(0x9E3779B97F4A7C15)
            ^ (salt as u64).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^= z >> 31;
        ((z >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
    }

    /// Two-exposure truth: Y = 2*X1 + 3*X2 (+ noise in instrument space).
    fn two_exposure_data(
        n: usize,
        seed_base: usize,
    ) -> (Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<f64>, Vec<f64>) {
        let mut bx = vec![vec![0.0; n]; 2];
        let mut sx = vec![vec![0.0; n]; 2];
        let mut by = vec![0.0; n];
        let mut sy = vec![0.0; n];
        for j in 0..n {
            // independent-ish exposure associations
            let x1 = 0.1 + 0.3 * (det(j + seed_base, 1) + 1.0);
            let x2 = 0.1 + 0.3 * (det(j + seed_base, 2) + 1.0);
            bx[0][j] = x1;
            bx[1][j] = x2;
            sx[0][j] = 0.01;
            sx[1][j] = 0.01;
            // outcome = 2*x1 + 3*x2 + small noise (noise ~ 0.002 scale)
            let noise = 0.002 * det(j + seed_base, 3);
            by[j] = 2.0 * x1 + 3.0 * x2 + noise;
            sy[j] = 0.01;
        }
        (bx, sx, by, sy)
    }

    #[test]
    fn mvmr_ivw_recovers_two_exposure_effects() {
        let (bx, sx, by, sy) = two_exposure_data(60, 0);
        let r = mvmr_ivw(&bx, &sx, &by, &sy).unwrap();
        assert!((r.beta[0] - 2.0).abs() < 0.05, "beta0 = {}", r.beta[0]);
        assert!((r.beta[1] - 3.0).abs() < 0.05, "beta1 = {}", r.beta[1]);
        assert!(r.p_value[0] < 1e-6 && r.p_value[1] < 1e-6);
        assert_eq!(r.df, 58);
    }

    #[test]
    fn mvmr_ivw_rejects_few_variants() {
        let bx = vec![vec![0.1, 0.2], vec![0.3, 0.4]];
        let sx = vec![vec![0.01, 0.01], vec![0.01, 0.01]];
        let by = vec![0.5, 0.6];
        let sy = vec![0.01, 0.01];
        assert!(mvmr_ivw(&bx, &sx, &by, &sy).is_err());
    }

    #[test]
    fn mvmr_ivw_rejects_bad_se() {
        let (bx, sx, by, mut sy) = two_exposure_data(30, 0);
        sy[5] = 0.0;
        assert!(mvmr_ivw(&bx, &sx, &by, &sy).is_err());
    }

    #[test]
    fn mvmr_strength_flags_strong_instruments() {
        let (bx, sx, _by, _sy) = two_exposure_data(60, 0);
        let r = mvmr_strength(&bx, &sx).unwrap();
        // associations ~U(0.1,0.7) with se 0.01 -> z >> 10, F should be huge
        assert!(r.f_stat[0] > 10.0, "F0 = {}", r.f_stat[0]);
        assert!(r.f_stat[1] > 10.0, "F1 = {}", r.f_stat[1]);
    }

    #[test]
    fn mvmr_ivw_rejects_zero_exposure_se() {
        // se_exposure <= 0 must be rejected even though the IVW point fit
        // does not use exposure SEs (shared input contract).
        let (mut bx, mut sx, by, sy) = two_exposure_data(30, 0);
        sx[1][7] = 0.0;
        assert!(mvmr_ivw(&bx, &sx, &by, &sy).is_err());
    }

    #[test]
    fn mvmr_strength_rejects_zero_exposure_se() {
        let (mut bx, mut sx, _by, _sy) = two_exposure_data(30, 0);
        sx[0][3] = -1.0;
        assert!(mvmr_strength(&bx, &sx).is_err());
    }

    #[test]
    fn mvmr_ivw_rejects_collinear_exposures() {
        // exposure 2 == 2 * exposure 1 exactly: design must error, not
        // return garbage via a clamped inverse diagonal.
        let (bx, sx, by, sy) = two_exposure_data(40, 0);
        let mut bx2 = bx.clone();
        for j in 0..bx2[0].len() {
            bx2[1][j] = 2.0 * bx2[0][j];
        }
        let mut sx2 = sx.clone();
        for j in 0..sx2[0].len() {
            sx2[1][j] = sx2[0][j];
        }
        assert!(mvmr_ivw(&bx2, &sx2, &by, &sy).is_err());
    }

    #[test]
    fn mvmr_ivw_accepts_n_equal_k_plus_one() {
        // df = 1 is legal (R's ivw_mvmr allows it); only n <= k errors.
        let (bx, sx, by, sy) = two_exposure_data(3, 0); // n=3, k=2 -> df=1
        let r = mvmr_ivw(&bx, &sx, &by, &sy).unwrap();
        assert_eq!(r.df, 1);
        assert!(r.se.iter().all(|s| s.is_finite()));
    }

    #[test]
    fn mvmr_strength_rejects_ragged() {
        let bx = vec![vec![0.1, 0.2], vec![0.3]];
        let sx = vec![vec![0.01, 0.01], vec![0.01, 0.01]];
        assert!(mvmr_strength(&bx, &sx).is_err());
    }

    #[test]
    fn mv_residual_golden() {
        // seed-42 data from R golden
        let b1: Vec<f64> = vec![
            0.4112875341,
            -0.1694094514,
            0.1089385234,
            0.1898587815,
            0.1212804969,
            -0.0318373548,
            0.4534565992,
            -0.0283977115,
            0.6055271142,
            -0.0188142297,
            0.3914608963,
            0.6859936178,
            -0.4166582103,
            -0.0836366300,
            -0.0399964009,
            0.1907851194,
            -0.0852758764,
            -0.7969366263,
            -0.7321400786,
            0.3960340037,
        ];
        let b2: Vec<f64> = vec![
            -0.0766596485,
            -0.4453271085,
            -0.0429793389,
            0.3036686748,
            0.4737983653,
            -0.1076172829,
            -0.0643173457,
            -0.4407907713,
            0.1150243387,
            -0.1599987190,
            0.1138625308,
            0.1762093343,
            0.2587758805,
            -0.1522315939,
            0.1262387808,
            -0.4292521698,
            -0.1961147521,
            -0.2127268985,
            -0.6035519125,
            0.0090306517,
        ];
        let bo: Vec<f64> = vec![
            0.1987421358,
            -0.2574948053,
            0.1203618360,
            0.2181749585,
            0.2072677904,
            -0.0343763249,
            0.2413975367,
            -0.1419444428,
            0.1876163545,
            -0.0431625829,
            0.2115274752,
            0.4051211374,
            -0.1016051547,
            -0.0175009518,
            -0.0184911692,
            0.0317440404,
            -0.0846799579,
            -0.4103610778,
            -0.5010991846,
            0.2367701055,
        ];
        let se_out: Vec<f64> = vec![
            0.0274481201,
            0.0147371562,
            0.0207708492,
            0.0293689564,
            0.0332747009,
            0.0269094052,
            0.0170111020,
            0.0126994155,
            0.0125683619,
            0.0191565511,
            0.0300227954,
            0.0100071669,
            0.0162570987,
            0.0379910238,
            0.0377693425,
            0.0320228290,
            0.0199921595,
            0.0254518999,
            0.0323192394,
            0.0285747772,
        ];

        // Interleave b1 and b2 as row-major matrix
        let n = 20;
        let mut exposure_beta = vec![0.0f64; n * 2];
        for i in 0..n {
            exposure_beta[i * 2] = b1[i];
            exposure_beta[i * 2 + 1] = b2[i];
        }

        let result = mv_residual(&exposure_beta, 2, &bo, &se_out, false).unwrap();

        // R golden: exp1 beta=0.4024041105 se=0.0474804532
        //           exp2 beta=0.2258636490 se=0.0446122067
        assert!(
            (result[0].0 - 0.4024041105).abs() < 1e-8,
            "exp1 beta: {} vs 0.4024041105",
            result[0].0
        );
        assert!(
            (result[0].1 - 0.0474804532).abs() < 1e-8,
            "exp1 se: {} vs 0.0474804532",
            result[0].1
        );
        assert!(
            (result[1].0 - 0.2258636490).abs() < 1e-8,
            "exp2 beta: {} vs 0.2258636490",
            result[1].0
        );
        assert!(
            (result[1].1 - 0.0446122067).abs() < 1e-8,
            "exp2 se: {} vs 0.0446122067",
            result[1].1
        );
    }
}
