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
}
