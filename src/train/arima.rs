//! ARIMA(p,d,q) time-series model — MADlib `arima` counterpart.
//!
//! Apply d-th order differencing, then fit ARMA(p,q) with intercept by
//! conditional least squares: residuals are computed recursively
//!   ε_t = w_t − c − Σ φ_j w_{t−j} − Σ θ_m ε_{t−m}
//! and [c, φ, θ] are optimized by gradient descent with central-difference
//! numerical gradients (small p+q, tiny cost). `predict([h])` rolls the
//! recursion h steps beyond the training window (future ε = 0) and reverses
//! the differencing. Deterministic.
//!
//! Blob layout: u32 p · u32 d · u32 q · p×f64 φ · q×f64 θ · f64 intercept ·
//! length-prefixed diff_tail and raw_tail (u32 counts, little endian)

/// Trained ARIMA model.
pub struct ArimaModel {
    pub p: usize,
    pub d: usize,
    pub q: usize,
    /// AR coefficients φ_1..φ_p.
    pub ar: Vec<f64>,
    /// MA coefficients θ_1..θ_q.
    pub ma: Vec<f64>,
    /// Fitted intercept c.
    pub intercept: f64,
    /// Last q innovations followed by max(p,1) differenced values, each oldest first.
    pub diff_tail: Vec<f64>,
    /// Last d raw values (most recent last) for differencing reversal.
    pub raw_tail: Vec<f64>,
}

fn differenced(y: &[f64], d: usize) -> Vec<f64> {
    let mut cur = y.to_vec();
    for _ in 0..d {
        let next: Vec<f64> = cur.windows(2).map(|w| w[1] - w[0]).collect();
        cur = next;
    }
    cur
}

/// Loss = Σ ε_t² over the differenced series (conditional least squares).
/// Non-centered form: w_t = c + Σ φ_j w_{t−j} + Σ θ_m ε_{t−m} + ε_t.
fn residual_loss(series: &[f64], c: f64, ar: &[f64], ma: &[f64]) -> f64 {
    innovations(series, c, ar, ma).iter().map(|e| e * e).sum()
}

fn innovations(series: &[f64], c: f64, ar: &[f64], ma: &[f64]) -> Vec<f64> {
    let p = ar.len();
    let q = ma.len();
    let n = series.len();
    let mut eps = vec![0.0f64; n];
    for t in 0..n {
        let mut e = series[t] - c;
        for j in 0..p {
            if t > j {
                e -= ar[j] * series[t - j - 1];
            }
        }
        for m in 0..q {
            if t > m {
                e -= ma[m] * eps[t - m - 1];
            }
        }
        eps[t] = e;
    }
    eps
}

/// Train ARIMA(p,d,q) on a time series `y` (length ≥ p+q+d+2).
pub fn train(
    y: &[f64],
    p: usize,
    d: usize,
    q: usize,
    lr: f64,
    max_epochs: usize,
) -> Result<ArimaModel, String> {
    if y.len() < p.saturating_add(q).saturating_add(d).saturating_add(2) {
        return Err(format!(
            "series too short: {} points for p={p} d={d} q={q}",
            y.len()
        ));
    }
    if !lr.is_finite() || lr <= 0.0 {
        return Err("lr must be > 0".into());
    }
    let series = differenced(y, d);
    if series.len() < 2 {
        return Err("series too short after differencing".into());
    }

    // Closed-form conditional least squares for pure AR (q = 0): fit
    // w_t = c + Σ φ_j w_{t−j} via normal equations. Exact, no tuning.
    let mut c;
    let mut ar;
    let mut ma = vec![0.0f64; q];
    if q == 0 && p >= 1 && series.len() > p {
        let np = p + 1;
        let mut xtx = vec![0.0f64; np * np];
        let mut xty = vec![0.0f64; np];
        for t in p..series.len() {
            let mut row = vec![1.0f64];
            for j in 1..=p {
                row.push(series[t - j]);
            }
            for a in 0..np {
                for b in 0..np {
                    xtx[a * np + b] += row[a] * row[b];
                }
                xty[a] += row[a] * series[t];
            }
        }
        // Gaussian elimination with partial pivoting
        let mut a = xtx;
        let mut b = xty;
        let mut singular = false;
        for col in 0..np {
            let mut piv = col;
            for r in col + 1..np {
                if a[r * np + col].abs() > a[piv * np + col].abs() {
                    piv = r;
                }
            }
            if a[piv * np + col].abs() < 1e-12 {
                // degenerate design (e.g. constant series after differencing):
                // no AR structure to estimate → φ = 0, c = series mean
                singular = true;
                break;
            }
            if piv != col {
                for k in 0..np {
                    a.swap(piv * np + k, col * np + k);
                }
                b.swap(piv, col);
            }
            for r in col + 1..np {
                let f = a[r * np + col] / a[col * np + col];
                if f != 0.0 {
                    for k in col..np {
                        a[r * np + k] -= f * a[col * np + k];
                    }
                    b[r] -= f * b[col];
                }
            }
        }
        if singular {
            c = series.iter().sum::<f64>() / series.len() as f64;
            ar = vec![0.0f64; p];
        } else {
            let mut beta = vec![0.0f64; np];
            for col in (0..np).rev() {
                let mut s = b[col];
                for k in col + 1..np {
                    s -= a[col * np + k] * beta[k];
                }
                beta[col] = s / a[col * np + col];
            }
            c = beta[0];
            ar = beta[1..].to_vec();
        }
    } else {
        // general ARMA(p,q): gradient descent on conditional least squares
        c = series.iter().sum::<f64>() / series.len() as f64; // warm start
        ar = vec![0.0f64; p];
    }

    if q > 0 {
        // GD path for ARMA: [c, φ, θ] with central-difference gradients
        let np = 1 + p + q;
        let mut prev = f64::MAX;
        let params = |c: f64, ar: &[f64], ma: &[f64]| -> Vec<f64> {
            let mut v = Vec::with_capacity(np);
            v.push(c);
            v.extend_from_slice(ar);
            v.extend_from_slice(ma);
            v
        };
        for _epoch in 0..max_epochs {
            let loss = residual_loss(&series, c, &ar, &ma);
            let mut grad = vec![0.0f64; np];
            let cur = params(c, &ar, &ma);
            let h = 1e-6;
            for i in 0..np {
                let mut up = cur.clone();
                let mut dn = cur.clone();
                up[i] += h;
                dn[i] -= h;
                let l_up = residual_loss(&series, up[0], &up[1..1 + p], &up[1 + p..]);
                let l_dn = residual_loss(&series, dn[0], &dn[1..1 + p], &dn[1 + p..]);
                grad[i] = (l_up - l_dn) / (2.0 * h);
            }
            let norm = grad.iter().map(|g| g * g).sum::<f64>().sqrt();
            if norm > 1e-12 {
                c -= lr * grad[0] / norm;
                for i in 0..p {
                    ar[i] -= lr * grad[1 + i] / norm;
                }
                for i in 0..q {
                    ma[i] -= lr * grad[1 + p + i] / norm;
                }
            }
            if (prev - loss).abs() < 1e-9 {
                break;
            }
            prev = loss;
        }
    }

    // Re-filter with the final parameters. Preserve the legacy q=0 layout.
    let mut diff_tail = Vec::with_capacity(q + p.max(1));
    if q > 0 {
        let eps = innovations(&series, c, &ar, &ma);
        diff_tail.extend_from_slice(&eps[eps.len() - q..]);
    }
    diff_tail.extend_from_slice(&series[series.len() - p.max(1)..]);
    if !c.is_finite()
        || ar
            .iter()
            .chain(&ma)
            .chain(&diff_tail)
            .any(|v| !v.is_finite())
    {
        return Err("non-finite ARIMA fit".into());
    }
    let raw_tail: Vec<f64> = y[y.len().saturating_sub(d)..].to_vec();

    Ok(ArimaModel {
        p,
        d,
        q,
        ar,
        ma,
        intercept: c,
        diff_tail,
        raw_tail,
    })
}

/// Forecast h steps beyond the training window (h ≥ 1).
pub fn forecast(m: &ArimaModel, h: usize) -> f64 {
    if m.diff_tail.len() != m.q + m.p.max(1) || m.raw_tail.len() != m.d || h == 0 {
        return f64::NAN;
    }
    let (errors, history) = m.diff_tail.split_at(m.q);
    let mut w = history.to_vec();
    // State contains the last level, first difference, ..., difference d-1.
    let mut raw = m.raw_tail.clone();
    let mut state = Vec::with_capacity(m.d);
    while let Some(&last) = raw.last() {
        state.push(last);
        for i in 1..raw.len() {
            raw[i - 1] = raw[i] - raw[i - 1];
        }
        raw.pop();
    }
    let mut value = 0.0;
    for step in 0..h {
        value = m.intercept;
        for (a, lag) in m.ar.iter().zip(w.iter().rev()) {
            value += a * lag;
        }
        // At step zero all q innovations are known. Future errors are zero.
        for (theta, e) in m.ma.iter().skip(step).zip(errors.iter().rev()) {
            value += theta * e;
        }
        w.push(value);
        for level in state.iter_mut().rev() {
            *level += value;
            value = *level;
        }
    }
    value
}

pub fn serialize(m: &ArimaModel) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(m.p as u32).to_le_bytes());
    out.extend_from_slice(&(m.d as u32).to_le_bytes());
    out.extend_from_slice(&(m.q as u32).to_le_bytes());
    for v in &m.ar {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for v in &m.ma {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&m.intercept.to_le_bytes());
    out.extend_from_slice(&(m.diff_tail.len() as u32).to_le_bytes());
    for v in &m.diff_tail {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&(m.raw_tail.len() as u32).to_le_bytes());
    for v in &m.raw_tail {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn deserialize(blob: &[u8]) -> Result<ArimaModel, String> {
    let mut off = 0usize;
    let rd_u32 = |off: &mut usize| -> Result<usize, String> {
        if blob.len() < *off + 4 {
            return Err("truncated blob".into());
        }
        let v = u32::from_le_bytes(blob[*off..*off + 4].try_into().unwrap()) as usize;
        *off += 4;
        Ok(v)
    };
    let rd_f64 = |off: &mut usize| -> Result<f64, String> {
        if blob.len() < *off + 8 {
            return Err("truncated blob".into());
        }
        let mut b = [0u8; 8];
        b.copy_from_slice(&blob[*off..*off + 8]);
        *off += 8;
        Ok(f64::from_le_bytes(b))
    };
    let p = rd_u32(&mut off)?;
    let d = rd_u32(&mut off)?;
    let q = rd_u32(&mut off)?;
    if [p, q, d].iter().any(|&n| n > blob.len() / 8) {
        return Err("invalid ARIMA dimensions".into());
    }
    let mut ar = Vec::with_capacity(p);
    for _ in 0..p {
        ar.push(rd_f64(&mut off)?);
    }
    let mut ma = Vec::with_capacity(q);
    for _ in 0..q {
        ma.push(rd_f64(&mut off)?);
    }
    let intercept = rd_f64(&mut off)?;
    let dt_len = rd_u32(&mut off)?;
    if dt_len != q + p.max(1) {
        return Err("invalid or missing ARIMA innovations, retrain the model".into());
    }
    let mut diff_tail = Vec::with_capacity(dt_len);
    for _ in 0..dt_len {
        diff_tail.push(rd_f64(&mut off)?);
    }
    let rt_len = rd_u32(&mut off)?;
    if rt_len != d || blob.len() - off != d * 8 {
        return Err("invalid ARIMA raw history".into());
    }
    let mut raw_tail = Vec::with_capacity(rt_len);
    for _ in 0..rt_len {
        raw_tail.push(rd_f64(&mut off)?);
    }
    Ok(ArimaModel {
        p,
        d,
        q,
        ar,
        ma,
        intercept,
        diff_tail,
        raw_tail,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_trend_ar1() {
        // y_t = 10 + 2t  → d=1 makes it constant → AR(1) φ→0, forecast exact
        let y: Vec<f64> = (0..30).map(|t| 10.0 + 2.0 * t as f64).collect();
        let m = train(&y, 1, 1, 0, 0.05, 800).unwrap();
        // one-step ahead: 10 + 2*30 = 70
        let f = forecast(&m, 1);
        assert!((f - 70.0).abs() < 0.01, "f={f}");
        // two-step ahead: 72
        let f2 = forecast(&m, 2);
        assert!((f2 - 72.0).abs() < 0.05, "f2={f2}");
    }

    #[test]
    fn ar1_series() {
        // y_t = 5 + 0.8·y_{t-1} + noise-free → forecast converges to 25
        let mut y = vec![5.0];
        for _ in 0..50 {
            let next = 5.0 + 0.8 * *y.last().unwrap();
            y.push(next);
        }
        let m = train(&y, 1, 0, 0, 0.01, 4000).unwrap();
        assert!((m.ar[0] - 0.8).abs() < 0.01, "ar={}", m.ar[0]);
        let f = forecast(&m, 1);
        let expect = 5.0 + 0.8 * y[50];
        assert!((f - expect).abs() < 0.1, "f={f} expect={expect}");
    }

    #[test]
    fn validation_errors() {
        assert!(train(&[1.0, 2.0, 3.0], 1, 1, 1, 0.05, 100).is_err());
        assert!(train(&[1.0; 20], 2, 0, 0, -0.05, 100).is_err());
        assert!(deserialize(&[0u8; 3]).is_err());
    }

    #[test]
    fn roundtrip() {
        let y: Vec<f64> = (0..20).map(|t| t as f64).collect();
        let m1 = train(&y, 1, 1, 0, 0.05, 500).unwrap();
        let m2 = deserialize(&serialize(&m1)).unwrap();
        assert_eq!(serialize(&m1), serialize(&m2));
        assert_eq!(forecast(&m2, 1), forecast(&m1, 1));
    }

    #[test]
    fn cubic_differences() {
        let y: Vec<_> = (0..10).map(|i| f64::from(i).powi(3)).collect();
        let m = train(&y, 0, 3, 0, 0.01, 40).unwrap();
        assert_eq!(forecast(&m, 1), 1000.0);
        assert_eq!(forecast(&m, 3), 1728.0);
    }

    #[test]
    fn moving_average_history() {
        let y = [0.2, 0.7, -0.1, 0.3, 0.9, -0.3, 0.8, 0.1, -0.4, 0.5];
        let m = train(&y, 1, 0, 2, 0.01, 40).unwrap();
        let (mut prev, mut e1, mut e2) = (0.0, 0.0, 0.0);
        for v in y {
            let err = v - (m.intercept + m.ar[0] * prev + m.ma[0] * e1 + m.ma[1] * e2);
            (prev, e1, e2) = (v, err, e1);
        }
        let bytes = serialize(&m);
        let saved = deserialize(&bytes).unwrap();
        let mut legacy = deserialize(&bytes).unwrap();
        legacy.diff_tail.drain(..legacy.q);
        assert!(deserialize(&serialize(&legacy))
            .err()
            .unwrap()
            .contains("retrain"));
        for h in 1..=6 {
            prev = m.intercept + m.ar[0] * prev + m.ma[0] * e1 + m.ma[1] * e2;
            assert!(
                (forecast(&saved, h) - prev).abs() < 1e-12,
                "h={h} expected {prev} got {}",
                forecast(&saved, h)
            );
            (e1, e2) = (0.0, e1);
        }
    }
}
