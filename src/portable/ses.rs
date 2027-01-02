//! Simple exponential smoothing with additive innovations and no trend or seasonality.
use super::Res;
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    observations: Vec<f64>,
    alpha: Option<f64>,
    initial: Option<f64>,
}

// With alpha fixed, every one-step prediction is affine in the initial level.
// Work relative to y[0] so a constant series has an exactly zero residual.
fn initial_level(y: &[f64], alpha: f64) -> f64 {
    let (mut state, mut weight, mut xy, mut xx) = (y[0], 1.0, 0.0, 0.0);
    for &v in y {
        xy += weight * (v - state);
        xx += weight * weight;
        weight *= 1.0 - alpha;
        state += alpha * (v - state);
    }
    y[0] + xy / xx
}

fn filter(y: &[f64], alpha: f64, initial: f64, mut emit: impl FnMut(f64, f64)) -> (f64, f64) {
    let mut state = initial;
    let mut sse = 0.0;
    for &v in y {
        let error = v - state;
        emit(state, error);
        sse += error * error;
        state += alpha * error;
    }
    (state, sse)
}

fn estimate(y: &[f64], initial: Option<f64>) -> Res<f64> {
    let loss = |a| {
        filter(
            y,
            a,
            initial.unwrap_or_else(|| initial_level(y, a)),
            |_, _| {},
        )
        .1
    };
    // Check both bounds and refine sampled local minima, including edge cells.
    let grid: Vec<_> = (0..=64)
        .map(|k| {
            let a = 0.0001 + 0.9998 * (k as f64 / 64.0);
            (a, loss(a))
        })
        .collect();
    let mut best = grid[0];
    for (i, &point) in grid.iter().enumerate() {
        if !point.1.is_finite() {
            return Err("SES: non-finite objective".into());
        }
        if point.1 < best.1 {
            best = point;
        }
        let left = grid[i.saturating_sub(1)];
        let right = grid[(i + 1).min(64)];
        if point.1 <= left.1 && point.1 <= right.1 && (point.1 < left.1 || point.1 < right.1) {
            let refined = so_optim::brent_min(loss, left.0, right.0, 1e-10, 128)?;
            if refined.1 < best.1 {
                best = refined;
            }
        }
    }
    Ok(best.0)
}

pub(super) fn ses(raw: &str, _: &str) -> Res<String> {
    let req: Request = serde_json::from_str(raw)?;
    let y = &req.observations;
    let k = usize::from(req.alpha.is_none()) + usize::from(req.initial.is_none());
    if y.len() <= k || y.len() < 2 || req.alpha.is_some_and(|a| !(0.0..=1.0).contains(&a)) {
        return Err(
            "SES: need at least two observations, positive residual df and alpha in [0,1]".into(),
        );
    }
    let alpha = match req.alpha {
        Some(a) => a,
        None => estimate(y, req.initial)?,
    };
    let initial = req.initial.unwrap_or_else(|| initial_level(y, alpha));
    let mut fitted = Vec::with_capacity(y.len());
    let mut residuals = Vec::with_capacity(y.len());
    let (level, sse) = filter(y, alpha, initial, |f, e| {
        fitted.push(f);
        residuals.push(e);
    });
    if !level.is_finite() || !sse.is_finite() {
        return Err("SES: non-finite fit".into());
    }
    let df = y.len() - k;
    Ok(
        json!({"n_used":y.len(),"df_residual":df,"sse":sse,"initial":initial,
        "fitted":fitted,"residuals":residuals,"alpha_estimated":req.alpha.is_none(),
        "initial_estimated":req.initial.is_none(),"model":{"kind":"ses-additive-v1",
        "alpha":alpha,"level":level,"sigma2":sse/df as f64}})
        .to_string(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fixed_and_profiled() {
        assert_eq!(filter(&[2., 4., 6.], 0.5, 2., |_, _| {}), (4.5, 13.));
        assert_eq!(initial_level(&[2., 4., 6.], 0.), 4.);
        assert_eq!(estimate(&[7.; 10], None).unwrap(), 0.0001);
        let y: Vec<_> = (0..100)
            .map(|i| (i % 9) as f64 + (i as f64).sin())
            .collect();
        let a = estimate(&y, Some(0.)).unwrap();
        assert!((a - 0.8826179028206965).abs() < 1e-6);
        assert!((initial_level(&y, estimate(&y, None).unwrap()) - 3.963789669475459).abs() < 1e-8);
    }
    #[test]
    fn invalid_inputs() {
        for s in [
            r#"{"observations":[1,2]}"#,
            r#"{"observations":[1,null,2]}"#,
            r#"{"observations":[1,2,3],"alpha":1.1}"#,
            r#"{"observations":[1e308,-1e308,1]}"#,
        ] {
            assert!(ses(s, "").is_err());
        }
    }
}
