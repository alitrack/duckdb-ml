//! Kaplan-Meier non-parametric survival estimator.
//!
//! Classic product-limit estimate: sort unique event times t_j, risk set
//! n_j = #{t_i >= t_j}, events d_j at t_j, S(t_j) = S(t_{j-1})·(1 − d_j/n_j).
//! Censored observations (event=0) stay in the risk set until their time.

/// Kaplan-Meier result: survival staircase.
#[derive(Clone, Debug)]
pub struct KmResult {
    /// Unique event times (ascending).
    pub times: Vec<f64>,
    /// Survival probability at each event time (right-continuous).
    pub survival: Vec<f64>,
    /// Total observations.
    pub n: usize,
    /// Number of events.
    pub events: usize,
}

#[derive(serde::Serialize)]
pub struct Step {
    pub time: f64,
    pub risk: usize,
    pub events: usize,
    pub censored: usize,
    pub survival: f64,
    pub se: Option<f64>,
    pub lower: Option<f64>,
    pub upper: Option<f64>,
}

pub fn validate(time: &[f64], event: &[f64]) -> Result<(), String> {
    if time.is_empty()
        || time.len() != event.len()
        || time.iter().any(|&t| !t.is_finite() || t < 0.)
        || event.iter().any(|&e| e != 0. && e != 1.)
    {
        return Err("expected equal nonempty arrays of nonnegative times and 0/1 events".into());
    }
    Ok(())
}

/// Input validated by SQL callers. Include censor-only times for risk tables.
pub fn curve(time: &[f64], event: &[f64]) -> Vec<Step> {
    let mut rows: Vec<_> = time.iter().copied().zip(event.iter().copied()).collect();
    rows.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out = Vec::new();
    let mut risk = rows.len();
    let mut s = 1.;
    let mut green: f64 = 0.;
    for group in rows.chunk_by(|a, b| a.0 == b.0) {
        let d = group.iter().filter(|r| r.1 == 1.).count();
        s *= (risk - d) as f64 / risk as f64;
        let (se, lower, upper) = if risk == d {
            (None, None, None)
        } else {
            green += d as f64 / risk as f64 / (risk - d) as f64;
            let h = 1.959963984540054 * green.sqrt();
            (
                Some(s * green.sqrt()),
                Some(s * (-h).exp()),
                Some((s * h.exp()).min(1.)),
            )
        };
        out.push(Step {
            time: group[0].0,
            risk,
            events: d,
            censored: group.len() - d,
            survival: s,
            se,
            lower,
            upper,
        });
        risk -= group.len();
    }
    out
}

pub fn train(time: &[f64], event: &[f64]) -> KmResult {
    let mut r = KmResult {
        times: vec![],
        survival: vec![],
        n: time.len(),
        events: 0,
    };
    for row in curve(time, event) {
        if row.events > 0 {
            r.events += row.events;
            r.times.push(row.time);
            r.survival.push(row.survival);
        }
    }
    r
}

/// Median survival time: first t with S(t) <= 0.5 (NaN if never reached).
pub fn median_survival(r: &KmResult) -> Option<f64> {
    for (i, &t) in r.times.iter().enumerate() {
        if r.survival[i] <= 0.5 {
            return Some(t);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_censoring_product_limit() {
        // 3 patients, all die at t=1,2,3
        let time = vec![1.0, 2.0, 3.0];
        let event = vec![1.0, 1.0, 1.0];
        let r = train(&time, &event);
        assert_eq!(r.times, vec![1.0, 2.0, 3.0]);
        // S(1)=2/3, S(2)=1/3, S(3)=0
        assert!((r.survival[0] - 2.0 / 3.0).abs() < 1e-12);
        assert!((r.survival[1] - 1.0 / 3.0).abs() < 1e-12);
        assert!(r.survival[2].abs() < 1e-12);
        assert_eq!(median_survival(&r), Some(2.0));
    }

    #[test]
    fn censoring_removes_from_risk_set_after_its_time() {
        // t=1 dies, t=2 censored (leaves the risk set at t=2), t=3 dies
        let time = vec![1.0, 2.0, 3.0];
        let event = vec![1.0, 0.0, 1.0];
        let r = train(&time, &event);
        // t=1: risk=3, d=1 → 2/3. t=3: risk = {t=3} only (t=2 censored left),
        // d=1 → S(3) = (2/3)·(1−1/1) = 0
        assert_eq!(r.times, vec![1.0, 3.0]);
        assert!((r.survival[0] - 2.0 / 3.0).abs() < 1e-12);
        assert!(r.survival[1].abs() < 1e-12);
    }

    #[test]
    fn median_absent_when_curve_stays_above_half() {
        // 1 event among 5 → S(1)=0.8, never crosses 0.5
        let time = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let event = vec![1.0, 0.0, 0.0, 0.0, 0.0];
        let r = train(&time, &event);
        assert!((r.survival[0] - 0.8).abs() < 1e-12);
        assert!(median_survival(&r).is_none());
    }

    #[test]
    fn all_censored_no_event_times() {
        let time = vec![1.0, 2.0, 5.0];
        let event = vec![0.0, 0.0, 0.0];
        let r = train(&time, &event);
        assert!(r.times.is_empty());
        assert_eq!(r.events, 0);
    }
}
