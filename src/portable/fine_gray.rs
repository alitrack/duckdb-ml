//! Unpenalized Fine–Gray regression with estimated censoring weights.
use super::Res;
use serde::Deserialize;
use serde_json::json;
use so_linalg::Mat;
use so_survival::{FineGrayConfig, FineGrayModel};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    time: Vec<f64>,
    event: Vec<i32>,
    target: i32,
    x: Vec<Vec<f64>>,
}

pub(super) fn fine_gray(s: &str, _: &str) -> Res<String> {
    if !s.trim_start().starts_with('{') {
        return Err("expected Fine-Gray object".into());
    }
    let Input {
        time,
        event,
        target,
        x,
    } = serde_json::from_str(s)?;
    let n = time.len();
    let p = x.first().map_or(0, Vec::len);
    if n != x.len()
        || n != event.len()
        || p >= n
        || !(1..=256).contains(&p)
        || x.iter()
            .any(|r| r.len() != p || r.iter().any(|v| !v.is_finite()))
    {
        return Err(
            "Fine-Gray: expected aligned rows and 1..256 finite predictors fewer than rows".into(),
        );
    }
    if target <= 0
        || !event.contains(&target)
        || event.iter().any(|v| *v < 0)
        || time.iter().any(|t| !t.is_finite() || *t <= 0.)
    {
        return Err(
            "Fine-Gray: expected positive times, nonnegative codes and observed target".into(),
        );
    }
    let codes: Vec<_> = event.into_iter().map(|v| v as usize).collect();
    let design = Mat::from_fn(n, p, |i, j| x[i][j]);
    let cfg = FineGrayConfig {
        tol: 1e-11,
        ..Default::default()
    };
    let fit = FineGrayModel::fit(design.as_ref(), &time, &codes, target as usize, &cfg)
        .map_err(|e| format!("Fine-Gray: {e}"))?;
    if !fit.converged {
        return Err("Fine-Gray: failed to converge".into());
    }
    let ll = fit.log_partial_likelihood;
    let lr = 2. * (ll - fit.null_log_partial_likelihood);
    if !ll.is_finite() || !lr.is_finite() || lr < -1e-9 {
        return Err("Fine-Gray: invalid likelihood".into());
    }
    let errors = crr_se(&fit, &time, &codes, &x)?;
    use statrs::distribution::{ContinuousCDF, Normal};
    let normal = Normal::new(0., 1.)?;
    let mut terms = Vec::with_capacity(p);
    for (j, &se) in errors.iter().enumerate() {
        let beta = fit.coefficients[j];

        let z = beta / se;
        let pv = 2. * normal.sf(z.abs());
        let shr = fit.subdistribution_hazard_ratios[j];
        let lower = (beta - 1.959963984540054 * se).exp();
        let upper = (beta + 1.959963984540054 * se).exp();
        let inv = (-beta).exp();
        if [beta, se, z, pv, shr, lower, upper, inv]
            .iter()
            .any(|v| !v.is_finite())
            || se <= 0.
            || lower <= 0.
            || !(0.0..=1.0).contains(&pv)
        {
            return Err("Fine-Gray: unstable inference".into());
        }
        terms.push(json!({"idx":j+1,"beta":beta,"shr":shr,"se":se,"z":z,"p_value":pv,"lower95":lower,"upper95":upper,"inverse_shr":inv}));
    }
    let h = &fit.centered_baseline_subhazard;
    if h.is_empty()
        || h.len() != fit.baseline_times.len()
        || h.iter().any(|v| !v.is_finite() || *v <= 0.)
        || h.windows(2).any(|w| w[1] < w[0])
        || fit.x_mean.iter().any(|v| !v.is_finite())
    {
        return Err("Fine-Gray: invalid centered baseline".into());
    }
    Ok(json!({"center":fit.x_mean,"baseline_times":fit.baseline_times,"centered_subhazard":h,
        "followup":time.iter().copied().fold(0.,f64::max),"n":n,"target":target,"events":fit.n_target_events,"competing":fit.n_competing_events,"censored":fit.n_censored,"loglik":ll,"lr":lr.max(0.),"df":p,"terms":terms}).to_string())
}
// cmprsk 2.2-11 uses the positive prior-competitor contrast for the
// censoring martingale. so-survival 0.8.1 uses its negative. Keep the
// library optimizer and inverse information, reconstruct subject influences.
fn crr_se(f: &so_survival::FineGrayFit, t: &[f64], e: &[usize], x: &[Vec<f64>]) -> Res<Vec<f64>> {
    use nalgebra::DVector;
    let n = t.len();
    let p = f.coefficients.len();
    let cause = f.target_cause;
    let mut order: Vec<_> = (0..n).collect();
    order.sort_by(|&i, &j| t[i].total_cmp(&t[j]));
    let groups: Vec<_> = order.chunk_by(|&i, &j| t[i] == t[j]).collect();
    // Homogeneous coordinates store a first moment and its mass together.
    let features = |i: usize| {
        DVector::from_fn(
            p + 1,
            |j, _| if j == p { 1. } else { x[i][j] - f.x_mean[j] },
        )
    };
    let weight: Vec<_> = (0..n)
        .map(|i| {
            features(i)
                .iter()
                .zip(&f.coefficients)
                .map(|(v, b)| v * b)
                .sum::<f64>()
                .exp()
        })
        .collect();
    let competing = |i: usize| e[i] != 0 && e[i] != cause;
    let zero = || DVector::<f64>::zeros(p + 1);
    let mut prior = zero();
    let mut left = 1.;
    let mut y = n;
    let mut history = Vec::with_capacity(groups.len());
    for &block in &groups {
        let lost = block.iter().filter(|&&i| e[i] == 0).count();
        history.push((prior.clone(), left, y as f64, lost as f64));
        for &i in block {
            if competing(i) {
                prior.axpy(weight[i] / left, &features(i), 1.);
            }
        }
        left *= (y - lost) as f64 / y as f64;
        y -= block.len();
    }
    // Reverse sweep: risk moments, hazard increments, and future weighted
    // increments from earlier competitors. At u, q uses target times >= u.
    let mut ordinary = zero();
    let mut future = zero();
    let mut steps = Vec::with_capacity(groups.len());
    let contrast = |v: &DVector<f64>, m: &DVector<f64>| v * m[p] - m * v[p];
    for (&block, (past, g, _, _)) in groups.iter().zip(&history).rev() {
        for &i in block {
            ordinary.axpy(weight[i], &features(i), 1.);
        }
        let d = block.iter().filter(|&&i| e[i] == cause).count() as f64;
        let mut mean = zero();
        let mut inc = zero();
        if d > 0. {
            let risk = &ordinary + past * *g;
            let mass = risk[p];
            if !mass.is_finite() || mass <= 0. {
                return Err("Fine-Gray: invalid risk mass".into());
            }
            mean = risk / mass;
            inc = &mean * (d / mass);
        }
        let later = future.clone();
        future.axpy(*g, &inc, 1.);
        let q = contrast(past, &future);
        steps.push((mean, inc, later, q));
    }
    // Compute the diagonal of the sandwich as sums of squared projected influences.
    let mut integrated = zero();
    let mut adjust = zero();
    let mut variance = vec![0.; p];
    for ((block, (_, g, risk, lost)), (mean, inc, later, q)) in
        groups.into_iter().zip(history).zip(steps.into_iter().rev())
    {
        integrated += inc;
        adjust.axpy(-lost / (risk * risk), &q, 1.);
        for &i in block {
            let row = features(i);
            let mut influence = &adjust - contrast(&row, &integrated) * weight[i];
            if e[i] == cause {
                influence += &row - &mean;
            } else if competing(i) {
                influence -= contrast(&row, &later) * (weight[i] / g);
            } else {
                influence += &q / risk;
            }
            for (j, v) in variance.iter_mut().enumerate() {
                let projected = (0..p)
                    .map(|k| f.naive_vcov[(j, k)] * influence[k])
                    .sum::<f64>();
                *v += projected * projected;
            }
        }
    }
    Ok(variance.into_iter().map(f64::sqrt).collect())
}
#[cfg(test)]
mod tests {
    use super::*;
    const INPUT: &str = r#"{"time":[1,1,1,2,2,2,3,3,4,4,5,6],"event":[1,0,3,3,1,0,1,3,0,1,3,1],"target":1,"x":[[0,1],[1,2],[0,-1],[1,0],[1,-1],[1,1],[0,0],[0,1],[1,0],[1,2],[0,0],[0,-1]]}"#;
    #[test]
    fn crr_censoring_correction() {
        let result = fine_gray(INPUT, "").unwrap();
        let v: serde_json::Value = serde_json::from_str(&result).unwrap();
        for (term, expected) in v["terms"]
            .as_array()
            .unwrap()
            .iter()
            .zip([1.10022296680968, 0.5036301475364766])
        {
            assert!((term["se"].as_f64().unwrap() - expected).abs() < 1e-10);
        }
        assert_eq!(v["baseline_times"], json!([1., 2., 3., 4., 6.]));
        assert_eq!(v["followup"], 6.);
        let offset: f64 = (0..2)
            .map(|j| v["center"][j].as_f64().unwrap() * v["terms"][j]["beta"].as_f64().unwrap())
            .sum();
        let h = v["centered_subhazard"][4].as_f64().unwrap() * (-offset).exp();
        assert!((h - 0.7187018278306694).abs() < 1e-10);
        assert_eq!(v["events"], 5);
        assert_eq!(v["censored"], 3);
        assert_eq!(v["competing"], 4);
    }
    #[test]
    fn rejects_invalid_design_or_outcome() {
        for (key, value) in [
            ("time", json!(vec![0; 12])),
            ("target", json!(9)),
            ("event", json!([1])),
            ("x", json!(vec![vec![0.]; 12])),
        ] {
            let mut d: serde_json::Value = serde_json::from_str(INPUT).unwrap();
            d[key] = value;
            assert!(fine_gray(&d.to_string(), "").is_err());
        }
    }
}
