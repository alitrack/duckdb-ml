//! Unpenalized binary logistic inference. Separate from the predictive trainer.
use super::{
    design::{logit_design, Design},
    unified::Fit,
    Res,
};
use crate::train::iv::{chi2_sf, normal_p_two_sided};
use nalgebra::{linalg::SVD, DMatrix, DVector};
use serde_json::{json, Value};
use statrs::distribution::{ContinuousCDF, Normal};

const UNSTABLE: &str = "possible separation or unstable logistic fit";

// Avoid spurious line-search failures when many small terms accumulate.
fn compensated(values: impl Iterator<Item = f64>) -> f64 {
    let mut sum = 0.;
    let mut error = 0.;
    for value in values {
        let add = value - error;
        let next = sum + add;
        error = (next - sum) - add;
        sum = next;
    }
    sum
}

fn loss(y: &DVector<f64>, eta: &DVector<f64>) -> f64 {
    compensated(y.iter().zip(eta).map(|(&v, &z)| {
        let margin = if v == 1. { -z } else { z };
        margin.max(0.) + (-margin.abs()).exp().ln_1p()
    }))
}

// A strictly signed vector in the null space of X' rules out a nonzero
// separating direction for a full-rank X. Project the score residuals, then
// require a numerical margin. Conservative rejection is intentional.
fn check_overlap(x: &DMatrix<f64>, r: &DVector<f64>) -> Res<()> {
    let q = x.clone().qr().q();
    let witness = r - &q * (q.transpose() * r);
    let tol = 128. * f64::EPSILON * (x.nrows() as f64).sqrt() * r.norm().max(1.);
    if witness
        .iter()
        .zip(r)
        .any(|(&w, &v)| !w.is_finite() || w.abs() <= tol || w.signum() != v.signum())
        || (x.transpose() * witness).amax() > tol
    {
        return Err(UNSTABLE.into());
    }
    Ok(())
}

fn summarize(d: Design, limit: usize, cov: bool) -> Res<Fit> {
    let Design {
        gvif_blocks,
        columns,
        rules,
        missing,
        terms,
        y,
        x,
        means,
        scales,
    } = d;
    let (n, p) = x.shape();
    let k = p + 1;
    if y.iter().any(|&v| v != 0. && v != 1.)
        || !y.as_slice().contains(&0.)
        || !y.as_slice().contains(&1.)
    {
        return Err("target requires both numeric 0 and 1 only".into());
    }
    let root = (n as f64).sqrt();
    let x = x.insert_column(0, root.recip());
    let events = y.sum();
    let mut b = DVector::zeros(k);
    b[0] = root * (events / (n as f64 - events)).ln();
    let mut eta = &x * &b;
    let null_loss = loss(&y, &eta);
    let mut current = null_loss;
    for iteration in 1..=limit {
        let mut weighted = x.clone();
        let mut residual = DVector::zeros(n);
        for i in 0..n {
            let z = eta[i];
            let a = (-z.abs()).exp();
            let small = a / (1. + a);
            let large = 1. / (1. + a);
            residual[i] = if y[i] == 1. {
                if z >= 0. {
                    small
                } else {
                    large
                }
            } else if z >= 0. {
                -large
            } else {
                -small
            };
            weighted.row_mut(i).scale_mut(a.sqrt() / (1. + a));
        }
        // V diag(1/s) factors the inverse observed information in scaled units.
        let svd = SVD::try_new(weighted, false, true, 5. * f64::EPSILON, 10000).ok_or(UNSTABLE)?;
        let s = svd.singular_values;
        let condition = s.max() / s.min();
        if !condition.is_finite() || condition >= 1e8 {
            return Err("rank deficient design or possible separation".into());
        }
        let mut factors = svd.v_t.ok_or(UNSTABLE)?.transpose();
        for j in 0..k {
            factors.column_mut(j).unscale_mut(s[j]);
        }
        let score = DVector::from_iterator(
            k,
            x.column_iter()
                .map(|col| compensated(col.iter().zip(&residual).map(|(a, b)| a * b))),
        );
        let step = &factors * (factors.transpose() * &score);
        if !step.iter().all(|v| v.is_finite()) {
            return Err(UNSTABLE.into());
        }
        // Require a small undamped Newton step, not just a flat likelihood.
        if step.amax() <= 1e-12 * root && score.amax() <= 1e-12 * root {
            check_overlap(&x, &residual)?;
            // Work before the change of units. Diagonal scaling cancels in GVIF.
            let inflation = gvif_blocks
                .as_ref()
                .map(|ids| super::gvif::compute(ids, factors.rows(1, p).transpose()))
                .transpose()?;
            // Apply the same change of units to beta and its covariance factor.
            let mut beta = b.component_div(&scales.clone().insert_row(0, root));
            let shift = means.dot(&beta.rows(1, p));
            beta[0] -= shift;
            factors.row_mut(0).unscale_mut(root);
            for j in 1..k {
                factors.row_mut(j).unscale_mut(scales[j - 1]);
                for col in 0..k {
                    factors[(0, col)] -= means[j - 1] * factors[(j, col)];
                }
            }
            let critical = Normal::new(0., 1.)?.inverse_cdf(0.975);
            let mut coefficients = Vec::with_capacity(k);
            for j in 0..k {
                let term: Value = if j == 0 {
                    json!([])
                } else {
                    serde_json::from_str(&terms[j - 1])?
                };
                let estimate = beta[j];
                let se = factors.row(j).norm();
                let z = estimate / se;
                let low = estimate - critical * se;
                let high = estimate + critical * se;
                let prob = normal_p_two_sided(z);
                if !se.is_normal()
                    || !z.powi(2).is_finite()
                    || !(0.0..=1.).contains(&prob)
                    || !low.exp().is_normal()
                    || !high.exp().is_finite()
                {
                    return Err("Wald or odds interval out of range".into());
                }
                coefficients.push(json!({
                    "term": term, "estimate": estimate, "std_error": se, "z_statistic": z,
                    "wald_chi2": z*z, "p_value": prob, "conf_low": low, "conf_high": high,
                    "odds_ratio": estimate.exp(), "or_low": low.exp(), "or_high": high.exp()
                }));
            }
            let lr = 2. * (null_loss - current).max(0.);
            let lr_p = chi2_sf(lr, p);
            if !(0.0..=1.).contains(&lr_p) {
                return Err("invalid likelihood ratio test".into());
            }
            let fitted = eta.map(|v| 1. / (1. + (-v).exp()));
            let mut report = json!({
                "n": n, "events": events as usize, "df_model": p, "df_residual": n-k,
                "coefficients": coefficients, "confidence": 0.95, "iterations": iteration, "converged": true,
                "log_likelihood": -current, "null_log_likelihood": -null_loss,
                "deviance": 2.*current, "null_deviance": 2.*null_loss,
                "aic": 2.*(current+k as f64), "bic": 2.*current+(n as f64).ln()*k as f64,
                "mcfadden_r_squared": lr/(2.*null_loss), "lr_chi2": lr, "lr_p_value": lr_p,
                "fitted": fitted.as_slice(), "columns": columns, "rules": rules, "missing_cells": missing
            });
            if let Some(v) = inflation {
                report["gvif"] = v;
            }
            if cov {
                let slopes = factors.rows(1, p);
                let v = slopes * slopes.transpose();
                if !v.iter().all(|a| a.is_finite()) {
                    return Err(UNSTABLE.into());
                }
                report["slope_cov"] = json!(v.as_slice());
            }
            return Ok(Fit {
                report,
                columns,
                rules,
                terms,
                intercept: beta[0],
                slopes: beta.as_slice()[1..].to_vec(),
            });
        }
        let mut fraction: f64 = 1.;
        loop {
            let candidate = &b + fraction * &step;
            let next_eta = &x * &candidate;
            let next = loss(&y, &next_eta);
            if next.is_finite() && next <= current + 8. * f64::EPSILON * current {
                b = candidate;
                eta = next_eta;
                current = next;
                break;
            }
            fraction *= 0.5;
            if fraction < 1e-10 {
                return Err(UNSTABLE.into());
            }
        }
    }
    Err("logistic fit did not converge within iteration limit; possible separation".into())
}

pub(in crate::portable) fn logit_summary(json: &str, _: &str) -> Res<String> {
    Ok(fit_logit(json)?.report.to_string())
}

pub(super) fn fit_logit(json: &str) -> Res<Fit> {
    let (d, width, cov) = logit_design(json)?;
    let Some(k) = width else {
        return summarize(d, 80, cov);
    };
    let keep = d.x.ncols().checked_sub(k).ok_or("invalid block")?;
    // Slice the validated, normalized design so both fits use identical rows.
    let reduced = if keep == 0 {
        None
    } else {
        let prefix = Design {
            gvif_blocks: None,
            columns: d.columns[..keep].to_vec(),
            rules: Vec::new(), // no reduced artifact is exported
            missing: 0,        // private reduced report is discarded
            terms: d.terms[..keep].to_vec(),
            y: d.y.clone(),
            x: d.x.columns(0, keep).into_owned(),
            means: d.means.rows(0, keep).into_owned(),
            scales: d.scales.rows(0, keep).into_owned(),
        };
        Some(
            summarize(prefix, 80, false)?.report["log_likelihood"]
                .as_f64()
                .ok_or(UNSTABLE)?,
        )
    };
    let mut fit = summarize(d, 80, cov)?;
    let base = reduced.unwrap_or(fit.report["null_log_likelihood"].as_f64().ok_or(UNSTABLE)?);
    let delta = 2. * (fit.report["log_likelihood"].as_f64().ok_or(UNSTABLE)? - base);
    if !delta.is_finite() || delta < -1e-10 * (1. + base.abs()) {
        return Err(UNSTABLE.into());
    }
    let chisq = delta.max(0.);
    let p = chi2_sf(chisq, k);
    if !(0.0..=1.).contains(&p) {
        return Err(UNSTABLE.into());
    }
    fit.report["lr_test"] = json!({"df":k,"reduced_loglik":base,"chisq":chisq,"p":p});
    Ok(fit)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn block() -> Res<()> {
        let mut req = json!({"columns":["a","b"],"rows":[[0,0],[0,0],[1,0],[1,0],[0,1],[0,1],[1,1],[1,1]],"target":[0,1,0,1,1,1,0,0]});
        let original = fit_logit(&req.to_string())?.report;
        assert!(original.get("lr_test").is_none());
        assert!(original.get("slope_cov").is_none());
        req["slope_cov"] = json!(true);
        req["lr_last"] = json!(1);
        let r = fit_logit(&req.to_string())?.report;
        assert_eq!(r["coefficients"], original["coefficients"]);
        let v = r["slope_cov"].as_array().unwrap();
        assert_eq!(v.len(), 4);
        assert_eq!(v[1], v[2]);
        for j in 0..2 {
            assert!(
                (v[3 * j].as_f64().unwrap()
                    - r["coefficients"][j + 1]["std_error"]
                        .as_f64()
                        .unwrap()
                        .powi(2))
                .abs()
                    < 1e-10
            );
        }
        assert!((r["lr_test"]["reduced_loglik"].as_f64().unwrap() + 4.49868115695).abs() < 1e-8);
        req["lr_last"] = json!(2);
        let r = fit_logit(&req.to_string())?.report;
        assert_eq!(r["lr_test"]["p"], original["lr_p_value"]);
        for bad in [json!(0), json!(3), json!(null), json!(1.5)] {
            req["lr_last"] = bad;
            assert!(fit_logit(&req.to_string()).is_err());
        }
        Ok(())
    }
    #[test]
    fn odds_and_limit() -> Res<()> {
        let raw = r#"{"columns":["x"],"rows":[[0],[0],[0],[0],[1],[1],[1],[1]],"target":[0,0,0,1,0,1,1,1]}"#;
        assert!(summarize(logit_design(raw)?.0, 1, false)
            .err()
            .expect("one iteration must fail")
            .to_string()
            .contains("iteration limit"));
        let report: Value = serde_json::from_str(&logit_summary(raw, "")?)?;
        assert!((report["coefficients"][1]["odds_ratio"].as_f64().unwrap() - 9.).abs() < 1e-7);
        Ok(())
    }
    #[test]
    fn separation() {
        for x in [vec![-2, -1, 1, 2], vec![-2, 0, 0, 2]] {
            let raw = json!({"columns":["x"],"rows":x.into_iter().map(|i|vec![i]).collect::<Vec<_>>(),"target":[0,0,1,1]});
            assert!(logit_summary(&raw.to_string(), "")
                .unwrap_err()
                .to_string()
                .contains("separation"));
        }
    }
}
