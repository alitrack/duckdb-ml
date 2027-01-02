//! Classical OLS inference on raw units. No registry or saved-model mutations.
use super::{
    design::{center, ols_design, Design},
    unified::Fit,
    Res,
};
use crate::train::iv::t_two_sided;
use serde_json::{json, Value};
use statrs::{
    distribution::{ContinuousCDF, StudentsT},
    function::beta::beta_reg,
};

pub(in crate::portable) fn ols_summary(json: &str, _: &str) -> Res<String> {
    Ok(fit_ols(json)?.report.to_string())
}

pub(super) fn fit_ols(json: &str) -> Res<Fit> {
    Ok(solve(json, false)?.0)
}

pub(super) fn solve(
    json: &str,
    detailed: bool,
) -> Res<(Fit, Option<super::diagnostics::Geometry>)> {
    let (design, options) = ols_design(json)?;
    let width = options.width;
    let Design {
        gvif_blocks,
        columns,
        rules,
        missing,
        terms: names,
        mut y,
        x,
        means,
        scales,
    } = design;
    let (n, p) = x.shape();
    let df = n - p - 1;
    let y_mean = center(&mut y)?;
    let total = y.norm_squared();
    // Thin SVD of centered unit-norm predictors. Reject unstable fits rather
    // than dropping terms or interpreting a minimum-norm solution as full rank.
    let svd = nalgebra::linalg::SVD::try_new(x.clone(), true, true, 5. * f64::EPSILON, 10000)
        .ok_or("OLS SVD did not converge")?;
    let s = &svd.singular_values;
    let condition = s.max() / s.min();
    if !condition.is_finite() || condition >= 1e8 {
        return Err("rank deficient or ill-conditioned design".into());
    }
    let b = svd.solve(&y, 0.)?;
    let fitted = &x * &b;
    let residual = &y - &fitted;
    let rss = residual.norm_squared();
    if !rss.is_normal() || rss / total <= 1e-24 {
        return Err("perfect or numerically perfect fit".into());
    }
    let sigma = (rss / df as f64).sqrt();
    let f = (fitted.norm_squared() / p as f64) / (rss / df as f64);
    // Direct upper tail avoids losing small probabilities to 1 - cdf.
    if !f.is_finite() {
        return Err("non-finite F statistic".into());
    }
    let fp = beta_reg(
        df as f64 / 2.,
        p as f64 / 2.,
        1. / (1. + f * p as f64 / df as f64),
    );
    let critical = StudentsT::new(0., 1., df as f64)?.inverse_cdf(0.975);
    let slopes = b.component_div(&scales);
    let intercept = y_mean - means.dot(&slopes);
    // Rows of V diag(1/s) give covariance factors on the normalized scale.
    let mut factors = svd.v_t.ok_or("missing right singular vectors")?.transpose();
    for j in 0..p {
        factors.column_mut(j).unscale_mut(s[j]);
    }
    let shift = factors.transpose() * means.component_div(&scales);
    let mut terms = Vec::new();
    let mut term = |name: Value, estimate: f64, se: f64, vif: Option<f64>| -> Res<()> {
        let t = estimate / se;
        let prob = t_two_sided(t, df);
        let low = estimate - critical * se;
        let high = estimate + critical * se;
        if se <= 0.
            || ![estimate, se, t, prob, low, high]
                .iter()
                .all(|v| v.is_finite())
            || !(0.0..=1.).contains(&prob)
        {
            return Err("invalid coefficient inference".into());
        }
        terms.push(json!({
            "term": name,
            "estimate": estimate,
            "std_error": se,
            "t_statistic": t,
            "p_value": prob,
            "conf_low": low,
            "conf_high": high,
            "vif": vif
        }));
        Ok(())
    };
    term(
        json!([]),
        intercept,
        sigma * (1. / n as f64 + shift.norm_squared()).sqrt(),
        None,
    )?;
    for j in 0..p {
        let vif = factors.row(j).norm_squared();
        term(
            serde_json::from_str(&names[j])?,
            slopes[j],
            sigma * vif.sqrt() / scales[j],
            Some(vif.max(1.0)),
        )?;
    }
    let fitted_values = fitted.add_scalar(y_mean);
    let adjusted = 1. - (rss / total) * ((n - 1) as f64 / df as f64);
    if !adjusted.is_finite()
        || !(0.0..=1.).contains(&fp)
        || !fitted_values.iter().all(|v| v.is_finite())
    {
        return Err("invalid OLS diagnostics".into());
    }
    let mut report = json!({
        "n": n,
        "df_model": p,
        "df_residual": df,
        "confidence": 0.95,
        "coefficients": terms,
        "r_squared": 1.-rss/total,
        "adj_r_squared": adjusted,
        "sigma": sigma,
        "f_statistic": f,
        "f_p_value": fp,
        "condition_number": condition,
        "fitted": fitted_values.as_slice(),
        "residuals": residual.as_slice(),
        "columns": columns,
        "rules": rules,
        "missing_cells": missing
    });
    if let Some(ids) = options.anova {
        // QR in input order partitions the fitted SS. For each adjusted test
        // whiten the block with its own covariance factor, as for f_last.
        let mut effects = y.clone();
        x.qr().q_tr_mul(&mut effects);
        let mut tests = Vec::new();
        let mut start = 0;
        while start < p {
            let k = ids[start..]
                .iter()
                .take_while(|&&id| id == ids[start])
                .count();
            let r = factors.rows(start, k).transpose().qr().r();
            let partial = r
                .transpose()
                .solve_lower_triangular(&b.rows(start, k))
                .ok_or("singular ANOVA block")?
                .norm_squared();
            for (kind, ss) in [
                ("I", effects.rows(start, k).norm_squared()),
                ("III", partial),
            ] {
                let statistic = (ss / k as f64) / (rss / df as f64);
                if !statistic.is_finite() {
                    return Err("invalid ANOVA statistic".into());
                }
                let prob = beta_reg(df as f64 / 2., k as f64 / 2., 1. / (1. + ss / rss));
                let eta = ss / (ss + rss);
                if !(0.0..=1.).contains(&prob) || !eta.is_finite() {
                    return Err("invalid ANOVA inference".into());
                }
                tests.push(json!({"block_id":ids[start],"ss_type":kind,"df":k,"ss":ss,"f_statistic":statistic,"p_value":prob,"partial_eta_squared":eta}));
            }
            start += k;
        }
        report["anova"] = json!(tests);
        report["residual_ss"] = json!(rss);
    }
    if let Some(ids) = gvif_blocks {
        report["gvif"] = super::gvif::compute(&ids, factors.transpose())?;
    }
    if let Some(k) = width {
        // For the last k normalized coefficients, Cov(b_tail)/sigma² = A Aᵀ
        // where A contains the last k rows of V diag(1/s). Thin QR of Aᵀ
        // yields RᵀR without forming a potentially ill-conditioned inverse.
        let keep = p.checked_sub(k).ok_or("invalid OLS block")?;
        let statistic = if keep == 0 {
            f
        } else {
            let r = factors.rows(keep, k).transpose().qr().r();
            let whitened = r
                .transpose()
                .solve_lower_triangular(&b.rows(keep, k))
                .ok_or("singular OLS block")?;
            (whitened.norm_squared() / k as f64) / (rss / df as f64)
        };
        let prob = beta_reg(
            df as f64 / 2.,
            k as f64 / 2.,
            1. / (1. + statistic * k as f64 / df as f64),
        );
        if !statistic.is_finite() || !(0.0..=1.).contains(&prob) || !critical.is_finite() {
            return Err("invalid OLS block inference".into());
        }
        report["f_test"] = json!({"df1":k,"df2":df,"statistic":statistic,"p":prob});
        report["critical_95"] = json!(critical);
    }
    let geometry = if detailed {
        // Reject offsets that would lose the training center when serialized.
        if means
            .iter()
            .zip(scales.iter())
            .any(|(m, s)| m.abs() * f64::EPSILON > 1e-8 * s)
        {
            return Err("unstable interval centering; recenter predictors first".into());
        }
        let u = svd.u.ok_or("missing left singular vectors")?;
        report["diagnostics"] =
            super::diagnostics::influence(&u, &factors, &means, &scales, &residual, sigma)?;
        Some(super::diagnostics::Geometry {
            n,
            sigma,
            means: means.as_slice().to_vec(),
            scales: scales.as_slice().to_vec(),
            factors: factors.as_slice().to_vec(),
        })
    } else {
        None
    };
    Ok((
        Fit {
            report,
            columns,
            rules,
            terms: names,
            intercept,
            slopes: slopes.as_slice().to_vec(),
        },
        geometry,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn simple_fit() -> Res<()> {
        let report: Value = serde_json::from_str(&ols_summary(
            r#"{"columns":["x"],"rows":[[1],[2],[3],[4],[5]],"target":[2,5,5,8,11]}"#,
            "",
        )?)?;
        let x = &report["coefficients"][1];
        for (field, want) in [
            ("estimate", 2.1),
            ("std_error", 0.3),
            ("t_statistic", 7.),
            ("p_value", 0.005986255697707055),
            ("vif", 1.),
        ] {
            assert!((x[field].as_f64().unwrap() - want).abs() < 1e-11)
        }
        assert!((report["f_statistic"].as_f64().unwrap() - 49.).abs() < 1e-10);
        Ok(())
    }
    #[test]
    fn trailing_f() -> Res<()> {
        let mut req = json!({"columns":["x","z"],"rows":[[1,1],[2,2],[3,0],[4,1],[5,2],[6,0],[7,1],[8,2]],"target":[2,4,3,7,6,7,9,12]});
        let baseline = fit_ols(&req.to_string())?.report;
        assert!(baseline.get("f_test").is_none());
        req["f_last"] = json!(1);
        let a = fit_ols(&req.to_string())?.report;
        assert_eq!(a["coefficients"], baseline["coefficients"]);
        // R anova(lm(y~x),lm(y~x+z))
        for (field, expected) in [("statistic", 2.78829604130809), ("p", 0.155823271692686)] {
            assert!((a["f_test"][field].as_f64().unwrap() - expected).abs() < 1e-10);
        }
        assert!((a["critical_95"].as_f64().unwrap() - 2.570581835636314).abs() < 1e-10);
        req["f_last"] = json!(2);
        let all = fit_ols(&req.to_string())?.report;
        assert_eq!(all["f_test"]["p"], baseline["f_p_value"]);
        for bad in [json!(null), json!(0), json!(1.5), json!(3)] {
            req["f_last"] = bad;
            assert!(fit_ols(&req.to_string()).is_err());
        }
        Ok(())
    }
    #[test]
    fn anova_blocks_are_opt_in() -> Res<()> {
        let mut req = json!({"columns":["x","z"],"rows":[[0,0],[0,1],[1,0],[1,1],[2,1]],"target":[0,1,2,4,3],"f_last":1});
        assert!(fit_ols(&req.to_string())?.report.get("anova").is_none());
        for bad in [json!(null), json!([1]), json!([1, 3]), json!([1, 1])] {
            req["anova_blocks"] = bad;
            assert!(fit_ols(&req.to_string()).is_err());
        }
        req["anova_blocks"] = json!([1, 2]);
        let report = fit_ols(&req.to_string())?.report;
        assert_eq!(report["anova"][3]["ss_type"], "III");
        assert!(
            (report["anova"][3]["f_statistic"].as_f64().unwrap()
                - report["f_test"]["statistic"].as_f64().unwrap())
            .abs()
                < 1e-10
        );
        Ok(())
    }
    #[test]
    fn reject_singular() {
        let j = json!({"columns":["x","z"],"rows":[[1,3],[2,5],[3,7],[4,9]],"target":[1,3,2,4]});
        assert!(ols_summary(&j.to_string(), "")
            .unwrap_err()
            .to_string()
            .contains("rank deficient"));
    }
}
#[test]
fn validates_blocks_and_excludes_intercept() {
    let mut req =
        json!({"columns":["a","b"],"rows":[[0,0],[0,1],[1,0],[1,1],[2,1]],"target":[0,1,2,4,3]});
    let fit = |v: &Value| fit_ols(&v.to_string()).map(|f| f.report);
    assert!(fit(&req).unwrap().get("gvif").is_none());
    for bad in [
        json!([]),
        json!([1]),
        json!([1, 1]),
        json!([1, 3]),
        json!([0, 1]),
        json!([1, 2, 3]),
        Value::Null,
    ] {
        req["gvif_blocks"] = bad;
        assert!(fit(&req).is_err());
    }
    req["gvif_blocks"] = json!([1, 2]);
    let r = fit(&req).unwrap();
    for j in 0..2 {
        assert!(
            (r["gvif"][j]["gvif"].as_f64().unwrap()
                - r["coefficients"][j + 1]["vif"].as_f64().unwrap())
            .abs()
                < 1e-10
        );
    }
}
