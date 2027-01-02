//! Log-link inference for independent counts with equal exposure.
use super::{
    design::{count_design, information_factor},
    Res,
};
use nalgebra::{DMatrix, DVector};
use serde_json::json;
use statrs::distribution::{ChiSquared, ContinuousCDF, FisherSnedecor, Normal, StudentsT};
const BAD: &str = "unstable count fit or no finite maximum";
struct Fit {
    beta: DVector<f64>,
    factor: DMatrix<f64>,
    dev: f64,
    pearson: f64,
}
fn deviance(y: &DVector<f64>, mu: &DVector<f64>) -> f64 {
    2. * y
        .iter()
        .zip(mu)
        .map(|(&a, &m)| {
            if !m.is_normal() {
                return f64::INFINITY;
            }
            if a == 0. {
                return m;
            }
            let u = (m - a) / a;
            if u.abs() < 0.5 {
                a * (u - u.ln_1p())
            } else {
                a * (a / m).ln() + m - a
            }
        })
        .sum::<f64>()
}
fn fit(x: &DMatrix<f64>, y: &DVector<f64>) -> Res<Fit> {
    let mut beta = DVector::zeros(x.ncols());
    beta[0] = y.mean().ln() * (x.nrows() as f64).sqrt();
    let mut mu = DVector::from_element(x.nrows(), y.mean());
    let mut dev = deviance(y, &mu);
    for _ in 0..100 {
        let mut weighted = x.clone();
        for (i, mut row) in weighted.row_iter_mut().enumerate() {
            row.scale_mut(mu[i].sqrt())
        }
        let factor = information_factor(weighted, BAD)?;
        let step = &factor * (factor.transpose() * (x.transpose() * (y - &mu)));
        let change = (x * &step).amax();
        if !change.is_finite() {
            return Err(BAD.into());
        }
        // Small deviance changes alone can indicate diverging coefficients at a boundary.
        if change < 1e-10 {
            let pearson = y
                .iter()
                .zip(&mu)
                .map(|(a, m)| (a - m).powi(2) / m)
                .sum::<f64>();
            if !pearson.is_finite() || !dev.is_finite() {
                return Err(BAD.into());
            }
            return Ok(Fit {
                beta,
                factor,
                dev,
                pearson,
            });
        }
        let mut scale = 1.;
        loop {
            let next = &beta + scale * &step;
            let means = (x * &next).map(f64::exp);
            let trial = deviance(y, &means);
            if trial.is_finite() && trial <= dev + 1e-12 * (1. + dev) {
                beta = next;
                mu = means;
                dev = trial;
                break;
            }
            scale *= 0.5;
            if scale < 1e-12 {
                return Err(BAD.into());
            }
        }
    }
    Err(BAD.into())
}
pub(in crate::portable) fn count_summary(family: &str, input: &str) -> Res<String> {
    let quasi = match family {
        "poisson" => false,
        "quasipoisson" => true,
        _ => return Err("expected poisson or quasipoisson".into()),
    };
    let (d, width) = count_design(input, quasi)?;
    let n = d.y.len();
    let root = (n as f64).sqrt();
    let x = d.x.insert_column(0, root.recip());
    let k = x.ncols();
    let df = n - k;
    let Fit {
        beta,
        factor,
        dev,
        pearson,
    } = fit(&x, &d.y)?;
    let dispersion = if quasi { pearson / df as f64 } else { 1. };
    // Allow for the final log-mean step tolerance on exactly fitted counts.
    if quasi && pearson <= 1e-19 * d.y.sum() {
        return Err("degenerate quasi dispersion".into());
    }
    let normal = Normal::new(0., 1.)?;
    let student = StudentsT::new(0., 1., df as f64)?;
    let critical = if quasi {
        student.inverse_cdf(0.975)
    } else {
        normal.inverse_cdf(0.975)
    };
    let mut transform = DMatrix::from_diagonal(&d.scales.insert_row(0, root).map(f64::recip));
    for j in 1..k {
        transform[(0, j)] = -d.means[j - 1] * transform[(j, j)]
    }
    let b = &transform * beta;
    let f = transform * factor;
    let mut coefficients = Vec::new();
    for j in 0..k {
        let term = if j == 0 {
            "(Intercept)"
        } else {
            &d.terms[j - 1]
        };
        let se = f.row(j).norm() * dispersion.sqrt();
        let z = b[j] / se;
        let p = 2.
            * if quasi {
                student.sf(z.abs())
            } else {
                normal.sf(z.abs())
            };
        let ratio = b[j].exp();
        let low = (b[j] - critical * se).exp();
        let high = (b[j] + critical * se).exp();
        if ![se, z, p, ratio, low, high].iter().all(|v| v.is_finite()) || low <= 0. {
            return Err(BAD.into());
        }
        coefficients.push(json!({"term":term,"estimate":b[j],"std_error":se,"statistic":z,"p_value":p,"mean_ratio":ratio,"lower":low,"upper":high}));
    }
    let mut report = json!({"family":family,"link":"log","n":n,"df_residual":df,"dispersion":dispersion,"deviance":dev,"pearson_chisq":pearson,"coefficients":coefficients});
    if let Some(w) = width {
        let reduced = fit(&x.columns(0, k - w).into_owned(), &d.y)?;
        let diff = reduced.dev - dev;
        if diff < -1e-9 * (1. + dev) {
            return Err(BAD.into());
        }
        let delta = diff.max(0.);
        if quasi {
            let stat = delta / (w as f64 * dispersion);
            let p = FisherSnedecor::new(w as f64, df as f64)?.sf(stat);
            report["f_test"] = json!({"df1":w,"df2":df,"statistic":stat,"p":p});
        } else {
            report["lr_test"] =
                json!({"df":w,"chisq":delta,"p":ChiSquared::new(w as f64)?.sf(delta)});
        }
    }
    Ok(report.to_string())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn grouped_counts() -> Res<()> {
        let mut q = json!({"columns":["x"],"rows":[[0],[0],[0],[1],[1],[1]],"target":[1,2,3,3,4,8],"lr_last":1});
        let a: serde_json::Value =
            serde_json::from_str(&count_summary("poisson", &q.to_string())?)?;
        assert!((a["lr_test"]["chisq"].as_f64().unwrap() - 3.98485886294).abs() < 1e-9);
        assert!(count_summary("quasipoisson", &q.to_string()).is_err());
        q.as_object_mut().unwrap().remove("lr_last");
        q["f_last"] = json!(1);
        let b: serde_json::Value =
            serde_json::from_str(&count_summary("quasipoisson", &q.to_string())?)?;
        assert!((b["dispersion"].as_f64().unwrap() - 0.95).abs() < 1e-9);
        assert!((b["coefficients"][1]["mean_ratio"].as_f64().unwrap() - 2.5).abs() < 1e-9);
        for y in [
            json!([1, 2, 3, 0, 0, 0]),
            json!([1, 2, 3, 1, 2, -1]),
            json!([1, 2, 3, 1, 2, 1.5]),
            json!([2, 2, 2, 2, 2, 2]),
            json!([1, 1, 1, 5, 5, 5]),
        ] {
            q["target"] = y;
            assert!(count_summary("quasipoisson", &q.to_string()).is_err())
        }
        Ok(())
    }
}
