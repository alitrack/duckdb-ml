//! Grambsch–Therneau score tests for an unstratified Cox fit.
use super::{fit, scan, DMatrix, DVector};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use statrs::distribution::{ChiSquared, ContinuousCDF};

#[derive(Default, Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Transform {
    #[default]
    Km,
    Rank,
    Identity,
    Log,
}

fn axis(time: &[f64], event: &[f64], order: &[usize], kind: Transform) -> Vec<f64> {
    let mut out = vec![0.; time.len()];
    let mut risk = time.len();
    let mut survival = 1.;
    // Ascending time. Rank includes censors and uses midranks. KM is left-continuous here.
    let mut ascending = order.to_vec();
    ascending.reverse();
    for block in ascending.chunk_by(|&i, &j| time[i] == time[j]) {
        let t = time[block[0]];
        let v = match kind {
            Transform::Km => 1. - survival,
            Transform::Rank => (time.len() - risk) as f64 + (block.len() as f64 + 1.) / 2.,
            Transform::Identity => t,
            Transform::Log => t.ln(),
        };
        for &i in block {
            out[i] = v
        }
        let d = block.iter().filter(|&&i| event[i] == 1.).count();
        survival *= (risk - d) as f64 / risk as f64;
        risk -= block.len();
    }
    out
}
fn test(q: f64, df: usize) -> Result<Value, String> {
    if !q.is_finite() || q < 0. {
        return Err("invalid PH statistic".into());
    }
    let p = ChiSquared::new(df as f64).map_err(|e| e.to_string())?.sf(q);
    if !p.is_finite() {
        return Err("invalid PH probability".into());
    }
    Ok(json!({"chisq":q,"df":df,"p":p}))
}
pub fn diagnose(
    x: &[Vec<f64>],
    time: &[f64],
    event: &[f64],
    kind: Transform,
) -> Result<Value, String> {
    diagnose_with_ties(x, time, event, kind, super::Ties::Breslow)
}
pub fn diagnose_with_ties(
    x: &[Vec<f64>],
    time: &[f64],
    event: &[f64],
    kind: Transform,
    ties: super::Ties,
) -> Result<Value, String> {
    let m = fit(x, time, event, ties)?;
    let p = m.beta.len();
    let times = axis(time, event, &m.order, kind);
    let mut ids: Vec<_> = (0..time.len()).filter(|&i| event[i] == 1.).collect();
    ids.sort_by(|&a, &b| time[a].total_cmp(&time[b]));
    let n = ids.len() as f64;
    let span = times[*ids.last().ok_or("no events")?] - times[ids[0]];
    if span <= 0. || !span.is_finite() {
        return Err("PH requires distinct transformed event times".into());
    }
    // Affine normalization leaves the score tests unchanged, even for large times.
    let norm = |i: usize| (times[i] - times[ids[0]]) / span;
    let center = ids.iter().map(|&i| norm(i)).sum::<f64>() / n;
    let mut b = DMatrix::zeros(p, p);
    let mut c = DMatrix::zeros(p, p);
    let mut u = DVector::zeros(p);
    let mut raw = vec![None; time.len()];
    let (_, _, a) = scan(
        x,
        time,
        event,
        &m.order,
        m.beta.as_slice(),
        ties,
        true,
        |i, mean, v| {
            let g = norm(i) - center;
            let r = DVector::from_iterator(p, x[i].iter().zip(mean).map(|(x, y)| x - y));
            u += &r * g;
            b += v * g;
            c += v * (g * g);
            raw[i] = Some(r);
        },
    )?;
    let singular = "singular PH information";
    let base = a.cholesky().ok_or(singular)?;
    // Eliminate the fitted constant effects before testing time interactions.
    let efficient = &c - b.transpose() * base.solve(&b);
    let chol = efficient.clone().cholesky().ok_or(singular)?;
    for j in 0..p {
        if chol.l_dirty()[(j, j)].powi(2) <= 1e-12 * c[(j, j)] {
            return Err(singular.into());
        }
    }
    let global = test(u.dot(&chol.solve(&u)), p)?;
    let mut tests = Vec::new();
    for j in 0..p {
        let mut row = test(u[j] * u[j] / efficient[(j, j)], 1)?;
        row["column"] = json!(j + 1);
        tests.push(row);
    }
    let scale = base.inverse() * n;
    if scale.iter().any(|v| !v.is_finite()) {
        return Err(singular.into());
    }
    let mut residuals = Vec::new();
    for i in ids {
        let r = raw[i].take().ok_or("missing event residual")?;
        let y = &scale * &r + &m.beta;
        if y.iter().chain(r.iter()).any(|v| !v.is_finite()) {
            return Err("invalid PH residual".into());
        }
        residuals.push(json!({"row_id":i+1,"time_raw":time[i],"time":times[i],"raw":r.as_slice(),"scaled":y.as_slice()}));
    }
    let var: Vec<Vec<_>> = (0..p)
        .map(|i| scale.row(i).iter().copied().collect())
        .collect();
    Ok(
        json!({"report":m.report,"transform":kind,"tests":tests,"global":global,"residuals":residuals,"var":var}),
    )
}
