//! Gray (1988), K-sample subdistribution test, unstratified rho=0.
//! Accumulate the covariance of the score and its nuisance influences jointly.
use super::Res;
use nalgebra::{DMatrix, DVector};
use serde::Deserialize;
use serde_json::{json, Value};
use statrs::distribution::{ChiSquared, ContinuousCDF};
use std::collections::BTreeSet;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    time: Vec<f64>,
    event: Vec<i32>,
    group: Vec<String>,
}
struct Row {
    t: f64,
    arm: usize,
    code: i32,
}

pub(super) fn gray_test(s: &str, _: &str) -> Res<String> {
    if !s.trim_start().starts_with('{') {
        return Err("expected Gray JSON object".into());
    }
    let Input { time, event, group } = serde_json::from_str(s)?;
    if time.is_empty()
        || event.len() != time.len()
        || group.len() != time.len()
        || time.iter().any(|v| !v.is_finite() || *v < 0.)
        || group.iter().any(|g| g.trim().is_empty())
        || event.iter().any(|c| *c < 0)
    {
        return Err("invalid Gray time, event or group".into());
    }
    let labels: Vec<_> = group.iter().collect::<BTreeSet<_>>().into_iter().collect();
    let causes: BTreeSet<_> = event.iter().copied().filter(|v| *v != 0).collect();
    if !(2..=64).contains(&labels.len()) || !(1..=64).contains(&causes.len()) {
        return Err("Gray requires 2..64 groups and 1..64 observed causes".into());
    }
    let mut sizes = vec![0.; labels.len()];
    let mut rows = Vec::with_capacity(time.len());
    for ((t, code), g) in time.into_iter().zip(event).zip(&group) {
        let arm = labels.binary_search(&g).map_err(|_| "missing group")?;
        sizes[arm] += 1.;
        rows.push(Row { t, arm, code });
    }
    rows.sort_unstable_by(|a, b| a.t.total_cmp(&b.t));
    let out: Vec<_> = causes
        .into_iter()
        .map(|cause| compare(&rows, sizes.clone(), cause))
        .collect();
    Ok(serde_json::to_string(&out)?)
}

fn compare(rows: &[Row], mut risk: Vec<f64>, cause: i32) -> Value {
    let k = risk.len();
    let df = k - 1;
    let failed =
        |why: &str| json!({"cause":cause,"df":df,"status":why,"statistic":null,"p_value":null});
    let mut survival = vec![1.; k];
    let mut cif = vec![0.; k];
    let mut pooled = 0.;
    let mut score = DVector::<f64>::zeros(df);
    let mut covariance = DMatrix::<f64>::zeros(df, df);
    let mut cross = DMatrix::<f64>::zeros(df, k);
    let mut nuisance = vec![0.; k];
    let mut counts = vec![[0.; 3]; k];
    for block in rows.chunk_by(|a, b| a.t == b.t) {
        counts.fill([0.; 3]);
        for row in block {
            let kind = if row.code == 0 {
                0
            } else if row.code == cause {
                1
            } else {
                2
            };
            counts[row.arm][kind] += 1.;
        }
        let deaths: f64 = counts.iter().map(|x| x[1]).sum();
        let weights: Vec<f64> = (0..k)
            .map(|j| {
                if risk[j] > 0. {
                    risk[j] / survival[j]
                } else {
                    0.
                }
            })
            .collect();
        let total = weights.iter().sum::<f64>();
        let subrisk = (0..k).map(|j| weights[j] * (1. - cif[j])).sum::<f64>();
        let jump = deaths / total;
        let hazard = if deaths > 0. {
            jump / (1. - pooled)
        } else {
            0.
        };
        pooled += jump;
        if !hazard.is_finite() || (deaths > 0. && subrisk <= 0.) {
            return failed("unstable");
        }
        if deaths > 0. {
            for i in 0..df {
                score[i] += counts[i][1] - deaths * weights[i] * (1. - cif[i]) / subrisk;
            }
        }
        for j in 0..k {
            if risk[j] == 0. {
                continue;
            }
            let [lost, d, other] = counts[j];
            let y = risk[j];
            let prev = survival[j];
            survival[j] *= (y - d - other) / y;
            cif[j] += d / weights[j];
            risk[j] -= lost + d + other;
            let tail = if survival[j] > 0. {
                (1. - pooled) / survival[j]
            } else {
                0.
            };
            if deaths > 0. {
                // Project each group's score contribution onto the first K-1 contrasts.
                let a = DVector::from_fn(df, |i, _| {
                    weights[j] * (f64::from(i == j) - weights[i] / total)
                });
                // Transport previous influence covariance through the new pooled hazard increment.
                let b = cross.column(j).into_owned();
                covariance += (&a * b.transpose() + &b * a.transpose()) * hazard;
                let correction = if deaths > 1. {
                    (total * prev - deaths) / (total * prev - 1.)
                } else {
                    1.
                };
                let noise = correction * jump / weights[j];
                covariance += (&a * a.transpose()) * (noise + nuisance[j] * hazard * hazard);
                cross
                    .column_mut(j)
                    .axpy(nuisance[j] * hazard + noise * (1. - tail), &a, 1.);
                nuisance[j] += noise * (1. - tail).powi(2);
            }
            if other > 0. && survival[j] > 0. {
                let correction = if other > 1. {
                    (y - other) / (y - 1.)
                } else {
                    1.
                };
                nuisance[j] += other * correction * (tail / weights[j]).powi(2);
            }
        }
    }
    if covariance
        .iter()
        .chain(score.iter())
        .any(|x| !x.is_finite())
    {
        return failed("unstable");
    }
    let scale = covariance.diagonal().amax();
    let Some(chol) = covariance.cholesky() else {
        return failed("singular");
    };
    if chol
        .l_dirty()
        .diagonal()
        .iter()
        .any(|v| v * v <= scale * 1e-12)
    {
        return failed("singular");
    }
    let stat = score.dot(&chol.solve(&score));
    let Ok(dist) = ChiSquared::new(df as f64) else {
        return failed("unstable");
    };
    let p = dist.sf(stat);
    if !stat.is_finite() || stat < 0. || !p.is_finite() {
        return failed("unstable");
    }
    json!({"cause":cause,"df":df,"status":"ok","statistic":stat,"p_value":p})
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gray_reference() {
        let raw=gray_test(r#"{"time":[0,1,1,2,3,3,1,2,3,4],"event":[1,1,2,0,0,2,0,1,0,0],"group":["A","A","A","A","A","A","B","B","B","B"]}"#,"").unwrap();
        let v: serde_json::Value = serde_json::from_str(&raw).unwrap();
        for (j, x) in [0.10576660439729903, 1.51542055206298043]
            .iter()
            .enumerate()
        {
            assert!((v[j]["statistic"].as_f64().unwrap() - x).abs() < 1e-10);
        }
    }
    #[test]
    fn gray_invalid() {
        for s in [
            r#"{"time":[1],"event":[1],"group":["a"]}"#,
            r#"{"time":[1,2],"event":[0,0],"group":["a","b"]}"#,
            r#"{"time":[-1,2],"event":[1,0],"group":["a","b"]}"#,
            r#"{"time":[1,2],"event":[1.2,0],"group":["a","b"]}"#,
        ] {
            assert!(gray_test(s, "").is_err());
        }
    }
}
