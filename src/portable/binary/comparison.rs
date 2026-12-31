//! Paired comparisons of frozen scores on the same observations.
use super::{
    diagnostics::{rank_metrics, regression, Bootstrap},
    evaluate, json, Deserialize, Moments, Res, Value,
};
use rand::Rng;
use statrs::distribution::{Binomial, ContinuousCDF, DiscreteCDF, Normal};
use std::collections::HashSet;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Model {
    name: String,
    scores: Vec<f64>,
}
#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum Kind {
    Binary,
    Regression,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    kind: Kind,
    target: Vec<f64>,
    models: Vec<Model>,
    threshold: Option<f64>,
    decision_thresholds: Option<Vec<f64>>,
    bootstrap: Option<Bootstrap>,
}

struct Ranked {
    order: Vec<usize>,
    pairs: Vec<(f64, bool)>,
    twice: Vec<i64>,
}
impl Ranked {
    fn new(y: &[f64], s: &[f64], pos: usize) -> Self {
        let mut order: Vec<_> = (0..y.len()).collect();
        order.sort_unstable_by(|&i, &j| s[i].total_cmp(&s[j]));
        let pairs: Vec<_> = order.iter().map(|&i| (s[i], y[i] == 1.)).collect();
        // Twice the number of wins against the opposite class, in original row order.
        let mut twice = vec![0; y.len()];
        let (mut lo, mut negatives, mut above) = (0, 0, pos);
        while lo < y.len() {
            let mut hi = lo + 1;
            while hi < y.len() && pairs[hi].0 == pairs[lo].0 {
                hi += 1;
            }
            let a = pairs[lo..hi].iter().filter(|v| v.1).count();
            let b = hi - lo - a;
            above -= a;
            for &i in &order[lo..hi] {
                twice[i] = if y[i] == 1. {
                    2 * negatives + b
                } else {
                    2 * above + a
                } as i64;
            }
            negatives += b;
            lo = hi;
        }
        Self {
            order,
            pairs,
            twice,
        }
    }
    fn draw(&self, w: &[usize], pos: usize, buf: &mut [usize]) -> [f64; 3] {
        for (v, &i) in buf.iter_mut().zip(&self.order) {
            *v = w[i];
        }
        rank_metrics(&self.pairs, buf, pos, w.len() - pos)
    }
}
fn delong(y: &[f64], a: &Ranked, b: &Ranked, pos: usize) -> Res<Value> {
    let neg = y.len() - pos;
    if pos < 2 || neg < 2 {
        return Ok(json!({"status":"insufficient_class_size","p":null}));
    }
    let (mut cases, mut controls) = (Moments::default(), Moments::default());
    let mut total = 0i64;
    for (i, &event) in y.iter().enumerate() {
        let diff = (a.twice[i] - b.twice[i]) as f64 * 0.5;
        if event == 1. {
            total += a.twice[i] - b.twice[i];
            cases.add(diff / neg as f64, 1)
        } else {
            controls.add(diff / pos as f64, 1)
        }
    }
    let se = (cases.variance_of_mean() + controls.variance_of_mean()).sqrt();
    if se == 0. {
        return Ok(json!({"status":"zero_variance","se":0.,"p":null}));
    }
    let delta = total as f64 / (2. * pos as f64 * neg as f64);
    let z = delta / se;
    let normal = Normal::new(0., 1.)?;
    let half = normal.inverse_cdf(0.975) * se;
    Ok(
        json!({"status":"ok","se":se,"z":z,"p":2.*normal.sf(z.abs()),"low":(delta-half).max(-1.),"high":(delta+half).min(1.)}),
    )
}
fn mcnemar(y: &[f64], a: &[f64], b: &[f64], t: f64) -> Res<Value> {
    let (mut left, mut right) = (0u64, 0u64);
    for (i, &v) in y.iter().enumerate() {
        if (a[i] >= t) != (b[i] >= t) {
            if (a[i] >= t) == (v == 1.) {
                left += 1
            } else {
                right += 1
            }
        }
    }
    let n = left + right;
    let p = if left.abs_diff(right) <= 1 {
        1.
    } else {
        (2. * Binomial::new(0.5, n)?.cdf(left.min(right))).min(1.)
    };
    if !p.is_finite() {
        return Err("invalid binomial tail".into());
    }
    Ok(json!({"left_only_correct":left,"right_only_correct":right,"p":p,"threshold":t}))
}
// Keep every planned pair in the family, including unavailable tests (p=1 internally).
pub(in crate::portable) fn adjust(rows: &mut [Value], key: &str) {
    let m = rows.len();
    let mut order: Vec<_> = (0..m)
        .map(|i| (rows[i][key]["p"].as_f64().unwrap_or(1.), i))
        .collect();
    order.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut holm = 0_f64;
    for (j, &(p, i)) in order.iter().enumerate() {
        holm = holm.max(p * (m - j) as f64).min(1.);
        if rows[i][key]["p"].is_number() {
            rows[i][key]["holm"] = json!(holm);
            rows[i][key]["bonferroni"] = json!((p * m as f64).min(1.));
        }
    }
    let mut bh = 1_f64;
    for (j, &(p, i)) in order.iter().enumerate().rev() {
        bh = bh.min(p * m as f64 / (j + 1) as f64);
        if rows[i][key]["p"].is_number() {
            rows[i][key]["bh_fdr"] = json!(bh);
        }
    }
}
fn binary_ci(config: &Bootstrap, y: &[f64], a: &Ranked, b: &Ranked) -> Res<Value> {
    let (cases, controls): (Vec<_>, Vec<_>) = (0..y.len()).partition(|&i| y[i] == 1.);
    if cases.len().min(controls.len()) < 2 {
        return Err("need two rows per class for bootstrap".into());
    }
    let mut w = vec![0; y.len()];
    let mut buf = w.clone();
    config.run(
        y.len(),
        "paired_stratified_percentile",
        ["roc_auc", "average_precision", "brier"],
        |rng| {
            w.fill(0);
            for group in [&cases, &controls] {
                for _ in 0..group.len() {
                    w[group[rng.random_range(0..group.len())]] += 1;
                }
            }
            let x = a.draw(&w, cases.len(), &mut buf);
            let z = b.draw(&w, cases.len(), &mut buf);
            Ok(std::array::from_fn(|i| x[i] - z[i]))
        },
    )
}
fn regression_ci(config: &Bootstrap, y: &[f64], a: &[f64], b: &[f64]) -> Res<Value> {
    let n = y.len();
    if n < 2 {
        return Err("need two rows for bootstrap".into());
    }
    config.run(n, "paired_percentile", ["rmse", "mae"], |rng| {
        let (mut x, mut z, mut abs) = (0., 0., 0.);
        for _ in 0..n {
            let i = rng.random_range(0..n);
            let l = y[i] - a[i];
            let r = y[i] - b[i];
            x += l * l;
            z += r * r;
            abs += l.abs() - r.abs();
        }
        Ok([
            (x / n as f64).sqrt() - (z / n as f64).sqrt(),
            abs / n as f64,
        ])
    })
}
pub(in crate::portable) fn compare(input: &str, _: &str) -> Res<String> {
    let Request {
        kind,
        target: y,
        models,
        threshold,
        decision_thresholds,
        bootstrap,
    } = serde_json::from_str(input)?;
    let k = models.len();
    if !(2..=16).contains(&k) {
        return Err("need 2..16 models".into());
    }
    let count = k * (k - 1) / 2;
    if y.is_empty()
        || y.len() > 500_000 / k
        || bootstrap
            .as_ref()
            .is_some_and(|b| b.repeats > 10_000_000 / count / y.len())
    {
        return Err("empty input or comparison budget exceeded".into());
    }
    let binary = matches!(kind, Kind::Binary);
    if !binary && (threshold.is_some() || decision_thresholds.is_some()) {
        return Err("thresholds require binary scores".into());
    }
    let mut seen = HashSet::new();
    let t = threshold.unwrap_or(0.5);
    let pos = y.iter().filter(|&&v| v == 1.).count();
    let mut ranks = Vec::new();
    let mut results = Vec::new();
    for m in &models {
        if m.name.trim().is_empty() || !seen.insert(m.name.trim()) || m.scores.len() != y.len() {
            return Err("unique nonblank model names and aligned scores required".into());
        }
        let report: Value = if binary {
            let request = json!({"target":y,"positive_probability":m.scores,"threshold":t,"decision_thresholds":decision_thresholds});
            let v = serde_json::from_str(&evaluate(&request.to_string(), "")?)?;
            ranks.push(Ranked::new(&y, &m.scores, pos));
            v
        } else {
            serde_json::from_str(&regression(
                &json!({"target":y,"predictions":m.scores}).to_string(),
                "",
            )?)?
        };
        results.push(json!({"name":m.name,"evaluation":report}));
    }
    let mut pairs = Vec::new();
    for (i, a) in models.iter().enumerate() {
        for (j, b) in models.iter().enumerate().skip(i + 1) {
            let mut row = json!({"left":a.name,"right":b.name,"delta":{}});
            let keys: &[&str] = if binary {
                &["roc_auc", "average_precision", "brier"]
            } else {
                &["rmse", "mae"]
            };
            for &key in keys {
                let get = |idx: usize| {
                    results[idx]["evaluation"][key]
                        .as_f64()
                        .ok_or("missing metric")
                };
                row["delta"][key] = json!(get(i)? - get(j)?);
            }
            if binary {
                row["delong"] = delong(&y, &ranks[i], &ranks[j], pos)?;
                row["mcnemar"] = mcnemar(&y, &a.scores, &b.scores, t)?;
            }
            if let Some(config) = &bootstrap {
                row["bootstrap"] = if binary {
                    binary_ci(config, &y, &ranks[i], &ranks[j])?
                } else {
                    regression_ci(config, &y, &a.scores, &b.scores)?
                };
            }
            pairs.push(row);
        }
    }
    if binary {
        adjust(&mut pairs, "delong");
        adjust(&mut pairs, "mcnemar");
    }
    Ok(json!({"models":results,"pairs":pairs,"n":y.len()}).to_string())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn adjustment_with_missing() {
        let mut rows = [
            json!({"d":{"p":0.03}}),
            json!({"d":{"p":0.01}}),
            json!({"d":{"p":null}}),
            json!({"d":{"p":0.04}}),
        ];
        adjust(&mut rows, "d");
        assert_eq!(rows[0]["d"]["holm"], 0.09);
        assert_eq!(rows[3]["d"]["holm"], 0.09);
        assert_eq!(rows[0]["d"]["bonferroni"], 0.12);
        assert_eq!(rows[0]["d"]["bh_fdr"], json!(0.16 / 3.));
        assert!(rows[2]["d"].get("holm").is_none());
    }
    #[test]
    fn exact_tail() -> Res<()> {
        let v = mcnemar(
            &[1.; 8],
            &[1., 1., 1., 1., 1., 1., 1., 0.],
            &[0., 0., 0., 0., 0., 0., 0., 1.],
            0.5,
        )?;
        assert!((v["p"].as_f64().ok_or("missing tail")? - 18. / 256.).abs() < 1e-12);
        Ok(())
    }
    #[test]
    fn perfectly_reversed() -> Res<()> {
        let y = [1., 0., 1., 0.];
        let a = Ranked::new(&y, &y, 2);
        let b = Ranked::new(&y, &[0., 1., 0., 1.], 2);
        assert_eq!(delong(&y, &a, &b, 2)?["status"], "zero_variance");
        Ok(())
    }
}
