//! Diagnostics for aligned out-of-sample predictions. No model fitting here.
use super::{json, Deserialize, Res, Value};
use crate::portable::named::mixed::resampling::metrics;
use rand::{rngs::StdRng, Rng, SeedableRng};

// Pairs arrive sorted by increasing risk. Include the entire tie at the cutoff.
pub(super) fn decision(pairs: &[(f64, bool)], pos: usize, grid: &[f64]) -> Res<Value> {
    if grid.is_empty()
        || grid.len() > 1000
        || grid.iter().any(|&v| !(0. < v && v < 1.))
        || grid.windows(2).any(|w| w[0] >= w[1])
    {
        return Err(
            "decision_thresholds requires 1..1000 increasing values strictly between 0 and 1"
                .into(),
        );
    }
    let n = pairs.len();
    let (mut below, mut tp) = (0, pos);
    let mut points = Vec::new();
    for &t in grid {
        while below < n && pairs[below].0 < t {
            tp -= usize::from(pairs[below].1);
            below += 1;
        }
        let fp = n - below - tp;
        let benefit = |a: usize, b: usize| (a as f64 - b as f64 * (t / (1. - t))) / n as f64;
        points.push(json!({"threshold":t,"tp":tp,"fp":fp,"model":benefit(tp,fp),"treat_all":benefit(pos,n-pos),"treat_none":0.}));
    }
    Ok(Value::Array(points))
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Bootstrap {
    pub(super) repeats: usize,
    seed: u64,
}
fn percentile(sorted: &[f64], q: f64) -> f64 {
    let k = q * (sorted.len() - 1) as f64;
    let lo = k.floor() as usize;
    sorted[lo] + (sorted[k.ceil() as usize] - sorted[lo]) * k.fract()
}
impl Bootstrap {
    pub(super) fn run<const K: usize>(
        &self,
        n: usize,
        method: &str,
        names: [&str; K],
        mut draw: impl FnMut(&mut StdRng) -> Res<[f64; K]>,
    ) -> Res<Value> {
        if !(100..=10000).contains(&self.repeats) || n > 10_000_000 / self.repeats {
            return Err(
                "bootstrap needs 100..10000 repeats and at most 10000000 sampled rows".into(),
            );
        }
        let mut rng = StdRng::seed_from_u64(self.seed);
        let mut samples = names.map(|_| Vec::with_capacity(self.repeats));
        for _ in 0..self.repeats {
            for (col, v) in samples.iter_mut().zip(draw(&mut rng)?) {
                if !v.is_finite() {
                    return Err("non-finite bootstrap metric".into());
                }
                col.push(v);
            }
        }
        let mut intervals = json!({});
        for (name, mut col) in names.into_iter().zip(samples) {
            col.sort_unstable_by(f64::total_cmp);
            intervals[name] = json!({"low":percentile(&col,0.025),"high":percentile(&col,0.975),"constant":col.first()==col.last()});
        }
        Ok(
            json!({"method":method,"level":0.95,"repeats":self.repeats,"seed":self.seed,"intervals":intervals}),
        )
    }
    pub(super) fn binary(&self, pairs: &[(f64, bool)], pos: usize) -> Res<Value> {
        let n = pairs.len();
        let neg = n - pos;
        if pos < 2 || neg < 2 {
            return Err("binary bootstrap needs at least two rows per class".into());
        }
        let (cases, controls): (Vec<_>, Vec<_>) = (0..n).partition(|&i| pairs[i].1);
        // Resample multiplicities instead of sorting each replicate again.
        let mut weights = vec![0usize; n];
        self.run(
            n,
            "stratified_percentile",
            ["roc_auc", "average_precision", "brier"],
            |rng| {
                weights.fill(0);
                for group in [&cases, &controls] {
                    for _ in 0..group.len() {
                        weights[group[rng.random_range(0..group.len())]] += 1;
                    }
                }
                Ok(rank_metrics(pairs, &weights, pos, neg))
            },
        )
    }
}
pub(super) fn rank_metrics(
    pairs: &[(f64, bool)],
    weights: &[usize],
    pos: usize,
    neg: usize,
) -> [f64; 3] {
    let (mut tp, mut fp, mut end) = (0, 0, pairs.len());
    let (mut wins, mut ap, mut brier) = (0., 0., 0.);
    while end > 0 {
        let p = pairs[end - 1].0;
        let (mut a, mut b) = (0, 0);
        while end > 0 && pairs[end - 1].0 == p {
            end -= 1;
            if pairs[end].1 {
                a += weights[end]
            } else {
                b += weights[end]
            }
        }
        tp += a;
        fp += b;
        wins += a as f64 * ((neg - fp) as f64 + 0.5 * b as f64);
        if a > 0 {
            ap += a as f64 * tp as f64 / (tp + fp) as f64;
        }
        brier += a as f64 * (1. - p).powi(2) + b as f64 * p * p;
    }
    [
        wins / (pos as f64 * neg as f64),
        ap / pos as f64,
        brier / pairs.len() as f64,
    ]
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Regression {
    target: Vec<f64>,
    predictions: Vec<f64>,
    bootstrap: Option<Bootstrap>,
}
pub(in crate::portable) fn regression(input: &str, _: &str) -> Res<String> {
    let Regression {
        target: y,
        predictions: p,
        bootstrap,
    } = serde_json::from_str(input)?;
    let mut out = metrics(&y, &p, false)?;
    let n = y.len();
    out["n"] = json!(n);
    out["residuals"] = json!(y.iter().zip(&p).map(|(a, b)| a - b).collect::<Vec<_>>());
    if let Some(config) = bootstrap {
        if n < 2 {
            return Err("regression bootstrap needs at least two rows".into());
        }
        out["bootstrap"] = config.run(n, "paired_percentile", ["rmse", "mae"], |rng| {
            let (mut sq, mut abs) = (0., 0.);
            for _ in 0..n {
                let i = rng.random_range(0..n);
                let err = y[i] - p[i];
                sq += err * err;
                abs += err.abs();
            }
            Ok([(sq / n as f64).sqrt(), abs / n as f64])
        })?;
    }
    out["target"] = json!(y);
    out["predictions"] = json!(p);
    Ok(out.to_string())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bootstrap_matches_materialized_samples() -> Res<()> {
        let pairs = [
            (0.1, false),
            (0.3, false),
            (0.3, true),
            (0.5, true),
            (0.8, false),
            (0.9, true),
        ];
        let config = Bootstrap {
            repeats: 101,
            seed: 73,
        };
        let fast = config.binary(&pairs, 3)?;
        let mut rng = StdRng::seed_from_u64(config.seed);
        let keys = ["roc_auc", "average_precision", "brier"];
        let mut samples = keys.map(|_| Vec::new());
        for _ in 0..config.repeats {
            let mut y = Vec::new();
            let mut p = Vec::new();
            for group in [[2usize, 3, 5], [0, 1, 4]] {
                for _ in 0..3 {
                    let (prob, event) = pairs[group[rng.random_range(0usize..3)]];
                    y.push(u8::from(event));
                    p.push(prob);
                }
            }
            let request = json!({"target":y,"positive_probability":p});
            let result: Value =
                serde_json::from_str(&super::super::evaluate(&request.to_string(), "")?)?;
            for (vals, key) in samples.iter_mut().zip(keys) {
                vals.push(result[key].as_f64().ok_or("missing metric")?);
            }
        }
        for (mut vals, key) in samples.into_iter().zip(keys) {
            vals.sort_by(f64::total_cmp);
            for (side, i) in [("low", 2), ("high", 97)] {
                let expected = (vals[i] + vals[i + 1]) / 2.;
                let actual = fast["intervals"][key][side]
                    .as_f64()
                    .ok_or("missing bound")?;
                assert!((actual - expected).abs() < 1e-12);
            }
        }
        Ok(())
    }
    #[test]
    fn interpolation() {
        assert_eq!(percentile(&[1., 3., 5.], 0.25), 2.);
    }
    #[test]
    fn ties_and_zero_weights() {
        let p = [(0., false), (0.5, false), (0.5, true), (1., true)];
        assert_eq!(rank_metrics(&p, &[0, 2, 2, 0], 2, 2), [0.5, 0.5, 0.25]);
        assert_eq!(rank_metrics(&p, &[2, 0, 0, 2], 2, 2), [1., 1., 0.]);
    }
    #[test]
    fn threshold_equality() -> Res<()> {
        let v = decision(&[(0.5, false), (0.5, true), (0.9, true)], 2, &[0.5])?;
        assert_eq!(v[0]["tp"], 2);
        assert_eq!(v[0]["fp"], 1);
        Ok(())
    }
}
