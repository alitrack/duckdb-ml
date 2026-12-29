//! Model-independent evaluation. Event 1, larger probabilities mean higher risk.
pub(super) mod comparison;
pub(super) mod diagnostics;
use super::Res;
use serde::Deserialize;
use serde_json::{json, Value};
use statrs::distribution::{ChiSquared, ContinuousCDF, Normal};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    target: Vec<f64>,
    positive_probability: Vec<f64>,
    #[serde(default = "half")]
    threshold: f64,
    #[serde(default = "ten")]
    groups: usize,
    decision_thresholds: Option<Vec<f64>>,
    bootstrap: Option<diagnostics::Bootstrap>,
}
fn half() -> f64 {
    0.5
}
fn ten() -> usize {
    10
}

// Weighted Welford updates for repeated DeLong placements.
#[derive(Default)]
struct Moments {
    n: usize,
    mean: f64,
    m2: f64,
}
impl Moments {
    fn add(&mut self, x: f64, w: usize) {
        if w == 0 {
            return;
        }
        let delta = x - self.mean;
        self.m2 += delta * delta * self.n as f64 * w as f64 / (self.n + w) as f64;
        self.n += w;
        self.mean += delta * w as f64 / self.n as f64;
    }
    fn variance_of_mean(&self) -> f64 {
        self.m2 / self.n as f64 / (self.n - 1) as f64
    }
}

fn calibration(pairs: &[(f64, bool)], groups: usize) -> Res<(Vec<Value>, Value)> {
    let n = pairs.len();
    let mut bins = Vec::new();
    let mut start = 0;
    let mut statistic = 0.;
    let mut sparse = false;
    let mut degenerate = false;
    // Ascending nearest-rank cuts. Extend each upper edge through the whole tie.
    for j in 1..=groups {
        let mut end = (j as u128 * n as u128).div_ceil(groups as u128) as usize;
        if end <= start {
            continue;
        }
        while end < n && pairs[end].0 == pairs[end - 1].0 {
            end += 1;
        }
        let slice = &pairs[start..end];
        let count = slice.len();
        let events = slice.iter().filter(|x| x.1).count();
        // Sum both tails independently for near-one probabilities.
        let expected = slice.iter().map(|x| x.0).sum::<f64>();
        let other = slice.iter().map(|x| 1. - x.0).sum::<f64>();
        sparse |= expected.min(other) < 5.;
        if expected == 0. || other == 0. {
            degenerate = true;
        } else {
            let diff = if expected < other {
                events as f64 - expected
            } else {
                other - (count - events) as f64
            };
            statistic += diff * diff / expected + diff * diff / other;
        }
        bins.push(json!({"n":count,"events":events,"expected":expected,
            "mean_probability":expected/count as f64,"observed_rate":events as f64/count as f64,
            "min":slice[0].0,"max":slice[count-1].0}));
        start = end;
    }
    let k = bins.len();
    let hl = if k < 3 {
        json!({"status":"too_few_groups"})
    } else if degenerate {
        json!({"status":"zero_expected_count"})
    } else if !statistic.is_finite() {
        json!({"status":"overflow"})
    } else {
        let df = k - 2;
        let p = if statistic == 0. {
            1.
        } else {
            ChiSquared::new(df as f64)?.sf(statistic)
        };
        if !(0.0..=1.).contains(&p) {
            return Err("invalid chi-square tail".into());
        }
        json!({"status":"ok","chi_square":statistic,"df":df,"p_value":p,"sparse":sparse})
    };
    Ok((bins, hl))
}

pub(super) fn evaluate(input: &str, _: &str) -> Res<String> {
    let Input {
        target,
        positive_probability,
        threshold,
        groups,
        decision_thresholds,
        bootstrap,
    } = serde_json::from_str(input)?;
    let n = target.len();
    if n == 0 || n != positive_probability.len() {
        return Err("nonempty equal length arrays required".into());
    }
    if !(3..=100).contains(&groups) {
        return Err("groups must be 3..100".into());
    }
    if !(0.0..=1.).contains(&threshold) {
        return Err("threshold outside [0,1]".into());
    }
    let mut pairs = Vec::with_capacity(n);
    let (mut pos, mut tp, mut fp) = (0usize, 0usize, 0usize);
    for (y, p) in target.into_iter().zip(positive_probability) {
        if y != 0. && y != 1. {
            return Err("target must be 0 or 1".into());
        }
        if !(0.0..=1.).contains(&p) {
            return Err("probability outside [0,1]".into());
        }
        let event = y == 1.;
        pos += event as usize;
        if p >= threshold {
            if event {
                tp += 1
            } else {
                fp += 1
            }
        }
        pairs.push((p, event));
    }
    let neg = n - pos;
    if pos == 0 || neg == 0 {
        return Err("both classes required".into());
    }
    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let brier = pairs
        .iter()
        .map(|&(p, y)| (p - f64::from(y)).powi(2))
        .sum::<f64>()
        / n as f64;
    let (bins, hl) = calibration(&pairs, groups)?;
    let tn = neg - fp;
    let missed = pos - tp;
    let ratio = |a: usize, b: usize| (b != 0).then(|| a as f64 / b as f64);
    let metrics = json!({"threshold":threshold,"tp":tp,"fp":fp,"tn":tn,"fn":missed,
        "sensitivity":ratio(tp,pos),"specificity":ratio(tn,neg),"ppv":ratio(tp,tp+fp),
        "npv":ratio(tn,tn+missed),"f1":ratio(2*tp,2*tp+fp+missed),"accuracy":ratio(tp+tn,n)});
    let mut curve = vec![json!({"threshold":null,"fpr":0.,"tpr":0.,"precision":1.,"recall":0.})];
    let (mut cases, mut controls) = (Moments::default(), Moments::default());
    let (mut hits, mut false_alarms, mut end) = (0usize, 0usize, n);
    let mut best = 0i128;
    let mut cutoffs = Vec::new();
    let mut ap = 0.;
    let mut concordant = 0u128;
    while end > 0 {
        let score = pairs[end - 1].0;
        let mut start = end - 1;
        while start > 0 && pairs[start - 1].0 == score {
            start -= 1;
        }
        let a = pairs[start..end].iter().filter(|x| x.1).count();
        let b = end - start - a;
        // Half credit for a tied case/control pair. Count in half-units.
        let lower = neg - false_alarms - b;
        concordant += a as u128 * (2 * lower as u128 + b as u128);
        cases.add((lower as f64 + 0.5 * b as f64) / neg as f64, a);
        controls.add((hits as f64 + 0.5 * a as f64) / pos as f64, b);
        hits += a;
        false_alarms += b;
        let recall = hits as f64 / pos as f64;
        let precision = hits as f64 / (hits + false_alarms) as f64;
        ap += precision * a as f64;
        curve.push(
            json!({"threshold":score,"fpr":false_alarms as f64/neg as f64,"tpr":recall,
            "precision":precision,"recall":recall}),
        );
        let j = hits as i128 * neg as i128 - false_alarms as i128 * pos as i128;
        if j > best {
            best = j;
            cutoffs.clear();
        }
        if j == best {
            cutoffs.push(score);
        }
        end = start;
    }
    let ap = ap / pos as f64;
    let denom = pos as f64 * neg as f64;
    let auc = concordant as f64 / (2. * denom);
    let ci = if pos < 2 || neg < 2 {
        json!({"status":"insufficient_class_size"})
    } else {
        let se = (cases.variance_of_mean() + controls.variance_of_mean()).sqrt();
        let w = Normal::new(0., 1.)?.inverse_cdf(0.975) * se;
        json!({"status":if se==0.{"degenerate"}else{"ok"},"se":se,"low":(auc-w).max(0.),"high":(auc+w).min(1.)})
    };
    let mut result = json!({"n":n,"events":pos,"metrics":metrics,"brier":brier,"roc_auc":auc,"delong_95":ci,
 "average_precision":ap,"curve":curve,"youden":{"j":best as f64/denom,"thresholds":cutoffs},
 "requested_groups":groups,"effective_groups":bins.len(),"calibration":bins,"hosmer_lemeshow":hl});
    if let Some(grid) = decision_thresholds {
        result["decision_curve"] = diagnostics::decision(&pairs, pos, &grid)?;
    }
    if let Some(config) = bootstrap {
        result["bootstrap"] = config.binary(&pairs, pos)?;
    }
    Ok(result.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn run(y: &[u8], p: &[f64]) -> Res<Value> {
        Ok(serde_json::from_str(&evaluate(
            &json!({"target":y,"positive_probability":p}).to_string(),
            "",
        )?)?)
    }
    #[test]
    fn tied() -> Res<()> {
        let v = run(&[1, 0, 1, 0], &[0.5; 4])?;
        assert_eq!(v["roc_auc"], 0.5);
        assert_eq!(v["average_precision"], 0.5);
        assert_eq!(v["metrics"]["tp"], 2);
        assert!(v["metrics"]["npv"].is_null());
        assert_eq!(v["effective_groups"], 1);
        assert_eq!(v["delong_95"]["status"], "degenerate");
        Ok(())
    }
    #[test]
    fn direction() -> Res<()> {
        let v = run(&[1, 1, 0, 0], &[0., 0., 1., 1.])?;
        assert_eq!(v["roc_auc"], 0.);
        assert_eq!(v["youden"]["j"], 0.);
        assert_eq!(run(&[0, 0, 1, 1], &[0., 0., 1., 1.])?["roc_auc"], 1.);
        Ok(())
    }
    #[test]
    fn invalid() {
        assert!(run(&[0, 1], &[0.]).is_err());
        assert!(run(&[0, 2], &[0., 1.]).is_err());
        assert!(run(&[0, 1], &[0., 1.1]).is_err());
        assert!(run(&[1], &[0.5]).is_err());
    }
}
