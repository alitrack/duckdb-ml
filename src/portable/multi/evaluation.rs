use super::{check_labels, json, winner, Res, Value};
use serde::Deserialize;
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    classes: Vec<Value>,
    target: Vec<Value>,
    probabilities: Vec<Vec<f64>>,
}
pub(in crate::portable) fn evaluate_multi(input: &str, _: &str) -> Res<String> {
    let Request {
        classes,
        target,
        probabilities,
    } = serde_json::from_str(input)?;
    Ok(evaluate(&classes, &target, &probabilities)?.to_string())
}
// Mann-Whitney pair count, half credit for equal scores.
fn auc(mut pairs: Vec<(f64, bool)>, pos: usize) -> Option<f64> {
    let neg = pairs.len() - pos;
    if pos == 0 || neg == 0 {
        return None;
    }
    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut lower = 0;
    let mut wins = 0.;
    for group in pairs.chunk_by(|a, b| a.0 == b.0) {
        let p = group.iter().filter(|v| v.1).count();
        let n = group.len() - p;
        wins += p as f64 * (lower as f64 + 0.5 * n as f64);
        lower += n;
    }
    Some(wins / (pos as f64 * neg as f64))
}
pub(in crate::portable) fn evaluate(c: &[Value], y: &[Value], p: &[Vec<f64>]) -> Res<Value> {
    let k = c.len();
    if !(3..=256).contains(&k)
        || y.is_empty()
        || y.len() != p.len()
        || c.iter().enumerate().any(|(i, v)| c[..i].contains(v))
    {
        return Err("invalid classes or row count".into());
    }
    check_labels(c)?;
    check_labels(y)?;
    let mut cm = vec![vec![0usize; k]; k];
    let mut ids = Vec::new();
    let mut loss = 0.;
    let mut clipped = 0;
    for (label, row) in y.iter().zip(p) {
        let i = c.iter().position(|v| v == label).ok_or("unknown target")?;
        if row.len() != k
            || row.iter().any(|v| !(0.0..=1.).contains(v))
            || (row.iter().sum::<f64>() - 1.).abs() > 1e-9
        {
            return Err("invalid probability row".into());
        }
        ids.push(i);
        cm[i][winner(row)] += 1;
        if row[i] < f64::EPSILON {
            clipped += 1
        }
        loss -= row[i].max(f64::EPSILON).ln();
    }
    let n = y.len() as f64;
    let mut per = Vec::new();
    let mut expected = 0.;
    let mut correct = 0.;
    let mut mac = [0.; 3];
    let mut weighted = [0.; 3];
    let mut auc_sum = Some(0.);
    for i in 0..k {
        let tp = cm[i][i] as f64;
        correct += tp;
        let support = cm[i].iter().sum::<usize>();
        let predicted = cm.iter().map(|r| r[i]).sum::<usize>();
        expected += support as f64 * predicted as f64;
        let stats = [
            tp / predicted.max(1) as f64,
            tp / support.max(1) as f64,
            2. * tp / (support + predicted).max(1) as f64,
        ];
        for j in 0..3 {
            mac[j] += stats[j] / k as f64;
            weighted[j] += stats[j] * support as f64 / n;
        }
        let a = auc(
            p.iter().zip(&ids).map(|(r, &id)| (r[i], id == i)).collect(),
            support,
        );
        auc_sum = auc_sum.zip(a).map(|(s, v)| s + v);
        per.push(json!({"class":c[i],"support":support,"predicted":predicted,"precision":stats[0],"recall":stats[1],"f1":stats[2],"roc_auc":a}));
    }
    let group = |s: [f64; 3]| json!({"precision":s[0],"recall":s[1],"f1":s[2]});
    let accuracy = correct / n;
    Ok(
        json!({"classes":c,"confusion_matrix":cm,"per_class":per,"macro":group(mac),"micro":group([accuracy;3]),"weighted":group(weighted),"accuracy":accuracy,"kappa":(expected<n*n).then(||(correct*n-expected)/(n*n-expected)),"log_loss":loss/n,"clipped":clipped,"macro_ovr_auc":auc_sum.map(|s|s/k as f64)}),
    )
}
#[test]
fn tied_scores() {
    assert_eq!(auc(vec![(0., true), (0., false)], 1), Some(0.5));
    assert_eq!(winner(&[0.5, 0.5, 0.]), 0);
}
