//! Harrell C and infinitesimal jackknife SE for independent right-censored rows.
use super::Res;
use crate::train::km;
use fenwick::array::{prefix_sum, update};
use serde::{Deserialize, Serialize};
use serde_json::json;
#[derive(Default, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Direction {
    #[default]
    Risk,
    Survival,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    time: Vec<f64>,
    event: Vec<f64>,
    score: Vec<f64>,
    #[serde(default)]
    direction: Direction,
}

pub(super) fn concordance(s: &str, _: &str) -> Res<String> {
    if !s.trim_start().starts_with('{') {
        return Err("expected a concordance JSON object".into());
    }
    let Input {
        time,
        event,
        mut score,
        direction,
    } = serde_json::from_str(s)?;
    km::validate(&time, &event)?;
    let n = time.len();
    if score.len() != n || score.iter().any(|x| !x.is_finite()) {
        return Err("expected one finite score per subject".into());
    }
    for x in &mut score {
        if *x == 0. {
            *x = 0.
        } else if matches!(direction, Direction::Survival) {
            *x = -*x
        }
    }
    let mut levels = score.clone();
    levels.sort_unstable_by(f64::total_cmp);
    levels.dedup();
    let rank: Vec<_> = score
        .iter()
        .map(|v| levels.partition_point(|x| x < v))
        .collect();
    let mut order: Vec<_> = (0..n).collect();
    // Same-time events precede censors. Group events so they never compare with each other.
    order.sort_unstable_by(|&i, &j| {
        time[i]
            .partial_cmp(&time[j])
            .unwrap()
            .then_with(|| event[j].partial_cmp(&event[i]).unwrap())
            .then(rank[i].cmp(&rank[j]))
    });
    let mut counts = vec![[0u64; 3]; n];
    let (mut tied_time, mut tied_both) = (0u64, 0u64);
    let pairs = |m: usize| m as u64 * (m as u64 - 1) / 2;
    // Forward counts earlier failures. Backward counts later subjects for each failure.
    for backward in [false, true] {
        if backward {
            order.reverse()
        }
        let mut tree = vec![0u64; levels.len()];
        let mut total = 0;
        for block in order.chunk_by(|&i, &j| time[i] == time[j] && event[i] == event[j]) {
            let failure = event[block[0]] == 1.;
            if !backward && failure {
                let both = block
                    .chunk_by(|&i, &j| rank[i] == rank[j])
                    .map(|g| pairs(g.len()))
                    .sum::<u64>();
                tied_both += both;
                tied_time += pairs(block.len()) - both;
            }
            if !backward || failure {
                for &i in block {
                    let k = rank[i];
                    let below = if k == 0 { 0 } else { prefix_sum(&tree, k - 1) };
                    let through = prefix_sum(&tree, k);
                    let above = total - through;
                    counts[i][0] += if backward { below } else { above };
                    counts[i][1] += if backward { above } else { below };
                    counts[i][2] += through - below;
                }
            }
            if backward || failure {
                for &i in block {
                    update(&mut tree, rank[i], 1);
                    total += 1;
                }
            }
        }
    }
    // Each comparable pair contributes to both endpoints. IJ uses both contributions.
    let sum = |j: usize| counts.iter().map(|v| v[j]).sum::<u64>() / 2;
    let (c, d, t) = (sum(0), sum(1), sum(2));
    let m = c + d + t;
    let index = (m > 0).then(|| (c as f64 + 0.5 * t as f64) / m as f64);
    let se = index.map(|h| {
        counts
            .iter()
            .map(|v| {
                ((v[0] as f64 + 0.5 * v[2] as f64 - h * v.iter().sum::<u64>() as f64) / m as f64)
                    .powi(2)
            })
            .sum::<f64>()
            .sqrt()
    });
    Ok(json!({"n":n,"direction":direction,"concordant":c,"discordant":d,"tied_score":t,"tied_time":tied_time,"tied_both":tied_both,"comparable":m,"c_index":index,"se":se}).to_string())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn harrell_ties() {
        let s = r#"{"time":[1,1,1,2,2,3],"event":[1,1,0,1,0,0],"score":[3,3,2,1,1,2]}"#;
        let v: serde_json::Value = serde_json::from_str(&concordance(s, "").unwrap()).unwrap();
        assert_eq!(v["concordant"], 8);
        assert_eq!(v["discordant"], 1);
        assert_eq!(v["tied_score"], 1);
        assert_eq!(v["tied_both"], 1);
        assert_eq!(v["c_index"], 0.85);
        assert!((v["se"].as_f64().unwrap().powi(2) - 0.01925).abs() < 1e-14);
    }
    #[test]
    fn harrell_pair_oracle() {
        // Exhaust all 3-subject combinations of two times, outcomes and scores.
        for code in 0..512 {
            let bits = |shift: usize| {
                (0..3usize)
                    .map(|i| (code >> (3 * i + shift)) & 1)
                    .collect::<Vec<i32>>()
            };
            let (t, e, x) = (bits(0), bits(1), bits(2));
            let mut expected = [0; 5];
            for i in 0..3 {
                for j in i + 1..3 {
                    if t[i] == t[j] && e[i] == 1 && e[j] == 1 {
                        expected[if x[i] == x[j] { 4 } else { 3 }] += 1;
                        continue;
                    }
                    let (a, b) = if (t[i], -e[i]) < (t[j], -e[j]) {
                        (i, j)
                    } else {
                        (j, i)
                    };
                    if e[a] == 1 {
                        expected[match x[a].cmp(&x[b]) {
                            std::cmp::Ordering::Greater => 0,
                            std::cmp::Ordering::Less => 1,
                            std::cmp::Ordering::Equal => 2,
                        }] += 1;
                    }
                }
            }
            let s = json!({"time":t,"event":e,"score":x}).to_string();
            let v: serde_json::Value = serde_json::from_str(&concordance(&s, "").unwrap()).unwrap();
            for (k, count) in [
                "concordant",
                "discordant",
                "tied_score",
                "tied_time",
                "tied_both",
            ]
            .iter()
            .zip(expected)
            {
                assert_eq!(v[*k], count, "{s}");
            }
            assert_eq!(
                v["c_index"].is_null(),
                expected[..3].iter().sum::<i32>() == 0
            );
        }
    }
    #[test]
    fn harrell_invalid() {
        for s in [
            "{}",
            r#"{"time":[1],"event":[1],"score":[]}"#,
            r#"{"time":[1],"event":[2],"score":[0]}"#,
            r#"{"time":[1],"event":[1],"score":[0],"direction":"wrong"}"#,
        ] {
            assert!(concordance(s, "").is_err())
        }
    }
}
