//! Greedy AIC search over a fixed complete numeric cohort.
use super::{
    named::mixed::{logit::logit_summary, ols::ols_summary},
    Res,
};
use crate::train::cox::{self, Ties};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashSet;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    family: String,
    direction: String,
    columns: Vec<String>,
    rows: Vec<Vec<f64>>,
    target: Vec<f64>,
    start: Option<Vec<String>>,
    time: Option<Vec<f64>>,
    ties: Option<Ties>,
}
struct Fit {
    score: f64,
    report: Value,
}
impl Request {
    fn names(&self, cols: &[usize]) -> Vec<&str> {
        cols.iter().map(|&i| self.columns[i].as_str()).collect()
    }
    fn fit(&self, cols: &[usize]) -> Res<Fit> {
        let n = self.target.len() as f64;
        let p = cols.len() as f64;
        let (score, report) = if cols.is_empty() {
            let mean = self.target.iter().sum::<f64>() / n;
            match self.family.as_str() {
                "ols" => {
                    // Center offsets first, matching the full OLS solver for large baselines.
                    let base = self.target[0];
                    let shift = self.target.iter().map(|y| y - base).sum::<f64>() / n;
                    let mean = base + shift;
                    let rss = self
                        .target
                        .iter()
                        .map(|y| (y - base - shift).powi(2))
                        .sum::<f64>();
                    (
                        n * (rss.ln() - n.ln()) + 2.,
                        json!({"intercept":mean,"rss":rss}),
                    )
                }
                "logit" => {
                    let ll = n * (mean * mean.ln() + (1. - mean) * (-mean).ln_1p());
                    (
                        -2. * ll + 2.,
                        json!({"intercept":(mean/(1.-mean)).ln(),"log_likelihood":ll}),
                    )
                }
                _ => {
                    let ll = cox::null_loglik(
                        &self.rows,
                        self.time.as_deref().ok_or("missing time")?,
                        &self.target,
                        self.ties.unwrap_or_default(),
                    )?;
                    (-2. * ll, json!({"loglik":ll,"terms":[]}))
                }
            }
        } else {
            let x: Vec<Vec<f64>> = self
                .rows
                .iter()
                .map(|row| cols.iter().map(|&j| row[j]).collect())
                .collect();
            if let Some(t) = &self.time {
                let r = cox::summary_with_ties(&x, t, &self.target, self.ties.unwrap_or_default())?;
                (
                    2. * (p - r["loglik"].as_f64().ok_or("missing partial likelihood")?),
                    r,
                )
            } else {
                let q =
                    json!({"columns":self.names(cols),"rows":x,"target":self.target}).to_string();
                if self.family == "ols" {
                    let r: Value = serde_json::from_str(&ols_summary(&q, "")?)?;
                    let sigma = r["sigma"].as_f64().ok_or("missing sigma")?;
                    (
                        n * (2. * sigma.ln() + ((n - p - 1.) / n).ln()) + 2. * (p + 1.),
                        r,
                    )
                } else {
                    let r: Value = serde_json::from_str(&logit_summary(&q, "")?)?;
                    (r["aic"].as_f64().ok_or("missing logistic AIC")?, r)
                }
            }
        };
        if !score.is_finite() {
            return Err("nonfinite step AIC".into());
        }
        Ok(Fit { score, report })
    }
}

pub(super) fn step_aic(raw: &str, _: &str) -> Res<String> {
    let q: Request = serde_json::from_str(raw)?;
    let p = q.columns.len();
    let n = q.rows.len();
    let cox = q.family == "cox";
    if !matches!(q.family.as_str(), "ols" | "logit" | "cox")
        || !matches!(q.direction.as_str(), "forward" | "backward" | "both")
        || cox != q.time.is_some()
        || (!cox && q.ties.is_some())
    {
        return Err("expected ols/logit/cox and forward/backward/both, time and ties only for Cox (time required)".into());
    }
    if !(1..=32).contains(&p)
        || n <= p + 1
        || q.target.len() != n
        || q.rows.iter().any(|r| r.len() != p)
        || q.columns.iter().any(|s| s.trim().is_empty())
        || q.columns.iter().collect::<HashSet<_>>().len() != p
    {
        return Err("expected 1..32 unique columns, aligned rows and n > p+1".into());
    }
    if q.family != "ols"
        && (q.target.iter().any(|&y| y != 0. && y != 1.)
            || !q.target.contains(&1.)
            || (!cox && !q.target.contains(&0.)))
    {
        return Err("invalid binary response or event indicator".into());
    }
    let initial = q.start.as_ref().unwrap_or(&q.columns);
    let mut cols: Vec<_> = (0..p)
        .filter(|&j| initial.contains(&q.columns[j]))
        .collect();
    if cols.len() != initial.len() {
        return Err("unknown or duplicate starting column".into());
    }
    let mut fit = q.fit(&cols)?;
    let mut path = vec![json!({"action":"start","columns":q.names(&cols),"score":fit.score})];
    loop {
        let mut best = fit.score;
        let mut update = None;
        let mut drop1 = Vec::new();
        // Always evaluate deletions for the final drop-one table, even in forward mode.
        for add in [false, true] {
            if add && q.direction == "backward" {
                continue;
            }
            for j in 0..p {
                if cols.contains(&j) == add {
                    continue;
                }
                let next: Vec<_> = (0..p)
                    .filter(|i| if *i == j { add } else { cols.contains(i) })
                    .collect();
                let trial = q
                    .fit(&next)
                    .map_err(|e| format!("candidate {:?}: {e}", q.names(&next)))?;
                if !add {
                    drop1.push(json!({"term":q.columns[j],"score":trial.score,"delta":trial.score-fit.score}));
                }
                if (add || q.direction != "forward") && trial.score < best - 1e-9 {
                    best = trial.score;
                    update = Some((next, trial, add, j));
                }
            }
        }
        let Some((next, trial, add, j)) = update else {
            return Ok(json!({"family":q.family,"direction":q.direction,"ties":if cox {Some(q.ties.unwrap_or_default())}else{None},"n":n,"selected":q.names(&cols),"score":fit.score,"path":path,"drop1":drop1,"report":fit.report}).to_string());
        };
        if path.len() > 100 {
            return Err("step AIC exceeded 100 moves".into());
        }
        cols = next;
        fit = trial;
        path.push(json!({"action":if add{"add"}else{"drop"},"term":q.columns[j],"columns":q.names(&cols),"score":fit.score}));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn directions_and_empty_model() -> Res<()> {
        let mut req = json!({"family":"ols","columns":["x","z"],"rows":[[0,0],[1,1],[2,0],[3,1],[4,0],[5,1]],"target":[1,3,5,6,8,11],"direction":"forward"});
        let fit =
            |v: &Value| -> Res<Value> { Ok(serde_json::from_str(&step_aic(&v.to_string(), "")?)?) };
        assert_eq!(fit(&req)?["path"].as_array().ok_or("path")?.len(), 1);
        req["start"] = json!([]);
        assert_eq!(fit(&req)?["path"][1]["term"], "x");
        req["target"] = json!([1, 0, 1, 0, 1, 0]);
        req["rows"] = json!([[0, 0], [1, 1], [2, 1], [3, 0], [4, 0], [5, 1]]);
        assert_eq!(fit(&req)?["selected"], json!([]));
        for bad in [json!(["x", "x"]), json!(["no"])] {
            req["start"] = bad;
            assert!(fit(&req).is_err());
        }
        req["start"] = json!([]);
        req["rows"][1][0] = Value::Null;
        assert!(fit(&req).is_err());
        Ok(())
    }
}
