//! Finite grid search. A fixed candidate sample is shared by every outer fold.
use super::{binary_algorithm, fit_mixed, multi, run, Input, Res, Split};
use crate::portable::named::validate_params;
use rand::{rngs::StdRng, seq::SliceRandom, SeedableRng};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    data: Input,
    seed: u64,
    k: usize,
    outer_k: Option<usize>,
    metric: String,
    candidates: Vec<Grid>,
    random_trials: Option<usize>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Grid {
    algorithm: String,
    #[serde(default)]
    grid: BTreeMap<String, Vec<f64>>,
}
#[derive(Clone, PartialEq, Serialize)]
pub(super) struct Candidate {
    pub(super) algorithm: String,
    pub(super) params: BTreeMap<String, f64>,
}
#[derive(Serialize)]
pub(super) struct Trial {
    #[serde(flatten)]
    pub(super) candidate: Candidate,
    score: f64,
}
pub(super) struct Search {
    pool: Vec<Candidate>,
    k: usize,
    path: String,
    minimize: bool,
}

fn expand(grids: Vec<Grid>, metric: &str) -> Res<Vec<Candidate>> {
    let mut pool = Vec::new();
    for Grid { algorithm, grid } in grids {
        if algorithm == "pca" {
            return Err("tuning requires supervised models".into());
        }
        let valid = if multi::supported(&algorithm) {
            matches!(metric, "macro_f1" | "accuracy" | "log_loss")
        } else if binary_algorithm(&algorithm) {
            matches!(metric, "roc_auc" | "f1" | "brier")
        } else {
            matches!(metric, "rmse" | "mae" | "r2")
        };
        if !valid {
            return Err(format!("incompatible metric {metric} for {algorithm}").into());
        }
        // Bound Cartesian expansion even for grids with many one-value axes.
        if grid.len() > 4 {
            return Err("too many parameter axes".into());
        }
        let mut combinations = vec![BTreeMap::new()];
        for (name, values) in grid {
            if values.is_empty() || values.len() > (1024 - pool.len()) / combinations.len() {
                return Err("empty axis or grid exceeds 1024 combinations".into());
            }
            let mut next = Vec::new();
            for params in combinations {
                for &v in &values {
                    let mut p = params.clone();
                    p.insert(name.clone(), v);
                    next.push(p)
                }
            }
            combinations = next;
        }
        for params in combinations {
            validate_params(
                &algorithm,
                &params.iter().map(|(k, v)| (k.clone(), *v)).collect(),
            )?;
            let candidate = Candidate {
                algorithm: algorithm.clone(),
                params,
            };
            if pool.len() >= 1024 || pool.contains(&candidate) {
                return Err("duplicate candidate or grid exceeds 1024 combinations".into());
            }
            pool.push(candidate);
        }
    }
    if pool.is_empty() {
        return Err("empty candidate list".into());
    }
    Ok(pool)
}
impl Search {
    pub(super) fn rank(&self, data: &mut Input, seed: u64) -> Res<Vec<Trial>> {
        let mut board = Vec::new();
        let mut assignment = None;
        for (i, c) in self.pool.iter().enumerate() {
            data.params = c.params.iter().map(|(k, v)| (k.clone(), *v)).collect();
            let result = run(
                &c.algorithm,
                data,
                seed,
                1,
                Split::Kfold { k: self.k },
                None,
            )
            .map_err(|e| format!("candidate {i} ({}): {e}", c.algorithm))?;
            let validation = &result["runs"][0];
            let ids = &validation["fold_id"];
            if assignment.get_or_insert_with(|| ids.clone()) != ids {
                return Err("candidate fold mismatch".into());
            }
            let score = validation["evaluation"]
                .pointer(&self.path)
                .and_then(Value::as_f64)
                .filter(|s| s.is_finite())
                .ok_or_else(|| format!("undefined objective for candidate {i}"))?;
            board.push(Trial {
                candidate: c.clone(),
                score,
            });
        }
        board.sort_by(|a, b| {
            let order = a.score.total_cmp(&b.score);
            if self.minimize {
                order
            } else {
                order.reverse()
            }
        });
        Ok(board)
    }
}
pub(in crate::portable) fn tune(input: &str, _: &str) -> Res<String> {
    let Request {
        mut data,
        seed,
        k,
        outer_k,
        metric,
        candidates,
        random_trials,
    } = serde_json::from_str(input)?;
    if !data.params.is_empty() {
        return Err("put parameters in candidate grids only".into());
    }
    Split::Kfold { k }.folds()?;
    if let Some(k) = outer_k {
        Split::Kfold { k }.folds()?;
    }
    let mut pool = expand(candidates, &metric)?;
    let grid_size = pool.len();
    if let Some(n) = random_trials {
        if !(1..=grid_size).contains(&n) {
            return Err("random_trials outside grid".into());
        }
        pool.shuffle(&mut StdRng::seed_from_u64(seed ^ 0xb7e151628aed2a6b));
        pool.truncate(n);
    }
    // One refit after each outer search and one after the final full-data search.
    let fits = (pool.len() * k + 1) * (outer_k.unwrap_or(0) + 1);
    if fits > 500 {
        return Err("search exceeds 500 fits including refits".into());
    }
    let path = match metric.as_str() {
        "macro_f1" => "/macro/f1".into(),
        "f1" => "/metrics/f1".into(),
        _ => format!("/{metric}"),
    };
    let minimize = matches!(metric.as_str(), "rmse" | "mae" | "brier" | "log_loss");
    let search = Search {
        pool,
        k,
        path,
        minimize,
    };
    let nested = if let Some(k) = outer_k {
        Some(run(
            &search.pool[0].algorithm,
            &data,
            seed ^ 0x9e3779b97f4a7c15,
            1,
            Split::Kfold { k },
            Some(&search),
        )?)
    } else {
        None
    };
    let board = search.rank(&mut data, seed)?;
    let best = &board[0].candidate;
    data.params = best.params.iter().map(|(k, v)| (k.clone(), *v)).collect();
    let model = crate::train::tree::with_seed(seed, || fit_mixed(&best.algorithm, data))?;
    Ok(json!({"seed":seed,"k":k,"metric":metric,"direction":if minimize{"minimize"}else{"maximize"},"grid_size":grid_size,"fits":fits,"leaderboard":board,"best":board[0],"model":model,"nested":nested}).to_string())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn expansion_order_and_invalid_axes() -> Res<()> {
        let grid = serde_json::from_str(
            r#"[{"algorithm":"decision_tree","grid":{"min_samples_leaf":[3,1],"max_depth":[2,4]}}]"#,
        )?;
        let pool = expand(grid, "rmse")?;
        let pairs: Vec<_> = pool
            .iter()
            .map(|c| (c.params["max_depth"], c.params["min_samples_leaf"]))
            .collect();
        assert_eq!(pairs, [(2., 3.), (2., 1.), (4., 3.), (4., 1.)]);
        assert!(expand(
            serde_json::from_str(
                r#"[{"algorithm":"rf_classifier","grid":{"n_estimators":[3,0]}}]"#
            )?,
            "f1"
        )
        .is_err());
        Ok(())
    }
    #[test]
    fn reject_before_training() {
        let request = json!({"data":{"columns":["x"],"rows":[],"target":[],"categorical":[],"numeric_fill":"mean","category_fill":"mode"},"seed":7,"metric":"mae","k":100,"outer_k":4,"candidates":[{"algorithm":"linear_regression"}]});
        assert!(tune(&request.to_string(), "")
            .unwrap_err()
            .to_string()
            .contains("500 fits"));
    }
}
