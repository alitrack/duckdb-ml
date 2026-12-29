//! Each split fits a fresh mixed pipeline. No full-data preprocessing or registry entries.
use super::{fit_mixed, score_mixed, Input, Raw, Res};
use crate::portable::multi;
use rand::{rngs::StdRng, seq::SliceRandom, RngCore, SeedableRng};
use serde::Deserialize;
use serde_json::{json, Value};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    data: Input,
    seed: u64,
    #[serde(default = "one")]
    repeats: usize,
    split: Split,
}
fn one() -> usize {
    1
}
#[derive(Deserialize, Clone, Copy)]
#[serde(tag = "method", rename_all = "snake_case", deny_unknown_fields)]
enum Split {
    Kfold { k: usize },
    Holdout { test_fraction: f64 },
}

fn binary_algorithm(algo: &str) -> bool {
    matches!(
        algo,
        "logistic_regression" | "rf_classifier" | "tree_classifier" | "xgboost_binary"
    )
}

fn targets(algo: &str, y: &[Value]) -> Res<(Vec<f64>, Option<Value>)> {
    match algo {
        _ if binary_algorithm(algo) => {
            let classes = if y.iter().all(Value::is_string) {
                let mut levels: Vec<_> = y.iter().filter_map(Value::as_str).collect();
                levels.sort_unstable();
                levels.dedup();
                if levels.len() != 2 {
                    return Err("expected two string classes".into());
                }
                json!(levels)
            } else {
                json!([0, 1])
            };
            let labels = y
                .iter()
                .map(|v| {
                    if v.is_string() && classes[0].is_string() {
                        Ok(f64::from(v == &classes[1]))
                    } else {
                        v.as_f64()
                            .filter(|&a| a == 0. || a == 1.)
                            .ok_or("expected binary 0/1 or two string classes")
                    }
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok((labels, Some(classes)))
        }
        "linear_regression"
        | "ridge_regression"
        | "lasso_regression"
        | "elastic_net"
        | "robust"
        | "polynomial_regression"
        | "decision_tree"
        | "random_forest"
        | "xgboost_regression" => Ok((
            y.iter()
                .map(|v| v.as_f64().ok_or("numeric target required"))
                .collect::<Result<_, _>>()?,
            None,
        )),
        _ => Err("unsupported resampling algorithm".into()),
    }
}

impl Split {
    fn folds(self) -> Res<usize> {
        match self {
            Self::Kfold { k } if (2..=100).contains(&k) => Ok(k),
            Self::Holdout { test_fraction } if test_fraction > 0. && test_fraction < 1. => Ok(1),
            _ => Err("expected k in 2..100 or test_fraction strictly between 0 and 1".into()),
        }
    }
    // Rotate the remainder between strata so total fold sizes also differ by at most one.
    fn assign(self, y: &[f64], strata: usize, rng: &mut StdRng) -> Res<Vec<Option<usize>>> {
        let mut out = vec![None; y.len()];
        let mut offset = 0;
        for class in 0..strata {
            let mut ids: Vec<_> = (0..y.len())
                .filter(|&i| strata == 1 || y[i] == class as f64)
                .collect();
            ids.shuffle(rng);
            match self {
                Self::Kfold { k } => {
                    if ids.len() < k {
                        return Err("each stratum needs at least k rows".into());
                    }
                    for i in ids {
                        out[i] = Some(offset % k);
                        offset += 1;
                    }
                }
                Self::Holdout { test_fraction } => {
                    let n = (ids.len() as f64 * test_fraction).round() as usize;
                    if n == 0 || n >= ids.len() {
                        return Err("empty training or test stratum after rounding".into());
                    }
                    for &i in &ids[..n] {
                        out[i] = Some(0);
                    }
                }
            }
        }
        Ok(out)
    }
}

pub(in crate::portable) fn metrics(y: &[f64], pred: &[f64], binary: bool) -> Res<Value> {
    if y.is_empty() || y.len() != pred.len() {
        return Err("missing validation rows".into());
    }
    if binary {
        let request = json!({"target":y,"positive_probability":pred});
        let result: Value = serde_json::from_str(&crate::portable::binary::evaluate(
            &request.to_string(),
            "",
        )?)?;
        // Avoid treating correlated OOF scores as independent observations for inference.
        return Ok(
            json!({"roc_auc":result["roc_auc"],"average_precision":result["average_precision"],"brier":result["brier"],"metrics":result["metrics"]}),
        );
    }
    let n = y.len() as f64;
    let mean = y.iter().sum::<f64>() / n;
    let mut sst = 0.;
    let mut sse = 0.;
    let mut abs = 0.;
    for (&a, &b) in y.iter().zip(pred) {
        sst += (a - mean).powi(2);
        sse += (a - b).powi(2);
        abs += (a - b).abs();
    }
    let r2 = (sst > 0. && y.iter().any(|v| *v != y[0])).then(|| 1. - sse / sst);
    if !sst.is_finite()
        || !sse.is_finite()
        || !abs.is_finite()
        || r2.is_some_and(|v| !v.is_finite())
    {
        return Err("non-finite validation metric".into());
    }
    Ok(json!({"mse":sse/n,"rmse":(sse/n).sqrt(),"mae":abs/n,"r2":r2}))
}

pub(in crate::portable) mod tuning;
fn subset(d: &Input, train: &[usize]) -> Input {
    let rows = |ids: &[usize]| ids.iter().map(|&i| d.rows[i].clone()).collect();
    Input {
        columns: d.columns.clone(),
        rows: rows(train),
        categorical: d.categorical.clone(),
        numeric_fill: d.numeric_fill,
        category_fill: d.category_fill,
        unknown: d.unknown,
        params: d.params.clone(),
        target: train.iter().map(|&i| d.target[i].clone()).collect(),
        standardize: d.standardize,
    }
}
fn fit_fold(
    algo: &str,
    d: &Input,
    train: &[usize],
    test: &[usize],
    seed: u64,
    classes: Option<&Value>,
    params: Option<&std::collections::BTreeMap<String, f64>>,
) -> Res<Vec<Value>> {
    let mut input = subset(d, train);
    if let Some(p) = params {
        input.params = p.iter().map(|(k, v)| (k.clone(), *v)).collect()
    }
    let fitted = crate::train::tree::with_seed(seed, || fit_mixed(algo, input))?;
    let output: Value = serde_json::from_str(&score_mixed(
        fitted,
        Raw {
            columns: d.columns.clone(),
            rows: test.iter().map(|&i| d.rows[i].clone()).collect(),
        },
    )?)?;
    let key = if let Some(c) = classes {
        if output["classes"] != *c {
            return Err("inconsistent class order".into());
        }
        if multi::supported(algo) {
            "probabilities"
        } else {
            "positive_probability"
        }
    } else {
        "predictions"
    };
    let values: Vec<Value> = serde_json::from_value(output[key].clone())?;
    if values.len() != test.len() {
        return Err("invalid validation predictions".into());
    }
    Ok(values)
}

pub(in crate::portable) fn resample(algo: &str, input: &str) -> Res<String> {
    let Request {
        data,
        seed,
        repeats,
        split,
    } = serde_json::from_str(input)?;
    Ok(run(algo, &data, seed, repeats, split, None)?.to_string())
}
fn run(
    algo: &str,
    data: &Input,
    seed: u64,
    repeats: usize,
    split: Split,
    search: Option<&tuning::Search>,
) -> Res<Value> {
    let n = data.rows.len();
    let k = split.folds()?;
    if n < 2 || n != data.target.len() {
        return Err("need at least two rows and matching targets".into());
    }
    if !(1..=100).contains(&repeats) || repeats * k > 500 || n > 1_000_000 / repeats {
        return Err("limits: 1..100 repeats, 500 fits and 1000000 rows across repeats".into());
    }
    let multi = multi::supported(algo);
    let (y, classes) = if multi {
        let (c, y) = multi::encode(&data.target)?;
        if n * repeats > 10_000_000 / c.len() || repeats * k * c.len().pow(2) > 5_000_000 {
            return Err("multiclass output exceeds probability or confusion matrix limit".into());
        }
        (y, Some(Value::Array(c)))
    } else {
        targets(algo, &data.target)?
    };
    let strata = classes
        .as_ref()
        .and_then(Value::as_array)
        .map_or(1, Vec::len);
    let evaluate = |ids: &[usize], pred: &[Value]| -> Res<Value> {
        if multi {
            let labels: Vec<_> = ids.iter().map(|&i| data.target[i].clone()).collect();
            let rows: Vec<Vec<f64>> = serde_json::from_value(json!(pred))?;
            return multi::evaluation::evaluate(
                classes
                    .as_ref()
                    .and_then(Value::as_array)
                    .ok_or("missing classes")?,
                &labels,
                &rows,
            );
        }
        let truth: Vec<_> = ids.iter().map(|&i| y[i]).collect();
        let values = pred
            .iter()
            .map(|v| v.as_f64().ok_or("invalid scalar score"))
            .collect::<Result<Vec<_>, _>>()?;
        metrics(&truth, &values, classes.is_some())
    };
    let stratified = classes.is_some();
    let mut rng = StdRng::seed_from_u64(seed);
    let mut runs = Vec::new();
    for repeat in 0..repeats {
        let assignment = split.assign(&y, strata, &mut rng)?;
        let mut scores = vec![None; n];
        let mut folds = Vec::new();
        for f in 0..k {
            let (test, train): (Vec<_>, Vec<_>) = (0..n).partition(|&i| assignment[i] == Some(f));
            let model_seed = rng.next_u64();
            let ranking;
            let mut choice = None;
            let (method, params) = if let Some(search) = search {
                // The inner search receives only the outer training rows.
                let mut inner = subset(data, &train);
                ranking = search.rank(&mut inner, model_seed)?;
                let best = &ranking[0];
                choice = Some(json!(best));
                (
                    best.candidate.algorithm.as_str(),
                    Some(&best.candidate.params),
                )
            } else {
                (algo, None)
            };
            let pred = fit_fold(
                method,
                data,
                &train,
                &test,
                model_seed,
                classes.as_ref(),
                params,
            )
            .map_err(|e| format!("repeat {repeat} fold {f}: {e}"))?;
            let evaluation = evaluate(&test, &pred)?;
            for (&i, v) in test.iter().zip(pred) {
                scores[i] = Some(v);
            }
            let mut fold =
                json!({"fold":f,"train_n":train.len(),"test_n":test.len(),"evaluation":evaluation});
            if let Some(best) = choice {
                fold["inner_best"] = best;
                fold["inner_seed"] = json!(model_seed);
            }
            folds.push(fold);
        }
        if scores
            .iter()
            .zip(&assignment)
            .any(|(v, f)| v.is_some() != f.is_some())
        {
            return Err("incomplete validation coverage".into());
        }
        let (ids, pred): (Vec<_>, Vec<_>) = scores
            .iter()
            .enumerate()
            .filter_map(|(i, v)| v.clone().map(|x| (i, x)))
            .unzip();
        let evaluation = evaluate(&ids, &pred)?;
        runs.push(json!({"repeat":repeat,"fold_id":assignment,"scores":scores,"folds":folds,"evaluation":evaluation}));
    }
    Ok(
        json!({"algorithm":if search.is_some(){"nested_search"}else{algo},"seed":seed,"classes":classes,"stratified":stratified,"score_kind":if multi{"probabilities"}else if stratified{"positive_probability"}else{"prediction"},"runs":runs}),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn imbalanced_remainders() -> Res<()> {
        let mut rng = StdRng::seed_from_u64(11);
        for k in 2..=9 {
            for neg in k..=2 * k {
                for pos in k..=2 * k {
                    let mut y = vec![0.; neg];
                    y.resize(neg + pos, 1.);
                    let ids = Split::Kfold { k }.assign(&y, 2, &mut rng)?;
                    for group in [&ids[..], &ids[..neg], &ids[neg..]] {
                        let mut counts = vec![0; k];
                        for id in group {
                            counts[id.ok_or("unassigned")?] += 1;
                        }
                        assert!(counts.iter().max().unwrap() - counts.iter().min().unwrap() <= 1);
                    }
                }
            }
        }
        Ok(())
    }
    #[test]
    fn regression_boundaries() -> Res<()> {
        assert_eq!(metrics(&[1., 1.], &[0., 2.], false)?["r2"], Value::Null);
        assert_eq!(metrics(&[1., 2.], &[3., 4.], false)?["r2"], -15.);
        assert!(metrics(&[f64::MAX], &[-f64::MAX], false).is_err());
        Ok(())
    }
    #[test]
    fn seeded_forests_are_isolated() -> Res<()> {
        let request=json!({"seed":7,"split":{"method":"kfold","k":3},"data":{"columns":["x"],"categorical":[],"numeric_fill":"mean","category_fill":"mode","rows":[[1],[2],[3],[4],[5],[6],[7],[8],[9],[10],[11],[12]],"target":[0,1,1,0,0,1,0,0,1,1,0,1],"params":{"n_estimators":13}}}).to_string();
        let result = resample("rf_classifier", &request)?;
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let req = request.clone();
                std::thread::spawn(move || resample("rf_classifier", &req).unwrap())
            })
            .collect();
        for h in handles {
            assert_eq!(h.join().unwrap(), result)
        }
        Ok(())
    }
}
