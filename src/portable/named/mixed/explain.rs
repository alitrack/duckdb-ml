//! Explanations use saved preprocessing and operate on whole raw features.
mod local;
use super::{resampling::metrics, score_mixed, Mixed, Raw, Res};
use crate::portable::{multi, Payload};
pub(in crate::portable) use local::explain;
use rand::{rngs::StdRng, seq::SliceRandom, SeedableRng};
use serde::Deserialize;
use serde_json::{json, Value};

fn load(model: &str) -> Res<Mixed> {
    let m: Mixed = serde_json::from_str(model)?;
    if m.version != 3 || matches!(m.inner.model, Payload::Pca { .. }) {
        return Err("expected supervised mixed v3 model".into());
    }
    Ok(m)
}
fn score(model: &str, columns: &[String], rows: &[Vec<Value>]) -> Res<Value> {
    Ok(serde_json::from_str(&score_mixed(
        load(model)?,
        Raw {
            columns: columns.to_vec(),
            rows: rows.to_vec(),
        },
    )?)?)
}
fn budget(model: &str, n: usize, calls: usize) -> Res<()> {
    let m = load(model)?;
    let outputs = match &m.inner.model {
        Payload::Multiclass { classifier } => classifier.classes.len(),
        _ => 1,
    };
    let width = m.inner.columns.len().max(outputs).max(1);
    if calls > 4096 || n == 0 || n > 10_000_000 / width / calls || model.len() > 512_000_000 / calls
    {
        return Err("explanation exceeds work budget or empty input".into());
    }
    Ok(())
}
fn finite(v: f64) -> Res<f64> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err("non-finite explanation".into())
    }
}
fn mean(v: &[f64]) -> Res<f64> {
    finite(v.iter().sum::<f64>() / v.len() as f64)
}
fn index(c: &[String], name: &str) -> Res<usize> {
    c.iter()
        .position(|v| v == name)
        .ok_or_else(|| format!("unknown feature: {name}").into())
}
fn selected(output: &Value, class: &Option<Value>) -> Res<(Option<usize>, Vec<f64>)> {
    if output.get("probabilities").is_some() {
        let j = output["classes"]
            .as_array()
            .and_then(|c| c.iter().position(|v| Some(v) == class.as_ref()))
            .ok_or("select a known multiclass label with class")?;
        let p = output["probabilities"]
            .as_array()
            .ok_or("missing probabilities")?
            .iter()
            .map(|r| r[j].as_f64().ok_or("missing probability"))
            .collect::<Result<_, _>>()?;
        Ok((Some(j), p))
    } else {
        if class.is_some() {
            return Err("class only applies to multiclass models".into());
        }
        let v = output
            .get("positive_probability")
            .unwrap_or(&output["predictions"]);
        Ok((None, serde_json::from_value(v.clone())?))
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Curve {
    columns: Vec<String>,
    rows: Vec<Vec<Value>>,
    feature: String,
    grid: Vec<Value>,
    class: Option<Value>,
    #[serde(default)]
    ice: bool,
}
pub(in crate::portable) fn dependence(model: &str, input: &str) -> Res<String> {
    let Curve {
        columns,
        mut rows,
        feature,
        grid,
        class,
        ice,
    } = serde_json::from_str(input)?;
    if grid.is_empty() || grid.len() > 256 {
        return Err("grid requires 1..256 values".into());
    }
    budget(model, rows.len(), grid.len() + 1)?;
    let j = index(&columns, &feature)?;
    let base = score(model, &columns, &rows)?;
    selected(&base, &class)?;
    let mut points = Vec::new();
    for v in grid {
        for r in &mut rows {
            r[j] = v.clone()
        }
        let (_, values) = selected(&score(model, &columns, &rows)?, &class)?;
        let mut point = json!({"value":v,"mean":mean(&values)?});
        if ice {
            point["ice"] = json!(values)
        }
        points.push(point);
    }
    Ok(json!({"feature":feature,"classes":base["classes"],"class":class.unwrap_or_else(||base["classes"][1].clone()),"points":points}).to_string())
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Permutation {
    columns: Vec<String>,
    rows: Vec<Vec<Value>>,
    target: Vec<Value>,
    features: Option<Vec<String>>,
    metric: String,
    repeats: usize,
    seed: u64,
}
fn objective(out: &Value, y: &[Value], metric: &str) -> Res<f64> {
    let (eval, key) = if out.get("probabilities").is_some() {
        let rows: Vec<Vec<f64>> = serde_json::from_value(out["probabilities"].clone())?;
        (
            multi::evaluation::evaluate(
                out["classes"].as_array().ok_or("missing labels")?,
                y,
                &rows,
            )?,
            match metric {
                "macro_f1" => "/macro/f1",
                "accuracy" => "/accuracy",
                "log_loss" => "/log_loss",
                _ => return Err("invalid multiclass metric".into()),
            },
        )
    } else {
        let (_, p) = selected(out, &None)?;
        let binary = out.get("positive_probability").is_some();
        let target = if binary {
            y.iter()
                .map(|v| {
                    if v == &out["classes"][0]
                        || (out["classes"][0].is_number() && v.as_f64() == Some(0.))
                    {
                        Ok(0.)
                    } else if v == &out["classes"][1]
                        || (out["classes"][1].is_number() && v.as_f64() == Some(1.))
                    {
                        Ok(1.)
                    } else {
                        Err("unknown binary label")
                    }
                })
                .collect::<Result<Vec<_>, _>>()?
        } else {
            serde_json::from_value(json!(y))?
        };
        (
            metrics(&target, &p, binary)?,
            match (binary, metric) {
                (true, "roc_auc") => "/roc_auc",
                (true, "f1") => "/metrics/f1",
                (true, "brier") => "/brier",
                (false, "rmse") => "/rmse",
                (false, "mae") => "/mae",
                (false, "r2") => "/r2",
                _ => return Err("incompatible metric".into()),
            },
        )
    };
    eval.pointer(key)
        .and_then(Value::as_f64)
        .ok_or_else(|| "undefined metric".into())
}
pub(in crate::portable) fn importance(model: &str, input: &str) -> Res<String> {
    let Permutation {
        columns,
        mut rows,
        target,
        features,
        metric,
        repeats,
        seed,
    } = serde_json::from_str(input)?;
    let features = match features {
        Some(f) => f,
        None => load(model)?.columns,
    };
    super::schema(&features)?;
    if !(1..=100).contains(&repeats)
        || features.len() > 1024
        || rows.len() != target.len()
        || rows.len() < 2
    {
        return Err(
            "need matching targets, 2+ rows, 1..100 repeats and at most 1024 features".into(),
        );
    }
    budget(model, rows.len(), features.len() * repeats + 1)?;
    let baseline = objective(&score(model, &columns, &rows)?, &target, &metric)?;
    let loss = matches!(metric.as_str(), "mae" | "rmse" | "brier" | "log_loss");
    let mut result = Vec::new();
    for feature in features {
        let j = index(&columns, &feature)?;
        let mut rng = StdRng::seed_from_u64(seed);
        let original: Vec<_> = rows.iter().map(|r| r[j].clone()).collect();
        let mut delta = Vec::new();
        for _ in 0..repeats {
            let mut perm = original.clone();
            perm.shuffle(&mut rng);
            for (r, v) in rows.iter_mut().zip(perm) {
                r[j] = v
            }
            let after = objective(&score(model, &columns, &rows)?, &target, &metric)?;
            delta.push(finite(if loss {
                after - baseline
            } else {
                baseline - after
            })?);
        }
        for (r, v) in rows.iter_mut().zip(original) {
            r[j] = v
        }
        let avg = mean(&delta)?;
        let sd = if repeats > 1 {
            Some(finite(
                (delta.iter().map(|v| (v - avg).powi(2)).sum::<f64>() / (repeats - 1) as f64)
                    .sqrt(),
            )?)
        } else {
            None
        };
        result.push(json!({"feature":feature,"importance":avg,"sd":sd,"deltas":delta}));
    }
    Ok(json!({"seed":seed,"metric":metric,"baseline":baseline,"features":result}).to_string())
}
