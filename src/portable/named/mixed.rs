//! Raw numeric/string inputs. The inner v2 model owns scaling and prediction.
use super::{fit, predict, schema, Batch, Named, Res, Training};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};

#[derive(Serialize, Deserialize, Clone, Copy)]
#[serde(rename_all = "snake_case")]
enum Numeric {
    Mean,
    Median,
}
#[derive(Serialize, Deserialize, Clone, Copy)]
#[serde(rename_all = "snake_case")]
enum Category {
    Mode,
    Separate,
}
#[derive(Serialize, Deserialize, Clone, Copy, Default)]
#[serde(rename_all = "snake_case")]
enum Unknown {
    #[default]
    Error,
    Baseline,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    columns: Vec<String>,
    rows: Vec<Vec<Value>>,
    categorical: Vec<String>,
    numeric_fill: Numeric,
    category_fill: Category,
    #[serde(default)]
    unknown: Unknown,
    #[serde(default)]
    params: HashMap<String, f64>,
    #[serde(default)]
    target: Vec<Value>,
    #[serde(default)]
    standardize: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Raw {
    columns: Vec<String>,
    rows: Vec<Vec<Value>>,
}
#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Rule {
    Numeric {
        method: Numeric,
        fill: f64,
    },
    // Sorted observed labels. Index zero is always the reference.
    Category {
        levels: Vec<String>,
        missing: Missing,
    },
}
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Missing {
    Mode(String),
    Separate(bool),
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Mixed {
    version: u32,
    columns: Vec<String>,
    rules: Vec<Rule>,
    unknown: Unknown,
    inner: Named,
}

fn learn(input: &Input, j: usize, category: bool) -> Res<Rule> {
    let name = &input.columns[j];
    let observed = input.rows.iter().map(|r| &r[j]).filter(|v| !v.is_null());
    if category {
        let mut counts = BTreeMap::new();
        for v in observed {
            *counts
                .entry(
                    v.as_str()
                        .ok_or_else(|| format!("expected string: {name}"))?,
                )
                .or_insert(0usize) += 1;
        }
        let mode = counts
            .iter()
            .rev()
            .max_by_key(|(_, n)| **n)
            .ok_or_else(|| format!("all missing: {name}"))?
            .0;
        let missing = match input.category_fill {
            Category::Mode => Missing::Mode(mode.to_string()),
            Category::Separate => Missing::Separate(input.rows.iter().any(|r| r[j].is_null())),
        };
        Ok(Rule::Category {
            levels: counts.into_keys().map(String::from).collect(),
            missing,
        })
    } else {
        let mut x = observed
            .map(|v| v.as_f64().ok_or_else(|| format!("expected number: {name}")))
            .collect::<Result<Vec<_>, _>>()?;
        if x.is_empty() {
            return Err(format!("all missing: {name}").into());
        }
        let fill = match input.numeric_fill {
            Numeric::Mean => x.iter().sum::<f64>() / x.len() as f64,
            Numeric::Median => {
                x.sort_unstable_by(f64::total_cmp);
                f64::midpoint(x[(x.len() - 1) / 2], x[x.len() / 2])
            }
        };
        Ok(Rule::Numeric {
            method: input.numeric_fill,
            fill,
        })
    }
}

fn encode(
    columns: &[String],
    rules: &[Rule],
    unknown: Unknown,
    raw: &[String],
    rows: &[Vec<Value>],
) -> Res<Batch> {
    schema(columns)?;
    let indices = schema(raw)?;
    if columns.len() != rules.len()
        || columns.len() != raw.len()
        || rows.is_empty()
        || rows.iter().any(|r| r.len() != raw.len())
    {
        return Err("invalid mixed schema or rows".into());
    }
    let mut names = Vec::new();
    let mut order = Vec::new();
    for (name, rule) in columns.iter().zip(rules) {
        order.push(
            *indices
                .get(name.as_str())
                .ok_or_else(|| format!("missing feature: {name}"))?,
        );
        match rule {
            Rule::Numeric { fill, .. } => {
                if !fill.is_finite() {
                    return Err("invalid fill".into());
                }
                names.push(serde_json::to_string(&(name,))?);
            }
            Rule::Category { levels, missing } => {
                if levels.len() > 1025 {
                    return Err("mixed expansion exceeds 1024 features".into());
                }
                if levels.is_empty()
                    || levels.windows(2).any(|w| w[0] >= w[1])
                    || matches!(missing,Missing::Mode(m) if levels.binary_search(m).is_err())
                {
                    return Err(format!("invalid levels: {name}").into());
                }
                if levels.len() == 1 && !matches!(missing, Missing::Separate(true)) {
                    return Err(format!("constant category: {name}").into());
                }
                for level in levels.iter().skip(1) {
                    names.push(serde_json::to_string(&(name, level))?);
                }
                if matches!(missing, Missing::Separate(true)) {
                    names.push(serde_json::to_string(&(name, Value::Null))?);
                }
            }
        }
    }
    if names.is_empty() || names.len() > 1024 || rows.len() > 10_000_000 / names.len() {
        return Err("mixed expansion exceeds 1024 features or 10000000 cells".into());
    }
    let mut data = Vec::with_capacity(rows.len());
    for row in rows {
        let mut out = Vec::with_capacity(names.len());
        for ((rule, &j), name) in rules.iter().zip(&order).zip(columns) {
            let v = &row[j];
            match rule {
                Rule::Numeric { fill, .. } => out.push(if v.is_null() {
                    *fill
                } else {
                    v.as_f64()
                        .ok_or_else(|| format!("expected number: {name}"))?
                }),
                Rule::Category { levels, missing } => {
                    let index = match (v, missing) {
                        (Value::Null, Missing::Mode(m)) => levels.binary_search(m).ok(),
                        (Value::Null, Missing::Separate(true)) => Some(levels.len()),
                        (Value::Null, Missing::Separate(false)) => None,
                        (Value::String(s), _) => levels.binary_search(s).ok(),
                        _ => return Err(format!("expected string: {name}").into()),
                    };
                    if index.is_none() && matches!(unknown, Unknown::Error) {
                        return Err(format!("unknown category: {name}").into());
                    }
                    let end =
                        levels.len() + usize::from(matches!(missing, Missing::Separate(true)));
                    out.extend((1..end).map(|i| f64::from(index == Some(i))));
                }
            }
        }
        data.push(out);
    }
    Ok(Batch {
        columns: names,
        rows: data,
    })
}

mod design;
pub(in crate::portable) mod diagnostics;
pub(in crate::portable) mod explain;
mod gvif;
pub(in crate::portable) mod count;
pub(in crate::portable) mod logit;
pub(in crate::portable) mod ols;
pub(in crate::portable) mod resampling;
pub(in crate::portable) mod unified;

fn prepare(algo: &str, input: &Input) -> Res<(Vec<Rule>, Batch)> {
    let names = schema(&input.columns)?;
    if names.len() > 1024 {
        return Err("mixed expansion exceeds 1024 features".into());
    }
    if input.rows.is_empty() || input.rows.iter().any(|r| r.len() != names.len()) {
        return Err("invalid training rows".into());
    }
    if !input.categorical.is_empty() {
        schema(&input.categorical)?;
        if input
            .categorical
            .iter()
            .any(|s| !names.contains_key(s.as_str()))
        {
            return Err("unknown categorical column".into());
        }
        if algo == "polynomial_regression"
            && input.params.get("degree").copied() != Some(1.)
            && !input.params.get("lambda").is_some_and(|v| *v > 0.)
        {
            return Err("categorical polynomial powers require positive lambda".into());
        }
    }
    let rules = input
        .columns
        .iter()
        .enumerate()
        .map(|(j, c)| learn(input, j, input.categorical.contains(c)))
        .collect::<Res<Vec<_>>>()?;
    let batch = encode(
        &input.columns,
        &rules,
        input.unknown,
        &input.columns,
        &input.rows,
    )?;
    Ok((rules, batch))
}

pub(in crate::portable) fn train_mixed(algo: &str, json: &str) -> Res<String> {
    Ok(serde_json::to_string(&fit_mixed(
        algo,
        serde_json::from_str(json)?,
    )?)?)
}
fn fit_mixed(algo: &str, input: Input) -> Res<Mixed> {
    let (rules, batch) = prepare(algo, &input)?;
    if algo == "polynomial_regression"
        && input.params.get("degree").copied().unwrap_or(2.) * batch.columns.len() as f64 > 1024.
    {
        return Err("polynomial expansion exceeds 1024 features".into());
    }
    let inner = fit(
        algo,
        Training {
            columns: batch.columns,
            rows: batch.rows,
            params: input.params,
            target: input.target,
            standardize: input.standardize,
        },
    )?;
    Ok(Mixed {
        version: 3,
        columns: input.columns,
        rules,
        unknown: input.unknown,
        inner,
    })
}
pub(in crate::portable) fn predict_mixed(json: &str, input: &str) -> Res<String> {
    let m: Mixed = serde_json::from_str(json)?;
    if m.version != 3 {
        return Err("unsupported mixed version".into());
    }
    score_mixed(m, serde_json::from_str(input)?)
}
fn score_mixed(m: Mixed, raw: Raw) -> Res<String> {
    let batch = encode(&m.columns, &m.rules, m.unknown, &raw.columns, &raw.rows)?;
    if batch.columns != m.inner.columns {
        return Err("inconsistent encoded columns".into());
    }
    predict(m.inner, batch)
}
#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn fitted_values_and_ties() -> Res<()> {
        let mut x: Input = serde_json::from_value(
            json!({"columns":["x","g"],"categorical":["g"],"rows":[[1,"B"],[2,"A"],[6,"A"],[11,"B"],[null,null]],"category_fill":"mode","numeric_fill":"median"}),
        )?;
        for (method, want) in [(Numeric::Median, 4.), (Numeric::Mean, 5.)] {
            x.numeric_fill = method;
            let rules = [learn(&x, 0, false)?, learn(&x, 1, true)?];
            let batch = encode(&x.columns, &rules, Unknown::Error, &x.columns, &x.rows)?;
            assert_eq!(batch.rows[4], vec![want, 0.]);
            assert_eq!(batch.rows[0], vec![1., 1.]);
        }
        Ok(())
    }
    #[test]
    fn missing_is_distinct_from_literal_null() -> Res<()> {
        let names = ["g".to_string()];
        let rules = [Rule::Category {
            levels: vec!["A".into(), "null".into()],
            missing: Missing::Separate(true),
        }];
        let rows = vec![vec![json!(null)], vec![json!("null")], vec![json!("Z")]];
        assert!(encode(&names, &rules, Unknown::Error, &names, &rows).is_err());
        let b = encode(&names, &rules, Unknown::Baseline, &names, &rows)?;
        assert_eq!(b.rows, vec![vec![0., 1.], vec![1., 0.], vec![0., 0.]]);
        Ok(())
    }
}
