//! Class index is the probability column throughout training and scoring.
pub(super) mod evaluation;
use super::Res;
use crate::train::{
    gbdt, multilogistic,
    tree::{predict_tree, RandomForestClassifier, TreeNode, TreeParams},
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
pub(super) fn supported(a: &str) -> bool {
    matches!(a, "multilogistic" | "rf_multiclass" | "xgboost_multiclass")
}
fn check_labels(v: &[Value]) -> Res<()> {
    if v.iter().all(|x| x.as_str().is_some_and(|s| !s.is_empty()))
        || v.iter().all(|x| {
            x.as_i64()
                .is_some_and(|i| i.unsigned_abs() <= 9007199254740991)
        })
    {
        Ok(())
    } else {
        Err("use nonempty strings or safe integer labels".into())
    }
}
pub(super) fn encode(y: &[Value]) -> Res<(Vec<Value>, Vec<f64>)> {
    check_labels(y)?;
    let mut c = y.to_vec();
    let cmp = |a: &Value, b: &Value| {
        a.as_str()
            .cmp(&b.as_str())
            .then_with(|| a.as_i64().cmp(&b.as_i64()))
    };
    c.sort_unstable_by(cmp);
    c.dedup();
    if !(3..=256).contains(&c.len()) {
        return Err("expected 3..256 classes".into());
    }
    let ids = y
        .iter()
        .map(|v| {
            c.binary_search_by(|a| cmp(a, v))
                .map(|i| i as f64)
                .map_err(|_| "missing class")
        })
        .collect::<Result<_, _>>()?;
    Ok((c, ids))
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Classifier {
    pub(super) n_features: usize,
    pub(super) classes: Vec<Value>,
    pub(super) method: Method,
}
#[derive(Serialize, Deserialize)]
#[serde(tag = "algorithm", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum Method {
    Multilogistic {
        weights: Vec<Vec<f64>>,
    },
    RfMulticlass {
        trees: Vec<TreeNode>,
    },
    XgboostMulticlass {
        learning_rate: f64,
        trees: Vec<TreeNode>,
    },
}
use Method::*;
fn valid(t: &TreeNode, d: usize, width: usize, votes: Option<usize>) -> bool {
    d <= 32
        && match t {
            TreeNode::Leaf { value: v } => {
                v.is_finite() && votes.is_none_or(|k| v.fract() == 0. && *v >= 0. && *v < k as f64)
            }
            TreeNode::Split {
                feature_index,
                threshold,
                left,
                right,
            } => {
                *feature_index < width
                    && threshold.is_finite()
                    && valid(left, d + 1, width, votes)
                    && valid(right, d + 1, width, votes)
            }
        }
}
fn winner(p: &[f64]) -> usize {
    (1..p.len()).fold(0, |i, j| if p[j] > p[i] { j } else { i })
}
impl Classifier {
    pub(super) fn fit(
        a: &str,
        x: &[Vec<f64>],
        target: &[Value],
        params: &HashMap<String, f64>,
    ) -> Res<Self> {
        if x.is_empty() || x.len() != target.len() {
            return Err("missing or mismatched target".into());
        }
        let (classes, y) = encode(target)?;
        let k = classes.len();
        let n_features = x[0].len();
        let get = |s: &str, d: f64| params.get(s).copied().unwrap_or(d);
        let count = get("n_estimators", 100.) as usize;
        let method = match a {
            "multilogistic" => Multilogistic {
                weights: multilogistic::train(
                    x,
                    &y,
                    get("lr", 0.1),
                    get("max_epochs", 500.) as usize,
                )?
                .weights,
            },
            "rf_multiclass" => RfMulticlass {
                trees: RandomForestClassifier::train(
                    x,
                    &y,
                    count,
                    &TreeParams {
                        max_depth: get("max_depth", 10.) as usize,
                        min_samples_split: get("min_samples_split", 5.) as usize,
                        min_samples_leaf: get("min_samples_leaf", 2.) as usize,
                        max_features: None,
                    },
                )
                .trees,
            },
            "xgboost_multiclass" => {
                if count * k > 10000 {
                    return Err("GBDT exceeds 10000 trees".into());
                }
                let learning_rate = get("learning_rate", 0.1);
                let m = gbdt::train_gbdt_softmax(
                    x,
                    &y,
                    &gbdt::GbdtParams {
                        n_estimators: count,
                        max_depth: get("max_depth", 6.) as usize,
                        learning_rate,
                        ..Default::default()
                    },
                    k,
                );
                if m.initial_prediction != 0.
                    || m.trees
                        .iter()
                        .enumerate()
                        .any(|(i, t)| t.class_idx != i % k)
                {
                    return Err("unexpected GBDT layout".into());
                }
                XgboostMulticlass {
                    learning_rate,
                    trees: m.trees.into_iter().map(|t| t.tree).collect(),
                }
            }
            _ => return Err("unsupported multiclass algorithm".into()),
        };
        let m = Self {
            classes,
            n_features,
            method,
        };
        m.validate()?;
        Ok(m)
    }
    pub(super) fn validate(&self) -> Res<()> {
        let k = self.classes.len();
        let d = self.n_features;
        let trees_ok = |ts: &[TreeNode], votes| {
            (1..=10000).contains(&ts.len()) && ts.iter().all(|t| valid(t, 0, d, votes))
        };
        if d == 0
            || !(3..=256).contains(&k)
            || encode(&self.classes)?.0 != self.classes
            || !match &self.method {
                Multilogistic { weights } => {
                    weights.len() == k
                        && weights.iter().all(|w| {
                            w.len().checked_sub(1) == Some(d) && w.iter().all(|v| v.is_finite())
                        })
                }
                RfMulticlass { trees } => trees_ok(trees, Some(k)),
                XgboostMulticlass {
                    trees,
                    learning_rate,
                } => {
                    *learning_rate > 0.
                        && learning_rate.is_finite()
                        && trees.len() % k == 0
                        && trees_ok(trees, None)
                }
            }
        {
            return Err("invalid multiclass model".into());
        }
        Ok(())
    }
    fn probabilities(&self, x: &[f64]) -> Res<Vec<f64>> {
        if x.len() != self.n_features || x.iter().any(|v| !v.is_finite()) {
            return Err("invalid feature row".into());
        }
        let k = self.classes.len();
        let mut p = vec![0.; k];
        match &self.method {
            Multilogistic { weights } => {
                for (s, w) in p.iter_mut().zip(weights) {
                    *s = x.iter().zip(w).fold(w[x.len()], |z, (v, b)| z + v * b)
                }
            }
            RfMulticlass { trees } => {
                for t in trees {
                    p[predict_tree(t, x) as usize] += 1.
                }
                for v in &mut p {
                    *v /= trees.len() as f64
                }
                return Ok(p);
            }
            XgboostMulticlass {
                trees,
                learning_rate,
            } => {
                for (i, t) in trees.iter().enumerate() {
                    p[i % k] += learning_rate * predict_tree(t, x)
                }
            }
        }
        if p.iter().any(|v| !v.is_finite()) {
            return Err("non-finite logits".into());
        }
        let max = p.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for v in &mut p {
            *v = (*v - max).exp()
        }
        let sum = p.iter().sum::<f64>();
        for v in &mut p {
            *v /= sum
        }
        Ok(p)
    }
    pub(super) fn score(&self, x: &[Vec<f64>]) -> Res<String> {
        let probabilities = x
            .iter()
            .map(|r| self.probabilities(r))
            .collect::<Res<Vec<_>>>()?;
        let predictions: Vec<_> = probabilities
            .iter()
            .map(|p| &self.classes[winner(p)])
            .collect();
        Ok(
            json!({"classes":self.classes,"predictions":predictions,"probabilities":probabilities})
                .to_string(),
        )
    }
}
