use super::{Algorithm, MlModel, Res};
use crate::model::{
    tree::{ForestClassifierModel, ForestModel, TreeModel},
    xgboost::XgbModel,
};
use crate::train::tree::TreeNode;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

pub(crate) fn valid_param(k: &str, v: f64) -> bool {
    match k {
        "max_depth" => v.fract() == 0. && (1.0..=32.).contains(&v),
        "n_estimators" => v.fract() == 0. && (1.0..=10000.).contains(&v),
        "min_samples_leaf" | "min_samples_split" => v.fract() == 0. && (1.0..=1e9).contains(&v),
        "subsample" => v > 0. && v <= 1.,
        _ => v > 0.,
    }
}
#[derive(Serialize, Deserialize, Clone, Copy, PartialEq)]
#[serde(rename_all = "snake_case")]
pub(super) enum Method {
    DecisionTree,
    TreeClassifier,
    RandomForest,
    RfClassifier,
    Gbdt,
    GbdtBinary,
}
use Method::*;
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Ensemble {
    pub(super) algorithm: Method,
    pub(super) n_features: usize,
    labels: Option<Vec<String>>,
    pub(super) base_score: f64,
    learning_rate: Option<f64>,
    pub(super) trees: Vec<TreeNode>,
}
impl Ensemble {
    pub(super) fn capture(m: &dyn MlModel, labels: &Option<Vec<String>>) -> Res<Option<Self>> {
        let mut base_score = 0.;
        let mut learning_rate = None;
        let (algorithm, trees) = match m.algorithm() {
            Algorithm::DecisionTreeRegressor | Algorithm::DecisionTreeClassifier => {
                let tree = TreeModel::deserialize(&m.serialize()?)?.tree;
                (
                    if m.algorithm() == Algorithm::DecisionTreeClassifier {
                        TreeClassifier
                    } else {
                        DecisionTree
                    },
                    vec![tree],
                )
            }
            Algorithm::RandomForestRegressor => (
                RandomForest,
                ForestModel::deserialize(&m.serialize()?)?.forest.trees,
            ),
            Algorithm::RandomForestClassifier => {
                let meta: Value = serde_json::from_str(&m.metadata().hyperparameters_json)?;
                if meta["binary_votes"] != true {
                    return Err("unsupported portable model: binary forest requires both 0 and 1 or two string classes".into());
                }
                (
                    RfClassifier,
                    ForestClassifierModel::deserialize(&m.serialize()?)?
                        .forest
                        .trees,
                )
            }
            Algorithm::XGBoostRegression | Algorithm::XGBoostBinary => {
                let bytes = m.serialize()?;
                let model = XgbModel::from_json(&bytes)?;
                let (base, trees) = model.portable_parts()?;
                base_score = base;
                let doc: Value = serde_json::from_slice(&bytes)?;
                learning_rate =
                    doc["learner"]["attributes"]["scikit_learn"]["learning_rate"].as_f64();
                (
                    if model.objective() == "binary:logistic" {
                        GbdtBinary
                    } else {
                        Gbdt
                    },
                    trees,
                )
            }
            _ => return Ok(None),
        };
        Ok(Some(Self {
            algorithm,
            n_features: m.metadata().num_features,
            labels: labels.clone(),
            base_score,
            learning_rate,
            trees,
        }))
    }
    fn binary(&self) -> bool {
        matches!(self.algorithm, TreeClassifier | RfClassifier | GbdtBinary)
    }
    pub(super) fn boosted(&self) -> bool {
        matches!(self.algorithm, Gbdt | GbdtBinary)
    }
    fn valid_node(&self, node: &TreeNode, d: usize) -> bool {
        if d > 32 {
            return false;
        }
        match node {
            TreeNode::Leaf { value } => {
                value.is_finite()
                    && match self.algorithm {
                        TreeClassifier => (0.0..=1.).contains(value),
                        RfClassifier => *value == 0. || *value == 1.,
                        _ => true,
                    }
            }
            TreeNode::Split {
                feature_index,
                threshold,
                left,
                right,
            } => {
                *feature_index < self.n_features
                    && threshold.is_finite()
                    && self.valid_node(left, d + 1)
                    && self.valid_node(right, d + 1)
            }
        }
    }
    pub(super) fn validate(&self) -> Res<()> {
        if self.n_features == 0
            || !(1..=10000).contains(&self.trees.len())
            || (matches!(self.algorithm, DecisionTree | TreeClassifier) && self.trees.len() != 1)
            || self
                .labels
                .as_ref()
                .is_some_and(|l| !self.binary() || l.len() != 2 || l[0] >= l[1])
            || !self.base_score.is_finite()
            || (if self.boosted() {
                !self.learning_rate.is_some_and(|r| r.is_finite() && r > 0.)
            } else {
                self.learning_rate.is_some() || self.base_score != 0.
            })
            || !self.trees.iter().all(|t| self.valid_node(t, 0))
        {
            return Err("invalid tree ensemble (check labels, features, depth <= 32 and tree count <= 10000)".into());
        }
        Ok(())
    }
    fn leaf(&self, mut t: &TreeNode, row: &[f64]) -> f64 {
        loop {
            match t {
                TreeNode::Leaf { value } => return *value,
                TreeNode::Split {
                    feature_index,
                    threshold,
                    left,
                    right,
                } => {
                    let x = row[*feature_index];
                    // The registered XGBoost reader uses strict <. CART uses <=.
                    t = if x < *threshold || (!self.boosted() && x == *threshold) {
                        left
                    } else {
                        right
                    };
                }
            }
        }
    }
    pub(super) fn score(&self, rows: &[Vec<f64>], probability_only: bool) -> Res<String> {
        if probability_only && !self.binary() {
            return Err("binary classifier required".into());
        }
        let mut values = Vec::with_capacity(rows.len());
        for row in rows {
            if row.len() != self.n_features || row.iter().any(|v| !v.is_finite()) {
                return Err("invalid tree feature count or value".into());
            }
            let sum = self.trees.iter().map(|t| self.leaf(t, row)).sum::<f64>();
            // Serialized boosting leaves already include the learning rate.
            let v = if self.boosted() {
                self.base_score + sum
            } else {
                sum / self.trees.len() as f64
            };
            if !v.is_finite() {
                return Err("non-finite tree prediction".into());
            }
            values.push(if self.algorithm == GbdtBinary {
                1. / (1. + (-v).exp())
            } else {
                v
            });
        }
        if !self.binary() {
            return Ok(json!({"predictions":values}).to_string());
        }
        let classes = self
            .labels
            .as_ref()
            .map_or_else(|| json!([0, 1]), |l| json!(l));
        let predictions: Vec<_> = values
            .iter()
            .map(|&v| &classes[usize::from(v > 0.5 || (v == 0.5 && self.algorithm == GbdtBinary))])
            .collect();
        Ok(
            json!({"classes":classes,"predictions":predictions,"positive_probability":values})
                .to_string(),
        )
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn leaf(value: f64) -> TreeNode {
        TreeNode::Leaf { value }
    }
    fn split() -> TreeNode {
        TreeNode::Split {
            feature_index: 0,
            threshold: 0.1,
            left: Box::new(leaf(0.25)),
            right: Box::new(leaf(0.75)),
        }
    }
    #[test]
    fn exact_cut_and_shrinkage() -> Res<()> {
        let mut e = Ensemble {
            algorithm: DecisionTree,
            n_features: 1,
            labels: None,
            base_score: 0.,
            learning_rate: None,
            trees: vec![split()],
        };
        let row = [vec![0.1]];
        e.validate()?;
        assert_eq!(
            serde_json::from_str::<Value>(&e.score(&row, false)?)?["predictions"],
            json!([0.25])
        );
        e.algorithm = Gbdt;
        e.learning_rate = Some(0.1);
        e.base_score = 2.;
        e.validate()?;
        assert_eq!(
            serde_json::from_str::<Value>(&e.score(&row, false)?)?["predictions"],
            json!([2.75])
        );
        Ok(())
    }
    #[test]
    fn forest_votes_and_invalid_artifacts() -> Res<()> {
        let mut e = Ensemble {
            algorithm: RfClassifier,
            n_features: 1,
            labels: Some(vec!["a".into(), "b".into()]),
            base_score: 0.,
            learning_rate: None,
            trees: vec![leaf(1.), leaf(0.)],
        };
        e.validate()?;
        let out: Value = serde_json::from_str(&e.score(&[vec![0.]], true)?)?;
        assert_eq!(out["predictions"], json!(["a"]));
        assert_eq!(out["positive_probability"], json!([0.5]));
        e.trees.push(leaf(0.1));
        assert!(e.validate().is_err());
        e.trees.clear();
        assert!(e.validate().is_err());
        Ok(())
    }
}
