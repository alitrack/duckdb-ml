//! Exact empirical interventional values. All dummy columns of a raw variable
//! share a single coalition membership, including repeated splits on one path.
use super::super::encode;
use super::{finite, index, json, load, score, selected, Deserialize, Payload, Res, Value};
use crate::{
    portable::{multi, named::Transform, trees},
    train::tree::TreeNode,
};
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    columns: Vec<String>,
    row: Vec<Value>,
    background: Vec<Vec<Value>>,
    class: Option<Value>,
}
struct Attribution {
    base: f64,
    output: f64,
    phi: Vec<f64>,
    splits: Vec<usize>,
    visits: usize,
}
struct Tree<'a> {
    groups: &'a [usize],
    x: &'a [f64],
    z: &'a [f64],
    strict: bool,
    scale: f64,
    vote: Option<usize>,
}
impl Tree<'_> {
    fn visit(
        &self,
        node: &TreeNode,
        path: &mut Vec<(usize, bool)>,
        out: &mut Attribution,
    ) -> Res<()> {
        out.visits += 1;
        if out.visits > 10_000_000 {
            return Err("tree explanation exceeds 10000000 visits".into());
        }
        match node {
            TreeNode::Split {
                feature_index,
                threshold,
                left,
                right,
            } => {
                let j = *feature_index;
                let g = self.groups[j];
                let branch = |v: f64| {
                    if v < *threshold || (!self.strict && v == *threshold) {
                        left.as_ref()
                    } else {
                        right.as_ref()
                    }
                };
                let a = branch(self.x[j]);
                let b = branch(self.z[j]);
                if std::ptr::eq(a, b) {
                    return self.visit(a, path, out);
                }
                if let Some((_, on)) = path.iter().find(|(i, _)| *i == g) {
                    return self.visit(if *on { a } else { b }, path, out);
                }
                for (child, on) in [(a, true), (b, false)] {
                    path.push((g, on));
                    self.visit(child, path, out)?;
                    path.pop();
                }
            }
            TreeNode::Leaf { value } => {
                let v = self.scale
                    * self
                        .vote
                        .map_or(*value, |j| f64::from(j == *value as usize));
                let a = path.iter().filter(|(_, on)| *on).count();
                let b = path.len() - a;
                if a == 0 {
                    out.base += v
                }
                if b == 0 {
                    out.output += v
                }
                // Leaf indicator requires a foreground and b background features.
                // In a random permutation all foreground members precede all background
                // members with probability 1/C(a+b,a). Last in adds, first out removes.
                let w = (1..=a).fold(v, |w, i| w * (i as f64 / (b + i) as f64));
                for &(g, on) in path.iter() {
                    out.phi[g] += if on { w / a as f64 } else { -w / b as f64 };
                }
            }
        }
        Ok(())
    }
}
fn count(t: &TreeNode, groups: &[usize], splits: &mut [usize]) {
    if let TreeNode::Split {
        feature_index,
        left,
        right,
        ..
    } = t
    {
        splits[groups[*feature_index]] += 1;
        count(left, groups, splits);
        count(right, groups, splits)
    }
}
struct Data<'a> {
    groups: &'a [usize],
    rows: &'a [Vec<f64>],
    transform: &'a Transform,
    terms: &'a [String],
}
impl Data<'_> {
    fn trees(
        &self,
        out: &mut Attribution,
        ts: &[TreeNode],
        strict: bool,
        scale: f64,
        vote: Option<usize>,
        stride: (usize, usize),
    ) -> Res<()> {
        let (x, bg) = self.rows.split_first().ok_or("missing row")?;
        for t in ts.iter().skip(stride.0).step_by(stride.1) {
            count(t, self.groups, &mut out.splits);
            for z in bg {
                Tree {
                    groups: self.groups,
                    x,
                    z,
                    strict,
                    scale: scale / bg.len() as f64,
                    vote,
                }
                .visit(t, &mut Vec::new(), out)?
            }
        }
        Ok(())
    }
    fn linear(
        &self,
        out: &mut Attribution,
        w: &[f64],
        intercept: f64,
        degree: usize,
    ) -> Res<Value> {
        let (x, bg) = self.rows.split_first().ok_or("missing row")?;
        let mut terms = Vec::new();
        let mut raw = intercept;
        out.base = intercept;
        out.output = intercept;
        if w.len() > 10_000_000 / self.rows.len() {
            return Err("too many polynomial terms".into());
        }
        for (j, weights) in w.chunks_exact(degree).enumerate() {
            let term = |v: f64| weights.iter().rev().fold(0., |s, c| (s + c) * v);
            let b = bg.iter().map(|r| term(r[j]) / bg.len() as f64).sum::<f64>();
            let y = term(x[j]);
            out.base += b;
            out.output += y;
            out.phi[self.groups[j]] += y - b;
            if degree == 1 {
                let (mu, sd) = match self.transform {
                    Transform::Identity {} => (0., 1.),
                    Transform::SampleZscore { mean, sd } => (mean[j], sd[j]),
                };
                let slope = finite(weights[0] / sd)?;
                raw -= slope * mu;
                terms.push(json!({"term":serde_json::from_str::<Value>(&self.terms[j])?,"fitted":weights[0],"raw":slope}));
            }
        }
        if degree != 1 {
            return Ok(Value::Null);
        }
        Ok(
            json!({"terms":terms,"standardized":matches!(self.transform,Transform::SampleZscore{..}),"raw_intercept":finite(raw)?,"fitted_intercept":intercept}),
        )
    }
}
pub(in crate::portable) fn explain(model: &str, input: &str) -> Res<String> {
    let Request {
        columns,
        row,
        mut background,
        class,
    } = serde_json::from_str(input)?;
    if background.is_empty() || background.len() > 10000 {
        return Err("need 1..10000 background rows".into());
    }
    let m = load(model)?;
    // The normal scorer validates the entire saved schema, tree and class mapping.
    let prediction = score(model, &columns, std::slice::from_ref(&row))?;
    let (selected_class, p) = selected(&prediction, &class)?;
    background.insert(0, row);
    let mut batch = encode(&m.columns, &m.rules, m.unknown, &columns, &background)?;
    m.inner
        .preprocessing
        .apply(&mut batch.rows, batch.columns.len())?;
    let groups = batch
        .columns
        .iter()
        .map(|name| {
            let v: Value = serde_json::from_str(name)?;
            index(&m.columns, v[0].as_str().ok_or("invalid term")?)
        })
        .collect::<Res<Vec<_>>>()?;
    let data = Data {
        groups: &groups,
        rows: &batch.rows,
        transform: &m.inner.preprocessing,
        terms: &batch.columns,
    };
    let mut out = Attribution {
        base: 0.,
        output: 0.,
        phi: vec![0.; m.columns.len()],
        splits: vec![0; m.columns.len()],
        visits: 0,
    };
    let mut coefficients = Value::Null;
    let mut scale = if prediction.get("classes").is_some() {
        "probability"
    } else {
        "prediction"
    };
    match &m.inner.model {
        Payload::Regression {
            algorithm,
            coefficients: w,
            intercept,
            degree,
            ..
        } => {
            if algorithm == "logistic_regression" {
                scale = "logit"
            }
            coefficients = data.linear(&mut out, w, *intercept, *degree)?;
        }
        Payload::Trees { ensemble: a } => {
            if a.algorithm == trees::Method::GbdtBinary {
                scale = "logit"
            }
            out.base = a.base_score;
            out.output = a.base_score;
            data.trees(
                &mut out,
                &a.trees,
                a.boosted(),
                if a.boosted() {
                    1.
                } else {
                    1. / a.trees.len() as f64
                },
                None,
                (0, 1),
            )?;
        }
        Payload::Multiclass { classifier: c } => {
            let j = selected_class.ok_or("select class")?;
            scale = "class_logit";
            match &c.method {
                multi::Method::Multilogistic { weights } => {
                    let d = c.n_features;
                    coefficients = data.linear(&mut out, &weights[j][..d], weights[j][d], 1)?;
                }
                multi::Method::RfMulticlass { trees } => {
                    scale = "probability";
                    data.trees(
                        &mut out,
                        trees,
                        false,
                        1. / trees.len() as f64,
                        Some(j),
                        (0, 1),
                    )?;
                }
                multi::Method::XgboostMulticlass {
                    learning_rate,
                    trees,
                } => data.trees(
                    &mut out,
                    trees,
                    false,
                    *learning_rate,
                    None,
                    (
                        j,
                        prediction["classes"]
                            .as_array()
                            .ok_or("missing classes")?
                            .len(),
                    ),
                )?,
            }
        }
        _ => return Err("unsupported model".into()),
    }
    let total = finite(finite(out.base)? + out.phi.iter().sum::<f64>())?;
    let error = finite(total - finite(out.output)?)?;
    if error.abs() > 1e-8 * (1. + out.output.abs()) {
        return Err("failed SHAP additivity check".into());
    }
    // One softmax logit alone cannot recover the class probability.
    let linked = if scale == "logit" {
        1. / (1. + (-out.output).exp())
    } else {
        out.output
    };
    if scale != "class_logit" && (linked - p[0]).abs() > 1e-8 * (1. + p[0].abs()) {
        return Err("explanation disagrees with saved prediction".into());
    }
    Ok(json!({"columns":m.columns,"class":class.unwrap_or_else(||prediction["classes"][1].clone()),"score":p[0],"scale":scale,"baseline":out.base,"output":out.output,"shap":out.phi,"split_counts":(out.visits>0).then_some(out.splits),"coefficients":coefficients}).to_string())
}
#[cfg(test)]
mod tests {
    use super::*;
    fn leaf(value: f64) -> TreeNode {
        TreeNode::Leaf { value }
    }
    fn split(feature_index: usize, l: TreeNode, r: TreeNode) -> TreeNode {
        TreeNode::Split {
            feature_index,
            threshold: 0.5,
            left: Box::new(l),
            right: Box::new(r),
        }
    }
    fn run(t: TreeNode, groups: &[usize], strict: bool) -> Res<Attribution> {
        let mut out = Attribution {
            base: 0.,
            output: 0.,
            phi: vec![0.; 2],
            splits: vec![0; 2],
            visits: 0,
        };
        Tree {
            x: &[0.5, 0.],
            z: &[1., 1.],
            groups,
            strict,
            scale: 1.,
            vote: None,
        }
        .visit(&t, &mut Vec::new(), &mut out)?;
        Ok(out)
    }
    #[test]
    fn equality_and_repeated_group() -> Res<()> {
        let t = split(0, split(1, leaf(6.), leaf(40.)), leaf(2.));
        assert_eq!(run(t.clone(), &[0, 0], false)?.phi, [4., 0.]);
        assert_eq!(run(t.clone(), &[0, 1], true)?.phi, [0., 0.]);
        let out = run(t, &[0, 1], false)?;
        assert_eq!(out.base, 2.);
        assert_eq!(out.output, 6.);
        assert_eq!(out.phi, [21., -17.]);
        Ok(())
    }
    #[test]
    fn repeated_numeric_split() -> Res<()> {
        let t = split(0, split(0, leaf(5.), leaf(99.)), leaf(1.));
        assert_eq!(run(t, &[0, 1], false)?.phi, [4., 0.]);
        Ok(())
    }
}
