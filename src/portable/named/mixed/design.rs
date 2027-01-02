//! Common raw-input validation and centered unit-norm columns for inference.
use super::{prepare, Category, Input, Numeric, Res, Rule, Unknown};
use nalgebra::{DMatrix, DVector};
use serde::Deserialize;
use serde_json::Value;
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    columns: Vec<String>,
    rows: Vec<Vec<Value>>,
    target: Vec<f64>,
    #[serde(default)]
    categorical: Vec<String>,
    numeric_fill: Option<Numeric>,
    category_fill: Option<Category>,
    #[serde(default, deserialize_with = "lr_width")]
    lr_last: Option<usize>,
    #[serde(default, deserialize_with = "lr_width")]
    f_last: Option<usize>,
    #[serde(default)]
    slope_cov: bool,
    #[serde(default, deserialize_with = "blocks")]
    gvif_blocks: Option<Vec<usize>>,
    #[serde(default, deserialize_with = "blocks")]
    anova_blocks: Option<Vec<usize>>,
}

fn blocks<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<Vec<usize>>, D::Error> {
    Vec::deserialize(d).map(Some)
}

// Center differences from an observed value first, to retain small variations.
pub(super) fn center(v: &mut DVector<f64>) -> Res<f64> {
    let offset = v[0];
    v.add_scalar_mut(-offset);
    let delta = v.mean();
    v.add_scalar_mut(-delta);
    let mean = offset + delta;
    if !mean.is_finite() || !v.norm_squared().is_normal() {
        return Err("constant or out-of-range column".into());
    }
    Ok(mean)
}

pub(super) struct Design {
    pub columns: Vec<String>,
    pub rules: Vec<Rule>,
    pub gvif_blocks: Option<Vec<usize>>,
    pub missing: usize,
    pub terms: Vec<String>,
    pub y: DVector<f64>,
    pub x: DMatrix<f64>,
    pub means: DVector<f64>,
    pub scales: DVector<f64>,
}
pub(super) struct OlsOptions {
    pub width: Option<usize>,
    pub anova: Option<Vec<usize>>,
}
pub(super) fn ols_design(json: &str) -> Res<(Design, OlsOptions)> {
    let r: Request = serde_json::from_str(json)?;
    if r.slope_cov {
        return Err("slope_cov requires logistic or Cox summary".into());
    }
    if r.lr_last.is_some() {
        return Err("lr_last requires logistic summary".into());
    }
    let width = r.f_last;
    if let Some(k) = width {
        if k == 0 || k > r.columns.len() || !r.categorical.is_empty() {
            return Err("f_last requires 1..p trailing numeric design columns".into());
        }
    }
    let options = OlsOptions {
        width,
        anova: r.anova_blocks.clone(),
    };
    Ok((prepare_design(r, "linear_regression")?, options))
}

fn lr_width<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<usize>, D::Error> {
    usize::deserialize(d).map(Some)
}

pub(super) fn logit_design(json: &str) -> Res<(Design, Option<usize>, bool)> {
    let r: Request = serde_json::from_str(json)?;
    if r.f_last.is_some() {
        return Err("f_last requires OLS".into());
    }
    let width = r.lr_last;
    if let Some(k) = width {
        if k == 0 || k > r.columns.len() || !r.categorical.is_empty() {
            return Err("lr_last requires 1..p trailing numeric design columns".into());
        }
    }
    let cov = r.slope_cov;
    Ok((prepare_design(r, "logistic_regression")?, width, cov))
}

pub(super) fn count_design(json: &str, quasi: bool) -> Res<(Design, Option<usize>)> {
    let r: Request = serde_json::from_str(json)?;
    if r.anova_blocks.is_some()
        || r.gvif_blocks.is_some()
        || r.slope_cov
        || (if quasi {
            r.lr_last.is_some()
        } else {
            r.f_last.is_some()
        })
    {
        return Err("unsupported count summary option".into());
    }
    let width = r.lr_last.or(r.f_last);
    if width.is_some_and(|k| k == 0 || k > r.columns.len() || !r.categorical.is_empty()) {
        return Err("test requires 1..p trailing numeric columns".into());
    }
    if r.target
        .iter()
        .any(|v| !(0.0..=9007199254740991.).contains(v) || v.fract() != 0.)
        || !r.target.iter().any(|v| *v > 0.)
    {
        return Err("expected nonnegative integer counts with positive total".into());
    }
    Ok((prepare_design(r, "linear_regression")?, width))
}
pub(super) fn information_factor(
    weighted: DMatrix<f64>,
    unstable: &'static str,
) -> Res<DMatrix<f64>> {
    let k = weighted.ncols();
    // V diag(1/s) factors the inverse observed information in scaled units.
    let svd = nalgebra::linalg::SVD::try_new(weighted, false, true, 5. * f64::EPSILON, 10000)
        .ok_or(unstable)?;
    let s = svd.singular_values;
    let condition = s.max() / s.min();
    if !condition.is_finite() || condition >= 1e8 {
        return Err("rank deficient design or possible separation".into());
    }
    let mut factors = svd.v_t.ok_or(unstable)?.transpose();
    for j in 0..k {
        factors.column_mut(j).unscale_mut(s[j]);
    }
    Ok(factors)
}
fn prepare_design(r: Request, algo: &str) -> Res<Design> {
    if r.anova_blocks.is_some() && algo != "linear_regression" {
        return Err("anova_blocks requires OLS".into());
    }
    for (key, ids) in [
        ("gvif_blocks", &r.gvif_blocks),
        ("anova_blocks", &r.anova_blocks),
    ] {
        let Some(ids) = ids else { continue };
        if !r.categorical.is_empty()
            || ids.len() != r.columns.len()
            || ids.first() != Some(&1)
            || ids.last() == Some(&1)
            || ids.windows(2).any(|w| w[1] < w[0] || w[1] - w[0] > 1)
        {
            return Err(format!("{key} requires numeric design columns with consecutive term IDs starting at 1 and at least two terms").into());
        }
    }
    let n = r.rows.len();
    if n != r.target.len() {
        return Err("target length mismatch".into());
    }
    let mut missing = 0usize;
    let categories: std::collections::HashSet<_> = r.categorical.iter().collect();
    for row in &r.rows {
        if row.len() != r.columns.len() {
            return Err("invalid training rows".into());
        }
        for (name, v) in r.columns.iter().zip(row) {
            if v.is_null() {
                missing += 1;
                let absent = if categories.contains(name) {
                    r.category_fill.is_none()
                } else {
                    r.numeric_fill.is_none()
                };
                if absent {
                    return Err(format!("explicit fill policy required: {name}").into());
                }
            }
        }
    }
    // Defaults can only affect columns without missing values.
    let input = Input {
        columns: r.columns,
        rows: r.rows,
        categorical: r.categorical,
        numeric_fill: r.numeric_fill.unwrap_or(Numeric::Mean),
        category_fill: r.category_fill.unwrap_or(Category::Mode),
        unknown: Unknown::Error,
        target: vec![],
        params: Default::default(),
        standardize: false,
    };
    let (rules, batch) = prepare(algo, &input)?;
    let p = batch.columns.len();
    if n <= p + 1 {
        return Err("positive residual degrees of freedom required".into());
    }

    let mut x = DMatrix::zeros(n, p);
    let mut means = DVector::zeros(p);
    let mut scales = DVector::zeros(p);
    for j in 0..p {
        let mut col = DVector::from_iterator(n, batch.rows.iter().map(|row| row[j]));
        means[j] = center(&mut col)?;
        scales[j] = col.norm();
        x.set_column(j, &(col / scales[j]));
    }
    Ok(Design {
        gvif_blocks: r.gvif_blocks,
        columns: input.columns,
        rules,
        missing,
        terms: batch.columns,
        y: DVector::from_vec(r.target),
        x,
        means,
        scales,
    })
}
