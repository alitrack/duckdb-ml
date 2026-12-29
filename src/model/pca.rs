//! Centered, unscaled PCA via thin SVD.

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PcaModel {
    /// Mean of training data (for centering)
    mean: Vec<f64>,
    /// Top-k principal components: components[comp_idx][feature_idx]
    components: Vec<Vec<f64>>,
    /// Explained variance ratio per component
    explained_variance_ratio: Vec<f64>,
}

impl PcaModel {
    /// Fit PCA to data, extracting top-k components.
    pub fn fit(x: &[Vec<f64>], k: usize) -> Result<Self, &'static str> {
        let n = x.len();
        let d = x.first().map_or(0, Vec::len);
        if n < 2
            || d == 0
            || x.iter()
                .any(|r| r.len() != d || r.iter().any(|v| !v.is_finite()))
        {
            return Err("PCA requires at least two finite, equally wide, nonempty rows");
        }
        if k == 0 || k > n.min(d) {
            return Err("PCA k must be in 1..=min(rows, columns)");
        }
        let mut mean = vec![0.; d];
        for row in x {
            for (m, v) in mean.iter_mut().zip(row) {
                *m += v;
            }
        }
        for m in &mut mean {
            *m /= n as f64;
        }
        let centered = nalgebra::DMatrix::from_fn(n, d, |i, j| x[i][j] - mean[j]);
        if !centered.iter().all(|v| v.is_finite()) || x.iter().all(|r| r == &x[0]) {
            return Err("PCA requires finite centered data with nonzero variance");
        }
        let svd = nalgebra::linalg::SVD::try_new(centered, false, true, f64::EPSILON * 5., 10000)
            .ok_or("PCA SVD did not converge")?;
        let vt = svd.v_t.ok_or("PCA missing right singular vectors")?;
        let total = svd.singular_values.norm_squared();
        if !total.is_finite() || total <= 0. || !vt.iter().all(|v| v.is_finite()) {
            return Err("PCA invalid variance or loadings");
        }
        let components = vt
            .row_iter()
            .take(k)
            .map(|r| r.iter().copied().collect())
            .collect();
        let explained_variance_ratio = svd
            .singular_values
            .iter()
            .take(k)
            .map(|v| v * v / total)
            .collect();
        Ok(Self {
            mean,
            components,
            explained_variance_ratio,
        })
    }

    pub fn output(&self, rows: &[Vec<f64>]) -> Result<String, Box<dyn std::error::Error>> {
        let mut scores = Vec::with_capacity(rows.len());
        for row in rows {
            if row.len() != self.n_features() {
                return Err("PCA feature count mismatch".into());
            }
            let score = self.transform(row);
            if !score.iter().all(|v| v.is_finite()) {
                return Err("non-finite PCA score".into());
            }
            scores.push(score);
        }
        Ok(serde_json::to_string(
            &serde_json::json!({"center":self.mean,"loadings":self.components,"explained_variance_ratio":self.explained_variance_ratio,"scores":scores}),
        )?)
    }

    pub(crate) fn valid_shape(&self) -> bool {
        let k = self.n_components();
        k > 0
            && k <= self.n_features()
            && self.components.iter().all(|c| c.len() == self.n_features())
            && self.explained_variance_ratio.len() == k
            && self
                .explained_variance_ratio
                .iter()
                .all(|&r| (0.0..=1.0 + 1e-12).contains(&r))
            && self.explained_variance_ratio.iter().sum::<f64>() <= 1.0 + 1e-10
    }

    /// Transform data to k-dimensional PCA space.
    pub fn transform(&self, features: &[f64]) -> Vec<f64> {
        self.components
            .iter()
            .map(|comp| {
                comp.iter()
                    .zip(features.iter())
                    .zip(self.mean.iter())
                    .map(|((&c, &x), &m)| c * (x - m))
                    .sum()
            })
            .collect()
    }

    /// Number of extracted components
    pub fn n_components(&self) -> usize {
        self.components.len()
    }

    /// Original feature count
    pub fn n_features(&self) -> usize {
        self.mean.len()
    }

    /// Explained variance ratios
    pub fn explained_variance_ratio(&self) -> &[f64] {
        &self.explained_variance_ratio
    }

    // For MlModel compatibility: PCA doesn't "predict" a single value.
    // Use transform() instead. predict() returns the first PC score.
    pub fn score(&self, features: &[f64]) -> f64 {
        self.transform(features).first().copied().unwrap_or(0.0)
    }

    // ——— Serialization ———

    pub fn to_bytes(&self) -> Vec<u8> {
        let nf = self.n_features();
        let nc = self.n_components();
        let mut buf = Vec::new();
        buf.extend_from_slice(&(nf as u32).to_le_bytes());
        buf.extend_from_slice(&(nc as u32).to_le_bytes());

        for &v in &self.mean {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for row in &self.components {
            for &v in row {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        for &v in &self.explained_variance_ratio {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf
    }

    pub fn from_bytes(data: &[u8]) -> Option<Self> {
        if data.len() < 8 {
            return None;
        }
        let nf = u32::from_le_bytes(data[0..4].try_into().ok()?) as usize;
        let nc = u32::from_le_bytes(data[4..8].try_into().ok()?) as usize;
        let expected = nf
            .checked_add(1)?
            .checked_mul(nc.checked_add(1)?)?
            .checked_mul(8)?;
        if nf == 0 || nc == 0 || data.len() < expected {
            return None;
        }

        let mut pos = 8;
        let mut mean = Vec::with_capacity(nf);
        for _ in 0..nf {
            let b: [u8; 8] = data[pos..pos + 8].try_into().ok()?;
            mean.push(f64::from_le_bytes(b));
            pos += 8;
        }

        let mut components = Vec::with_capacity(nc);
        for _ in 0..nc {
            let mut row = Vec::with_capacity(nf);
            for _ in 0..nf {
                let b: [u8; 8] = data[pos..pos + 8].try_into().ok()?;
                row.push(f64::from_le_bytes(b));
                pos += 8;
            }
            components.push(row);
        }

        let mut evr = Vec::with_capacity(nc);
        for _ in 0..nc {
            let b: [u8; 8] = data[pos..pos + 8].try_into().ok()?;
            evr.push(f64::from_le_bytes(b));
            pos += 8;
        }

        if !mean
            .iter()
            .chain(components.iter().flatten())
            .chain(&evr)
            .all(|v| v.is_finite())
        {
            return None;
        }
        Some(Self {
            mean,
            components,
            explained_variance_ratio: evr,
        })
    }
}

// ── MlModel wrapper ──

use crate::model::{Algorithm, MlModel, ModelError, ModelMetadata};

pub struct PcaMlModel {
    pub metadata: ModelMetadata,
    pub inner: PcaModel,
}

impl MlModel for PcaMlModel {
    /// Returns the first principal component score (use transform() for full projection)
    fn predict(&self, features: &[f64]) -> Result<f64, ModelError> {
        if features.len() != self.inner.n_features() {
            return Err(ModelError::FeatureCountMismatch {
                expected: self.inner.n_features(),
                got: features.len(),
            });
        }
        Ok(self.inner.score(features))
    }

    fn algorithm(&self) -> Algorithm {
        Algorithm::PCA
    }

    fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    fn serialize(&self) -> Result<Vec<u8>, ModelError> {
        Ok(self.inner.to_bytes())
    }

    fn deserialize(blob: &[u8]) -> Result<Self, ModelError> {
        let inner = PcaModel::from_bytes(blob)
            .ok_or_else(|| ModelError::Serialization("Failed to decode PCA model".into()))?;
        Ok(Self {
            metadata: ModelMetadata {
                algorithm: Algorithm::PCA,
                num_features: inner.n_features(),
                num_samples: 0,
                r_squared: None,
                mse: None,
                coefficients_count: inner.n_components() * inner.n_features(),
                hyperparameters_json: serde_json::json!({
                    "n_components": inner.n_components(),
                    "explained_variance_ratio": inner.explained_variance_ratio()
                })
                .to_string(),
            },
            inner,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pca_simple() {
        // 2D data strongly correlated
        let x: Vec<Vec<f64>> = vec![
            vec![1.0, 2.0],
            vec![2.0, 4.0],
            vec![3.0, 6.0],
            vec![4.0, 8.0],
            vec![5.0, 10.0],
        ];
        let pca = PcaModel::fit(&x, 2).unwrap();
        assert_eq!(pca.n_components(), 2);
        assert!(pca.explained_variance_ratio[0] > 0.9);

        // Transform should give one strong component and one weak one
        let t = pca.transform(&[3.0, 6.0]);
        assert!(t.len() >= 1);
        assert!(
            t[1].abs() < 0.01,
            "second component should be near zero: {}",
            t[1]
        );
    }

    #[test]
    fn test_pca_serialization() {
        let x = vec![
            vec![1.0, 2.0],
            vec![3.0, 4.0],
            vec![5.0, 6.0],
            vec![7.0, 8.0],
        ];
        let pca = PcaModel::fit(&x, 1).unwrap();
        let bytes = pca.to_bytes();
        let recovered = PcaModel::from_bytes(&bytes).unwrap();
        assert_eq!(recovered.n_components(), 1);
        assert_eq!(recovered.n_features(), 2);

        let t1 = pca.score(&[4.0, 5.0]);
        let t2 = recovered.score(&[4.0, 5.0]);
        assert!((t1 - t2).abs() < 0.01);
    }

    #[test]
    fn test_pca_mlmodel_roundtrip() {
        let x = vec![
            vec![1.0, 2.0],
            vec![3.0, 4.0],
            vec![5.0, 6.0],
            vec![7.0, 8.0],
        ];
        let inner = PcaModel::fit(&x, 1).unwrap();
        let model = PcaMlModel {
            metadata: ModelMetadata {
                algorithm: Algorithm::PCA,
                num_features: 2,
                num_samples: 4,
                r_squared: None,
                mse: None,
                coefficients_count: 2,
                hyperparameters_json: "{}".into(),
            },
            inner,
        };

        let blob = model.serialize().unwrap();
        let recovered = PcaMlModel::deserialize(&blob).unwrap();
        assert_eq!(recovered.algorithm(), Algorithm::PCA);
        assert_eq!(recovered.inner.n_features(), 2);

        let orig = model.predict(&[4.0, 5.0]).unwrap();
        let recv = recovered.predict(&[4.0, 5.0]).unwrap();
        assert!((orig - recv).abs() < 0.01);
    }

    #[test]
    fn negative_correlation_and_full_output() {
        let x = vec![vec![1., -1.], vec![-1., 1.], vec![2., -2.], vec![-2., 2.]];
        let m = PcaModel::fit(&x, 2).unwrap();
        assert!((m.score(&x[0]).abs() - 2f64.sqrt()).abs() < 1e-12);
        let j: serde_json::Value = serde_json::from_str(&m.output(&x).unwrap()).unwrap();
        assert_eq!(j["scores"].as_array().unwrap().len(), 4);
        assert_eq!(j["loadings"][1].as_array().unwrap().len(), 2);
        assert!(m.output(&[vec![1.]]).is_err());
        assert!(PcaModel::fit(&x, 3).is_err());
        assert!(PcaModel::fit(&[vec![1.], vec![1.]], 1).is_err());
        assert!(PcaModel::from_bytes(&[255; 8]).is_none());
    }
}
