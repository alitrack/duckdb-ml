use crate::model::{global_registry, pca::PcaModel, Algorithm};
use arrow::{
    array::{Array, ArrayRef, StringArray},
    datatypes::DataType,
    record_batch::RecordBatch,
};
use duckdb::vscalar::arrow::{ArrowFunctionSignature, VArrowScalar};
use std::{error::Error, sync::Arc};

pub struct PcaOutputFn;
impl VArrowScalar for PcaOutputFn {
    type State = ();
    fn invoke(_: &(), input: RecordBatch) -> Result<ArrayRef, Box<dyn Error>> {
        let strings = |i| {
            input
                .column(i)
                .as_any()
                .downcast_ref::<StringArray>()
                .ok_or("expected VARCHAR")
        };
        let names = strings(0)?;
        let matrices = strings(1)?;
        let mut results = Vec::with_capacity(input.num_rows());
        for i in 0..input.num_rows() {
            if names.is_null(i) || matrices.is_null(i) {
                results.push(None);
                continue;
            }
            let model = global_registry()
                .get(names.value(i))
                .ok_or("PCA model not loaded")?;
            if model.algorithm() != Algorithm::PCA {
                return Err("expected a PCA model".into());
            }
            let pca = PcaModel::from_bytes(&model.serialize()?).ok_or("invalid PCA model")?;
            let rows: Vec<Vec<f64>> = serde_json::from_str(matrices.value(i))?;
            results.push(Some(pca.output(&rows)?));
        }
        Ok(Arc::new(StringArray::from(results)))
    }
    fn signatures() -> Vec<ArrowFunctionSignature> {
        vec![ArrowFunctionSignature::exact(
            vec![DataType::Utf8, DataType::Utf8],
            DataType::Utf8,
        )]
    }
}
