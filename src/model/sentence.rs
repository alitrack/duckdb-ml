//! In-process text embedding (AD-003): tokenize + ONNX encoder → sentence vector.
//!
//! SQL surface:
//!
//! ```sql
//! SELECT * FROM ml_load_sentence('minilm', '/path/model.onnx', '/path/tokenizer.json', 128);
//! SELECT ml_embed_sentence('minilm', 'the cat sat on the mat') AS v;  -- LIST[DOUBLE] 384-d
//! ```
//!
//! Pooling: mean over all (non-padded) positions, then L2-normalize — the
//! standard sentence-transformers default for MiniLM.

use std::collections::BTreeMap;
use std::error::Error;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex, RwLock};

use arrow::array::{Array, ArrayRef, Float64Array, Int64Array, ListArray, StringArray};
use arrow::buffer::{OffsetBuffer, ScalarBuffer};
use arrow::datatypes::{DataType, Field};
use arrow::record_batch::RecordBatch;
use duckdb::{
    core::{DataChunkHandle, LogicalTypeHandle, LogicalTypeId},
    vscalar::arrow::{ArrowFunctionSignature, VArrowScalar},
    vtab::{arrow::record_batch_to_duckdb_data_chunk, BindInfo, InitInfo, TableFunctionInfo, VTab},
};
use tokenizers::Tokenizer;

use crate::model::onnx::OnnxModel;
use crate::model::ModelError;

/// A loaded sentence encoder: the ONNX model plus its HF tokenizer.
pub struct SentenceEncoder {
    pub model: OnnxModel,
    pub tokenizer: Mutex<Tokenizer>,
    pub max_len: usize,
    pub dim: usize,
}

static SENTENCE_REGISTRY: LazyLock<
    RwLock<std::collections::HashMap<String, Arc<SentenceEncoder>>>,
> = LazyLock::new(|| RwLock::new(std::collections::HashMap::new()));

pub fn register_sentence(name: &str, enc: Arc<SentenceEncoder>) {
    SENTENCE_REGISTRY
        .write()
        .unwrap()
        .insert(name.to_string(), enc);
}

pub fn get_sentence(name: &str) -> Option<Arc<SentenceEncoder>> {
    SENTENCE_REGISTRY.read().unwrap().get(name).cloned()
}

/// Encode text to the int64 tensors the encoder expects, only for declared inputs.
fn tokenize_for(
    tokenizer: &Tokenizer,
    session_input_names: &[String],
    text: &str,
    max_len: usize,
) -> Result<BTreeMap<String, (Vec<usize>, Vec<i64>)>, Box<dyn Error>> {
    let enc = tokenizer
        .encode(text, true)
        .map_err(|e| format!("tokenizer: {e}"))?;
    let ids: Vec<i64> = enc
        .get_ids()
        .iter()
        .take(max_len)
        .map(|&i| i as i64)
        .collect();
    let seq = ids.len().max(1);
    let shape = vec![1usize, seq];
    let mut out = BTreeMap::new();
    let has = |s: &str| session_input_names.iter().any(|x| x == s);
    if has("input_ids") {
        out.insert("input_ids".to_string(), (shape.clone(), ids));
    }
    if has("attention_mask") {
        out.insert(
            "attention_mask".to_string(),
            (shape.clone(), vec![1i64; seq]),
        );
    }
    if has("token_type_ids") {
        out.insert(
            "token_type_ids".to_string(),
            (shape.clone(), vec![0i64; seq]),
        );
    }
    Ok(out)
}

/// Mean-pool positions of a [1, seq, dim] (or [1, dim]) output and L2-normalize.
fn pool_and_normalize(shape: &[usize], data: &[f32]) -> Vec<f64> {
    let dim = *shape.last().unwrap_or(&0);
    if dim == 0 {
        return Vec::new();
    }
    let v: Vec<f32> = if shape.len() >= 3 {
        let seq = shape[shape.len() - 2] as usize;
        let mut acc = vec![0f32; dim];
        for s in 0..seq {
            let base = s * dim;
            for d in 0..dim {
                acc[d] += data.get(base + d).copied().unwrap_or(0.0);
            }
        }
        let inv = 1.0f32 / seq.max(1) as f32;
        acc.iter().map(|x| x * inv).collect()
    } else {
        data.to_vec()
    };
    let mut out: Vec<f64> = v.iter().map(|&x| x as f64).collect();
    let norm: f64 = out.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm > 0.0 {
        for x in out.iter_mut() {
            *x /= norm;
        }
    }
    out
}

/// Core: embed one text with a loaded encoder.
fn embed_one(enc: &SentenceEncoder, text: &str) -> Result<(usize, Vec<f64>), Box<dyn Error>> {
    let names = enc.model.session_input_names();
    let inputs = {
        let tz = enc.tokenizer.lock().unwrap();
        tokenize_for(&tz, &names, text, enc.max_len)?
    };
    let (shape, data) = enc
        .model
        .embed_tokens(&inputs)
        .map_err(|e: ModelError| -> Box<dyn Error> { Box::new(e) })?;
    let dim = *shape.last().unwrap_or(&0);
    Ok((dim, pool_and_normalize(&shape, &data)))
}

// ── ml_load_sentence (table function; side-effectful load) ────────────────────

#[repr(C)]
pub struct SInitData {
    done: AtomicBool,
}

#[repr(C)]
pub struct SBindData {
    name: String,
    status: String,
    dim: i64,
}

pub struct LoadSentenceFn;

impl VTab for LoadSentenceFn {
    type BindData = SBindData;
    type InitData = SInitData;

    fn bind(bind: &BindInfo) -> Result<Self::BindData, Box<dyn Error>> {
        let n = bind.get_parameter_count();
        if n < 4 {
            return Err(
                "ml_load_sentence requires: name, model_path, tokenizer_path, max_len".into(),
            );
        }
        let name: String = bind.get_parameter(0).to_string();
        let model_path: String = bind.get_parameter(1).to_string();
        let tokenizer_path: String = bind.get_parameter(2).to_string();
        let max_len: usize = bind
            .get_parameter(3)
            .to_string()
            .parse::<usize>()
            .unwrap_or(128);

        let model = OnnxModel::new(&model_path, 0)?;
        let tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| format!("tokenizer '{tokenizer_path}': {e}"))?;

        let dim = {
            let names = model.session_input_names();
            let inputs = tokenize_for(&tokenizer, &names, "dim probe", max_len)?;
            let (shape, _data) = model.embed_tokens(&inputs)?;
            *shape.last().unwrap_or(&0)
        };

        register_sentence(
            &name,
            Arc::new(SentenceEncoder {
                model,
                tokenizer: Mutex::new(tokenizer),
                max_len,
                dim,
            }),
        );

        bind.add_result_column("name", LogicalTypeHandle::from(LogicalTypeId::Varchar));
        bind.add_result_column("status", LogicalTypeHandle::from(LogicalTypeId::Varchar));
        bind.add_result_column("dim", LogicalTypeHandle::from(LogicalTypeId::Bigint));
        Ok(SBindData {
            name,
            status: "loaded".to_string(),
            dim: dim as i64,
        })
    }

    fn init(_: &InitInfo) -> Result<Self::InitData, Box<dyn Error>> {
        Ok(SInitData {
            done: AtomicBool::new(false),
        })
    }

    fn func(
        func: &TableFunctionInfo<Self>,
        output: &mut DataChunkHandle,
    ) -> Result<(), Box<dyn Error>> {
        let init = func.get_init_data();
        if init.done.load(Ordering::Relaxed) {
            output.set_len(0);
            return Ok(());
        }
        let bind = func.get_bind_data();
        let schema = Arc::new(arrow::datatypes::Schema::new(vec![
            Field::new("name", DataType::Utf8, false),
            Field::new("status", DataType::Utf8, false),
            Field::new("dim", DataType::Int64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(vec![bind.name.as_str()])),
                Arc::new(StringArray::from(vec![bind.status.as_str()])),
                Arc::new(Int64Array::from(vec![bind.dim])),
            ],
        )?;
        record_batch_to_duckdb_data_chunk(&batch, output)?;
        init.done.store(true, Ordering::Relaxed);
        Ok(())
    }

    fn parameters() -> Option<Vec<LogicalTypeHandle>> {
        Some(vec![
            LogicalTypeHandle::from(LogicalTypeId::Varchar),
            LogicalTypeHandle::from(LogicalTypeId::Varchar),
            LogicalTypeHandle::from(LogicalTypeId::Varchar),
            LogicalTypeHandle::from(LogicalTypeId::Integer),
        ])
    }
}

// ── ml_embed_sentence (scalar) ────────────────────────────────────────────────

pub struct EmbedSentenceFn;

fn col_str(batch: &RecordBatch, idx: usize) -> Result<&StringArray, Box<dyn Error>> {
    batch
        .column(idx)
        .as_any()
        .downcast_ref::<StringArray>()
        .ok_or_else(|| "arg not VARCHAR".to_string().into())
}

impl VArrowScalar for EmbedSentenceFn {
    type State = ();

    fn invoke(_state: &Self::State, input: RecordBatch) -> Result<ArrayRef, Box<dyn Error>> {
        let n = input.num_rows();
        let name_col = col_str(&input, 0)?;
        let text_col = col_str(&input, 1)?;

        let name = if name_col.is_null(0) {
            return Err("NULL model name".to_string().into());
        } else {
            name_col.value(0).to_string()
        };
        let enc = get_sentence(&name).ok_or_else(|| {
            format!("sentence model '{name}' not loaded (run ml_load_sentence first)")
        })?;

        let mut offsets: Vec<i32> = vec![0i32];
        let mut values: Vec<f64> = Vec::new();
        for i in 0..n {
            if text_col.is_null(i) {
                // null row → empty list (offset does not advance)
                offsets.push(offsets.last().unwrap().clone());
                continue;
            }
            let (_dim, vec) = embed_one(&enc, text_col.value(i))?;
            values.extend_from_slice(&vec);
            offsets.push(values.len() as i32);
        }
        let list_field = Field::new_list_field(DataType::Float64, true);
        let offsets = OffsetBuffer::new(ScalarBuffer::from(offsets));
        let values = Arc::new(Float64Array::from(values)) as ArrayRef;
        let arr = ListArray::try_new(Arc::new(list_field), offsets, values, None)?;
        Ok(Arc::new(arr))
    }

    fn signatures() -> Vec<ArrowFunctionSignature> {
        let list_field = Field::new_list_field(DataType::Float64, true);
        vec![ArrowFunctionSignature::exact(
            vec![DataType::Utf8, DataType::Utf8],
            DataType::List(Arc::new(list_field)),
        )]
    }
}
