//! Term-wise generalized variance inflation from a slope covariance factor.
use super::Res;
use nalgebra::DMatrix;
use serde_json::{json, Value};

fn log_volume(a: DMatrix<f64>) -> f64 {
    a.qr().r().diagonal().iter().map(|v| v.abs().ln()).sum()
}

// C = A' A = R' R. By Jacobi's complementary minor identity the GVIF of
// block B is det(C_BB) det((C^-1)_BB). QR on the selected columns avoids
// forming normal equations or factoring a large complement for every term.
pub(super) fn compute(ids: &[usize], a: DMatrix<f64>) -> Res<Value> {
    let p = ids.len();
    if a.ncols() != p || a.nrows() < p {
        return Err("GVIF dimension mismatch".into());
    }
    let r = a.qr().r();
    let inv = r
        .solve_upper_triangular(&DMatrix::identity(p, p))
        .ok_or("singular GVIF factor")?;
    let mut start = 0;
    let mut out = Vec::new();
    for group in ids.chunk_by(|a, b| a == b) {
        let df = group.len();
        let log_root = log_volume(r.columns(start, df).into_owned())
            + log_volume(inv.rows(start, df).transpose());
        let gvif = (2. * log_root).exp();
        if !gvif.is_finite() || log_root < -1e-7 {
            return Err("unstable or overflowing GVIF".into());
        }
        out.push(json!({"block_id":group[0],"df":df,"gvif":gvif.max(1.),"adjusted":(log_root.max(0.)/df as f64).exp()}));
        start += df;
    }
    Ok(Value::Array(out))
}
