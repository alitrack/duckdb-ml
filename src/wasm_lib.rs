// Wasm target entry: the extension-ci-tools rust.Makefile builds wasm platforms
// via `cargo build --target wasm32-unknown-emscripten --example ml`, and
// emscripten side modules need a `staticlib` crate-type — Cargo cannot select
// crate-type per target, so this file remaps the lib crate by path. Mirrors
// duckdb-tantivy's src/wasm_lib.rs (which mirrors duckdb-html-readability).
//
// The `pub use` re-exports the modules at the example crate root so the
// `crate::...` paths inside src/lib.rs and its submodules still resolve.
//
// Native builds never touch this file.
#[path = "lib.rs"]
mod ml_ext;

pub use ml_ext::*;
