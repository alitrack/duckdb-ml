# Experimental DuckDB-Wasm smoke test

This branch builds `ml` as an Emscripten side module. Build success does not
establish runtime compatibility. Use the EH kernel; MVP runtime is not validated.
The default build excludes the optional native ONNX runtime.

## Version contract

- Browser package: `@duckdb/duckdb-wasm@1.33.1-dev57.0` (kernel v1.5.4).
- Rust target: `wasm32-unknown-emscripten`.
- Emscripten: 6.0.9, matching the CI recipe.
- Artifact routing: `ext/v1.5.4/wasm_eh/ml.duckdb_extension.wasm`.
- Extension initialization requests stable C API **v1.2.0**, as declared in
  DuckDB v1.5.4 `src/include/duckdb/main/capi/extension_api.hpp`. This API
  version is distinct from the engine release used in the repository URL.

The native entrypoint remains unchanged. Community distribution exclusions
remain unchanged until broader compatibility testing is complete.

## Reproduce

In a disposable directory, install the pinned browser package and bundle its
browser entry (it imports Arrow by bare module name):

```sh
npm init -y
npm install --save-exact @duckdb/duckdb-wasm@1.33.1-dev57.0
npm exec --yes --package=esbuild@0.28.2 -- esbuild node_modules/@duckdb/duckdb-wasm/dist/duckdb-browser.mjs --bundle --format=esm --platform=browser --outfile=duckdb-bundled.mjs
```

Download the `ml-wasm_eh` artifact from the branch's **Wasm build** workflow.
Place the unpacked file at the routing path above. Also mirror the official
JSON extension into the same repository (initialization uses JSON columns):

```sh
curl --fail --location https://extensions.duckdb.org/v1.5.4/wasm_eh/json.duckdb_extension.wasm -o ext/v1.5.4/wasm_eh/json.duckdb_extension.wasm
```

Copy `wasm-smoke.html` from this directory to the disposable directory as
`smoke.html`. Serve that directory
with a static HTTP server, then open `smoke.html` in a browser supporting WASM EH.

The page uses unsigned local extensions and `FORCE INSTALL`. When replacing a
binary at the same URL, also disable/clear the browser HTTP cache: FORCE INSTALL
alone did not prevent stale bytes in the verified browser session.
Do not enable unsigned extensions for untrusted repositories.

Acceptance is `window.acceptance.status === 'passed'`. Any thrown query or
failed assertion records `failed`. Capture `window.acceptance` as the result.
Checks include kernel identity, installation/loading, linear training and a
held-out prediction of 25, forest training/prediction, k-means training, cosine
retrieval, missing model rejection, and a successful query after that rejection.

## Observed result

CI run [49730817890](https://github.com/alitrack/duckdb-ml/actions/runs/49730817890)
built both platforms successfully at commit `b346a09`. The EH artifact SHA-256 is
`ffc96ce679f5117ee9f7e24e3231da82dc80fe660d9e9fda83dd53f8e910030e`.
The browser acceptance output is saved in `wasm-acceptance.json`: all checks
passed, including linear prediction 25, forest prediction 30, and cosine top-1
row 1 with score 1. Native `cargo test --lib --locked` reported 248 passed,
0 failed, 1 pre-existing fixture-dependent ignored test. An older artifact
requesting C API v1.5.4 was explicitly rejected by the same fail-fast harness.
Timings in the JSON are smoke-run observations, not benchmark claims.

These small fixtures do not establish parity across all algorithms, performance
at large data sizes, persistent model storage, ONNX support, or MVP runtime.
