# packs/

Machine-readable signature manifest for this extension, owned by the extension
and **pinned by consumers**.

`ml.yml` answers, without reading Rust or running the engine:

- which SQL functions the extension registers (`sql_functions`),
- which algorithm names `ml_train` / `ml_compare` accept (`algorithms`),
- which DuckDB version line this build targets (`duckdb_target`),
- whether the declared algorithm list and the trainer's `match` arms agree
  (`checks`).

## Why a checked-in copy

Consumers (dataapp node palette, swanflow node specs, agent skills) must not
maintain their own hand-copied list of "what ml can do" — that copy drifts
silently and then a UI offers a model the trainer does not implement. Instead:

- the extension owns the shape and regenerates the file,
- the consumer commits the same file and reads it at build time,
- CI compares the file with the source of truth and fails on drift.

## Contract

```bash
make packs         # regenerate packs/ml.yml from src/
make packs-check   # exit 1 if packs/ml.yml is stale (use this in CI)
python3 scripts/gen_packs.py --summary   # human-readable counts + drift
```

The generator parses source only (no build, no engine), so the gate runs in
seconds and works on a fresh checkout:

| file | what is extracted |
|---|---|
| `src/model/types.rs` | `"name" => Some(Algorithm::Variant)` — the public algorithm names |
| `src/train/mod.rs` | `Algorithm::Variant` match arms — what the trainer really handles |
| `src/lib.rs` | `register_scalar_function::<…>("name")` / `register_table_function` — the SQL surface |

Current manifest: 24 SQL functions, 34 algorithms, 34 trainer variants, no
drift. See `ml.yml`.

## Rules

1. Never hand-edit `ml.yml`; run `make packs`.
2. A change to the SQL surface or the algorithm list **is** a change to the
   consumer contract: bump `cargo_version` and let consumers re-pin.
3. If `checks` lists a variant, that is a real bug (declared but not trainable,
   or trainable but not reachable by name) — fix the code, do not silence the
   check.