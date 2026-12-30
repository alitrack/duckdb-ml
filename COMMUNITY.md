# DuckDB community release checklist

Release v0.4.0 of `ml` from [alitrack/duckdb-ml](https://github.com/alitrack/duckdb-ml) under the MIT license.

1. Match the package version in Cargo.toml, Cargo.lock and description.yml. Run `python3 scripts/gen_packs.py --check`.
2. Run `cargo test --locked --lib`, `cargo clippy --locked --lib` and `cargo build --locked --release`. Run the SQL tests in `scripts/test_*.py` against the packaged build, including the held-out scoring regression.
3. Verify the distribution pipeline for the release commit and tag. Check platform exclusions in description.yml.
4. Update `extensions/ml/description.yml` in [duckdb/community-extensions](https://github.com/duckdb/community-extensions) with the version and full release commit. Submit a pull request.
5. Once deployed, install from community in a fresh extension directory. Verify the loaded version, execute the descriptor example and repeat the CV regression.
