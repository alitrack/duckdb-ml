.PHONY: clean clean_all

PROJ_DIR := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))

EXTENSION_NAME=ml
USE_UNSTABLE_C_API=0
# NOTE: Cargo.toml pins duckdb = "~1.10504.0" (DuckDB 1.5.4 ABI); the extension is
# published against 1.5.6. Same 1.5.x ABI line, no known break — kept deliberately.
TARGET_DUCKDB_VERSION=v1.5.6

SKIP_TESTS=1

all: configure debug

include extension-ci-tools/makefiles/c_api_extensions/base.Makefile
include extension-ci-tools/makefiles/c_api_extensions/rust.Makefile

configure: venv platform extension_version

debug: build_extension_library_debug build_extension_with_metadata_debug
release: build_extension_library_release build_extension_with_metadata_release

test: test_debug
test_debug: test_extension_debug
test_release: test_extension_release

clean: clean_build clean_rust
clean_all: clean_configure clean
