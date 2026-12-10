.PHONY: clean clean_all

PROJ_DIR := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))

EXTENSION_NAME=ml
USE_UNSTABLE_C_API=0
# Target must match .github/workflows/MainDistributionPipeline.yml (duckdb_version:
# v1.5.4) — the published binaries come from CI, so local builds use the same ABI.
TARGET_DUCKDB_VERSION=v1.5.4

SKIP_TESTS=1

all: configure debug

# Signature manifest for consumer side (dataapp / swanflow / agent skills).
# `make packs-check` is the drift gate: it fails when the code surface changed
# but packs/ml.yml was not regenerated.
.PHONY: packs packs-check
packs:
	python3 scripts/gen_packs.py --write
packs-check:
	python3 scripts/gen_packs.py --check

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
