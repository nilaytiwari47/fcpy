#!/usr/bin/env bash

set -euo pipefail

PACKAGE_ROOT=$(realpath "$(dirname "$0")/../")
OUTPUT_DIR="$PACKAGE_ROOT/doc/deps"

mkdir -p "$OUTPUT_DIR"

usage() {
    cat <<'EOF'
Usage:
  make deps
    make deps args='fcpy'
  make deps args='cfl'
  make deps args='test_cfl'
    make deps args='src/fcpy/cfl/asset_options.py --noshow -o doc/deps/asset_options.svg'

Behavior:
    - No args: generates fcpy graph at doc/deps/fcpy.svg
  - Presets: cfl | test_cfl | fcpy
  - Otherwise: passes args directly to pydeps
EOF
}

PYTHONPATH_DEFAULT="$PACKAGE_ROOT/src:$PACKAGE_ROOT${PYTHONPATH:+:$PYTHONPATH}"

if ! poetry run pydeps --version >/dev/null 2>&1; then
    echo "Error: pydeps is not installed in the poetry environment."
    echo "Install with: poetry add --group dev pydeps"
    exit 1
fi

if [ $# -eq 0 ]; then
    PYTHONPATH="$PYTHONPATH_DEFAULT" poetry run pydeps \
        "$PACKAGE_ROOT/src/fcpy" \
        --noshow \
        -o "$OUTPUT_DIR/fcpy.svg"
    echo "Wrote: $OUTPUT_DIR/fcpy.svg"
    exit 0
fi

first_arg=$1
shift || true

case "$first_arg" in
    -h|--help)
        usage
        ;;
    cfl)
        PYTHONPATH="$PYTHONPATH_DEFAULT" poetry run pydeps \
            "$PACKAGE_ROOT/src/fcpy/cfl" \
            --noshow \
            -o "$OUTPUT_DIR/cfl.svg" \
            "$@"
        echo "Wrote: $OUTPUT_DIR/cfl.svg"
        ;;
    test_cfl)
        PYTHONPATH="$PYTHONPATH_DEFAULT" poetry run pydeps \
            "$PACKAGE_ROOT/tests/test_cfl" \
            --noshow \
            -o "$OUTPUT_DIR/test_cfl.svg" \
            "$@"
        echo "Wrote: $OUTPUT_DIR/test_cfl.svg"
        ;;
    fcpy)
        PYTHONPATH="$PYTHONPATH_DEFAULT" poetry run pydeps \
            "$PACKAGE_ROOT/src/fcpy" \
            --noshow \
            -o "$OUTPUT_DIR/fcpy.svg" \
            "$@"
        echo "Wrote: $OUTPUT_DIR/fcpy.svg"
        ;;
    *)
        PYTHONPATH="$PYTHONPATH_DEFAULT" poetry run pydeps "$first_arg" "$@"
        ;;
esac
