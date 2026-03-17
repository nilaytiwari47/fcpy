#!/usr/bin/env bash

PACKAGE_ROOT=$(realpath $(dirname $0)/../)
SRC_FOLDER=$PACKAGE_ROOT/src
TESTS_FOLDER=$PACKAGE_ROOT/tests

ARGS=("$@")

if [ ${#ARGS[@]} -eq 0 ]; then
	poetry run ruff check "$SRC_FOLDER" "$TESTS_FOLDER"
else
	poetry run ruff check "${ARGS[@]}"
fi
