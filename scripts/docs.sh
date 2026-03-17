#!/usr/bin/env bash

set -euo pipefail

PACKAGE_ROOT=$(realpath $(dirname $0)/../)
OUTPUT_DIR=$PACKAGE_ROOT/doc/pdoc
MODE=html
SCOPE=all

usage() {
	echo "Usage: make docs [args='[html|pdf] [all|cfl|prb]']"
	echo "Defaults: mode=html, scope=all (both cfl and prb)"
}

if [ $# -ge 1 ]; then
	case "$1" in
		html|pdf)
			MODE="$1"
			shift
			;;
		all|cfl|prb)
			SCOPE="$1"
			shift
			;;
		*)
			echo "Unknown docs argument: $1"
			usage
			exit 1
			;;
	esac
fi

if [ $# -ge 1 ]; then
	case "$1" in
		all|cfl|prb)
			SCOPE="$1"
			shift
			;;
		*)
			echo "Unknown docs scope: $1"
			usage
			exit 1
			;;
	esac
fi

if [ $# -ne 0 ]; then
	echo "Too many arguments."
	usage
	exit 1
fi

if [ "$SCOPE" = "all" ]; then
	SCOPES=(cfl prb)
else
	SCOPES=("$SCOPE")
fi

mkdir -p "$OUTPUT_DIR"

case "$MODE" in
	html)
		;;
	pdf)
		if ! command -v pandoc >/dev/null 2>&1; then
			echo "Error: pandoc is required for PDF docs."
			echo "Install pandoc and a LaTeX engine, then run: make docs args='pdf [$SCOPE]'"
			exit 1
		fi

		if ! command -v xelatex >/dev/null 2>&1; then
			echo "Error: xelatex is required for PDF docs generated from pdoc3 output."
			echo "Install xelatex (texlive-xetex), then run: make docs args='pdf [$SCOPE]'"
			exit 1
		fi
		;;
	*)
		echo "Unknown docs mode: $MODE"
		usage
		exit 1
		;;
esac

for ITEM in "${SCOPES[@]}"; do
	case "$ITEM" in
		cfl)
			SOURCE_DIR=$PACKAGE_ROOT/src/fcpy/cfl
			HTML_INDEX=$OUTPUT_DIR/cfl/index.html
			PDF_FILE=$OUTPUT_DIR/cfl.pdf
			;;
		prb)
			SOURCE_DIR=$PACKAGE_ROOT/src/fcpy/prb
			HTML_INDEX=$OUTPUT_DIR/prb/index.html
			PDF_FILE=$OUTPUT_DIR/prb.pdf
			;;
	esac

case "$MODE" in
	html)
		python -m pdoc \
			--output-dir "$OUTPUT_DIR" \
			--force \
			--html \
			--config latex_math=True \
			"$SOURCE_DIR"
		echo "Docs generated: $HTML_INDEX"
		;;
	pdf)
		tmp_md=$(mktemp)
		tmp_md_fixed=$(mktemp)

		python -m pdoc \
			--pdf \
			--config latex_math=True \
			"$SOURCE_DIR" > "$tmp_md"

		python - "$tmp_md" "$tmp_md_fixed" <<'PY'
import re
import sys

source_path, target_path = sys.argv[1], sys.argv[2]
text = open(source_path, encoding="utf-8").read()

text = re.sub(
	r"\$\$\s*\\begin\{align\*\}(.*?)\\end\{align\*\}\s*\$\$",
	r"\\begin{align*}\1\\end{align*}",
	text,
	flags=re.S,
)

unicode_spaces = {
	0x00A0: 0x20,
	0x2000: 0x20,
	0x2001: 0x20,
	0x2002: 0x20,
	0x2003: 0x20,
	0x2004: 0x20,
	0x2005: 0x20,
	0x2006: 0x20,
	0x2007: 0x20,
	0x2008: 0x20,
	0x2009: 0x20,
	0x200A: 0x20,
	0x202F: 0x20,
	0x205F: 0x20,
	0x3000: 0x20,
}
text = text.translate(unicode_spaces)
text = text.replace("&ensp;", " ")

text = re.sub(r"^([^\n]+)\n-----=$", r"## \1", text, flags=re.MULTILINE)

open(target_path, "w", encoding="utf-8").write(text)
PY

		pandoc \
			--from=markdown+abbreviations+tex_math_single_backslash \
			--pdf-engine=xelatex \
			--toc --toc-depth=4 \
			-o "$PDF_FILE" "$tmp_md_fixed"
		rm -f "$tmp_md" "$tmp_md_fixed"
		echo "Docs generated: $PDF_FILE"
		;;
esac
done
