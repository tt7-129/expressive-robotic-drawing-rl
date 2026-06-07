#!/usr/bin/env bash
# Compile the LaTeX report inside a TeX Live Docker container.
# Usage: bash scripts/compile_latex.sh
# Requires: Docker.
#
# Falls back to a local pdflatex if one is on PATH.
set -euo pipefail

cd "$(dirname "$0")/.."
REPORT_DIR="report"

# Prefer local pdflatex/xelatex if available
if command -v xelatex >/dev/null 2>&1; then
  echo "[compile] using local xelatex"
  cd "$REPORT_DIR"
  for i in 1 2 3; do
    xelatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null || true
    bibtex main || true
  done
  xelatex -interaction=nonstopmode -halt-on-error main.tex
  cd ..
  echo "[compile] done — see $REPORT_DIR/report.pdf"
  exit 0
fi

if ! command -v docker >/dev/null 2>&1; then
  echo "[compile] neither xelatex nor docker found; install basictex or docker" >&2
  exit 1
fi

echo "[compile] using Docker (texlive/texlive) + xelatex for CJK"
docker run --rm -i \
  -v "$(pwd):/work" \
  -w "/work/$REPORT_DIR" \
  texlive/texlive:latest \
  bash -c '
    set -e
    for i in 1 2 3; do
      xelatex -interaction=nonstopmode -halt-on-error main.tex || true
    done
  '
# Also produce a stable filename
cp "$REPORT_DIR/main.pdf" "$REPORT_DIR/report.pdf" 2>/dev/null || true
echo "[compile] done — see $REPORT_DIR/report.pdf"
