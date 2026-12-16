#!/bin/bash
# Numbers, figures, write-up and slides from results/ (needs galpy with actionAngleStaeckelInverse)
set -e
cd "$(dirname "$0")"; PY=${PY:-python}
$PY texnumbers.py; $PY figures.py oned training sixd orbit; $PY slidefigs.py
for d in writeup/main slides/slides; do (cd $(dirname $d); for i in 1 2; do pdflatex -interaction=nonstopmode -halt-on-error $(basename $d).tex | grep -E "ndefined|Output written"; done); done
