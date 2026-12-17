#!/usr/bin/env bash
# Typeset the paper: bash paper/tools/build_pdf.sh   (needs pandoc and xelatex with DejaVu and Latin Modern Math, matplotlib)
set -euo pipefail
T="$(cd "$(dirname "$0")" && pwd)"; P="$(cd "$T/.." && pwd)"
W="$(mktemp -d)"
python3 "$T/prepare_md.py" "$P/TV-KAN_release.md" "$W/paper.md"
python3 "$T/seed_spread_edges.py" "$P/fig_seed_spread_edges_rows.json" "$W/seed_spread_edges.png"
( cd "$W" && pandoc paper.md -o paper.pdf --pdf-engine=xelatex --lua-filter="$T/widths.lua" -H "$T/hdr.tex" \
    -V mainfont="DejaVu Serif" -V sansfont="DejaVu Sans" -V monofont="DejaVu Sans Mono" -V mathfont="Latin Modern Math" \
    -V geometry:margin=2cm -V fontsize=10pt -V colorlinks=true -V linkcolor=blue -V urlcolor=blue --resource-path=. )
cp "$W/paper.pdf" "$P/TV-KAN_release.pdf"; cp "$W/seed_spread_edges.png" "$P/"
echo "wrote $P/TV-KAN_release.pdf"
