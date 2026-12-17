#!/usr/bin/env bash
# Typeset one release snapshot: bash build_pdf.sh ../V3   (needs pandoc and xelatex with DejaVu and Latin Modern Math)
set -euo pipefail
V="$(cd "$1" && pwd)"; T="$(cd "$(dirname "$0")" && pwd)"; N="$(basename "$V")"
W="$(mktemp -d)"
python3 "$T/prepare_md.py" "$V/TV-KAN_release_$N.md" "$W/paper.md"
python3 "$T/seed_spread_edges.py" "$V/fig_seed_spread_edges_rows.json" "$W/seed_spread_edges.png"
( cd "$W" && pandoc paper.md -o paper.pdf --pdf-engine=xelatex --lua-filter="$T/widths.lua" -H "$T/hdr.tex" \
    -V mainfont="DejaVu Serif" -V sansfont="DejaVu Sans" -V monofont="DejaVu Sans Mono" -V mathfont="Latin Modern Math" \
    -V geometry:margin=2cm -V fontsize=10pt -V colorlinks=true -V linkcolor=blue -V urlcolor=blue --resource-path=. )
cp "$W/paper.pdf" "$V/TV-KAN_release_$N.pdf"; cp "$W/seed_spread_edges.png" "$V/"
echo "wrote $V/TV-KAN_release_$N.pdf"
