# Paper

The current text of "TV-KAN: Tensor Voting for Structure Discovery in Kolmogorov–Arnold Networks"; earlier versions are in the git history.

- `TV-KAN_release.md` - Markdown export of the text (Figure 1 is a placeholder line there)
- `TV-KAN_release.pdf` - typeset from the .md: formulas as math, Figure 1 drawn from its data
- `seed_spread_edges.png` - Figure 1 (Section 7)
- `fig_seed_spread_edges_rows.json` - per-seed edges and solved flags behind Figure 1 (after grid extension)
- `tools/` - the build: `bash paper/tools/build_pdf.sh` (needs pandoc, xelatex, DejaVu fonts, Latin Modern Math, matplotlib)

Sensitivity check of Section 6 (I.40.1 in the reference set): `python code/analyze_tables.py <runs dir> ext --with-I.40.1`.
