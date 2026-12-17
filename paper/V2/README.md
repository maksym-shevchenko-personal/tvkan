# TV-KAN release V2

Snapshot of the release doc (claude.ai artifact 0d63fd05-5a38-47c6-b7ff-77c77a801eaf), doc revision 20, 2026-12-17.

Changes since V1 (revision 9):
- §6: "true graph" -> reference topology on a chosen set of eight formulas; I.40.1 caveat; sensitivity with I.40.1 added (TV-KAN 80/90, pykan 18/90, BIMT 5/90; without Occam 46/90, pykan + Occam 79/90).
- §7: definition of "same graph" (node counts per layer, edge count, inputs of the output; invariant to hidden-node permutation).
- §9: training time 1.6x vs plain pykan, 1.3x vs pykan + Occam, 0.9x without Occam on either side.
- §10: 8 hand-chosen input ranges (was 7); softer wording on voting in multi-input tests; ring as failure of sums of pairwise products.
- Appendix E: Table E1 gains pre-registered structure rows (false coupling, h in one node, branches pure, ring true pairs); bullets and conclusion reworded.

Files:
- TV-KAN_release_V2.md - Markdown export of the doc (the figure is a placeholder line)
- TV-KAN_release_V2.pdf - typeset from the .md with paper/tools/build_pdf.sh (pandoc + xelatex): formulas as math, Figure 1 from the rows
- seed_spread_edges.png - Figure 1 (Section 7), drawn by paper/tools/seed_spread_edges.py
- fig_seed_spread_edges_rows.json - per-seed edges and solved flags behind Figure 1 (after grid extension)

Sensitivity check of Section 6 (I.40.1 in the reference set): python code/analyze_tables.py <runs dir> ext --with-I.40.1
