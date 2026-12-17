# TV-KAN release V3

Snapshot of the release doc (claude.ai artifact 0d63fd05-5a38-47c6-b7ff-77c77a801eaf), doc revision 31, 2026-12-17.

Changes since V2 (revision 20):
- Header line: author and date only; machine type and which tables come from the rerun moved to Code availability.
- Related work: new paragraphs "Learned sparse KAN architectures" (Bagrow and Bongard 2025, v2; Fan et al. 2025, ShapKAN) and "Robustness of KAN interpretations" (Sovrano et al. 2026; Jaraiz et al. 2026), checked against the full texts.
- New References section (15 entries, after the Conclusion), including the data sources of Appendix C (ATNF, NASA Exoplanet Archive, AME2020).

Checked: "Liu's thesis, Table 2.10" is the Feynman dataset table of Liu (2025), MIT PhD thesis. Open: Newcomb (1882) is not yet in References.

Files:
- TV-KAN_release_V3.md - Markdown export of the doc (the figure is a placeholder line)
- TV-KAN_release_V3.pdf - typeset from the .md with paper/tools/build_pdf.sh (pandoc + xelatex): formulas as math, Figure 1 from the rows
- seed_spread_edges.png - Figure 1 (Section 7), drawn by paper/tools/seed_spread_edges.py
- fig_seed_spread_edges_rows.json - per-seed edges and solved flags behind Figure 1 (after grid extension)

Sensitivity check of Section 6 (I.40.1 in the reference set): python code/analyze_tables.py <runs dir> ext --with-I.40.1
