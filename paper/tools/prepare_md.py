"""Turn the Markdown export of the release doc into pandoc input:
LaTeX code blocks -> display math, the chart placeholder -> the figure, two symbols -> math."""
import re, sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src, encoding="utf-8").read()
s = re.sub(r"```latex\n(.*?)\n```", lambda m: "$$\n" + m.group(1) + "\n$$", s, flags=re.S)
s = re.sub(r"^\*Chart: .*? \((Feynman held-out runs.*?)\)\*$",
           lambda m: "![Edges of the selected network for each formula and seed; all 10 seeds, one dot per seed (seeds 0–9 left to right), "
                     "filled = solved after grid extension, hollow = not solved; vertical line = range across seeds. "
                     + m.group(1)[0].upper() + m.group(1)[1:] + ".](seed_spread_edges.png){width=100%}", s, flags=re.M)
s = s.replace("ℓ₀", "$\\ell_0$").replace("𝒩(", "$\\mathcal{N}$(")
open(dst, "w", encoding="utf-8").write(s)
