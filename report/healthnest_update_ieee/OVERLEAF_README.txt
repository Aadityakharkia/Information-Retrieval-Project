HealthNest update report - IEEE conference format (IEEEtran)

1. overleaf.com -> New Project -> Upload Project -> choose healthnest_update_ieee_overleaf.zip.
2. Menu -> Main document: healthnest_update_ieee.tex. Compiler: pdfLaTeX (the default). Recompile.

Before submitting:
- Tables in tables/ and the figure in figures/ are generated from eval/results/beir_summary.json by
  report/make_update_figures.py. Re-run it after a new benchmark instead of editing numbers by hand.
- Section II / Table I list some changes as "WT" (working tree, not committed on 30 Nov 2026).
  Once they are committed, change that wording.
- References use the course format "Author, A., Year, Month. Title. In Venue (pp. x-y)." with IEEE [n] citations.
- The Declaration of AI Assistance names only Claude (this update) and the AI coding assistant logged in
  docs/AI_USAGE_LOG.md. Add any other AI tools the team used (see the TODO comment above that section).
