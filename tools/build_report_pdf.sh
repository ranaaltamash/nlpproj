#!/usr/bin/env bash
# Build report/report.pdf from report/report.md.
#   pandoc  : Markdown -> standalone HTML (MathML for equations, figures embedded)
#   chromium: HTML -> PDF (A4), headless
# Usage: bash tools/build_report_pdf.sh [path/to/chrome]
set -euo pipefail
cd "$(dirname "$0")/.."
CHROME="${1:-${CHROME:-$(command -v chromium || command -v google-chrome || echo /opt/pw-browsers/chromium-1243/chrome-linux64/chrome)}}"
OUT_HTML="report/report.html"

pandoc report/report.md \
  --from markdown+tex_math_dollars+pipe_tables+implicit_figures \
  --to html5 --standalone --mathml --embed-resources \
  --resource-path=report:. \
  --css tools/report.css \
  --metadata pagetitle="MeZO reproduction report" \
  -o "$OUT_HTML"

"$CHROME" --headless --no-sandbox --disable-gpu \
  --no-pdf-header-footer --print-to-pdf="report/report.pdf" \
  "file://$PWD/$OUT_HTML" 2>/dev/null
rm -f "$OUT_HTML"
echo "wrote report/report.pdf"
