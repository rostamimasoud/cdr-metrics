"""WP1 figures (figures/): PNG copies of the main-case figures.

The 11 figures are drawn by the upstream scripts (rerun by run_d1b.py with the
corrected model, non-fossil methane) straight into figures/ as PDF. This script adds
a PNG of each, so that every figure is there in both formats, as in WP02/WP03.

  fig1_framework      measure families, cooling and the CH4/N2O/CO2 pulses (panel d gas-only, see README)
  fig2_durability     compensation ratio and horizon sensitivity against durability
  fig3_portfolio      agricultural pathway and the least-cost portfolio
  fig4_uncertainty    Monte Carlo cost, Sobol indices, guaranteed neutrality
  fig5_dynamic        deployment schedule (upstream per-period costing, see README)
  fig6_atlas          compensation-ratio atlas, eight gases
  figS1-figS5         SI figures: algebra check, ingredients, structural check,
                      credit vs peak, portfolio geometry
"""
import sys
from pathlib import Path

import pypdfium2 as pdfium

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
EXPECTED = 11
WIDTH_PX = 1400


def main() -> int:
    pdfs = sorted(FIG.glob("*.pdf"))
    for p in pdfs:
        doc = pdfium.PdfDocument(str(p))
        page = doc[0]
        img = page.render(scale=WIDTH_PX / page.get_width()).to_pil()
        img.save(p.with_suffix(".png"))
        print(f"  figure -> figures/{p.stem}.png {img.size}")
        page.close()
        doc.close()
    if len(pdfs) != EXPECTED:
        print(f"expected {EXPECTED} figures in figures/, found {len(pdfs)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
