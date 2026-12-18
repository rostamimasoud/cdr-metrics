"""Assemble the manuscript figure set.

Copies the 13 main-text figures and the 26 supplementary figures (vector PDF) into
manuscript/figures and manuscript/si_figures, and rasterises each PDF to a PNG with PyMuPDF
(1,200 dpi for line art, 600 dpi for combination art), so that every figure ships as both
.pdf and .png as the journal requires.

Run: bash analysis/py.sh paper/manuscript/make_figures.py
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
LATEX = HERE.parent / "manuscript_LaTeX"   # LaTeX package of the manuscript and SI
PAPER = HERE.parent
RP = PAPER.parent / "analysis"
WP = {n: RP / d / "figures" for n, d in {
    2: "WP02_multigas_atlas", 3: "WP03_translation_layer", 4: "WP04_crediting_error", 5: "WP05_metrics_attainability",
    6: "WP06_optimal_robust_portfolios", 7: "WP07_noregret_fixed_mixes", 8: "WP08_multibasket_rules",
    9: "WP09_timing_path_constraints", 10: "WP10_uncertainty_confidence", 12: "WP12_application_robustness"}.items()}
G = PAPER / "figures"

MAIN = {
    "fig01_framework": G / "Fig_framework.pdf",
    "fig02_decomposition": G / "Fig1.pdf",
    "fig03_metrics_portfolios": G / "Fig3.pdf",
    "fig04_net_warming": G / "Fig_networming.pdf",
    "fig05_ambiguity_cost": G / "Fig4.pdf",
    "fig06_schedules": WP[9] / "figW9_1_schedules.pdf",
    "fig07_two_basket": G / "Fig5.pdf",
    "fig08_basket_warming": WP[8] / "figW8_1_temperature.pdf",
    "fig09_confidence": WP[10] / "figW10_3_confidence.pdf",
    "fig10_robustness": WP[12] / "figW12_1_robustness.pdf",
    "fig11_new_zealand": G / "Fig_nz.pdf",
    "fig12_crediting_error": WP[4] / "figW4_2_error_horizon.pdf",
    "fig13_rule_portfolios": WP[4] / "figW4_4_portfolios.pdf",
}

SI = {
    "figS01_tier1": WP[2] / "figW2_1_tier1.pdf",
    "figS02_atlas": WP[2] / "figW2_3_atlas_contours.pdf",
    "figS03_atlas3d": G / "FigS_atlas3d.pdf",
    "figS04_step_error": WP[2] / "figW2_7_grid_step_SI.pdf",
    "figS05_horizon_profiles": WP[2] / "figW2_5_horizon_profiles.pdf",
    "figS06_uncertainty_width": WP[2] / "figW2_4_uncertainty_width.pdf",
    "figS07_sobol_ratio": WP[2] / "figW2_6_sobol.pdf",
    "figS08_gas_error": WP[3] / "figW3_3_gas_error.pdf",
    "figS09_storage_by_metric": WP[3] / "figW3_1_storage_ratio.pdf",
    "figS10_storage_vs_gas_error": WP[3] / "figW3_2_h2.pdf",
    "figS11_store_credit": WP[4] / "figW4_3_store_credit.pdf",
    "figS12_credit_horizon": WP[5] / "figW5_1_attainability.pdf",
    "figS13_cost_horizon": WP[6] / "figW6_2_cost.pdf",
    "figS14_reversals": WP[9] / "figW9_5_reversal.pdf",
    "figS15_noregret": WP[7] / "figW7_1_noregret.pdf",
    "figS16_fixedmix": WP[7] / "figW7_2_fixedmix.pdf",
    "figS17_matrices": WP[6] / "figW6_3_matrices.pdf",
    "figS18_schedule_warming": WP[9] / "figW9_3_temperature.pdf",
    "figS19_path_constraints": WP[9] / "figW9_4_path.pdf",
    "figS20_pareto": WP[9] / "figW9_6_pareto.pdf",
    "figS21_blend": WP[9] / "figW9_7_blend.pdf",
    "figS22_rules_thermal": WP[8] / "figW8_2_rules.pdf",
    "figS23_sequential": WP[8] / "figW8_4_h5.pdf",
    "figS24_gasmetric": WP[9] / "figW9_8_gasmetric.pdf",
    "figS25_montecarlo": WP[10] / "figW10_1_montecarlo.pdf",
    "figS26_sobol_cost": WP[10] / "figW10_2_sobol.pdf",
}


LINE_ART_DPI = 1200    # vector line art (journal minimum 1,000-1,200 dpi)
COMBINATION_DPI = 600  # line art with embedded halftone (rasterised contour fills, heat maps)


def rasterise(pdf: Path, png: Path) -> int:
    """Write the PNG copy of a one-page PDF and return the dpi used.

    A figure whose PDF embeds raster images is combination art (600 dpi); a purely
    vector figure is line art (1,200 dpi).
    """
    doc = pymupdf.open(pdf)
    page = doc[0]
    dpi = COMBINATION_DPI if page.get_images() else LINE_ART_DPI
    pix = page.get_pixmap(dpi=dpi, alpha=False)
    pix.save(png)
    doc.close()
    return dpi


def assemble(mapping: dict, outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    for stale in outdir.glob("fig*.*"):  # drop files from a previous numbering
        stale.unlink()
    for name, src in mapping.items():
        if not src.exists():
            raise FileNotFoundError(src)
        shutil.copyfile(src, outdir / f"{name}.pdf")
        dpi = rasterise(src, outdir / f"{name}.png")
        print(f"  {name}: pdf + {dpi}-dpi png  <- {src.name}")


def main() -> int:
    assemble(MAIN, LATEX / "figures")
    assemble(SI, LATEX / "si_figures")
    print("figures assembled")
    return 0


if __name__ == "__main__":
    sys.exit(main())
