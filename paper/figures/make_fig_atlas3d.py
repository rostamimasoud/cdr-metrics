"""Supplementary 3D view of the compensation-ratio atlas.

Two 3D surfaces of log10 alpha(tau_bar, T_H) for non-fossil methane and nitrous oxide,
first-order release, central parameters — the same data as the contour atlas
(figW2_3_atlas_contours; alpha = iGTP_s x D), rendered as surfaces with the decade
contours projected onto the base plane. Viridis is perceptually uniform, so the surface
stays readable in black-and-white print.

Run: bash analysis/py.sh paper/figures/make_fig_atlas3d.py   (writes paper/figures/FigS_atlas3d.pdf/.png)
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE.parent.parent / "analysis" / "WP02_multigas_atlas" / "results"
sys.path.insert(0, str(HERE.parent.parent / "analysis" / "WP02_multigas_atlas"))

from common import DOUBLE, configure, panel_label  # noqa: E402  (upstream, read-only)

GASES = [("CH4", "CH$_4$ (non-fossil)"), ("N2O", "N$_2$O")]


def main() -> int:
    configure()
    gff = pd.read_csv(RES / "gas_factors_fine.csv.gz")
    sff = pd.read_csv(RES / "storage_factors_fine.csv.gz")
    sff = sff[sff.family == "Exponential release"]
    tau = np.sort(sff.tau_bar_yr.unique())
    th = np.sort(sff.horizon_yr.unique())
    D = sff.pivot(index="tau_bar_yr", columns="horizon_yr", values="D").loc[tau, th].values
    LT, LH = np.meshgrid(np.log10(tau), np.log10(th), indexing="ij")

    fig = plt.figure(figsize=(DOUBLE, 0.46 * DOUBLE))
    for j, ((key, lab), letter) in enumerate(zip(GASES, "ab"), start=1):
        g = gff[gff.gas == key].set_index("horizon_yr").iGTP.loc[th].values
        K = np.log10(D * g[None, :])
        ax = fig.add_subplot(1, 2, j, projection="3d")
        surf = ax.plot_surface(LT, LH, K, cmap="viridis", rstride=1, cstride=1,
                               linewidth=0, antialiased=True, alpha=0.95)
        # decade contours projected on the base plane, as in the 2D atlas
        dec = np.arange(np.ceil(K.min()), np.floor(K.max()) + 1)
        if len(dec):
            ax.contour(LT, LH, K, levels=dec, zdir="z", offset=K.min() - 0.4,
                       colors="#555555", linewidths=0.5)
        ax.set_zlim(K.min() - 0.4, K.max())
        ax.view_init(elev=24, azim=-125)
        ax.set_xticks(np.log10([1, 10, 100, 1000]))
        ax.set_xticklabels(["1", "10", "100", "1,000"], fontsize=5.8)
        ax.set_yticks(np.log10([20, 50, 100, 200, 500]))
        ax.set_yticklabels(["20", "50", "100", "200", "500"], fontsize=5.8)
        zt = np.arange(np.ceil(K.min()), np.floor(K.max()) + 1)
        ax.set_zticks(zt)
        ax.set_zticklabels([f"$10^{{{int(v)}}}$" for v in zt], fontsize=5.8)
        ax.set_xlabel(r"Mean storage time $\bar\tau$ (yr)", fontsize=6.2, labelpad=-4)
        ax.set_ylabel("Time horizon $T_H$ (yr)", fontsize=6.2, labelpad=-4)
        ax.set_zlabel(r"$\alpha$ (kg CO$_2$ per kg gas)", fontsize=6.2, labelpad=-4)
        ax.tick_params(pad=-2)
        # colour duplicates the z axis, so no colour bar; the gas name sits inside the axes
        ax.set_box_aspect((1.15, 1.0, 0.62))
        # 3D axes have no transAxes offset like 2D; place the panel label manually
        ax.text2D(0.02, 0.92, letter, transform=ax.transAxes, fontsize=8.5,
                  fontweight="bold", va="top", ha="left")
    fig.subplots_adjust(left=0.02, right=0.98, top=1.02, bottom=0.04, wspace=0.10)
    fig.savefig(HERE / "FigS_atlas3d.pdf")
    fig.savefig(HERE / "FigS_atlas3d.png", dpi=600)
    plt.close(fig)
    print("figure -> paper/figures/FigS_atlas3d.pdf")
    return 0


if __name__ == "__main__":
    sys.exit(main())
