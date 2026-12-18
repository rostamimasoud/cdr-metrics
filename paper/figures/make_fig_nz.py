"""Fig. 11 of the manuscript: New Zealand map and the sectoral pathways being offset.

a  The 16 regions of New Zealand (Natural Earth 10 m admin-1 boundaries, public domain)
   coloured by the 2024 emissions of the agriculture, forestry and fishing industry per unit
   area (Stats NZ regional accounts, CC BY 4.0; nz_regions.py), largest cities (populated-places
   10 m), capital starred; inset: locator in the south-west Pacific (Natural Earth 50 m).
   Plate-carree with latitude-corrected aspect; 200-km scale bar.
b-e  The four sectoral pathways of WP4 (same data and styles as figW4_1_pathways):
   agricultural CH4 with the nine SSP extensions after 2050 (SSP5-3.4-OS highlighted),
   agricultural N2O, energy CO2 and energy CH4 held constant after 2050; dotted grey,
   Inventory 2026 history 1990-2024.
Run: bash analysis/py.sh paper/figures/make_fig_nz.py   (writes paper/figures/Fig_nz.pdf/.png)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
RP = HERE.parent.parent / "analysis"
sys.path.insert(0, str(RP / "WP04_crediting_error"))
sys.path.insert(0, str(HERE))

import nz_data as D  # noqa: E402
import nz_regions as R  # noqa: E402
import wp4 as W  # noqa: E402
from common import COLOURS, DOUBLE, configure, panel_label  # noqa: E402  (upstream, read-only)

INK, MUTED = "#2a2a2a", "#7a7a7a"
LAND, LAND_EDGE, SEA = "#e8e3d3", "#5a5a5a", "white"
#: class edges of the agricultural-emission intensity (t CO2-e km-2 yr-1)
INTENSITY_BOUNDS = [0, 50, 100, 150, 200, 250, 350]
MAPD = HERE / "map_data"
#: main-island window (Chatham and subantarctic islands excluded)
LON0, LON1, LAT0, LAT1 = 165.5, 179.3, -47.6, -33.8
#: labelled cities; every label offset places the text over open sea, not over a coloured region
CITIES = ["Auckland", "Tauranga", "Wellington", "Christchurch", "Dunedin"]
CITY_OFF = {"Auckland": (4, 2, "left"), "Tauranga": (4, 2, "left"), "Wellington": (6, -9, "left"),
            "Christchurch": (5, 6, "left"), "Dunedin": (5, -1, "left")}


def _rings(geom):
    """Outer rings of a (Multi)Polygon as [n x 2] arrays."""
    if geom["type"] == "Polygon":
        return [np.asarray(geom["coordinates"][0], float)]
    return [np.asarray(p[0], float) for p in geom["coordinates"]]


def _fill(ax, geom, **kw):
    for poly in R.polygons(geom):
        ring = poly[0]
        lon = np.where(ring[:, 0] < 0, ring[:, 0] + 360.0, ring[:, 0])
        if lon.min() > LON1 or lon.max() < LON0 or ring[:, 1].min() > LAT1 or ring[:, 1].max() < LAT0:
            continue
        ax.fill(lon, ring[:, 1], **kw)


def draw_map(ax):
    ax.set_facecolor(SEA)
    # regions coloured by agricultural emissions per unit area; discrete classes of a sequential
    # map that is monotonic in lightness, so the classes stay distinct in grey-scale print
    n_cls = len(INTENSITY_BOUNDS) - 1
    cmap = ListedColormap(plt.get_cmap("YlOrBr")(np.linspace(0.12, 0.95, n_cls)))
    norm = BoundaryNorm(INTENSITY_BOUNDS, ncolors=n_cls)
    for r in R.regions():
        _fill(ax, r["geometry"], facecolor=cmap(norm(r["intensity_t_per_km2"])),
              edgecolor=LAND_EDGE, lw=0.35, zorder=2)
    for g in R.other_land():  # outlying islands that are not one of the 16 regions
        _fill(ax, g, facecolor=LAND, edgecolor=LAND_EDGE, lw=0.35, zorder=2)
    # colour bar in the open Tasman Sea west of the South Island, ticks and label on its right
    cax = ax.inset_axes([0.04, 0.30, 0.03, 0.30])
    cb = plt.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, spacing="uniform",
                      ticks=INTENSITY_BOUNDS)
    cb.ax.tick_params(labelsize=5.0, length=1.6, pad=1.2)
    cb.outline.set_linewidth(0.5)
    cb.set_label("Agricultural emissions\n(t CO$_2$-e km$^{-2}$ yr$^{-1}$)", fontsize=5.2, labelpad=2)
    # graticule
    for x in range(166, 180, 4):
        ax.axvline(x, color="#b9c4cc", lw=0.3, zorder=1)
    for y in range(-46, -33, 4):
        ax.axhline(y, color="#b9c4cc", lw=0.3, zorder=1)
    ax.set_xticks(range(166, 180, 4))
    ax.set_xticklabels([f"{x}°E" for x in range(166, 180, 4)], fontsize=5.4)
    ax.set_yticks(range(-46, -33, 4))
    ax.set_yticklabels([f"{-y}°S" for y in range(-46, -33, 4)], fontsize=5.4)
    ax.tick_params(length=2, pad=1.5)
    # cities
    cities = {c["name"]: c for c in json.loads((MAPD / "nz_cities.json").read_text(encoding="utf8"))}
    for name in CITIES:
        c = cities[name]
        cap = bool(c.get("cap"))
        ax.plot(c["lon"], c["lat"], marker="*" if cap else "o", ms=6.0 if cap else 2.6,
                mfc="#ff0000" if cap else INK, mec="white", mew=0.4, zorder=5, ls="none")
        dx, dy, ha = CITY_OFF[name]
        ax.annotate(name + (" (capital)" if cap else ""), (c["lon"], c["lat"]),
                    xytext=(dx, dy), textcoords="offset points", fontsize=5.4, color=INK,
                    zorder=6, va="center", ha=ha,
                    path_effects=[pe.withStroke(linewidth=1.6, foreground="white")])
    # sea names (open water, clear of the colour bar and the scale bar)
    ax.text(170.4, -38.8, "Tasman\nSea", fontsize=5.4, color="#5f7685", style="italic",
            ha="center", linespacing=1.2, zorder=3)
    ax.text(178.0, -40.9, "Pacific\nOcean", fontsize=5.4, color="#5f7685", style="italic",
            ha="center", linespacing=1.2, zorder=3)
    # 200-km scale bar at ~45.8 S (1 deg lon = 111.32 cos(45.8) = 77.6 km)
    lat_bar = -46.9
    deg = 200.0 / (111.32 * np.cos(np.radians(abs(lat_bar))))
    x0 = 171.6
    ax.plot([x0, x0 + deg], [lat_bar, lat_bar], color=INK, lw=1.2, zorder=5)
    for x in (x0, x0 + deg):
        ax.plot([x, x], [lat_bar - 0.08, lat_bar + 0.08], color=INK, lw=0.8, zorder=5)
    ax.text(x0 + deg / 2, lat_bar + 0.15, "200 km", ha="center", va="bottom", fontsize=5.4, color=INK)
    # north arrow
    ax.annotate("N", xy=(178.6, -34.6), xytext=(178.6, -35.9), fontsize=6.5, color=INK,
                ha="center", va="top", fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", lw=0.9, color=INK))
    ax.set_xlim(LON0, LON1)
    ax.set_ylim(LAT0, LAT1)
    ax.set_aspect(1.0 / np.cos(np.radians(41.0)))
    for s in ax.spines.values():
        s.set_linewidth(0.6)
        s.set_color(INK)
    # inset: locator in the south-west Pacific (upper-left corner, open ocean)
    axi = ax.inset_axes([0.015, 0.725, 0.40, 0.26])
    axi.set_facecolor(SEA)
    world = json.loads((MAPD / "world_50m.json").read_text(encoding="utf8"))
    for f in world["features"]:
        for ring in _rings(f["geometry"]):
            lon = np.where(ring[:, 0] < 0, ring[:, 0] + 360.0, ring[:, 0])
            if lon.min() > 215 or lon.max() < 108 or ring[:, 1].min() > 8 or ring[:, 1].max() < -55:
                continue
            if (lon.max() - lon.min()) > 180:  # ring crossing the cut, skip (outside window anyway)
                continue
            axi.fill(lon, ring[:, 1], facecolor="#d6d0bf", edgecolor="none", lw=0, zorder=2)
    axi.add_patch(Rectangle((LON0, LAT0), LON1 - LON0, LAT1 - LAT0, facecolor="none",
                            edgecolor="#ff0000", lw=0.9, zorder=4))
    axi.text(133.0, -24.0, "Australia", fontsize=4.8, color="#6b665a", ha="center", zorder=3)
    axi.text(172.0, -31.5, "New\nZealand", fontsize=4.8, color="#ff0000", ha="center",
             linespacing=1.1, zorder=4)
    axi.set_xlim(110, 195)
    axi.set_ylim(-52, 0)
    axi.set_aspect(1.0 / np.cos(np.radians(30.0)))
    axi.set_xticks([])
    axi.set_yticks([])
    for s in axi.spines.values():
        s.set_linewidth(0.6)
        s.set_color(INK)


def draw_pathways(axes):
    """Panels b-e: same data, styles and labelling as WP4 figW4_1_pathways."""
    nodes = pd.read_csv(W.OUT / "pathway_nodes.csv")
    inv = D.inventory_table()
    panels = [("agriculture", "CH4", "3. Agriculture", "CH4", "Agricultural CH$_4$ (Mt CH$_4$ yr$^{-1}$)", 1e9),
              ("agriculture", "N2O", "3. Agriculture", "N2O", "Agricultural N$_2$O (kt N$_2$O yr$^{-1}$)", 1e6),
              ("energy", "CO2", "1. Energy", "CO2", "Energy CO$_2$ (Mt CO$_2$ yr$^{-1}$)", 1e9),
              ("energy", "CH4_fossil", "1. Energy", "CH4", "Energy CH$_4$ (kt CH$_4$ yr$^{-1}$)", 1e6)]
    for ax, (sec, sp, cat, sheet, ylab, unit), letter in zip(axes, panels, "bcde"):
        hist = inv[(cat, sheet)]
        ax.plot(hist.index, [D.to_mass(sp, v) / unit for v in hist.values], color="#555555", lw=1.0,
                ls=(0, (1.5, 1.2)), label="Inventory 2026 (1990-2024)")
        sub = nodes[(nodes.sector == sec) & (nodes.species == sp)]
        scen = sorted(sub.scenario.unique(), key=lambda s: W.SSP_LABELS.index(s) if s in W.SSP_LABELS else 0)
        if sp != "CH4":  # only agricultural CH4 follows the SSPs
            scen = scen[:1]
        multi = len(scen) > 1
        for sc in scen:
            s = sub[sub.scenario == sc].sort_values("t_yr")
            hi = sc == "SSP5-3.4-OS"
            ax.plot(s.year, s.rate_kg_per_yr / unit, color=(("#ff0000" if multi else "#0000ff") if (not multi or hi) else "#808080"),
                    lw=1.1 if not multi or hi else 0.7, zorder=3 if hi else 2,
                    label=None if multi and not hi else ("Pathway (SSP5-3.4-OS)" if hi else
                                                         "Pathway (WEM-central)" if sec == "energy" else
                                                         "Pathway (WEM-central, all nine SSPs)"))
        if multi:
            ax.plot([], [], color="#808080", lw=0.7, label="Pathway, other eight SSPs")
        ax.axvline(W.BASE_YEAR, color=COLOURS["grid"], lw=0.6, ls=":")
        ax.set_xlim(1990, W.BASE_YEAR + W.END_T)
        ax.set_ylim(bottom=0)
        ax.set_ylabel(ylab)
        ax.grid(True, axis="y", color=COLOURS["grid"], lw=0.4, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=5.8)
        panel_label(ax, letter, dx=-0.16, dy=1.08)
        ax.legend(loc="lower left", fontsize=5.0)
    for ax in axes[2:]:
        ax.set_xlabel("Year")


def main() -> int:
    configure()
    fig = plt.figure(figsize=(DOUBLE, 0.62 * DOUBLE))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.18, 1.0, 1.0], wspace=0.38, hspace=0.34,
                          left=0.065, right=0.99, top=0.94, bottom=0.09)
    axm = fig.add_subplot(gs[:, 0])
    draw_map(axm)
    panel_label(axm, "a", dx=-0.14, dy=1.045)
    axes = [fig.add_subplot(gs[i, j]) for i in (0, 1) for j in (1, 2)]
    draw_pathways(axes)
    fig.savefig(HERE / "Fig_nz.pdf")
    fig.savefig(HERE / "Fig_nz.png", dpi=600)
    plt.close(fig)
    print("wrote Fig_nz.pdf/.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
