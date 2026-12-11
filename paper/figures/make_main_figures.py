"""Main-text figures of the paper, composed from the WP results.

Every panel is redrawn from the WP result files with the plotting code of the WP figure it comes
from (styles of WP1/upstream/scripts/common.py); nothing is recomputed. Fig. 2 and Fig. 6 are the
WP figures W4-2 and W10-3 unchanged and are copied.

  Fig1  a, b: W2-3 (CH4, N2O); c: W2-2; d, e: W3-6; f: W3-5 at TH = 100 yr
  Fig3  a-d: W9-5 at TH = 100 yr; e: W5-1 a; f-h: W6-1
  Fig4  a, b: W9-2; c: W9-6 a; d: W6-4 a (with capacity limits)
  Fig5  a, b: W8-2 a, b; c: W8-3 a; d, e: W9-8 at TH = 100 yr
Run: bash analysis/py.sh paper/figures/make_main_figures.py   (writes paper/figures/Fig1-Fig6 .pdf/.png)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import ListedColormap, LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import (FixedLocator, FuncFormatter, LogFormatterMathtext, LogLocator,  # noqa: E402
                               NullFormatter, ScalarFormatter)

from common import COLOURS, DOUBLE, configure, halo, panel_label  # noqa: E402  (upstream, read-only)

HERE = Path(__file__).resolve().parent
RP = HERE.parent.parent / "analysis"
WPDIR = {"2": "WP02_multigas_atlas", "3": "WP03_translation_layer", "4": "WP04_crediting_error", "5": "WP05_metrics_attainability",
         "6": "WP06_optimal_robust_portfolios", "8": "WP08_multibasket_rules", "9": "WP09_timing_path_constraints",
         "10": "WP10_uncertainty_confidence"}
RES = {k: RP / v / "results" for k, v in WPDIR.items()}
WPFIG = {k: RP / v / "figures" for k, v in WPDIR.items()}
NF = "non_fossil"
INK, MUTED, NA = "#2a2a2a", "#7a7a7a", "#d9d9d9"
METRICS = ("CRF", "dT", "CT")
HORIZONS = (20.0, 30.0, 50.0, 75.0, 100.0, 120.0, 150.0)
METRIC_STYLE = {"CRF": ("#0000ff", "o", "Cumulative radiative forcing"),
                "dT": ("#ff8c00", "s", "End-of-horizon temperature"),
                "CT": ("#800080", "^", "Cumulative temperature")}
METRIC_SHORT = {"CRF": "CRF", "dT": "$\\Delta T$", "CT": "CT"}
MEASURE_STYLE = {"soil_carbon": ("#ff8c00", "Soil carbon"), "biochar": ("#0000ff", "Biochar"),
                 "wood_products": ("#8b4513", "Wood products"), "afforestation": ("#008000", "Afforestation"),
                 "beccs": ("#800080", "BECCS"), "methane_removal": ("#ff0000", "Methane removal")}
TH_RAMP = {20.0: "#0000ff", 50.0: "#008000", 100.0: "#ff8c00", 150.0: "#ff0000"}
#: one marker per horizon, so the horizon stays identifiable in grey-scale print
TH_MARKER = {20.0: "o", 50.0: "s", 100.0: "^", 150.0: "D"}

#: W2-2 labelled gases. Offsets in points next to the point, except the LEADER gases, whose labels
#: sit in the empty upper-left part of the panel (data coordinates) with a leader line, clear of
#: the dense scatter
NAMED = {"CH4": ("CH$_4$", (5, -3)), "N2O": ("N$_2$O", (5, -2)), "HFC-32": ("HFC-32", (1.5e-3, 1.6e3)),
         "HFC-134a": ("HFC-134a", (1.5e-3, 1.4e4)), "SF6": ("SF$_6$", (2.0e1, 1.2e5)),
         "PFC-14": ("CF$_4$", (5, -2))}
LEADER = {"HFC-32", "HFC-134a", "SF6"}
GF_HORIZON = {20.0: COLOURS["exp_short"], 100.0: COLOURS["exp_long"], 500.0: COLOURS["permanent"]}
#: W3-5 / W3-6 styles
FAM_STYLE = {"Exponential release": ("#00ced1", "o", "First-order release"),
             "Delayed pulse": ("#a0522d", "s", "Fixed-term store"),
             "Constant-rate release": ("#ff69b4", "^", "Constant-rate release"),
             "Afforestation": ("#ff00ff", "D", "Afforestation")}
EPS_GASES = [("HFC-32", "HFC-32", "#0000ff", "o"), ("CH4", "CH$_4$ (non-fossil)", "#ff0000", "s"),
             ("CFC-11", "CFC-11", "#ff8c00", "^"), ("N2O", "N$_2$O", "#800080", "D"),
             ("SF6", "SF$_6$", "#008000", "v")]
#: W9-5
FAMILY_TITLE = {"exponential": "First-order release", "fixed_term": "Fixed-term storage",
                "afforestation": "Afforestation", "species_removal": "Species removal"}
#: W8-2 / W8-3
RULE_STYLE = {"irf": ("#0000ff", "o"), "single": ("#ff0000", "s"), "dT_20": ("#ff8c00", "^"),
              "dT_30": ("#ff8c00", "v"), "peak_20": ("#008000", "D"), "peak_30": ("#008000", "P")}
SHORT = {"irf": "IRF", "single": "Single", "dT_20": "$\\Delta T$ 20", "dT_30": "$\\Delta T$ 30",
         "peak_20": "Peak 20", "peak_30": "Peak 30"}
#: label offset (points) and horizontal alignment of each rule marker; each label sits next to its own
#: marker, clear of the other markers and of the frontier curves
LABEL_OFFSET = {"peak_abs_mK": {"single": (-5, -9, "right"), "peak_20": (18, -14, "left"),
                                "peak_30": (6, -2, "left")},
                "peak_abs_0_30_mK": {"peak_20": (6, -8, "left"), "peak_30": (6, 2, "left")}}
YLIM = {"peak_abs_mK": (6.0, 14.0), "peak_abs_0_30_mK": (0.0, 14.0)}


def save(fig, name):
    HERE.mkdir(exist_ok=True)
    fig.savefig(HERE / f"{name}.pdf")
    fig.savefig(HERE / f"{name}.png", dpi=220)
    plt.close(fig)
    print(f"  figure -> paper/figures/{name}.pdf")


def grid(ax, axis="both"):
    ax.grid(True, axis=axis, color=COLOURS["grid"], lw=0.4, zorder=0)
    ax.set_axisbelow(True)


def log_ticks(axis, ticks):
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(NullFormatter())


def th_ticks(ax):
    ax.set_xticks(HORIZONS)
    ax.set_xticklabels([f"{h:g}" if h in (20, 50, 100, 150) else "" for h in HORIZONS])
    ax.set_xlabel("Time horizon $T_H$ (yr)")


# ------------------------------------------------------------------ Fig. 1 panels
def p_contour(fig, ax, key, lab):
    """W2-3 panel: compensation ratio, first-order release, mean storage time x TH."""
    gff = pd.read_csv(RES["2"] / "gas_factors_fine.csv.gz")
    sff = pd.read_csv(RES["2"] / "storage_factors_fine.csv.gz")
    sff = sff[sff.family == "Exponential release"]
    gl = pd.read_csv(RES["2"] / "gas_factors.csv").drop_duplicates("gas").set_index("gas").lifetime_yr
    tau, th = np.sort(sff.tau_bar_yr.unique()), np.sort(sff.horizon_yr.unique())
    D = sff.pivot(index="tau_bar_yr", columns="horizon_yr", values="D").loc[tau, th].values
    g = gff[gff.gas == key].set_index("horizon_yr").iGTP.loc[th].values
    k = D * g[None, :]
    vmin, vmax = np.nanpercentile(k, 1), np.nanpercentile(k, 99)
    cf = ax.contourf(tau, th, k.T, levels=np.geomspace(vmin, vmax, 24), norm=LogNorm(vmin, vmax),
                     cmap="viridis", extend="both")
    cf.set_rasterized(True)
    # white decade contours; their values are read on the colour bar, where the same lines are
    # drawn, so no text sits on the colour field
    dec = 10.0 ** np.arange(np.ceil(np.log10(vmin)), np.floor(np.log10(vmax)) + 1)
    cs = ax.contour(tau, th, k.T, levels=dec, colors="white", linewidths=0.45, alpha=0.8) if len(dec) else None
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator([20, 50, 100, 200, 500]))
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(labelsize=5.8)
    ax.set_xlabel(r"Mean storage time $\bar\tau$ (yr)")
    cb = fig.colorbar(cf, ax=ax, pad=0.025, fraction=0.05, aspect=17)
    cb.ax.tick_params(labelsize=5.2, length=1.6, pad=1.2)
    cb.locator = LogLocator(base=10.0, subs=(1.0,), numticks=5)
    cb.formatter = LogFormatterMathtext()
    cb.update_ticks()
    if cs is not None:
        cb.add_lines(cs)
    cb.set_label("kg CO$_2$ per kg gas", fontsize=5.2, labelpad=1)


def p_gas_factors(ax):
    """W2-2: iGTP against lifetime at 20, 100, 500 yr."""
    gf = pd.read_csv(RES["2"] / "gas_factors.csv")
    gf = gf[(gf.gas != "CO2") & (gf.iGTP > 0) & gf.lifetime_yr.notna()]
    for h, c in GF_HORIZON.items():
        s = gf[gf.horizon_yr == h]
        ax.scatter(s.lifetime_yr, s.iGTP, s=5, color=c, lw=0, label=f"$T_H$ = {h:g} yr")
    s100 = gf[gf.horizon_yr == 100.0].set_index("gas")
    for k, (lab, off) in NAMED.items():
        p = (s100.loc[k, "lifetime_yr"], s100.loc[k, "iGTP"])
        ax.scatter(*p, s=13, facecolor="none", edgecolor=INK, lw=0.6, zorder=3)
        if k in LEADER:
            ax.annotate(lab, p, fontsize=5.2, xytext=off, textcoords="data", color=INK, zorder=4, va="center",
                        arrowprops=dict(arrowstyle="-", lw=0.4, color=INK, shrinkA=1, shrinkB=2.5))
        else:
            ax.annotate(lab, p, fontsize=5.2, xytext=off, textcoords="offset points", color=INK,
                        path_effects=halo(1.6), zorder=4)
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_ylim(top=4e5)  # head room for the SF6 label above the scatter
    ax.set_xlabel("Perturbation lifetime (yr)")
    ax.set_ylabel("Gas factor iGTP$_s(T_H)$")
    ax.tick_params(labelsize=5.8)
    ax.legend(fontsize=5.4, frameon=False, loc="lower right", markerscale=1.5)


def p_eps(ax, M):
    """W3-6 panel: eps^M against TH, five gases with 5-95 % bands, all-gas range in grey."""
    ge = pd.read_csv(RES["3"] / "gas_errors_fine.csv.gz")
    gq = pd.read_csv(RES["3"] / "gas_error_quantiles.csv")
    allg = ge[(ge.gas != "CO2") & ge.eps_GWP.notna()]
    rng = allg.groupby("horizon_yr")[["eps_GWP", "eps_GTP"]].agg(["min", "max"])
    h = rng.index.values
    ax.fill_between(h, 100 * rng[(f"eps_{M}", "min")], 100 * rng[(f"eps_{M}", "max")], color=NA, ec="#bdbdbd",
                    lw=0.3, label="All gases (range)")
    for gas, lab, c, mk in EPS_GASES:
        s = ge[ge.gas == gas].sort_values("horizon_yr")
        q = gq[gq.gas == gas].sort_values("horizon_yr")
        ax.fill_between(q.horizon_yr, 100 * q[f"eps_{M}_p05"], 100 * q[f"eps_{M}_p95"], color=c, alpha=0.25, lw=0)
        ax.plot(s.horizon_yr, 100 * s[f"eps_{M}"], color=c, lw=1.1, marker=mk, ms=2.6, markevery=8, label=lab)
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.set_xscale("log")
    ax.set_xlim(20, 500)
    ax.xaxis.set_major_locator(FixedLocator([20, 50, 100, 200, 500]))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Time horizon $T_H$ (yr)")
    ax.set_ylabel(f"Translation error $\\varepsilon^{{\\mathrm{{{M}}}}}_s$ (%)")
    ax.tick_params(labelsize=5.8)
    grid(ax, "y")


def p_storage_factor(ax, h=100.0):
    """W3-5 panel: storage factor D_i of four families at one TH, central value and 5-95 %."""
    at = pd.read_csv(RES["2"] / "atlas.csv.gz",
                     usecols=["gas", "family", "tau_bar_yr", "horizon_yr", "kappa", "kappa_p05", "kappa_p95"])
    at = at[(at.gas == "CO2") & at.family.isin(FAM_STYLE) & (at.horizon_yr == h)]
    for fam, (c, mk, lab) in FAM_STYLE.items():
        f = at[at.family == fam].sort_values("tau_bar_yr")
        ax.fill_between(f.tau_bar_yr, f.kappa_p05, f.kappa_p95, color=c, alpha=0.13, lw=0)
        ax.plot(f.tau_bar_yr, f.kappa, color=c, lw=1.1, marker=mk, ms=2.6, markevery=6, label=lab)
    ax.axhline(1, color=MUTED, lw=0.6, ls="--", label="Permanent removal")
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xlabel("Mean storage time (yr)")
    ax.set_ylabel(f"Storage factor $D_i$ at {h:g} yr")
    ax.tick_params(labelsize=5.8)
    ax.grid(color=COLOURS["grid"], lw=0.3)
    ax.legend(fontsize=5.2, frameon=False, loc="upper right")


def fig1():
    fig, axes = plt.subplots(2, 3, figsize=(DOUBLE, 0.64 * DOUBLE))
    p_contour(fig, axes[0, 0], "CH4", "CH$_4$ (non-fossil)")
    p_contour(fig, axes[0, 1], "N2O", "N$_2$O")
    axes[0, 0].set_ylabel("Time horizon $T_H$ (yr)")
    p_gas_factors(axes[0, 2])
    p_eps(axes[1, 0], "GWP")
    p_eps(axes[1, 1], "GTP")
    p_storage_factor(axes[1, 2])
    for k, ax in enumerate(axes.ravel()):
        panel_label(ax, "abcdef"[k], dx=-0.22, dy=1.1)
    h_, l_ = axes[1, 0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=6, fontsize=5.6, frameon=False, bbox_to_anchor=(0.36, 0.0))
    fig.subplots_adjust(left=0.07, right=0.985, top=0.95, bottom=0.14, wspace=0.62, hspace=0.42)
    save(fig, "Fig1")


# ------------------------------------------------------------------ Fig. 3 panels
MEASURE_LABEL = {"soil_carbon": "Soil carbon", "biochar": "Biochar", "wood_products": "Wood products",
                 "afforestation": "Afforestation", "methane_removal": "Methane removal"}


#: label anchor (data coordinates, horizontal alignment) of each agricultural measure in the
#: reversal panels at 100 years: every label sits in empty space and is joined to its diamond by
#: a leader line, so no text overlaps a curve or the grey band
REVERSAL_LABEL = {"soil_carbon": (2.0, 0.62, "left"), "biochar": (900.0, 0.18, "right"),
                  "wood_products": (1.3, 0.80, "left"), "afforestation": (1.5, 0.55, "left"),
                  "methane_removal": (900.0, 0.32, "right")}


def p_reversal(ax, fam, h=100.0):
    """W9-5 panel: credit per unit relative to permanent removal, three metrics, reversal band."""
    mp = pd.read_csv(RES["9"] / "reversal_map.csv")
    pt = pd.read_csv(RES["9"] / "reversal_points.csv")
    g = mp[(mp.horizon_yr == h) & (mp.family == fam)].sort_values("x_yr")
    ax.fill_between(g.x_yr, g.band_lo, g.band_hi, color=COLOURS["grid"], lw=0, zorder=1)
    for k, m in enumerate(METRICS):
        # metric markers, staggered along the curve, keep CRF and CT apart where they coincide
        ax.plot(g.x_yr, g[f"r_{m}"], color=METRIC_STYLE[m][0], lw=1.1, zorder=3,
                marker=METRIC_STYLE[m][1], ms=2.4, markevery=(0.04 + 0.03 * k, 0.11))
    ax.axhline(0.0, color=MUTED, lw=0.5, zorder=2)
    for _, r in pt[(pt.horizon_yr == h) & (pt.family == fam)].iterrows():
        ax.plot(r.x_yr, r.y, marker="D", ms=3.2, color=INK, zorder=5)
        x, y, ha = REVERSAL_LABEL[r.measure]
        ax.annotate(MEASURE_LABEL[r.measure], (r.x_yr, r.y), xytext=(x, y), textcoords="data",
                    fontsize=5.0, color=INK, ha=ha, va="center", zorder=6,
                    arrowprops=dict(arrowstyle="-", lw=0.4, color=INK, shrinkA=1.5, shrinkB=2.5))
    ax.set_xscale("log")
    ax.set_xlim(1, 1000)
    grid(ax)
    ax.tick_params(labelsize=5.6)
    ax.set_xlabel("Gas lifetime (yr)" if fam == "species_removal" else "Mean storage time (yr)", fontsize=5.8)
    ax.set_ylabel("Credit / iGTP of the gas" if fam == "species_removal"
                  else "Credit per unit relative\nto permanent removal", fontsize=5.8)


def p_coverage(ax):
    """W5-1 a: largest compensation within capacity / target, against TH."""
    att = pd.read_csv(RES["5"] / "attainability.csv")
    att = att[att.ch4 == NF]
    ax.axhline(1.0, color=INK, lw=0.6)
    for m, (c, mk, _) in METRIC_STYLE.items():
        s = att[att.metric == m].sort_values("horizon_yr")
        ax.plot(s.horizon_yr, s.coverage, color=c, marker=mk, ms=2.6, lw=1.1)
    ax.set_ylabel("Coverage within capacity\n(available / target)", fontsize=5.8)
    ax.set_ylim(0, None)
    ax.set_xlim(15, 155)
    th_ticks(ax)
    ax.tick_params(labelsize=5.6)
    grid(ax)


def p_composition(ax, m):
    """W6-1 panel: share of the metric-m target delivered by each measure, hatched = uncapped."""
    opt = pd.read_csv(RES["6"] / "optima.csv")
    opt = opt[opt.ch4 == NF]
    for j, h in enumerate(HORIZONS):
        c = opt[(opt.metric == m) & (opt.horizon_yr == h) & (opt.caps == "capped")].iloc[0]
        capped = bool(c.attainable)
        r = c if capped else opt[(opt.metric == m) & (opt.horizon_yr == h) & (opt.caps == "uncapped")].iloc[0]
        bottom = 0.0
        for n, (col, _) in MEASURE_STYLE.items():
            v = max(float(r[f"cool_share_{n}"]), 0.0)
            if v > 0:
                ax.bar(j, v, bottom=bottom, width=0.72, color=col, edgecolor="white", lw=0.5,
                       hatch=None if capped else "////")
                bottom += v
    ax.set_xticks(np.arange(len(HORIZONS)))
    ax.set_xticklabels([f"{h:g}" for h in HORIZONS], fontsize=5.4)
    ax.set_xlabel("Time horizon $T_H$ (yr)")
    ax.set_ylim(0, 1.0)
    ax.tick_params(labelsize=5.6)
    grid(ax, "y")


def fig3():
    fig, axes = plt.subplots(2, 4, figsize=(DOUBLE, 0.6 * DOUBLE))
    for ax, fam in zip(axes[0], FAMILY_TITLE):
        p_reversal(ax, fam)
    p_coverage(axes[1, 0])
    for ax, m in zip(axes[1, 1:], METRICS):
        p_composition(ax, m)
        if m != "CRF":
            ax.set_yticklabels([])
    axes[1, 1].set_ylabel("Share of the target\ndelivered by each measure", fontsize=5.8)
    for k, ax in enumerate(axes.ravel()):
        panel_label(ax, "abcdefgh"[k], dx=-0.3, dy=1.1)
    hl = [Line2D([], [], color=METRIC_STYLE[m][0], marker=METRIC_STYLE[m][1], ms=2.6, lw=1.1,
                 label=METRIC_STYLE[m][2]) for m in METRICS]
    hl += [Line2D([], [], color=INK, marker="D", ms=3.2, lw=0, label="Agricultural measure, cost relative to BECCS"),
           Patch(color=COLOURS["grid"], label="Ranking against BECCS depends on the metric")]
    hl += [Patch(color=c, label=lab) for c, lab in MEASURE_STYLE.values()]
    hl.append(Patch(facecolor="white", edgecolor=MUTED, hatch="////", label="Not attainable within capacity"))
    fig.legend(handles=hl, loc="lower center", ncol=4, fontsize=5.4, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.08, right=0.99, top=0.95, bottom=0.2, wspace=0.5, hspace=0.5)
    save(fig, "Fig3")


# ------------------------------------------------------------------ Fig. 4 panels
def p_cost_timing(ax):
    """W9-2 a: least cost against TH, timing free (solid) and at t = 0 (dashed), with caps."""
    s = pd.read_csv(RES["9"] / "schedules.csv")
    s = s[s.caps == "capped"]
    rob6 = pd.read_csv(RES["6"] / "robust.csv")
    rob6 = rob6[(rob6.ch4 == NF) & (rob6.caps == "capped") & rob6.alpha_R_solved]
    for m, (c, mk, _) in METRIC_STYLE.items():
        o = s[(s.kind == "metric optimum") & (s.metric == m)].sort_values("horizon_yr")
        oa = o[o.attainable]
        ax.plot(oa.horizon_yr, oa.cost_bn_usd, color=c, lw=1.2, marker=mk, ms=2.6)
        st = o[o.static_attainable]
        ax.plot(st.horizon_yr, st.static_cost_bn_usd, color=c, lw=1.0, ls=(0, (4, 2)), marker=mk, ms=2.4, mfc="white")
    r = s[(s.kind == "simultaneous compliance") & s.attainable].sort_values("horizon_yr")
    ax.plot(r.horizon_yr, r.cost_bn_usd, color=INK, lw=1.0, marker="D", ms=2.4)
    ax.plot(rob6.horizon_yr, rob6.C_R_bn_usd, color=INK, lw=0.9, ls=(0, (4, 2)), marker="D", ms=2.4, mfc="white")
    ax.set_yscale("log")
    log_ticks(ax.yaxis, (100, 200, 500, 1000, 2000))
    ax.set_ylabel("Least cost (billion USD)")
    th_ticks(ax)
    grid(ax)
    return r, rob6


def p_ambiguity(ax, r, rob6):
    """W9-2 b: cost of metric ambiguity, timing free and at t = 0."""
    ax.plot(r.horizon_yr, 100 * r.dC_amb_rel, color=INK, lw=1.1, marker="D", ms=2.6)
    ax.plot(rob6.horizon_yr, 100 * rob6.dC_amb_rel, color=INK, lw=1.0, ls=(0, (4, 2)), marker="D", ms=2.6, mfc="white")
    ax.set_ylim(0, None)
    ax.set_ylabel("Cost of metric ambiguity\n$\\Delta C_{amb}$ / min$_m C^*_m$ (%)")
    th_ticks(ax)
    grid(ax)


def p_pareto(ax):
    """W9-6 a: least cost / C*_CT against eps_dT with eps_CT = 1 (eps_CRF = 0), t = 0."""
    pa = pd.read_csv(RES["9"] / "pareto.csv")
    o6 = pd.read_csv(RES["6"] / "optima.csv")
    o6 = o6[(o6.ch4 == NF) & (o6.metric == "CT")]
    for caps, ls in (("capped", "-"), ("uncapped", "--")):
        for h, c in TH_RAMP.items():
            g = pa[(pa.horizon_yr == h) & (pa.caps == caps) & (pa.eps_CT == 1.0) & (pa.eps_CRF == 0.0)]
            g = g[g.feasible].sort_values("eps_dT")
            q = o6[(o6.horizon_yr == h) & (o6.caps == caps)].iloc[0]
            if len(g) and bool(q.attainable):
                ax.plot(100 * g.eps_dT, g.cost_bn_usd / q.cost_bn_usd, color=c, ls=ls, lw=1.1,
                        marker=TH_MARKER[h], ms=2.2)
    ax.set_xlabel("End-of-horizon temperature compensation\nrequired, $\\varepsilon_{\\Delta T}$ (%)")
    ax.set_ylabel("Least cost / $C^*_{\\mathrm{CT}}$")
    ax.set_xlim(0, 100)
    grid(ax)


def p_frontier(ax, caps="capped"):
    """W6-4 panel: worst-case shortfall against budget / min C*, t = 0."""
    fr = pd.read_csv(RES["6"] / "frontier.csv")
    fr = fr[(fr.ch4 == NF) & (fr.caps == caps)]
    for h, c in TH_RAMP.items():
        s = fr[fr.horizon_yr == h].sort_values("k")
        ax.plot(s.K_rel, 100 * s.shortfall, color=c, lw=1.2, marker=TH_MARKER[h], ms=2.2)
    ax.set_xlabel("Budget $K$ / min$_m C^*_m$")
    ax.set_ylabel("Worst-case shortfall\nmax$_m [1 - E_m]_+$ (%)")
    ax.set_xlim(1, None)
    ax.set_ylim(0, None)
    grid(ax)


def fig4():
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE, 0.7 * DOUBLE))
    r, rob6 = p_cost_timing(axes[0, 0])
    p_ambiguity(axes[0, 1], r, rob6)
    p_pareto(axes[1, 0])
    p_frontier(axes[1, 1])
    for k, ax in enumerate(axes.ravel()):
        ax.tick_params(labelsize=5.8)
        panel_label(ax, "abcd"[k], dx=-0.14, dy=1.08)
    h1 = [Line2D([], [], color=c, marker=mk, ms=2.6, lw=1.1, label=lab) for c, mk, lab in METRIC_STYLE.values()]
    h1 += [Line2D([], [], color=INK, marker="D", ms=2.6, lw=1.0, label="All three metrics at once"),
           Line2D([], [], color=MUTED, lw=1.1, label="Deployment timing free"),
           Line2D([], [], color=MUTED, lw=1.0, ls=(0, (4, 2)), label="All measures at the start")]
    # one column in the empty lower right, below the end-of-horizon curve
    axes[0, 0].legend(handles=h1, fontsize=5.0, frameon=False, loc="lower right", ncol=1)
    h2 = [Line2D([], [], color=c, lw=1.1, marker=TH_MARKER[h], ms=2.2, label=f"$T_H$ = {h:g} yr")
          for h, c in TH_RAMP.items()]
    h2 += [Line2D([], [], color=MUTED, lw=1.1, label="With capacity limits"),
           Line2D([], [], color=MUTED, lw=1.1, ls="--", label="Without capacity limits")]
    axes[1, 0].legend(handles=h2, fontsize=5.0, frameon=False, loc="upper left")
    axes[1, 1].legend(handles=h2[:4], fontsize=5.0, frameon=False, loc="upper right")
    fig.tight_layout()
    save(fig, "Fig4")


# ------------------------------------------------------------------ Fig. 5 panels
def p_rules(ax, col):
    """W8-2 a or b: cost against peak |dT_net| per rule, and the eps frontier of the peak option."""
    r = pd.read_csv(RES["8"] / "rules.csv")
    ef = pd.read_csv(RES["8"] / "eps_frontier.csv")
    main = r[r.scenario == "AR6_Ch7"].set_index("rule")
    for th, ls in ((20.0, "-"), (30.0, (0, (4, 2)))):
        f = ef[ef.th_s == th].sort_values("eps_mK")
        ax.plot(f.cost_bn_usd / 1e3, f[col], color=RULE_STYLE["peak_20"][0], ls=ls, lw=0.9, zorder=2)
    ax.scatter([0.0], [main.loc["no_action", col]], color=MUTED, marker="X", s=22, zorder=3)
    ax.annotate("No action", (0.0, main.loc["no_action", col]), textcoords="offset points", xytext=(5, 2),
                fontsize=5.2, color=INK)
    for rule, (c, mk) in RULE_STYLE.items():
        x, y = main.loc[rule, "cost_bn_usd"] / 1e3, main.loc[rule, col]
        ax.scatter([x], [y], color=c, marker=mk, s=22, edgecolor="white", lw=0.6, zorder=4)
        dx, dy, ha = LABEL_OFFSET[col].get(rule, (5, -2, "left"))
        # a label moved away from its marker (here Peak 20) gets a leader line
        far = abs(dx) > 12 or abs(dy) > 12
        ax.annotate(SHORT[rule], (x, y), textcoords="offset points", xytext=(dx, dy),
                    fontsize=5.2, color=INK, ha=ha, va="center" if far else "baseline",
                    arrowprops=dict(arrowstyle="-", lw=0.4, color=INK, shrinkA=1.0, shrinkB=2.5)
                    if far else None)
    ax.set_xlabel("Cost (trillion USD)")
    ax.set_ylabel("Peak $|\\Delta T_{\\rm net}|$, years " + ("0–100" if col == "peak_abs_mK" else "0–30") + " (mK)")
    ax.set_xlim(-0.05, 1.45)
    ax.set_ylim(*YLIM[col])
    grid(ax)


def p_allocation(ax):
    """W8-3 a: deployment of the five CO2 stores credited to each basket, per rule."""
    a = pd.read_csv(RES["8"] / "allocation.csv")
    a = a[a.scenario == "AR6_Ch7"]
    stores = [n for n in MEASURE_STYLE if n != "methane_removal"]
    bars, labels, groups, x = [], [], [], 0.0
    for rule in RULE_STYLE:
        d = a[a.rule == rule]
        ks = sorted(d.basket_index.unique())
        for k in ks:
            dk = d[d.basket_index == k]
            bars.append((x, {n: float(dk[dk.measure == n].u_Mt.sum()) / 1e3 for n in stores}))
            labels.append({"all": "All", "CH4": "CH$_4$", "N2O": "N$_2$O"}[dk.gas.iloc[0]])
            x += 0.9
        groups.append((x - 0.9 * len(ks) / 2 - 0.45, SHORT[rule]))
        x += 0.6
    for xb, vals in bars:
        bottom = 0.0
        for n in stores:
            if vals[n] > 0:
                ax.bar(xb, vals[n], bottom=bottom, width=0.75, color=MEASURE_STYLE[n][0], edgecolor="white",
                       lw=0.5, zorder=3)
                bottom += vals[n]
    ax.set_xticks([b[0] for b in bars])
    ax.set_xticklabels(labels, fontsize=5.2)
    for xg, lab in groups:
        ax.text(xg, -0.16, lab, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=5.6, color=INK)
    ax.set_ylabel("Deployment\n(Gt CO$_2$ at peak storage)")
    grid(ax, "y")


def p_gasmetric(ax, caps, norm, h=100.0):
    """W9-8 cell: least cost with one basket per gas / CT for both gases; hatched = unattainable."""
    gp = pd.read_csv(RES["9"] / "gasmetric_pure.csv")
    g = gp[(gp.horizon_yr == h) & (gp.caps == caps)]
    ref = g[(g.metric_CH4 == "CT") & (g.metric_N2O == "CT")].cost_bn_usd.iloc[0]
    order = list(METRICS)
    C = g.pivot(index="metric_CH4", columns="metric_N2O", values="cost_bn_usd").loc[order, order] / ref
    A = g.pivot(index="metric_CH4", columns="metric_N2O", values="attainable").loc[order, order]
    im = ax.imshow(np.where(A.values.astype(bool), C.values, np.nan), cmap="Blues", norm=norm)
    for a in range(3):
        for b in range(3):
            if not bool(A.values[a, b]):
                ax.add_patch(plt.Rectangle((b - 0.5, a - 0.5), 1, 1, facecolor=NA, edgecolor="white", hatch="////", lw=0))
                continue
            v = C.values[a, b]
            ax.text(b, a, f"{v:.2f}", ha="center", va="center", fontsize=5.8, color="white" if v > 1.6 else INK)
    labs = [METRIC_SHORT[m] for m in order]
    ax.set_xticks(range(3))
    ax.set_xticklabels(labs, fontsize=5.8)
    ax.set_yticks(range(3))
    ax.set_yticklabels(labs, fontsize=5.8)
    ax.set_xlabel("N$_2$O metric")
    ax.set_ylabel("CH$_4$ metric")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    return im


def fig5():
    fig = plt.figure(figsize=(DOUBLE, 0.68 * DOUBLE))
    gs = fig.add_gridspec(2, 20, height_ratios=(1.0, 1.0))
    a = fig.add_subplot(gs[0, 0:7])
    b = fig.add_subplot(gs[0, 9:16])
    c = fig.add_subplot(gs[1, 0:10])
    d = fig.add_subplot(gs[1, 12:15])
    e = fig.add_subplot(gs[1, 16:19])
    cax = fig.add_subplot(gs[1, 19:20])
    p_rules(a, "peak_abs_mK")
    p_rules(b, "peak_abs_0_30_mK")
    p_allocation(c)
    gp = pd.read_csv(RES["9"] / "gasmetric_pure.csv")
    g = gp[gp.horizon_yr == 100.0]
    ref = {cv: g[(g.caps == cv) & (g.metric_CH4 == "CT") & (g.metric_N2O == "CT")].cost_bn_usd.iloc[0]
           for cv in ("capped", "uncapped")}
    vmax = float(max((g[g.caps == cv].cost_bn_usd / ref[cv]).max() for cv in ref))
    norm = LogNorm(vmin=1.0, vmax=vmax)
    p_gasmetric(d, "uncapped", norm)
    im = p_gasmetric(e, "capped", norm)
    e.set_ylabel("")
    e.set_yticklabels([])
    cb = fig.colorbar(im, cax=cax)
    log_ticks(cb.ax.yaxis, [t for t in (1.0, 1.2, 1.5, 2.0, 3.0) if t <= vmax])
    cb.set_label("Least cost / CT for both gases", fontsize=5.4)
    cb.ax.tick_params(labelsize=5.2)
    cax.set_box_aspect(6)
    for ax, letter, dx in zip((a, b, c, d, e), "abcde", (-0.13, -0.13, -0.08, -0.5, -0.12)):
        ax.tick_params(labelsize=5.8)
        panel_label(ax, letter, dx=dx, dy=1.08)
    hl = [Line2D([], [], color=RULE_STYLE["peak_20"][0], lw=0.9, label="Peak rule,\ntolerance varied, 20 yr"),
          Line2D([], [], color=RULE_STYLE["peak_20"][0], lw=0.9, ls=(0, (4, 2)), label="Peak rule,\ntolerance varied, 30 yr")]
    hl += [Patch(color=MEASURE_STYLE[n][0], label=MEASURE_STYLE[n][1]) for n in MEASURE_STYLE if n != "methane_removal"]
    fig.legend(handles=hl, loc="upper right", fontsize=5.2, frameon=False, bbox_to_anchor=(0.995, 0.96))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.95, bottom=0.12, wspace=1.4, hspace=0.62)
    save(fig, "Fig5")


def copy_unchanged():
    for src, dst in ((WPFIG["4"] / "figW4_2_error_horizon", "Fig2"), (WPFIG["10"] / "figW10_3_confidence", "Fig6")):
        for ext in (".pdf", ".png"):
            shutil.copyfile(src.with_suffix(ext), HERE / f"{dst}{ext}")
        print(f"  figure -> paper/figures/{dst}.pdf (copied from {src.name})")


def main() -> int:
    configure()
    fig1()
    copy_unchanged()
    fig3()
    fig4()
    fig5()
    print("main figures done")
    return 0


if __name__ == "__main__":
    sys.exit(main())