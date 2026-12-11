"""WP3 figures (figures/).

  figW3_1_storage_ratio   D_{i,m}/D_{i,CT} against mean storage time, CRF and dT,
                          TH = 20, 100, 500 yr (storage-by-metric remark). Dotted verticals: dT
                          crossover; D_{i,dT} is undefined to their left (b_{i,dT} <= 0)
                          and grows without bound as they are approached from the right.
                          The fixed-term store has D_{i,dT} = D_{i,CT} = 1 once its mean
                          storage time exceeds TH, so under dT it exceeds the gas error
                          only between the crossover and TH.
Method notes belong here and in the README, not inside the figures.
  figW3_2_h2              H2: storage-factor error against gas-factor error
  figW3_3_gas_error       eps^GWP and eps^GTP of every gas at 100 yr, 5-95 % range
  figW3_4_translated      translated values with 5-95 % range, CH4 and N2O, first-order release
  figW3_5_storage_factor  storage factor D_i (Definition 2) of the four storage families,
                          central value and 5-95 % range, TH = 20, 100, 500 yr
  figW3_6_eps_horizon     eps^GWP and eps^GTP against horizon, five named gases with their
                          5-95 % range, and the range over all gases

Style from upstream scripts/common.py. Family colours are the upstream ones
(palette checked, all checks pass; the orange is
below 3:1 contrast, so every family also has its own marker and a legend).
"""
from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter  # noqa: E402

import wp3 as C  # noqa: E402
from common import COLOURS, DOUBLE, configure, panel_label  # noqa: E402  (upstream, read-only)
from wp3 import FIG, OUT  # noqa: E402

FAM_STYLE = {"Exponential release": ("#00ced1", "o", "First-order release"),
             "Delayed pulse": ("#a0522d", "s", "Fixed-term store"),
             "Constant-rate release": ("#ff69b4", "^", "Constant-rate release"),
             "Afforestation": ("#ff00ff", "D", "Afforestation")}
INK, MUTED = "#2a2a2a", "#7a7a7a"


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"  figure -> figures/{name}.pdf")


def fam_lines(ax, df, col, every=6):
    for fam, (c, mk, lab) in FAM_STYLE.items():
        s = df[df.family == fam].sort_values("tau_bar_yr")
        ax.plot(s.tau_bar_yr, s[col], color=c, lw=1.2, marker=mk, ms=3, markevery=every, label=lab)


def fig_storage_ratio():
    st = pd.read_csv(OUT / "storage_by_metric.csv")
    st = st[st.family.isin(FAM_STYLE)]
    xo = pd.read_csv(OUT / "dT_crossover.csv")
    fig, axes = plt.subplots(2, 3, figsize=(DOUBLE, 0.58 * DOUBLE), sharex=True)
    for j, h in enumerate((20.0, 100.0, 500.0)):
        s = st[st.horizon_yr == h]
        ax = axes[0, j]
        fam_lines(ax, s, "ratio_CRF")
        ax.axhline(1, color=MUTED, lw=0.6, ls="--")
        ax.set_ylim(0.85, 1.28)
        ax = axes[1, j]
        fam_lines(ax, s, "ratio_dT")
        ax.axhline(1, color=MUTED, lw=0.6, ls="--")
        ax.set_yscale("log")
        ax.set_ylim(0.4, 3e3)
        for fam, (c, mk, _) in FAM_STYLE.items():
            t = xo[(xo.family == fam) & (xo.horizon_yr == h)].tau_bar_crossover_yr.iloc[0]
            ax.axvline(t, color=c, lw=0.6, ls=":")
        ax.set_xlabel("Mean storage time (yr)")
    for ax in axes.ravel():
        ax.set_xscale("log")
        ax.grid(axis="y", color=COLOURS["grid"], lw=0.4)
    axes[0, 0].set_ylabel("$D_{i,\\mathrm{CRF}}/D_{i,\\mathrm{CT}}$")
    axes[1, 0].set_ylabel("$D_{i,\\Delta T}/D_{i,\\mathrm{CT}}$")
    axes[0, 1].legend(fontsize=5.6, frameon=False, loc="lower left")
    for k, ax in enumerate(axes.ravel()):
        panel_label(ax, "abcdef"[k])
    fig.tight_layout()
    save(fig, "figW3_1_storage_ratio")


def fig_storage_factor():
    """D_i against mean storage time, four storage families, TH = 20, 100, 500 yr.

    The 5-95 % band comes from the WP2 atlas rows of CO2: for CO2 the compensation
    ratio is iGTP_CO2 * D_i = D_i in every draw (Methods), so those rows are
    the uncertainty of D_i under the same 512 draws. Line = central value.
    """
    at = pd.read_csv(C.A2.OUT / "atlas.csv.gz")
    at = at[(at.gas == "CO2") & at.family.isin(FAM_STYLE)]
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 0.36 * DOUBLE), sharey=True)
    for ax, h, letter in zip(axes, (20.0, 100.0, 500.0), "abc"):
        s = at[at.horizon_yr == h]
        for fam, (c, mk, lab) in FAM_STYLE.items():
            f = s[s.family == fam].sort_values("tau_bar_yr")
            ax.fill_between(f.tau_bar_yr, f.kappa_p05, f.kappa_p95, color=c, alpha=0.13, lw=0)
            ax.plot(f.tau_bar_yr, f.kappa, color=c, lw=1.2, marker=mk, ms=3, markevery=6, label=lab)
        ax.axhline(1, color=MUTED, lw=0.6, ls="--", label="Permanent removal")
        ax.set_xscale("log"), ax.set_yscale("log")
        ax.set_xlabel("Mean storage time (yr)")
        ax.grid(color=COLOURS["grid"], lw=0.3)
        panel_label(ax, letter)
    axes[0].set_ylabel("Storage factor $D_i(T_H)$")
    axes[2].legend(fontsize=5.6, frameon=False, loc="upper right")
    fig.tight_layout()
    save(fig, "figW3_5_storage_factor")


#: named gases of figW3_6, short -> long lifetime (palette check, this order: all
#: categorical checks pass; the orange is below 3:1 contrast, so there is a legend)
EPS_GASES = [("HFC-32", "HFC-32", "#0000ff", "o"), ("CH4", "CH$_4$ (non-fossil)", "#ff0000", "s"),
             ("CFC-11", "CFC-11", "#ff8c00", "^"), ("N2O", "N$_2$O", "#800080", "D"),
             ("SF6", "SF$_6$", "#008000", "v")]


def fig_eps_horizon():
    """eps^GWP and eps^GTP against horizon (H2, Corollary 1), as metric-against-horizon
    figures of AR6 Fig. 7.21 and Olivie & Peters (2013) Fig. 4. Lines: central values on the
    fine horizon grid; bands: 5-95 % range of the WP2 draws (9 atlas horizons); grey: range
    over all gases except CO2 (eps = 0 by definition) and the one gas with zero RE."""
    ge = pd.read_csv(OUT / "gas_errors_fine.csv.gz")
    gq = pd.read_csv(OUT / "gas_error_quantiles.csv")
    allg = ge[(ge.gas != "CO2") & ge.eps_GWP.notna()]
    rng = allg.groupby("horizon_yr")[["eps_GWP", "eps_GTP"]].agg(["min", "max"])
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 0.38 * DOUBLE))
    for ax, M, letter in zip(axes, ("GWP", "GTP"), "ab"):
        h = rng.index.values
        ax.fill_between(h, 100 * rng[(f"eps_{M}", "min")], 100 * rng[(f"eps_{M}", "max")],
                        color="#d9d9d9", ec="#bdbdbd", lw=0.3, label="All gases (range)")
        for gas, lab, c, mk in EPS_GASES:
            s = ge[ge.gas == gas].sort_values("horizon_yr")
            q = gq[gq.gas == gas].sort_values("horizon_yr")
            ax.fill_between(q.horizon_yr, 100 * q[f"eps_{M}_p05"], 100 * q[f"eps_{M}_p95"],
                            color=c, alpha=0.25, lw=0)
            ax.plot(s.horizon_yr, 100 * s[f"eps_{M}"], color=c, lw=1.2, marker=mk, ms=3,
                    markevery=8, label=lab)
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_xscale("log")
        ax.set_xlim(20, 500)
        ax.xaxis.set_major_locator(FixedLocator([20, 50, 100, 200, 500]))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("Time horizon $T_H$ (yr)")
        ax.set_ylabel(f"Translation error $\\varepsilon^{{\\mathrm{{{M}}}}}_s$ (%)")
        ax.grid(axis="y", color=COLOURS["grid"], lw=0.4)
        panel_label(ax, letter)
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=6, fontsize=5.8, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "figW3_6_eps_horizon")


def fig_h2():
    st = pd.read_csv(OUT / "storage_by_metric.csv")
    st = st[st.family.isin(FAM_STYLE)]
    ge = pd.read_csv(OUT / "gas_errors.csv")
    h2 = pd.read_csv(OUT / "h2_crossover.csv")
    gases = {"CH4": "CH$_4$", "N2O": "N$_2$O", "SF6": "SF$_6$"}
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE, 0.62 * DOUBLE))
    for j, (m, M) in enumerate(C.PAIRS):
        ax = axes[0, j]
        s = st[st.horizon_yr == 100.0].assign(err=lambda d: 100 * np.abs(d[f"ratio_{m}"] - 1))
        fam_lines(ax, s, "err")
        g = ge[ge.horizon_yr == 100.0].set_index("gas")
        errs = {k: 100 * abs(g.loc[k, f"eps_{M}"]) for k in gases}
        lowest = min(errs, key=errs.get)
        for k, lab in gases.items():
            e = errs[k]
            ax.axhline(e, color=INK, lw=0.6, ls="--")
            below = k == lowest                     # label under the lowest line, above the others
            ax.text(1.1, e / 1.12 if below else e * 1.08, f"|$\\varepsilon^{{\\mathrm{{{M}}}}}$| {lab}",
                    fontsize=5.4, color=INK, va="top" if below else "bottom")
        ax.set_xscale("log"), ax.set_yscale("log")
        ax.set_xlim(0.8, 1.3e3)
        ax.set_ylim(0.05, 1e4 if m == "dT" else 60)
        ax.set_xlabel("Mean storage time (yr)")
        ax.set_ylabel(f"Storage-factor error under {m.replace('dT', 'ΔT')} (%)")
        ax = axes[1, j]
        for fam, (c, mk, lab) in FAM_STYLE.items():
            s = h2[(h2.gas == "CH4") & (h2.family == fam) & (h2.store_metric == m)].sort_values("horizon_yr")
            ax.plot(s.horizon_yr, s.tau_star_yr.replace(np.inf, np.nan), color=c, marker=mk, ms=3, lw=1.2,
                    label=lab)
        ax.plot([20, 500], [20, 500], color=MUTED, lw=0.6, ls="--")
        # the 1:1 line is labelled in the empty upper-left corner, joined by a leader line
        ax.annotate("$\\bar\\tau = T_H$", (35, 35), xytext=(24, 260), textcoords="data", fontsize=5.4,
                    color=MUTED, arrowprops=dict(arrowstyle="-", lw=0.4, color=MUTED, shrinkA=1.5, shrinkB=1.5))
        ax.set_xscale("log"), ax.set_yscale("log")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(FixedLocator([20, 50, 100, 200, 500]))
            axis.set_major_formatter(ScalarFormatter())
            axis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("Horizon $T_H$ (yr)")
        ax.set_ylabel("$\\bar\\tau^{*}$ for CH$_4$ (yr)")
    axes[0, 0].legend(fontsize=5.4, frameon=False, loc="lower left")
    for k, ax in enumerate(axes.ravel()):
        ax.grid(color=COLOURS["grid"], lw=0.3)
        # the top-row y-labels are long; place the letter left of them so they do not overlap
        panel_label(ax, "abcd"[k], dx=-0.2 if k < 2 else -0.16, dy=1.1 if k < 2 else 1.04)
    fig.tight_layout()
    save(fig, "figW3_2_h2")


def fig_gas_error():
    gq = pd.read_csv(OUT / "gas_error_quantiles.csv")
    ge = pd.read_csv(OUT / "gas_errors.csv")
    x = ge.merge(gq, on=["gas", "horizon_yr"])
    x = x[(x.horizon_yr == 100.0) & x.lifetime_yr.notna() & x.eps_GWP.notna()]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 0.34 * DOUBLE))
    for ax, M in zip(axes, ("GWP", "GTP")):
        lo, mid, hi = (100 * x[f"eps_{M}_p{q}"] for q in ("05", "50", "95"))
        ax.vlines(x.lifetime_yr, lo, hi, color=COLOURS["exp_mid"], lw=0.5, alpha=0.7, label="5–95 % range")
        ax.scatter(x.lifetime_yr, 100 * x[f"eps_{M}"], s=5, color=COLOURS["permanent"], lw=0, zorder=3,
                   label="central")
        # CH4 and N2O labels sit in the empty upper-left area with leader lines, clear of the
        # points and the uncertainty bars; SF6 sits above the plateau at the top right
        for k, lab, xy in (("CH4", "CH$_4$", (0.28, 0.42)), ("N2O", "N$_2$O", (0.28, 0.60))):
            r = x[x.gas == k].iloc[0]
            ax.annotate(lab, (r.lifetime_yr, 100 * r[f"eps_{M}"]), fontsize=5.4, xytext=xy,
                        textcoords="axes fraction", color=INK, va="center",
                        arrowprops=dict(arrowstyle="-", lw=0.4, color=INK, shrinkA=1.5, shrinkB=2.0))
        r = x[x.gas == "SF6"].iloc[0]
        ax.annotate("SF$_6$", (r.lifetime_yr, 100 * r[f"eps_{M}"]), fontsize=5.4, xytext=(0, 6),
                    textcoords="offset points", color=INK, ha="center")
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_xscale("log")
        ax.set_xlabel("Perturbation lifetime (yr)")
        ax.set_ylabel(f"$\\varepsilon^{{\\mathrm{{{M}}}}}_s$(100 yr) (%)")
        ax.grid(axis="y", color=COLOURS["grid"], lw=0.4)
    axes[0].legend(fontsize=5.6, frameon=False, loc="lower right")
    for k, ax in enumerate(axes):
        panel_label(ax, "ab"[k])
    fig.tight_layout()
    save(fig, "figW3_3_gas_error")


def fig_translated():
    tq = pd.read_csv(OUT / "translated_quantiles.csv.gz")
    at = pd.read_csv(C.A2.OUT / "atlas.csv.gz")
    sel = dict(family="Exponential release", horizon_yr=100.0)
    series = [("alpha", "exact $\\alpha$ (iGTP·$D_i$)", COLOURS["permanent"], "o"),
              ("alpha_GWP", "GWP·$D_i$", COLOURS["exp_long"], "s"),
              ("alpha_CRF", "GWP·$D_{i,\\mathrm{CRF}}$", COLOURS["linear"], "^"),
              ("alpha_GTP", "GTP·$D_i$", COLOURS["delayed"], "D")]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 0.36 * DOUBLE))
    for ax, (gas, lab) in zip(axes, (("CH4", "CH$_4$ (non-fossil)"), ("N2O", "N$_2$O"))):
        t = tq[(tq.gas == gas) & (tq.family == sel["family"]) & (tq.horizon_yr == sel["horizon_yr"])].sort_values("tau_bar_yr")
        a = at[(at.gas == gas) & (at.family == sel["family"]) & (at.horizon_yr == sel["horizon_yr"])].sort_values("tau_bar_yr")
        for col, name, c, mk in series:
            if col == "alpha":
                x, lo, mid, hi = a.tau_bar_yr, a.kappa_p05, a.kappa_p50, a.kappa_p95
            else:
                x, lo, mid, hi = t.tau_bar_yr, t[f"{col}_p05"], t[f"{col}_p50"], t[f"{col}_p95"]
            ax.fill_between(x, lo, hi, color=c, alpha=0.15, lw=0)
            ax.plot(x, mid, color=c, lw=1.2, marker=mk, ms=3, markevery=6, label=name)
        ax.set_xscale("log"), ax.set_yscale("log")
        ax.set_xlabel("Mean storage time (yr)")
        ax.set_ylabel("kg CO$_2$ stored per kg gas")
        ax.grid(color=COLOURS["grid"], lw=0.3)
    axes[0].legend(fontsize=5.6, frameon=False, loc="upper right")
    for k, ax in enumerate(axes):
        panel_label(ax, "ab"[k])
    fig.tight_layout()
    save(fig, "figW3_4_translated")


def main() -> int:
    configure()
    fig_storage_ratio()
    fig_h2()
    fig_gas_error()
    fig_translated()
    fig_storage_factor()
    fig_eps_horizon()
    return 0


if __name__ == "__main__":
    sys.exit(main())
