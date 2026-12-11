"""WP2 figures (figures/): tier-1 validation, gas factors, atlas contours for eight
gases, and the width of the uncertainty range.

2026-11-16 (user): the translation-error panel of figW2_2 was dropped because
WP3 figW3_3 shows the same errors with their 5-95 % range; the contour colour
bars carry the unit of the compensation ratio.

Style from upstream scripts/common.py (configure, panel_label, COLOURS) so the
figures match the reference implementation. Metric series carry both colour and
marker shape (the five-colour set has a deutan pair at dE 6.3, which needs a
second encoding).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.ticker import (FixedLocator, LogFormatterMathtext, LogLocator,  # noqa: E402
                               NullFormatter, ScalarFormatter)

from common import COLOURS, DOUBLE, SINGLE, configure, halo, panel_label  # noqa: E402  (upstream, read-only)

HERE = Path(__file__).resolve().parent
RES, FIG = HERE / "results", HERE / "figures"
METRIC_STYLE = {"GWP20": ("#0000ff", "o"), "GWP100": ("#ff8c00", "s"), "GWP500": ("#800080", "^"),
                "GTP50": ("#008000", "D"), "GTP100": ("#ff0000", "v")}
HORIZON_STYLE = {20.0: COLOURS["exp_short"], 100.0: COLOURS["exp_long"], 500.0: COLOURS["permanent"]}
#: labelled gases in the gas-factor panel, with label offsets in points
NAMED = {"CH4": ("CH$_4$", (5, -3)), "N2O": ("N$_2$O", (5, -2)), "HFC-32": ("HFC-32", (-30, 5)),
         "HFC-134a": ("HFC-134a", (1.0, 1.6e4)), "SF6": ("SF$_6$", (-4, 6)), "PFC-14": ("CF$_4$", (5, -2))}
#: labels placed in data coordinates with a leader line, because the scatter around them is dense
LEADER = {"HFC-134a"}
CONTOUR_GASES = [("HFC-152a", "HFC-152a"), ("HFC-32", "HFC-32"), ("CH4", "CH$_4$ (non-fossil)"),
                 ("HFC-134a", "HFC-134a"), ("CFC-11", "CFC-11"), ("N2O", "N$_2$O"),
                 ("HFC-23", "HFC-23"), ("SF6", "SF$_6$")]


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"  figure -> figures/{name}.pdf")


def fig_tier1():
    df = pd.read_csv(RES / "tier1_validation.csv").dropna(subset=["closed_err"])
    fig, ax = plt.subplots(figsize=(0.62 * DOUBLE, 0.36 * DOUBLE))
    for met, (c, mk) in METRIC_STYLE.items():
        s = df[df.metric == met]
        ax.scatter(s.lifetime_yr, 100 * s.closed_err, s=9, c=c, marker=mk, lw=0, label=met, alpha=0.85)
    for y, lab in ((2, "GWP limit 2 %"), (5, "GTP limit 5 %")):
        for sgn in (1, -1):
            ax.axhline(sgn * y, color="#7a7a7a", lw=0.6, ls="--")
        # right end, above the line: no gas lies there, so the label overlaps no marker
        ax.text(1.0e5, y + 0.15, lab, fontsize=5.6, color="#4a4a4a", ha="right")
    ax.set_xscale("log")
    ax.set_xlim(5e-5, 2e5)
    ax.set_ylim(-6, 6)
    ax.set_xlabel("Perturbation lifetime (yr)")
    ax.set_ylabel("Deviation from the AR6 value (%)")
    ax.legend(ncol=5, fontsize=5.6, frameon=False, loc="lower center", handletextpad=0.2, columnspacing=0.8)
    ax.grid(axis="y", color=COLOURS["grid"], lw=0.4)
    save(fig, "figW2_1_tier1")


def fig_gas_factors():
    gf = pd.read_csv(RES / "gas_factors.csv")
    gf = gf[(gf.gas != "CO2") & (gf.iGTP > 0) & gf.lifetime_yr.notna()]
    fig, ax = plt.subplots(figsize=(SINGLE, 0.78 * SINGLE))
    for h, c in HORIZON_STYLE.items():
        s = gf[gf.horizon_yr == h]
        ax.scatter(s.lifetime_yr, s.iGTP, s=6, color=c, lw=0, label=f"$T_H$ = {h:g} yr")
    s100 = gf[gf.horizon_yr == 100.0].set_index("gas")
    for k, (lab, off) in NAMED.items():
        p = (s100.loc[k, "lifetime_yr"], s100.loc[k, "iGTP"])
        ax.scatter(*p, s=14, facecolor="none", edgecolor="#2a2a2a", lw=0.6, zorder=3)
        if k in LEADER:
            ax.annotate(lab, p, fontsize=5.4, xytext=off, textcoords="data", color="#2a2a2a", zorder=4,
                        va="center", arrowprops=dict(arrowstyle="-", lw=0.4, color="#2a2a2a",
                                                     shrinkA=1, shrinkB=2.5))
        else:
            ax.annotate(lab, p, fontsize=5.4, xytext=off, textcoords="offset points", color="#2a2a2a",
                        path_effects=halo(1.6), zorder=4)
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xlabel("Perturbation lifetime (yr)")
    ax.set_ylabel("Gas factor iGTP$_s(T_H)$")
    ax.legend(fontsize=5.6, frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, "figW2_2_gas_factors")


def fig_contours():
    gff = pd.read_csv(RES / "gas_factors_fine.csv.gz")
    sff = pd.read_csv(RES / "storage_factors_fine.csv.gz")
    sff = sff[sff.family == "Exponential release"]
    gl = pd.read_csv(RES / "gas_factors.csv").drop_duplicates("gas").set_index("gas").lifetime_yr
    tau = np.sort(sff.tau_bar_yr.unique())
    th = np.sort(sff.horizon_yr.unique())
    D = sff.pivot(index="tau_bar_yr", columns="horizon_yr", values="D").loc[tau, th].values
    fig, axes = plt.subplots(2, 4, figsize=(DOUBLE, 0.52 * DOUBLE), sharex=True, sharey=True)
    for ax, (key, lab), letter in zip(axes.flat, CONTOUR_GASES, "abcdefgh"):
        g = gff[gff.gas == key].set_index("horizon_yr").iGTP.loc[th].values
        k = D * g[None, :]
        vmin, vmax = np.nanpercentile(k, 1), np.nanpercentile(k, 99)
        cf = ax.contourf(tau, th, k.T, levels=np.geomspace(vmin, vmax, 24), norm=LogNorm(vmin, vmax),
                         cmap="viridis", extend="both")
        cf.set_rasterized(True)
        # white decade contours; their values are read on the colour bar, where the same lines
        # are drawn, so no text sits on the colour field
        dec = 10.0 ** np.arange(np.ceil(np.log10(vmin)), np.floor(np.log10(vmax)) + 1)
        cs = ax.contour(tau, th, k.T, levels=dec, colors="white", linewidths=0.45, alpha=0.8) if len(dec) else None
        ax.set_xscale("log"), ax.set_yscale("log")
        ax.yaxis.set_major_locator(FixedLocator([20, 50, 100, 200, 500]))
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(labelsize=5.8)
        # the gas of each panel is named in the legend of the figure (no in-figure titles)
        cb = fig.colorbar(cf, ax=ax, pad=0.025, fraction=0.048, aspect=17)
        cb.ax.tick_params(labelsize=5.2, length=1.6, pad=1.2)
        cb.locator = LogLocator(base=10.0, subs=(1.0,), numticks=5)
        cb.formatter = LogFormatterMathtext()
        cb.update_ticks()
        if cs is not None:
            cb.add_lines(cs)
        panel_label(ax, letter, dx=-0.13, dy=1.12)
    for ax in axes[1, :]:
        ax.set_xlabel(r"Mean storage time $\bar\tau$ (yr)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Time horizon $T_H$ (yr)")
    fig.subplots_adjust(hspace=0.30, wspace=0.46, right=0.95)
    # one shared unit label for the eight colour bars (each bar has its own range)
    fig.text(0.99, 0.5, "Compensation ratio $\\alpha$ (kg CO$_2$ stored per kg gas)", rotation=90,
             va="center", ha="right", fontsize=6.5)
    save(fig, "figW2_3_atlas_contours")


def fig_uncertainty():
    at = pd.read_csv(RES / "atlas.csv.gz")
    gf = pd.read_csv(RES / "gas_factors.csv")[["gas", "horizon_yr", "lifetime_yr"]]
    tb = at.tau_bar_yr.dropna().unique()
    t50 = tb[np.argmin(np.abs(np.log(tb / 50.0)))]
    s = at[(at.family == "Exponential release") & (at.tau_bar_yr == t50) & (at.kappa > 0)]
    s = s.merge(gf, on=["gas", "horizon_yr"])
    s = s[s.lifetime_yr.notna()]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 0.36 * DOUBLE), sharey=True)
    for ax, suf, title, letter in ((axes[0], "", "all parameters", "a"),
                                   (axes[1], "_fixed_durability", "durability fixed", "b")):
        for h, c in HORIZON_STYLE.items():
            x = s[s.horizon_yr == h]
            w = 100 * (x[f"kappa_p95{suf}"] - x[f"kappa_p05{suf}"]) / x[f"kappa_p50{suf}"]
            ax.scatter(x.lifetime_yr, w, s=6, color=c, lw=0, label=f"$T_H$ = {h:g} yr")
        ax.set_xscale("log")
        ax.set_xlabel("Perturbation lifetime (yr)")
        ax.grid(axis="y", color=COLOURS["grid"], lw=0.4)
        panel_label(ax, letter)
    axes[0].set_ylabel(r"5–95 % range / median (%)")
    axes[0].legend(fontsize=5.6, frameon=False)
    fig.subplots_adjust(wspace=0.12)
    save(fig, "figW2_4_uncertainty_width")


#: representative storage times (upstream scenarios.REPRESENTATIVE: soil carbon,
#: wood products, afforestation, biochar), drawn at the nearest atlas grid point
REPRESENTATIVE_TAU = (25.0, 55.0, 120.0, 350.0)
#: one-hue ordinal ramp for the ordered storage times, short -> long (palette check:
#: monotone lightness, step gaps >= 0.06, light end 2.18:1 vs surface, hue spread 11 deg)
TAU_RAMP = ("#0000ff", "#008000", "#ff8c00", "#ff0000")
#: one marker per storage time, so the series stay identifiable in grey-scale print
TAU_MARKER = ("s", "^", "v", "D")
INK = "#2a2a2a"


def fig_horizon_profiles():
    """Compensation ratio against horizon, CH4 (non-fossil) and N2O, ratio against horizon,
    with the 5-95 % range of the 512 joint draws as a band (line = central value)."""
    at = pd.read_csv(RES / "atlas.csv.gz")
    grid = np.sort(at.tau_bar_yr.dropna().unique())
    taus = [grid[np.argmin(np.abs(np.log(grid / t)))] for t in REPRESENTATIVE_TAU]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 0.38 * DOUBLE))
    for ax, (gas, lab), letter in zip(axes, (("CH4", "CH$_4$"), ("N2O", "N$_2$O")), "ab"):
        g = at[at.gas == gas]
        series = [(g[g.family == "Permanent removal"], "Permanent removal", INK, (0, (4, 2)), "o")]
        series += [(g[(g.family == "Exponential release") & (g.tau_bar_yr == t)],
                    f"First-order release, $\\bar\\tau$ = {t:.0f} yr", c, "-", mk)
                   for t, c, mk in zip(taus, TAU_RAMP, TAU_MARKER)]
        for s, name, c, ls, mk in series:
            s = s.sort_values("horizon_yr")
            ax.fill_between(s.horizon_yr, s.kappa_p05, s.kappa_p95, color=c, alpha=0.12, lw=0)
            ax.plot(s.horizon_yr, s.kappa, color=c, ls=ls, lw=1.2, marker=mk, ms=2.6, label=name)
        ax.set_xscale("log"), ax.set_yscale("log")
        ax.set_xlim(18, 560)
        ax.xaxis.set_major_locator(FixedLocator([20, 50, 100, 200, 500]))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("Time horizon $T_H$ (yr)")
        ax.set_ylabel(f"Compensation ratio $\\alpha$\n(kg CO$_2$ stored per kg {lab})")
        ax.grid(color=COLOURS["grid"], lw=0.3)
        panel_label(ax, letter)
    # one legend below the panels, clear of the bands
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=5, fontsize=5.4, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "figW2_5_horizon_profiles")


#: Sobol parameters, stacking order and colours (palette check: lightness and chroma
#: pass; worst adjacent CVD pair green/red dE 6.3, legal with the white gaps and legend)
SOBOL_STYLE = {"RE": ("Radiative efficiency", "#0000ff"), "lifetime": ("Lifetime", "#ff8c00"),
               "Storage durability": ("Storage durability", "#800080"),
               "Climate sensitivity": ("Climate sensitivity", "#008000"),
               "CO2 permanent fraction": ("CO$_2$ permanent fraction", "#ff0000"),
               "Carbon feedback strength": ("Carbon-climate feedback", "#ff69b4")}
SOBOL_GASES = [("HFC-32", "HFC-32"), ("CH4", "CH$_4$"), ("HFC-134a", "HFC-134a"),
               ("CFC-11", "CFC-11"), ("N2O", "N$_2$O"), ("SF6", "SF$_6$")]


def fig_sobol():
    """First-order Sobol indices of every representative cell, stacked (the model is close
    to additive: sum of S1 >= 0.967 and ST - S1 <= 0.05 in every cell, sobol_cells.csv),
    as a stacked variance attribution, one panel per gas."""
    so = pd.read_csv(RES / "sobol_cells.csv")
    so["tau"] = so.tau_bar_yr.fillna(np.inf)
    rows, y, heads, pos = [], [], [], 1.7
    for h in (20, 100, 500):
        heads.append((h, pos - 1.05))
        for t in (np.inf, 350.0, 120.0, 25.0):
            rows.append((h, t)), y.append(pos)
            pos += 1.0
        pos += 1.3
    labels = ["permanent" if t == np.inf else f"$\\bar\\tau$ = {t:.0f} yr" for _, t in rows]
    fig, axes = plt.subplots(2, 3, figsize=(DOUBLE, 0.62 * DOUBLE), sharex=True, sharey=True)
    for ax, (gas, lab), letter in zip(axes.flat, SOBOL_GASES, "abcdef"):
        g = so[so.gas == gas].set_index(["horizon_yr", "tau", "parameter"]).S1.clip(lower=0)
        left = np.zeros(len(rows))
        for p, (name, c) in SOBOL_STYLE.items():
            w = np.array([g.get((h, t, p), 0.0) for h, t in rows])
            ax.barh(y, w, left=left, height=0.8, color=c, edgecolor="white", lw=0.5, label=name)
            left += w
        ax.set_xlim(0, 1.0)
        ax.grid(axis="x", color=COLOURS["grid"], lw=0.3)
        ax.set_axisbelow(True)
        # panel letters above the frame, clear of the first horizon header
        panel_label(ax, letter, dx=-0.06 if letter not in "ad" else -0.30, dy=1.15)
    axes[0, 0].set_yticks(y)
    axes[0, 0].set_yticklabels(labels)
    axes[0, 0].set_ylim(pos - 1.3 + 0.5, 0.0)
    for ax in axes[:, 0]:
        ax.tick_params(axis="y", labelsize=5.4)
        for h, yh in heads:     # horizon header in the gap above each group of four rows
            ax.text(-0.02, yh, f"$T_H$ = {h} yr", transform=ax.get_yaxis_transform(), ha="right",
                    va="center", fontsize=5.6, fontweight="bold", color=INK)
    for ax in axes[1, :]:
        ax.set_xlabel("First-order Sobol index $S_1$")
    h_, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=6, fontsize=5.6, frameon=False)
    fig.subplots_adjust(left=0.11, right=0.98, top=0.93, bottom=0.15, wspace=0.10, hspace=0.30)
    save(fig, "figW2_6_sobol")


STEP_GASES = [("CH4_gas", "CH$_4$", "#ff0000", "o"), ("N2O", "N$_2$O", "#0000ff", "s"),
              ("HFC-32", "HFC-32", "#ff8c00", "^"), ("CFC-11", "CFC-11", "#800080", "D"),
              ("SF6", "SF$_6$", "#008000", "v")]


def fig_grid_step():
    """SI: share of the carbon-cycle term that the official AR6 grid scheme misses, against
    its time step (tier1_step_convergence.csv). First order: the share halves with the step."""
    sc = pd.read_csv(RES / "tier1_step_convergence.csv")
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 0.36 * DOUBLE), sharey=True)
    cols = (("agwp_cc500_grid_over_exact", "AGWP, $T_H$ = 500 yr"),
            ("agtp_cc100_grid_over_exact", "AGTP, $T_H$ = 100 yr"))
    for ax, (col, title), letter in zip(axes, cols, "ab"):
        for gas, lab, c, mk in STEP_GASES:
            s = sc[sc.gas == gas].sort_values("dt_yr")
            ax.plot(s.dt_yr, 1 - s[col], color=c, marker=mk, ms=3.5, lw=1.0, label=lab)
        dt = np.array([0.02, 0.12])
        ax.plot(dt, 0.4 * dt / 0.1, color=MUTED_REF, lw=0.7, ls="--", label="$\\propto \\Delta t$")
        ax.axvline(0.1, color=MUTED_REF, lw=0.6, ls=":", label="AR6 step, 0.1 yr")
        ax.set_xscale("log"), ax.set_yscale("log")
        # plain decimal ticks at the tested steps and on the share axis
        ax.xaxis.set_major_locator(FixedLocator([0.025, 0.05, 0.1]))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_locator(FixedLocator([0.03, 0.05, 0.1, 0.2, 0.4]))
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("Time step $\\Delta t$ (yr)")
        ax.grid(color=COLOURS["grid"], lw=0.3)
        panel_label(ax, letter)
    axes[0].set_ylabel("Share missed by the grid scheme\n1 − grid / closed form")
    axes[0].legend(fontsize=5.4, frameon=False, loc="lower right", ncol=2)
    fig.tight_layout()
    save(fig, "figW2_7_grid_step_SI")


MUTED_REF = "#7a7a7a"


def main() -> int:
    configure()
    fig_tier1()
    fig_gas_factors()
    fig_contours()
    fig_uncertainty()
    fig_horizon_profiles()
    fig_sobol()
    fig_grid_step()
    return 0


if __name__ == "__main__":
    sys.exit(main())
