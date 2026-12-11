"""WP4 figures (figures/). Main case throughout: co-temporal deployment, scaled caps
(k = 0.1417), non-fossil methane; agriculture as the range over the nine SSPs.

  figW4_1_pathways        the pathways being offset, by gas and sector, with the Inventory 2026
                          history (1990-2024). Layout: the emission pathway being offset, by gas.
  figW4_2_error_horizon   H3: E_CT, cost ratio and residual-warming ratio of the current-rule
                          portfolio relative to the IRF optimum, against TH, agriculture and
                          energy side by side on a shared y axis per row. Layout: metric against
                          horizon as WP3 figW3_6, range band for the SSPs.
  figW4_3_store_credit    IRF cooling per unit of rule credit counted by TH (relative to permanent
                          removal on the same schedule; Moura-Costa by yearly crediting),
                          per measure, against TH: where the tonne-year rules and GWP100 over- or
                          under-credit. Same layout.
  figW4_4_portfolios      deployment: share of B_E,CT delivered by each measure (bar height = E_CT),
                          IRF optimum vs the two rules, TH = 20, 50, 100, 150 yr, AR5. Layout:
                          composition against the policy horizon.

Where the capped rule problem is not attainable (its credited capacity is below the GWP100
target), the point is drawn open from the uncapped solution; the share of such cells is in
the README. Method notes belong here and in the README, not in the figures.

Colours (palette check, light surface): measures in stacking order soil carbon, biochar,
wood products, afforestation, BECCS, DACCS, methane removal = #ff8c00 #0000ff #8b4513 #008000
#800080 #ff69b4 #ff0000, all checks pass, worst adjacent CVD dE 11.0; the agricultural set
(no DACCS) also passes (worst 11.5). Rules: Moura-Costa #0000ff, Lashof #ff0000 (all pass);
IRF benchmark in ink. Orange and ochre are below 3:1 contrast, so every figure has a legend.
"""
from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter  # noqa: E402

import nz_data as D  # noqa: E402
import wp4 as W  # noqa: E402
from common import COLOURS, DOUBLE, configure, panel_label  # noqa: E402  (upstream, read-only)

INK, MUTED = "#2a2a2a", "#7a7a7a"
RULE_STYLE = {"moura_costa": ("#0000ff", "o", "Moura-Costa"), "lashof": ("#ff0000", "s", "Lashof")}
GWP_LS = {"AR5": "-", "AR6": (0, (4, 2))}
MEASURE_STYLE = {"soil_carbon": ("#ff8c00", "Soil carbon"), "biochar": ("#0000ff", "Biochar"),
                 "wood_products": ("#8b4513", "Wood products"), "afforestation": ("#008000", "Afforestation"),
                 "beccs": ("#800080", "BECCS"), "daccs": ("#ff69b4", "DACCS"),
                 "methane_removal": ("#ff0000", "Methane removal")}
#: one marker per measure, so lines stay identifiable in grey-scale print
MEASURE_MARKER = {"soil_carbon": "o", "biochar": "s", "wood_products": "^", "afforestation": "D",
                  "beccs": "v", "daccs": "P", "methane_removal": "X"}
SECTOR_LABEL = {"agriculture": "Agriculture (CH$_4$, N$_2$O)", "energy": "Energy (CO$_2$, fossil CH$_4$)"}
MAIN = dict(deploy="cotemporal", ch4="non_fossil")


def save(fig, name):
    W.FIG.mkdir(exist_ok=True)
    fig.savefig(W.FIG / f"{name}.pdf")
    fig.savefig(W.FIG / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"  figure -> figures/{name}.pdf")


def select(df, **kw):
    for k, v in kw.items():
        df = df[df[k] == v]
    return df


def grid(ax, axis="both"):
    ax.grid(True, axis=axis, color=COLOURS["grid"], lw=0.4, zorder=0)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------ figure 1
def fig_pathways():
    nodes = pd.read_csv(W.OUT / "pathway_nodes.csv")
    inv = D.inventory_table()
    panels = [("agriculture", "CH4", "3. Agriculture", "CH4", "Agricultural CH$_4$ (Mt CH$_4$ yr$^{-1}$)", 1e9),
              ("agriculture", "N2O", "3. Agriculture", "N2O", "Agricultural N$_2$O (kt N$_2$O yr$^{-1}$)", 1e6),
              ("energy", "CO2", "1. Energy", "CO2", "Energy CO$_2$ (Mt CO$_2$ yr$^{-1}$)", 1e9),
              ("energy", "CH4_fossil", "1. Energy", "CH4", "Energy CH$_4$ (kt CH$_4$ yr$^{-1}$)", 1e6)]
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE, 0.55 * DOUBLE), sharex=True)
    for ax, (sec, sp, cat, sheet, ylab, unit), letter in zip(axes.ravel(), panels, "abcd"):
        hist = inv[(cat, sheet)]
        ax.plot(hist.index, [D.to_mass(sp, v) / unit for v in hist.values], color=MUTED, lw=1.0,
                ls=(0, (1.5, 1.2)), label="Inventory 2026 (1990-2024)")
        sub = select(nodes, sector=sec, species=sp)
        scen = sorted(sub.scenario.unique(), key=lambda s: W.SSP_LABELS.index(s) if s in W.SSP_LABELS else 0)
        # only agricultural CH4 follows the SSPs; N2O is the same pathway in all nine (item 8)
        if sp != "CH4":
            scen = scen[:1]
        multi = len(scen) > 1
        for sc in scen:
            s = sub[sub.scenario == sc].sort_values("t_yr")
            hi = sc == "SSP5-3.4-OS"
            ax.plot(s.year, s.rate_kg_per_yr / unit, color=INK if not multi or hi else "#9a9a9a",
                    lw=1.1 if not multi or hi else 0.7, zorder=3 if hi else 2,
                    label=None if multi and not hi else ("Pathway (SSP5-3.4-OS)" if hi else
                                                         "Pathway (WEM-central)" if sec == "energy" else
                                                         "Pathway (WEM-central, all nine SSPs)"))
        if multi:
            ax.plot([], [], color="#9a9a9a", lw=0.7, label="Pathway, other eight SSPs")
        ax.axvline(W.BASE_YEAR, color=COLOURS["grid"], lw=0.6, ls=":")
        ax.set_xlim(1990, W.BASE_YEAR + W.END_T)
        ax.set_ylim(bottom=0)
        ax.set_ylabel(ylab)
        grid(ax, "y")
        panel_label(ax, letter, dx=-0.13, dy=1.08)
        ax.legend(loc="lower left", fontsize=5.4)
    for ax in axes[1]:
        ax.set_xlabel("Year")
    fig.tight_layout()
    save(fig, "figW4_1_pathways")


# ------------------------------------------------------------------ figure 2
def _series(df, col, full):
    """Per TH: (min, median, max) of col over scenarios; NaN unless all `full` scenarios are present."""
    out = []
    for h in W.HORIZONS:
        v = df[(df.horizon_yr == h) & df.feasible][col].dropna()
        out.append((h, v.min(), v.median(), v.max()) if len(v) == full else (h, np.nan, np.nan, np.nan))
    return np.array(out, float).T


def fig_error_horizon():
    """Solid: scaled caps, drawn where the rule and the IRF problem are attainable for every SSP;
    dashed: no caps, every TH (the complete H3 test, see h3.py). Band: range over the nine SSPs
    of the uncapped result. AR5 GWP100 only: AR6 differs by at most 0.022 in E_CT, 0.030 in the
    cost ratio and 0.014 in the residual-warming share (README). Bottom row: residual warming
    int dT_net^2 relative to that with no measures, W(alpha)/W(0) (the ratio to the IRF optimum
    is ill-conditioned where the IRF optimum tracks almost perfectly, 2e4 at 20 yr); ink = IRF."""
    rule = select(pd.read_csv(W.OUT / "rule_portfolios.csv"), gwp="AR5", **MAIN)
    irf = select(pd.read_csv(W.OUT / "irf_optimum.csv"), schedule_gwp="AR5", **MAIN)
    rows = [("E_CT", "IRF coverage of the rule portfolio\n$E_{CT}=\\sum_i\\alpha_i b_i/B_{E,CT}$"),
            ("cost_ratio", "Cost, rule / IRF optimum"),
            ("residual_warming_share", "Residual warming relative to no action\n"
             "$\\int_0^{T_H}\\Delta T_{net}^2dt\\;/\\int_0^{T_H}\\Delta T_E^2dt$")]
    fig, axes = plt.subplots(3, 2, figsize=(DOUBLE, 0.95 * DOUBLE), sharex=True, sharey="row")
    for j, sector in enumerate(W.SECTORS):
        n = len(D.scenarios(sector))
        for i, (col, ylab) in enumerate(rows):
            ax = axes[i, j]
            if i < 2:
                ax.axhline(1.0, color=INK, lw=0.6)
            else:
                for caps, ls in (("capped", "-"), ("uncapped", (0, (4, 2)))):
                    h, lo, med, hi = _series(select(irf, sector=sector, caps=caps), col, n)
                    ax.plot(h, med, color=INK, ls=ls, lw=1.0)
            for rl, (c, mk, lab) in RULE_STYLE.items():
                r = select(rule, sector=sector, rule=rl)
                h, lo, med, hi = _series(r[r.caps == "uncapped"], col, n)
                if n > 1:
                    ax.fill_between(h, lo, hi, color=c, alpha=0.14, lw=0)
                ax.plot(h, med, color=c, ls=(0, (4, 2)), lw=1.1)
                ax.scatter(h, med, facecolor="white", edgecolor=c, marker=mk, s=10, lw=0.8, zorder=3)
                rc = r[r.caps == "capped"]
                if col == "cost_ratio":
                    rc = rc[rc.cost_ratio.notna()]          # IRF optimum also attainable
                ok = rc.groupby("horizon_yr").size().reindex(W.HORIZONS).fillna(0).to_numpy() == n
                h, lo, med, hi = _series(rc, col, n)
                ax.plot(h, np.where(ok, med, np.nan), color=c, ls="-", lw=1.1)
                ax.scatter(h[ok], med[ok], color=c, marker=mk, s=10, zorder=4)
            ax.set_xlim(15, 155)
            ax.set_xticks(W.HORIZONS)
            ax.set_xticklabels([f"{x:g}" for x in W.HORIZONS])
            grid(ax)
            if j == 0:
                ax.set_ylabel(ylab)
            if i == 0:
                pass
            if i == 2:
                ax.set_xlabel("Time horizon $T_H$ (yr)")
            panel_label(ax, "abcdef"[2 * i + j], dx=-0.12 if j else -0.2, dy=1.1)
    # log scales after all series are drawn: the rows are ratios, so over- and under-statement
    # by the same factor are equally far from 1 (E_CT and cost), and the residual-warming share
    # spans 1e-3 to 3
    for i, ticks in enumerate(((0.25, 0.5, 1, 2, 3), (0.25, 0.5, 1, 2, 4, 6), (1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1))):
        axes[i, 0].set_yscale("log")
        axes[i, 0].yaxis.set_major_locator(FixedLocator(ticks))
        axes[i, 0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axes[i, 0].yaxis.set_minor_formatter(NullFormatter())
    axes[2, 0].set_ylim(1e-5, 5)
    handles = [Line2D([], [], color=c, marker=mk, ms=3, lw=1.1, label=lab + " rule") for c, mk, lab in RULE_STYLE.values()]
    handles += [Line2D([], [], color=INK, lw=1.0, label="IRF optimum"),
                Line2D([], [], color=MUTED, ls="-", lw=1.1, label="Scaled caps (where attainable for every SSP)"),
                Line2D([], [], color=MUTED, ls=(0, (4, 2)), lw=1.1, label="No caps"),
                Patch(color=MUTED, alpha=0.3, label="Agriculture: range over nine SSPs")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04), fontsize=5.8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "figW4_2_error_horizon")


# ------------------------------------------------------------------ figure 3
def fig_store_credit():
    cr = pd.read_csv(W.OUT / "irf_credit_per_rule_credit.csv")
    # schedule of the scenario that defines k (SSP4-3.4); the energy schedule gives values within
    # 9.4 % of these, the other SSPs within 27 % (README)
    sub = select(cr, sector="agriculture", scenario="SSP4-3.4", ch4="non_fossil", deploy="cotemporal",
                 schedule_gwp="AR5").sort_values("horizon_yr")
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 0.4 * DOUBLE), sharey=True)
    for ax, rl, letter in zip(axes, RULE_STYLE, "ab"):
        ax.axhline(1.0, color=INK, lw=0.6)
        for m, (c, lab) in MEASURE_STYLE.items():
            col = f"irf_per_unit_{m}"
            if m == "daccs" or col not in sub:
                continue                     # DACCS = BECCS (both permanent): identical line
            ratio = sub[col] / sub[f"credit_{rl}_AR5_{m}"]     # credit counted by TH (item 13a)
            ax.plot(sub.horizon_yr, ratio, color=c, lw=1.1, marker=MEASURE_MARKER[m], ms=2.8,
                    label=lab + (" and DACCS" if m == "beccs" else ""))
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(FixedLocator([0.3, 0.5, 1, 2, 3, 4]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks(W.HORIZONS)
        ax.set_xticklabels([f"{x:g}" for x in W.HORIZONS])
        ax.set_xlabel("Time horizon $T_H$ (yr)")
        grid(ax)
        panel_label(ax, letter, dx=-0.12, dy=1.1)
    axes[0].set_ylabel("IRF cooling per unit of credit\n(relative to permanent removal)")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=5.8)
    fig.tight_layout()
    save(fig, "figW4_3_store_credit")


# ------------------------------------------------------------------ figure 4
def fig_portfolios():
    irf = pd.read_csv(W.OUT / "irf_optimum.csv")
    rule = pd.read_csv(W.OUT / "rule_portfolios.csv")
    ths = (20.0, 50.0, 100.0, 150.0)
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 0.42 * DOUBLE), sharey=True)
    for ax, (sector, sc), letter in zip(axes, (("agriculture", "SSP4-3.4"), ("energy", "WEM-central")), "ab"):
        x, ticks, labs = 0.0, [], []
        for h in ths:
            sel = dict(sector=sector, scenario=sc, horizon_yr=h, **MAIN)
            bars = [("IRF", select(irf, schedule_gwp="AR5", **sel))]
            bars += [("M-C" if rl == "moura_costa" else "Lashof", select(rule, rule=rl, gwp="AR5", **sel))
                     for rl in RULE_STYLE]
            for name, d in bars:
                c = d[d.caps == "capped"]
                capped = bool(c.feasible.iloc[0])
                row = (c if capped else d[d.caps == "uncapped"]).iloc[0]
                bottom = 0.0
                for m, (col, _) in MEASURE_STYLE.items():
                    v = row.get(f"share_{m}", np.nan)
                    if not np.isfinite(v) or v <= 0:
                        continue
                    ax.bar(x, v, bottom=bottom, width=0.8, color=col, edgecolor="white", lw=0.6,
                           hatch=None if capped else "////")
                    bottom += v
                ticks.append(x), labs.append(name)
                x += 1.0
            ax.text(x - 2.0, -0.2, f"$T_H$ = {h:g} yr", ha="center", va="top", transform=ax.get_xaxis_transform(),
                    fontsize=6.2)
            x += 0.8
        ax.axhline(1.0, color=INK, lw=0.6)
        ax.set_xticks(ticks)
        ax.set_xticklabels(labs, fontsize=5.8, rotation=90)
        grid(ax, "y")
        panel_label(ax, letter, dx=-0.1, dy=1.1)
    axes[0].set_ylabel("Share of $B_{E,CT}$ delivered\n(bar height = $E_{CT}$)")
    handles = [Patch(color=c, label=lab) for c, lab in MEASURE_STYLE.values()]
    handles.append(Patch(facecolor="white", edgecolor=MUTED, hatch="////", label="Not attainable within caps (uncapped)"))
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.1), fontsize=5.8)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "figW4_4_portfolios")


def main() -> int:
    configure()
    fig_pathways()
    fig_error_horizon()
    fig_store_credit()
    fig_portfolios()
    print("figures done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
