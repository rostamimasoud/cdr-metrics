"""WP8 figures (figures/), non-fossil methane, all measures deployed at t = 0, with capacity limits.

  figW8_1_temperature  dT_net(t), 0-150 yr, of no action and of the least-cost portfolios of the
                       IRF, single-basket and two-basket rules (a: endpoint-temperature option,
                       b: peak option), AR6 Ch. 7 response; dotted verticals at T_H,S = 20, 30
                       and T_H,L = 100 yr. Layout: standard panel layout.
  figW8_2_rules        a, b: cost against peak |dT_net| on [0, 100] and on [0, 30] yr, one point
                       per rule and the eps frontier of the peak option (AR6 Ch. 7);
                       c, d: peak deviation on [0, 100] yr and cost relative to the single
                       basket, per rule, three thermal responses (scenario analysis,
                       validation tier 5). Layout a, b: cost against
                       residual-warming frontier, single strategies as separate marks.
  figW8_3_allocation   a: deployment of the five CO2 stores in each basket u_{i,k} (stacked by
                       measure), per rule; b: methane removal (Mt CH4, own unit, so its own
                       panel) with its capacity; AR6 Ch. 7. Layout: deployment
                       stacked by measure.
  figW8_4_h5. a, b: sequential margin C_seq / C_joint - 1 of the two-basket rules
                       against cost curvature gamma, with caps, CH4 basket first (a) and N2O
                       basket first (b); c, d: margin against the dispersion of ln(b_i1/b_i2)
                       for the per-gas metric pairs with different metrics, without caps,
                       coloured by gamma; open marks where some measure has a credit <= 0 in
                       one basket (dT at TH >= 75 yr) and is left out of the dispersion.

Colours (colour-contrast check, light background, all pairs): rules IRF #0000ff, single basket
#ff0000, two-basket endpoint #ff8c00, two-basket peak #008000 - pass, CVD worst pair 6.2 (floor
band) and #ff8c00 contrast warning, so every rule also has its own marker and line style and is
labelled directly; no action is the neutral reference #7a7a7a. Measures as WP4-WP6 (pass). gamma
as the one-hue ordinal blue ramp of WP6 (#c0c0c0 #8c8c8c #555555 #000000, ordinal checks pass).
Scenarios are told apart by marker shape. No method notes inside the figures.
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

import wp8 as W  # noqa: E402
from common import COLOURS, DOUBLE, configure, panel_label  # noqa: E402  (upstream, read-only)

INK, MUTED = "#2a2a2a", "#7a7a7a"
MEASURE_STYLE = {"soil_carbon": ("#ff8c00", "Soil carbon"), "biochar": ("#0000ff", "Biochar"),
                 "wood_products": ("#8b4513", "Wood products"), "afforestation": ("#008000", "Afforestation"),
                 "beccs": ("#800080", "BECCS"), "methane_removal": ("#ff0000", "Methane removal")}
#: rule -> (colour, line style, marker, label)
RULE_STYLE = {
    "irf": ("#0000ff", "-", "o", "IRF (CT 100 yr)"),
    "single": ("#ff0000", "-", "s", "Single basket (GWP100)"),
    "dT_20": ("#ff8c00", "-", "^", "Two baskets, $\\Delta T$ 20 yr"),
    "dT_30": ("#ff8c00", (0, (4, 2)), "v", "Two baskets, $\\Delta T$ 30 yr"),
    "peak_20": ("#008000", "-", "D", "Two baskets, peak 20 yr"),
    "peak_30": ("#008000", (0, (4, 2)), "P", "Two baskets, peak 30 yr"),
}
SHORT = {"irf": "IRF", "single": "Single", "dT_20": "$\\Delta T$ 20", "dT_30": "$\\Delta T$ 30",
         "peak_20": "Peak 20", "peak_30": "Peak 30"}
SCEN_MARK = {"AR6_Ch7": "o", "AR6_Ch6": "s", "AR5": "^"}
GAMMA_RAMP = {1.2: "#0000ff", 1.6: "#008000", 2.0: "#ff8c00", 3.0: "#ff0000"}
#: one marker per curvature, so gamma stays identifiable in grey-scale print
GAMMA_MARKER = {1.2: "o", 1.6: "s", 2.0: "^", 3.0: "D"}
#: figW8_2 a, b: label offsets (points) where the rule marks lie close together
#: label offset (points) and horizontal alignment of each rule marker; each label sits next to its own
#: marker, clear of the other markers and of the frontier curves
LABEL_OFFSET = {"a": {"single": (-5, -9, "right"), "peak_20": (18, -14, "left"), "peak_30": (6, -2, "left")},
                "b": {"peak_20": (6, -8, "left"), "peak_30": (6, 2, "left")}}
YLIM = {"a": (6.0, 14.0), "b": (0.0, 14.0)}


def save(fig, name):
    W.FIG.mkdir(exist_ok=True)
    fig.savefig(W.FIG / f"{name}.pdf")
    fig.savefig(W.FIG / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"  figure -> figures/{name}.pdf")


def grid(ax, axis="both"):
    ax.grid(True, axis=axis, color=COLOURS["grid"], lw=0.4, zorder=0)
    ax.set_axisbelow(True)


def fig_temperature():
    ser = pd.read_csv(W.OUT / "series.csv.gz")
    ser = ser[ser.scenario == "AR6_Ch7"]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 0.38 * DOUBLE), sharey=True)
    for ax, option, letter, title in zip(axes, ("dT", "peak"), "ab",
                                         ("Short-lived basket: end-of-horizon temperature",
                                          "Short-lived basket: peak deviation")):
        d = ser[ser.rule == "no_action"]
        ax.plot(d.t_yr, d.dT_net_mK, color=MUTED, lw=1.0, label="No action")
        for rule in ("irf", "single", f"{option}_20", f"{option}_30"):
            c, ls, _, lab = RULE_STYLE[rule]
            d = ser[ser.rule == rule]
            ax.plot(d.t_yr, d.dT_net_mK, color=c, ls=ls, lw=1.2, label=lab)
        ax.axhline(0.0, color=INK, lw=0.5)
        for x in (20.0, 30.0, W.TH_L):
            ax.axvline(x, color=MUTED, lw=0.6, ls=":")
        ax.set_xlim(0, 150)
        ax.set_xlabel("Year")
        grid(ax)
        ax.legend(loc="lower right", fontsize=5.4, handlelength=2.2)
        panel_label(ax, letter, dx=-0.12, dy=1.06)
    axes[0].set_ylabel("Net warming $\\Delta T_{\\rm net}$ (mK)")
    fig.tight_layout()
    save(fig, "figW8_1_temperature")


def fig_rules():
    r = pd.read_csv(W.OUT / "rules.csv")
    ef = pd.read_csv(W.OUT / "eps_frontier.csv")
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE, 0.72 * DOUBLE))
    main = r[r.scenario == "AR6_Ch7"].set_index("rule")
    for ax, col, letter, ylab in ((axes[0, 0], "peak_abs_mK", "a", "Peak $|\\Delta T_{\\rm net}|$, years 0–100 (mK)"),
                                  (axes[0, 1], "peak_abs_0_30_mK", "b", "Peak $|\\Delta T_{\\rm net}|$, years 0–30 (mK)")):
        for th, ls in ((20.0, "-"), (30.0, (0, (4, 2)))):
            f = ef[ef.th_s == th].sort_values("eps_mK")
            ax.plot(f.cost_bn_usd / 1e3, f[col], color=RULE_STYLE["peak_20"][0], ls=ls, lw=0.9, zorder=2)
        ax.scatter([0.0], [main.loc["no_action", col]], color=MUTED, marker="X", s=26, zorder=3)
        ax.annotate("No action", (0.0, main.loc["no_action", col]), textcoords="offset points", xytext=(5, 2),
                    fontsize=5.4, color=INK)
        for rule, (c, _, mk, _) in RULE_STYLE.items():
            x, y = main.loc[rule, "cost_bn_usd"] / 1e3, main.loc[rule, col]
            ax.scatter([x], [y], color=c, marker=mk, s=26, edgecolor="white", lw=0.6, zorder=4)
            dx, dy, ha = LABEL_OFFSET[letter].get(rule, (5, -2, "left"))
            # a label moved away from its marker (here Peak 20) gets a leader line
            far = abs(dx) > 12 or abs(dy) > 12
            ax.annotate(SHORT[rule], (x, y), textcoords="offset points", xytext=(dx, dy),
                        fontsize=5.4, color=INK, ha=ha, va="center" if far else "baseline",
                        arrowprops=dict(arrowstyle="-", lw=0.4, color=INK, shrinkA=1.0, shrinkB=2.5)
                        if far else None)
        ax.set_xlabel("Cost (trillion USD)")
        ax.set_ylabel(ylab)
        ax.set_xlim(-0.05, 1.45)
        ax.set_ylim(*YLIM[letter])
        grid(ax)
        panel_label(ax, letter, dx=-0.13, dy=1.06)
    rules = list(RULE_STYLE)
    base = r[r.rule == "single"].set_index("scenario")
    xs = np.arange(len(rules))
    for ax, col, letter, ylab in ((axes[1, 0], "peak_abs_mK", "c", "Peak deviation, years 0–100,\nrelative to single basket"),
                                  (axes[1, 1], "cost_bn_usd", "d", "Cost relative to single basket")):
        for j, sc in enumerate(W.SCENARIOS):
            for i, rule in enumerate(rules):
                v = float(r[(r.scenario == sc) & (r.rule == rule)][col].iloc[0]) / float(base.loc[sc, col])
                ax.scatter([xs[i] + (j - 1) * 0.18], [v], color=RULE_STYLE[rule][0], marker=SCEN_MARK[sc], s=18,
                           edgecolor="white", lw=0.5, zorder=3)
        ax.axhline(1.0, color=INK, lw=0.6)
        ax.set_xticks(xs)
        ax.set_xticklabels([SHORT[k] for k in rules], fontsize=5.8)
        ax.set_ylabel(ylab)
        grid(ax, "y")
        panel_label(ax, letter, dx=-0.13, dy=1.06)
    handles = [Line2D([], [], color=RULE_STYLE["peak_20"][0], lw=0.9, label="Peak option, tolerance varied, 20 yr"),
               Line2D([], [], color=RULE_STYLE["peak_20"][0], lw=0.9, ls=(0, (4, 2)), label="Peak option, tolerance varied, 30 yr")]
    handles += [Line2D([], [], color=MUTED, marker=SCEN_MARK[sc], ls="none", ms=4, label=W.SCENARIO_LABEL[sc])
                for sc in W.SCENARIOS]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01), fontsize=5.6)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "figW8_2_rules")


def fig_allocation():
    a = pd.read_csv(W.OUT / "allocation.csv")
    a = a[a.scenario == "AR6_Ch7"]
    bars, labels, groups = [], [], []
    x = 0.0
    for rule in RULE_STYLE:
        d = a[a.rule == rule]
        ks = sorted(d.basket_index.unique())
        for k in ks:
            dk = d[d.basket_index == k]
            gas = dk.gas.iloc[0]
            bars.append((x, {n: float(dk[dk.measure == n].u_Mt.sum()) / 1e3 for n in MEASURE_STYLE}))
            labels.append({"all": "All", "CH4": "CH$_4$", "N2O": "N$_2$O"}[gas])
            x += 0.9
        groups.append((x - 0.9 * len(ks) / 2 - 0.45, SHORT[rule]))
        x += 0.6
    fig, (ax, axm) = plt.subplots(1, 2, figsize=(DOUBLE, 0.38 * DOUBLE), gridspec_kw=dict(width_ratios=(3.2, 1.0)))
    stores = [n for n in MEASURE_STYLE if n != W.REMOVAL]
    for xb, vals in bars:
        bottom = 0.0
        for n in stores:
            if vals[n] > 0:
                ax.bar(xb, vals[n], bottom=bottom, width=0.75, color=MEASURE_STYLE[n][0], edgecolor="white", lw=0.5,
                       zorder=3)
                bottom += vals[n]
    ax.set_xticks([b[0] for b in bars])
    ax.set_xticklabels(labels, fontsize=5.8)
    for xg, lab in groups:
        ax.text(xg, -0.15, lab, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6.2, color=INK)
    ax.set_ylabel("Deployment (Gt CO$_2$ at peak storage)")
    grid(ax, "y")
    panel_label(ax, "a", dx=-0.08, dy=1.04)
    # methane removal (Mt CH4), credited to the methane basket only
    rules = list(RULE_STYLE)
    mr = [float(a[(a.rule == r) & (a.measure == W.REMOVAL)].u_Mt.sum()) for r in rules]
    cap = float(a[a.measure == W.REMOVAL].cap_Mt.iloc[0])
    xs = np.arange(len(rules))
    axm.bar(xs, mr, width=0.7, color=MEASURE_STYLE[W.REMOVAL][0], edgecolor="white", lw=0.5, zorder=3)
    axm.axhline(cap, color=INK, lw=0.6, ls=(0, (4, 2)))
    axm.annotate("Capacity", (len(rules) - 0.6, cap), textcoords="offset points", xytext=(0, 2), ha="right",
                 fontsize=5.4, color=INK)
    axm.set_xticks(xs)
    axm.set_xticklabels([SHORT[r] for r in rules], rotation=60, ha="right", fontsize=5.6)
    axm.set_ylabel("Methane removal (Mt CH$_4$)")
    axm.set_ylim(0, cap * 1.15)
    grid(axm, "y")
    panel_label(axm, "b", dx=-0.38, dy=1.04)
    handles = [Patch(color=MEASURE_STYLE[n][0], label=MEASURE_STYLE[n][1]) for n in stores]
    ax.legend(handles=handles, loc="upper right", fontsize=5.6, frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "figW8_3_allocation")


def fig_h5():
    h = pd.read_csv(W.OUT / "h5.csv")
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE, 0.72 * DOUBLE))
    tb = h[(h.family == "two_basket") & (h.caps == "capped")]
    for ax, tag, letter, title in ((axes[0, 0], "short_first", "a", "CH$_4$ basket solved first"),
                                   (axes[0, 1], "long_first", "b", "N$_2$O basket solved first")):
        top = 0.0
        for rule in W.TWO_BASKET_RULES:
            c, ls, mk, lab = RULE_STYLE[rule]
            d = tb[tb.rule == rule].sort_values("gamma")
            ok = d[f"{tag}_feasible"] == True  # noqa: E712
            if ok.any():
                ax.plot(d.gamma[ok], 100 * d[f"{tag}_margin"][ok], color=c, ls=ls, marker=mk, ms=3.5, lw=1.0, label=lab)
                top = max(top, float(100 * d[f"{tag}_margin"][ok].max()))
        nf = tb[tb[f"{tag}_feasible"] == False]  # noqa: E712
        if len(nf):
            names = sorted({SHORT[r] for r in nf.rule})
            ax.text(0.97, 0.05, "Not attainable within capacity: " + ", ".join(names), transform=ax.transAxes,
                    fontsize=5.4, color=INK, va="bottom", ha="right")
        ax.set_xticks(W.GAMMAS)
        ax.set_xlabel("Cost curvature $\\gamma$")
        ax.set_ylabel("Sequential cost above joint (%)")
        ax.set_ylim(0, max(top * 1.25, 1.0))
        grid(ax)
        ax.legend(loc="upper center", fontsize=5.2)
        panel_label(ax, letter, dx=-0.13, dy=1.06)
    pg = h[(h.family == "per_gas") & (h.caps == "uncapped") & (h.joint_feasible == True)]  # noqa: E712
    pg = pg[pg.rule.str.split("/").str[0] != pg.rule.str.split("/").str[1]]
    for ax, tag, letter, title in ((axes[1, 0], "short_first", "c", "CH$_4$ basket solved first"),
                                   (axes[1, 1], "long_first", "d", "N$_2$O basket solved first")):
        for g, c in GAMMA_RAMP.items():
            d = pg[pg.gamma == g]
            both = d.n_one_basket_only == 0
            ax.scatter(d.dispersion_ln_sd[both], 100 * d[f"{tag}_margin"][both], color=c, s=10, edgecolor="white",
                       lw=0.4, zorder=3, marker=GAMMA_MARKER[g])
            ax.scatter(d.dispersion_ln_sd[~both], 100 * d[f"{tag}_margin"][~both], facecolor="none", edgecolor=c,
                       s=12, lw=0.7, zorder=3, marker=GAMMA_MARKER[g])
        ax.set_xlabel("Dispersion of relative credit, s.d. of ln($b_{i,1}/b_{i,2}$)")
        ax.set_ylabel("Sequential cost above joint (%)")
        ax.set_ylim(bottom=0)
        grid(ax)
        panel_label(ax, letter, dx=-0.13, dy=1.06)
    # one legend for c and d, below the panels, so that no point is covered
    handles = [Line2D([], [], color=c, marker=GAMMA_MARKER[g], ls="none", ms=3.5, label=f"$\\gamma$ = {g:g}")
               for g, c in GAMMA_RAMP.items()]
    handles.append(Line2D([], [], color=MUTED, marker="o", mfc="none", ls="none", ms=3.5,
                          label="Some measures credited in one basket only"))
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.005), fontsize=5.6)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "figW8_4_h5")


def main() -> int:
    configure()
    fig_temperature()
    fig_rules()
    fig_allocation()
    fig_h5()
    print("figures done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
