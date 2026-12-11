"""Shared set-up of WP8: multi-basket allocation and the two-basket rule.

Agricultural case of the upstream cipo model (rpwork.models.agriculture_case: pathway, measures,
unit costs, caps, power cost gamma = 1.6; methane removal on CH4_gas), AR6M with non-fossil
methane. All measures deployed at t = 0 (option A). Costs always on totals.

Baskets (eq. 28): a basket holds one gas ("CH4", "N2O") or the whole pathway ("all") to
  kind "metric": sum_i u_ik b_{i,m}(TH) >= B^(k)_{E,m}(TH)                     (eq. 28 rows)
  kind "band":   |dT_k(t) + sum_i u_ik r_i(t)| <= eps on a 0.25-yr grid on [0, TH]
                 ("peak-deviation constraint", target 0 as the upstream peak objective; grid and target
                 as WP9, rpwork.solvers.path_rows)
Methane removal is admissible only in a basket that contains methane.

Policy rules:
  two-basket : CH4 held to dT(T_H,S) or to the band on [0, T_H,S], T_H,S in {20, 30} yr; N2O held
               to CT(T_H,L), T_H,L = 100 yr (no T_H,L is prescribed)
  single     : the pathway converted to CO2-e with GWP100 (AR6 WGI Table 7.15: non-fossil CH4
               27.0, N2O 273; rpwork.crediting.GWP100["AR6"]) and held to CT(100) as a CO2
               emission; stores earn their IRF CT credit; methane removal earns GWP100 x mass,
               with the gas-only AR6 value 27.9 (Table 7.SM.7, as WP4), times iAGTP_CO2(100)
  irf        : CT(100) neutrality of the whole pathway (= WP6 optimum)
Every portfolio is then evaluated in the IRF model over [0, T_H,L]: cost, CT coverage of the
whole pathway, residual warming int dT_net^2 dt (exact, rpwork.fastint), peak |dT_net|, maximum
overshoot max(dT_net, 0) (as WP9), all against dT_target = 0.

Peak option tolerance: no published value exists. eps is set from the
least attainable band on [0, T_H,S] (LP, the upstream peak objective) plus 2 % of the range up to the
no-action peak of the basket, the margin used in WP9 (path.py MARGIN); the whole eps range is
reported as a frontier ("cost vs constraint").
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linprog

from cipo.climate import AR5_THERMAL, AR6_CH6_THERMAL
from cipo.pathways import EmissionPathway
from rpwork import crediting as Cr
from rpwork import fastint as F
from rpwork import metrics as Mt
from rpwork import models as M
from rpwork import solvers as S
from rpwork.climate import AR6M

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
FIG = HERE / "figures"

GASES = ("CH4", "N2O")
METRICS = Mt.METRICS
TH_L = 100.0                                  # long-lived basket and evaluation window
TH_S = (20.0, 30.0)                           # T_H,S between 20 and 30 yr
HORIZONS = (20.0, 30.0, 50.0, 75.0, 100.0, 120.0, 150.0)   # per-gas metric baskets, as WP5/WP6
GAMMA0 = 1.6
GAMMAS = (1.2, 1.6, 2.0, 3.0)
#: thermal responses of the upstream structural test (validation.py tier 4)
SCENARIOS = ("AR6_Ch7", "AR6_Ch6", "AR5")
SCENARIO_LABEL = {"AR6_Ch7": "AR6 Ch. 7 (ECS 3.0 K)", "AR6_Ch6": "AR6 Ch. 6 (ECS 3.5 K)",
                  "AR5": "AR5 (Boucher and Reddy 2008)"}
GWP_SET = "AR6"
GRID_STEP = 0.25                              # yr, band grid (as rpwork.dynamic_metric)
EVAL_N = 2001                                 # peak grid on [0, TH_L] (cipo peak_deviation)
PEAK_MARGIN = 0.02                            # as WP9 path.py
N_EPS = 10                                    # eps frontier points (as WP9 N_PATH)
REMOVAL = "methane_removal"
FEAS_START_T = 1.2


@dataclass(frozen=True)
class Basket:
    gas: str                     # "CH4", "N2O" or "all"
    kind: str                    # "metric" | "band" | "co2e"
    horizon: float
    metric: Optional[str] = None
    eps: Optional[float] = None  # band half-width, K

    @property
    def label(self) -> str:
        if self.kind == "band":
            return f"{self.gas}:peak{self.horizon:g}"
        if self.kind == "co2e":
            return f"{self.gas}:GWP100-CT{self.horizon:g}"
        return f"{self.gas}:{self.metric}{self.horizon:g}"

    def with_eps(self, eps: float) -> "Basket":
        return Basket(self.gas, self.kind, self.horizon, self.metric, float(eps))


def thermal_of(scenario: str):
    return {"AR6_Ch7": None, "AR6_Ch6": AR6_CH6_THERMAL, "AR5": AR5_THERMAL}[scenario]


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=float), encoding="utf-8")


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
def is_removal(iv) -> bool:
    return iv.name == REMOVAL


class Case:
    """Model, measures, credits, targets and solvers for one (scenario, gamma, caps)."""

    def __init__(self, scenario: str = "AR6_Ch7", gamma: float = GAMMA0, capped: bool = True,
                 drop: Sequence[str] = ()):
        th = thermal_of(scenario)
        cm = AR6M() if th is None else AR6M().replace(thermal=th)
        base = M.agriculture_case(model=cm)
        ms = base.measures
        if gamma != GAMMA0:
            ms = M.with_cost_curvature(ms, gamma)
        if not capped:
            ms = M.without_caps(ms)
        ms = [m for m in ms if m.name not in drop]
        self.scenario, self.gamma, self.capped = scenario, float(gamma), bool(capped)
        self.cm, self.pathway, self.measures = cm, base.pathway, ms
        self.names = [m.name for m in ms]
        self.N = len(ms)
        self.caps = S.caps_of(ms)
        self.sub = {"all": self.pathway, "CH4": M.species_pathway(self.pathway, ["CH4"]),
                    "N2O": M.species_pathway(self.pathway, ["N2O"])}
        self.co2e = EmissionPathway({"CO2": Cr.co2e_rate(self.pathway, GWP_SET)},
                                    f"{self.pathway.name} [GWP100 {GWP_SET} CO2-e]")
        self.responses = [iv.response_signal(cm) for iv in ms]
        self.dte = self.pathway.response(cm)
        self._b: Dict[tuple, np.ndarray] = {}
        self._B: Dict[tuple, float] = {}
        self._grid: Dict[tuple, tuple] = {}
        self.t_eval = np.linspace(0.0, TH_L, EVAL_N)
        self.R_eval = np.column_stack([r.eval(self.t_eval) for r in self.responses])
        self.dte_eval = self.dte.eval(self.t_eval)
        self._Q: Optional[F.Quadratic] = None

    # --------------------------------------------------------------- pieces
    @property
    def Q(self) -> F.Quadratic:
        """Residual warming over [0, TH_L], exact quadratic form in the totals."""
        if self._Q is None:
            self._Q = F.Quadratic(self.dte, self.responses, TH_L)
        return self._Q

    def credit(self, metric: str, h: float) -> np.ndarray:
        key = (metric, float(h))
        if key not in self._b:
            self._b[key] = np.array([Mt.credit(self.cm, iv, metric, float(h)) for iv in self.measures])
        return self._b[key]

    def target(self, gas: str, metric: str, h: float) -> float:
        key = (gas, metric, float(h))
        if key not in self._B:
            self._B[key] = Mt.target(self.cm, self.sub[gas], metric, float(h))
        return self._B[key]

    def co2e_credit(self, h: float) -> np.ndarray:
        """Single-basket credits: IRF CT credit of the stores; methane removal GWP100 x mass."""
        psi = Mt.co2_pulse_effect(self.cm, "CT", h)
        b = self.credit("CT", h).copy()
        for i, iv in enumerate(self.measures):
            if is_removal(iv):
                b[i] = Cr.credit(iv, "lashof", GWP_SET) * psi    # rule argument unused for removal
        return b

    def co2e_target(self, h: float) -> float:
        key = ("co2e", "CT", float(h))
        if key not in self._B:
            self._B[key] = Mt.target(self.cm, self.co2e, "CT", float(h))
        return self._B[key]

    def band_grid(self, gas: str, h: float):
        key = (gas, float(h))
        if key not in self._grid:
            t = np.arange(0.0, float(h) + 1e-9, GRID_STEP)
            R = np.column_stack([r.eval(t) for r in self.responses])
            self._grid[key] = (t, R, self.sub[gas].response(self.cm).eval(t))
        return self._grid[key]

    def admissible(self, bk: Basket) -> np.ndarray:
        """Methane removal only in a basket holding methane."""
        return np.array([(not is_removal(iv)) or bk.gas in ("CH4", "all") for iv in self.measures])

    def basket_rows(self, bk: Basket) -> Tuple[np.ndarray, np.ndarray]:
        """Rows A u_k >= c on the basket's own deployment u_k (N,)."""
        adm = self.admissible(bk)
        if bk.kind == "metric":
            A, c = self.credit(bk.metric, bk.horizon)[None, :], np.array([self.target(bk.gas, bk.metric, bk.horizon)])
        elif bk.kind == "co2e":
            A, c = self.co2e_credit(bk.horizon)[None, :], np.array([self.co2e_target(bk.horizon)])
        elif bk.kind == "band":
            if bk.eps is None:
                raise ValueError(f"{bk.label}: band without eps")
            _, R, base = self.band_grid(bk.gas, bk.horizon)
            A, c = S.path_rows(base, R, band=bk.eps)
        else:
            raise ValueError(bk.kind)
        return np.where(adm[None, :], A, 0.0), c

    def basket_value(self, bk: Basket, u) -> float:
        """E_k = credit / target of the basket (metric kinds)."""
        A, c = self.basket_rows(bk)
        return float(A[0] @ np.asarray(u, float)) / float(c[0])

    # --------------------------------------------------------------- joint problem
    def rows(self, baskets: Sequence[Basket]):
        N, K = self.N, len(baskets)
        blocks, cs, tags = [], [], []
        for k, bk in enumerate(baskets):
            Ak, ck = self.basket_rows(bk)
            A = np.zeros((Ak.shape[0], N * K))
            A[:, np.arange(N) * K + k] = Ak
            blocks.append(A)
            cs.append(ck)
            tags += [k] * len(ck)
        G = np.kron(np.eye(N), np.ones((1, K)))
        fin = np.isfinite(self.caps)
        if np.any(fin):
            blocks.append(-G[fin])
            cs.append(-self.caps[fin])
            tags += [-1] * int(fin.sum())
        up = np.array([np.inf if self.admissible(bk)[i] else 0.0 for i in range(N) for bk in baskets])
        return np.vstack(blocks), np.concatenate(cs), G, up, np.array(tags)

    def solve_joint(self, baskets: Sequence[Basket]) -> Optional[S.Solution]:
        """eq. 28 with K = len(baskets); None if no allocation meets every basket."""
        A, c, G, up, tags = self.rows(baskets)
        t, v0 = feasible_start(A, c, None, up)
        if t < 1.0 - 1e-9:
            return None
        sol = solve_convex(self.measures, A, c, G=G, upper=up, v0=v0)
        sol.extra["u"] = sol.v.reshape(self.N, len(baskets))
        sol.extra["tags"] = tags
        sol.extra["start"] = v0
        return sol

    def coverage(self, baskets: Sequence[Basket]) -> float:
        """Largest common fraction t of every (metric-kind) basket target attainable within caps."""
        if any(bk.kind == "band" for bk in baskets):
            raise ValueError("coverage is defined for metric baskets only")
        A, c, G, up, _ = self.rows(baskets)
        t, _ = feasible_start(A, c, None, up, t_max=1e3)
        return float(t)

    def min_eps(self, baskets: Sequence[Basket], k: int) -> float:
        """Least attainable band half-width of basket k given the other baskets and caps (LP)."""
        bk = baskets[k]
        trial = [b if j != k else b.with_eps(0.0) for j, b in enumerate(baskets)]
        A, c, G, up, tags = self.rows(trial)
        band = tags == k
        # rows of the band: -R u >= base - eps  and  R u >= -eps - base ; eps enters with +1
        z_col = np.where(band, 1.0, 0.0)
        _, _, base = self.band_grid(bk.gas, bk.horizon)
        return lp_min_z(A, c, z_col, up, z_scale=float(np.max(np.abs(base))))

    def eps_free(self, bk: Basket) -> float:
        """No-action peak |dT| of the basket gas on [0, TH_S] (the band stops binding there)."""
        _, _, base = self.band_grid(bk.gas, bk.horizon)
        return float(np.max(np.abs(base)))

    def eps_rule(self, baskets: Sequence[Basket], k: int) -> Tuple[float, float, float]:
        lo, hi = self.min_eps(baskets, k), self.eps_free(baskets[k])
        return lo + PEAK_MARGIN * (hi - lo), lo, hi

    # --------------------------------------------------------------- sequential
    def solve_sequential(self, baskets: Sequence[Basket], order: Sequence[int]) -> dict:
        """Baskets solved one after another; each later basket only adds deployment within the
        capacity left. Cost is charged on totals, so a later basket
        minimises the cost increment C(alpha_prev + w) - C(alpha_prev)."""
        alpha = np.zeros(self.N)
        for step, k in enumerate(order):
            bk = baskets[k]
            Ak, ck = self.basket_rows(bk)
            adm = self.admissible(bk)
            lower = alpha.copy()
            upper = np.where(adm, self.caps, alpha)
            c = ck + Ak @ alpha
            t, v0 = feasible_start(Ak, c, lower, upper)
            if t < 1.0 - 1e-9:
                cov = float("nan")
                if bk.kind != "band":
                    room = np.where(adm, np.maximum(self.caps - alpha, 0.0), 0.0)
                    cov = float(np.maximum(Ak[0], 0.0) @ room) / float(ck[0])
                return dict(feasible=False, failed_step=step, failed_basket=bk.label,
                            coverage_failed=cov, alpha=alpha, cost=float("inf"))
            sol = solve_convex(self.measures, Ak, c, lower=lower, upper=upper, v0=v0)
            alpha = sol.alpha
        return dict(feasible=True, alpha=alpha, cost=S.total_cost(self.measures, alpha))

    # --------------------------------------------------------------- evaluation
    def cost(self, alpha) -> float:
        return S.total_cost(self.measures, np.asarray(alpha, float))

    def net_eval(self, alpha) -> np.ndarray:
        return self.dte_eval + self.R_eval @ np.asarray(alpha, float)

    def evaluate(self, alpha) -> dict:
        """IRF evaluation of a portfolio (totals) over [0, TH_L], target dT = 0."""
        alpha = np.asarray(alpha, float)
        net = self.net_eval(alpha)
        W = self.Q(alpha)
        t = self.t_eval
        out = dict(cost_bn_usd=self.cost(alpha) / 1e9,
                   E_CT100_all=float(self.credit("CT", TH_L) @ alpha) / self.target("all", "CT", TH_L),
                   residual_warming_K2yr=W, residual_warming_share=W / self.Q.c0,
                   peak_abs_mK=1e3 * float(np.max(np.abs(net))),
                   max_overshoot_mK=1e3 * float(max(np.max(net), 0.0)),
                   max_undershoot_mK=1e3 * float(max(-np.min(net), 0.0)),
                   dT_net_TH_mK=1e3 * float(net[-1]))
        for h in TH_S:
            out[f"peak_abs_0_{h:g}_mK"] = 1e3 * float(np.max(np.abs(net[t <= h + 1e-9])))
        return out

    def no_action(self) -> dict:
        return self.evaluate(np.zeros(self.N))


@lru_cache(maxsize=None)
def case(scenario: str = "AR6_Ch7", gamma: float = GAMMA0, capped: bool = True,
         drop: Tuple[str, ...] = ()) -> Case:
    return Case(scenario, gamma, capped, drop)


# ------------------------------------------------------------------ rules
def two_basket(short_kind: str, th_s: float) -> List[Basket]:
    """CH4 to dT(T_H,S) or to the band on [0, T_H,S]; N2O to CT(T_H,L)."""
    if short_kind == "dT":
        s = Basket("CH4", "metric", th_s, "dT")
    elif short_kind == "peak":
        s = Basket("CH4", "band", th_s)
    else:
        raise ValueError(short_kind)
    return [s, Basket("N2O", "metric", TH_L, "CT")]


def single_basket() -> List[Basket]:
    return [Basket("all", "co2e", TH_L)]


def irf() -> List[Basket]:
    return [Basket("all", "metric", TH_L, "CT")]


def per_gas(m_ch4: str, m_n2o: str, h: float) -> List[Basket]:
    return [Basket("CH4", "metric", h, m_ch4), Basket("N2O", "metric", h, m_n2o)]


def rule_baskets(C: Case, rule: str) -> List[Basket]:
    """Baskets of a named rule; the peak option gets its tolerance from C (eps_rule)."""
    if rule == "single":
        return single_basket()
    if rule == "irf":
        return irf()
    kind, th = rule.split("_")          # e.g. "dT_20", "peak_30"
    bks = two_basket(kind, float(th))
    if kind == "peak":
        eps, _, _ = C.eps_rule(bks, 0)
        bks = [bks[0].with_eps(eps), bks[1]]
    return bks


RULES = ("irf", "single", "dT_20", "dT_30", "peak_20", "peak_30")
TWO_BASKET_RULES = ("dT_20", "dT_30", "peak_20", "peak_30")


def relative_credit_dispersion(C: Case, baskets: Sequence[Basket]) -> Tuple[float, int]:
    """dispersion of b_{i,k1}/b_{i,k2}: standard deviation of ln(b_i1/b_i2) over measures
    admissible in both baskets with positive credit in both; also the number of measures
    excluded because one of their credits is <= 0 (usable in one basket only)."""
    if len(baskets) != 2 or any(b.kind == "band" for b in baskets):
        return float("nan"), 0
    A1, _ = C.basket_rows(baskets[0])
    A2, _ = C.basket_rows(baskets[1])
    both = C.admissible(baskets[0]) & C.admissible(baskets[1])
    ok = both & (A1[0] > 0) & (A2[0] > 0)
    excluded = int(np.sum(both & ~ok))
    if ok.sum() < 2:
        return float("nan"), excluded
    return float(np.std(np.log(A1[0][ok] / A2[0][ok]))), excluded


def closed_form(measures, b, B, caps) -> np.ndarray:
    """Least-cost totals for one constraint b.alpha >= B and a common power cost (the upstream
    closed form, bisection on the multiplier; measures with b <= 0 get zero; as WP6 optima.py)."""
    cms = [m.cost_model for m in measures]
    gam = {c.gamma for c in cms}
    if len(gam) != 1:
        raise ValueError("closed form needs a common gamma")
    expo = 1.0 / (gam.pop() - 1.0)
    u = np.array([c.unit_cost for c in cms])
    ref = np.array([c.reference_scale for c in cms])
    bp = np.maximum(b, 0.0)

    def alpha_of(lam):
        return np.minimum(ref * np.power(lam * bp / u, expo), caps)

    lo, hi = 0.0, 1.0
    while alpha_of(hi) @ b < B:
        hi *= 2.0
        if hi > 1e300:
            raise ValueError("closed form: target not attainable")
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if alpha_of(mid) @ b < B else (lo, mid)
    return alpha_of(hi)


# ------------------------------------------------------------------ convex solver
def solve_convex(measures, A, c, *, G=None, lower=None, upper=None, v0=None) -> S.Solution:
    """min sum_i C_i((G v)_i) s.t. A v >= c, bounds; rpwork.solvers scaling, constraint and KKT
    checks (S._Scaled, S._finish), with two changes needed for gamma = 1.2 and 3.0:
      * the cost is scaled by its value at the feasible start v0, not at full capacity (at
        gamma = 3 the full-capacity cost is orders of magnitude above the optimum and SLSQP
        stops on its tolerance before the KKT conditions hold);
      * the trust-constr fallback gets the exact Hessian G' diag(C'') G of the separable power
        cost, and its iterate is clipped to the bounds before evaluation;
      * a result is accepted when it passes the residual and KKT checks, whatever the
        optimiser's status message.
    Kept in WP8 so that rpwork.solvers, used by WP4-WP9, is unchanged."""
    from scipy.optimize import Bounds, LinearConstraint, minimize
    N = len(measures)
    G = np.eye(N) if G is None else np.asarray(G, float)
    A, c = np.atleast_2d(np.asarray(A, float)), np.atleast_1d(np.asarray(c, float))
    if v0 is None:
        t, v0 = feasible_start(A, c, lower, upper)
        if t < 1.0 - 1e-9:
            raise S.SolverError("infeasible")
    c0 = S.total_cost(measures, G @ v0)
    P = S._Scaled(measures, G, A, c, lower, upper, cost_ref=c0 if c0 > 0 else None)
    lb, ub = P.bounds().lb, P.bounds().ub
    x0 = np.clip(v0 / P.s, lb, ub)
    cons = [LinearConstraint(P.An, P.cn, np.inf)]

    def hess(x):
        alpha = np.maximum(P.alpha(x), 1e-12 * np.maximum(P.G @ P.s, 1.0))
        d = np.array([_power_second(m.cost_model, a) for m, a in zip(P.measures, alpha)])
        Gs = P.G * P.s[None, :]
        return Gs.T @ (d[:, None] * Gs) / P.cost_ref

    best = None
    for method in ("SLSQP", "trust-constr"):
        if method == "SLSQP":
            res = minimize(P.f, x0, jac=P.g, bounds=P.bounds(), constraints=cons, method="SLSQP",
                           options={"maxiter": 5000, "ftol": 1e-15})
        else:
            start = x0 if best is None else np.clip(best.v / P.s, lb, ub)
            res = minimize(P.f, start, jac=P.g, hess=hess, bounds=P.bounds(), constraints=cons,
                           method="trust-constr", options={"maxiter": 20000, "gtol": 1e-12, "xtol": 1e-14})
        # acceptance rests on the constraint-residual and KKT checks of S._finish
        # (solver checks), not on the optimiser's status: SLSQP can stop on "positive directional
        # derivative for linesearch" at a point that already meets them
        out = S._finish(P, np.clip(res.x, lb, ub), True, f"{method}: {res.message}", None, False)
        if out.success:
            return out
        if best is None or out.kkt["stationarity"] < best.kkt["stationarity"]:
            best = out
    raise S.SolverError(best.message)


def _power_second(cm, a: float) -> float:
    x = a / cm.reference_scale
    return float(cm.unit_cost * (cm.gamma - 1.0) * x ** (cm.gamma - 2.0) / cm.reference_scale)


# ------------------------------------------------------------------ LP helpers
def _normalise(A, c, sref):
    As = A * sref
    row = np.maximum(np.abs(c), np.max(np.abs(As), axis=1))
    row[row == 0] = 1.0
    return As / row[:, None], c / row


def _sref(A, c, upper):
    pos = (c > 0) & np.any(A > 0, axis=1)
    ref = float(np.max(c[pos] / np.max(A[pos], axis=1))) if np.any(pos) else 1.0
    up = np.full(A.shape[1], np.inf) if upper is None else np.asarray(upper, float)
    return np.where(np.isfinite(up) & (up > 0), up, ref)


def feasible_start(A, c, lower, upper, t_max: float = FEAS_START_T):
    """max t s.t. A v >= t c on rows with c > 0, A v >= c on the others, bounds (row-normalised
    LP, as rpwork.dynamic_metric.feasible_start). Returns (t, v); t < 1 means infeasible."""
    A, c = np.asarray(A, float), np.asarray(c, float)
    V = A.shape[1]
    lo = np.zeros(V) if lower is None else np.asarray(lower, float)
    up = np.full(V, np.inf) if upper is None else np.asarray(upper, float)
    s = _sref(A, c, up)
    An, cn = _normalise(A, c, s)
    pos = cn > 0
    A_ub = np.hstack([-An, np.where(pos, cn, 0.0)[:, None]])
    b_ub = np.where(pos, 0.0, -cn)
    bounds = [(l / si, None if not np.isfinite(u) else u / si) for l, u, si in zip(lo, up, s)] + [(0.0, t_max)]
    res = linprog(np.r_[np.zeros(V), -1.0], A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        return 0.0, lo.copy()
    return float(res.x[-1]), res.x[:-1] * s


def lp_min_z(A, c, z_col, upper, z_scale: float) -> float:
    """min z s.t. A v + z_col z >= c, 0 <= v <= upper, z >= 0 (row-normalised LP)."""
    A, c = np.asarray(A, float), np.asarray(c, float)
    V = A.shape[1]
    s = _sref(A, c, upper)
    Az = np.hstack([A * s, (z_col * z_scale)[:, None]])
    row = np.maximum(np.abs(c), np.max(np.abs(Az), axis=1))
    row[row == 0] = 1.0
    An, cn = Az / row[:, None], c / row
    up = np.asarray(upper, float)
    bounds = [(0.0, None if not np.isfinite(u) else u / si) for u, si in zip(up, s)] + [(0.0, None)]
    res = linprog(np.r_[np.zeros(V), 1.0], A_ub=-An, b_ub=-cn, bounds=bounds, method="highs")
    if not res.success:
        raise S.SolverError(f"lp_min_z: {res.message}")
    return float(res.x[-1] * z_scale)
