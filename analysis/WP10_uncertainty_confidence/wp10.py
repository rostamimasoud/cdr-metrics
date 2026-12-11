"""Shared set-up of WP10: uncertainty, confidence ceilings (eq. 38).
The capacity-investment problem (eq. 39) is not solved: no capacity costs per cumulative
capacity are available in the literature.

Case: the agricultural case (rpwork.models.agriculture_case), AR6M non-fossil methane, all
measures at t = 0 (option A), caps fixed.

Parameters:
  * the seven of the upstream fig4_uncertainty.SPECS (rpwork.perturb.FIG4_PARAMS), uniform;
  * unit costs of soil carbon, biochar, afforestation and BECCS, uniform within IPCC AR6 WGIII
    Table 12.6 (rpwork.perturb.cost_params).
Costs do not enter the credits b or the targets B_E, so the moments of eq. 38 depend on the seven
climate and durability parameters only, and are drawn exactly as in the upstream cipo model (cipo.uncertainty.
cooling_moments: n = 256, seed 31), which makes the CT 100-yr ceiling comparable with the WP01
baseline. Seeds and sizes as the upstream fig4: Monte Carlo 512 draws, seed 11; Sobol seed 23, n_base 128 (and 320
for the convergence check).

Eq. 38: mu_m' alpha - kappa(eta) sqrt(alpha' Sigma_m alpha + sigma_E,m^2) >= B_E,m
with the mean target on the right (the upstream robust constraint uses the draw mean, cipo fig4 mean_w), kappa =
sqrt(eta / (1 - eta)) (Cantelli), no Cov(b, B_E) term. Reference for the premium: neutrality in
expectation, kappa = 0 (as in the WP01 baseline).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import Bounds, NonlinearConstraint, minimize, nnls

from rpwork import metrics as Mt
from rpwork import models as M
from rpwork import perturb as P
from rpwork import solvers as S

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
FIG = HERE / "figures"
HORIZONS = (20.0, 30.0, 50.0, 75.0, 100.0, 120.0, 150.0)
METRICS = Mt.METRICS
N_MC, SEED_MC = 512, 11
N_MOM, SEED_MOM = 256, 31
SEED_SOBOL, N_SOBOL = 23, (128, 320)
SOBOL_TH = (50.0, 100.0)            # the baseline uses 100 yr; 50 yr is where all metrics attain
CONFIDENCES = (0.50, 0.55, 0.60, 0.625, 0.65, 0.675)   # upstream fig4_uncertainty.CONFIDENCES
#: simultaneous compliance with caps is solved at 20 and 50 yr only
JOINT_CAPPED_TH = (20.0, 50.0)

CASE = M.agriculture_case()
NAMES = [m.name for m in CASE.measures]
CLIMATE_PARAMS = list(P.FIG4_PARAMS)
COST_PARAMS = P.cost_params(M.UNIT_COSTS)
PARAMS = CLIMATE_PARAMS + COST_PARAMS


def measures(capped: bool = True):
    return CASE.measures if capped else M.without_caps(CASE.measures)


def evaluate(values, params=PARAMS):
    """One draw: perturbed measures, credits b[(m, h)] (N,), targets B[(m, h)]."""
    cm, ms = P.apply(CASE.model, CASE.measures, params, values)
    b = {(m, h): np.array([Mt.credit(cm, iv, m, h) for iv in ms]) for m in METRICS for h in HORIZONS}
    B = {(m, h): float(Mt.target(cm, CASE.pathway, m, h)) for m in METRICS for h in HORIZONS}
    return ms, b, B


def coverage(b, B, caps) -> float:
    return float(np.maximum(b, 0.0) @ caps) / B if np.all(np.isfinite(caps)) else float("inf")


def closed_form(ms, b, B, caps) -> Optional[np.ndarray]:
    """Least-cost alpha for one constraint, common power cost (closed form); None if
    unattainable within caps. Measures with b <= 0 get zero; a zero unit cost (AR6 lower bound 0)
    puts the measure at its cap."""
    if coverage(b, B, caps) < 1.0:
        return None
    cms = [m.cost_model for m in ms]
    expo = 1.0 / (cms[0].gamma - 1.0)
    u = np.array([c.unit_cost for c in cms])
    ref = np.array([c.reference_scale for c in cms])
    bp = np.maximum(b, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        def f(lam):
            x = np.where(bp > 0, ref * np.power(lam * bp / np.where(u > 0, u, np.nan), expo), 0.0)
            x = np.where((bp > 0) & (u <= 0), np.inf, x)
            return np.minimum(np.nan_to_num(x, nan=np.inf), caps)
        lo, hi = 0.0, 1.0
        while f(hi) @ b < B:
            hi *= 2.0
            if hi > 1e300:
                return None
        for _ in range(300):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if f(mid) @ b < B else (lo, mid)
        return f(hi)


def kappa(eta: float) -> float:
    return float(np.sqrt(eta / (1.0 - eta)))


def eta_of(k: float) -> float:
    return float(k * k / (1.0 + k * k))


# ------------------------------------------------------------------ eq. 38
class Robust:
    """min sum_i C_i(alpha_i) s.t. for every row m: mu_m' a - k sqrt(a' S_m a + v_m) >= B_m,
    0 <= a <= caps. Variables scaled by a reference deployment, each row by its target."""

    def __init__(self, ms, rows: Sequence[Tuple[np.ndarray, np.ndarray, float, float]], caps):
        self.ms, self.caps = list(ms), np.asarray(caps, float)
        self.rows = [(np.asarray(mu, float), np.asarray(Sg, float), float(B), float(v)) for mu, Sg, B, v in rows]
        ref = max(B / max(float(np.max(mu)), 1e-300) for mu, _, B, _ in self.rows)
        self.s = np.where(np.isfinite(self.caps), self.caps, ref)
        self.N = len(self.ms)

    def margins(self, x, k):
        a = x * self.s
        out = []
        for mu, Sg, B, v in self.rows:
            out.append((mu @ a - k * np.sqrt(max(a @ Sg @ a + v, 0.0)) - B) / B)
        return np.array(out)

    def jac(self, x, k):
        a = x * self.s
        J = []
        for mu, Sg, B, v in self.rows:
            sd = np.sqrt(max(a @ Sg @ a + v, 1e-300))
            J.append((mu - k * (Sg @ a) / sd) * self.s / B)
        return np.array(J)

    def bounds(self):
        ub = np.where(np.isfinite(self.caps), self.caps / self.s, np.inf)
        return Bounds(np.zeros(self.N), ub)

    def max_margin(self, k) -> Tuple[float, np.ndarray]:
        """max_x min_m margin_m(x) within the box (concave): > 0 means the guarantee at k exists.
        Only meaningful with caps (without caps it grows without bound below kappa_max)."""
        def f(y):
            return -y[-1]

        def g(y):
            return self.margins(y[:-1], k) - y[-1]

        def gj(y):
            return np.hstack([self.jac(y[:-1], k), -np.ones((len(self.rows), 1))])
        bd = self.bounds()
        lb, ub = np.r_[bd.lb, -np.inf], np.r_[np.where(np.isfinite(bd.ub), bd.ub, 1e6), np.inf]
        best = (-np.inf, None)
        for x0 in (np.minimum(ub[:-1], 1.0), np.minimum(ub[:-1], 0.5)):
            y0 = np.r_[x0, float(np.min(self.margins(x0, k)))]
            res = minimize(f, y0, jac=lambda y: np.r_[np.zeros(self.N), -1.0], bounds=Bounds(lb, ub),
                           constraints=[NonlinearConstraint(g, 0.0, np.inf, jac=gj)], method="SLSQP",
                           options={"maxiter": 2000, "ftol": 1e-14})
            val = float(np.min(self.margins(res.x[:-1], k)))
            if val > best[0]:
                best = (val, res.x[:-1] * self.s)
        return best

    def min_cost(self, k: float, x0=None) -> Dict[str, object]:
        """Least cost at kappa = k; feasibility, KKT stationarity reported."""
        cref = max(S.total_cost(self.ms, self.s * 0.5), 1.0)

        def f(x):
            return S.total_cost(self.ms, np.clip(x, 0, None) * self.s) / cref

        def g(x):
            return S.marginal_cost(self.ms, np.clip(x, 0, None) * self.s) * self.s / cref
        cons = [NonlinearConstraint(lambda x: self.margins(x, k), 0.0, np.inf, jac=lambda x: self.jac(x, k))]
        if x0 is None:
            m0, a0 = self.max_margin(k) if np.all(np.isfinite(self.caps)) else (1.0, None)
            if m0 < 0:
                return dict(feasible=False, alpha=None, cost=np.inf, kkt=np.nan, margin=m0)
            x0 = (a0 / self.s) if a0 is not None else np.full(self.N, 0.5)
        best = None
        for method in ("SLSQP", "trust-constr"):
            kw = {"maxiter": 3000, "ftol": 1e-15} if method == "SLSQP" else {"maxiter": 8000, "gtol": 1e-12, "xtol": 1e-14}
            res = minimize(f, x0, jac=g, bounds=self.bounds(), constraints=cons, method=method, options=kw)
            x = np.clip(res.x, self.bounds().lb, self.bounds().ub)
            mg = self.margins(x, k)
            st = self._kkt(x, k, g(x), mg)
            out = dict(feasible=bool(np.all(mg >= -1e-9)), alpha=x * self.s, cost=S.total_cost(self.ms, x * self.s),
                       kkt=st, margin=float(mg.min()), method=method)
            if out["feasible"] and st <= 1e-4:
                return out
            if best is None or st < best["kkt"]:
                best = out
            x0 = x
        return best

    def _kkt(self, x, k, grad, mg):
        lb, ub = self.bounds().lb, self.bounds().ub
        free = (x > lb + 1e-9) & (x < ub - 1e-9)
        act = mg <= 1e-6
        J = self.jac(x, k)
        lam = np.zeros(len(mg))
        if np.any(act) and np.any(free):
            lam[act], _ = nnls(J[act][:, free].T, grad[free])
        r = grad - J.T @ lam
        sc = max(float(np.max(np.abs(grad))), 1e-300)
        stat = float(np.max(np.abs(r[free]))) / sc if np.any(free) else 0.0
        at_lb, at_ub = (~free) & (x <= lb + 1e-9), (~free) & (x >= ub - 1e-9)
        sign = max([0.0] + list(-r[at_lb] / sc) + list(r[at_ub] / sc))
        return max(stat, sign)


def kappa_max(rows, n_restart: int = 24, seed: int = 0) -> Tuple[float, np.ndarray]:
    """Covariance limit (confidence-ceiling equation), for several rows at once:
    max over d >= 0, sum d = 1 of min_m mu_m'd / sqrt(d' S_m d). Multi-start SLSQP on the epigraph,
    as cipo.uncertainty.max_guaranteed_confidence (24 Dirichlet restarts, seed 0)."""
    N = len(rows[0][0])
    rng = np.random.default_rng(seed)
    scale = [float(np.max(mu)) for mu, _, _, _ in rows]

    def ratios(d):
        d = np.maximum(d, 0.0)
        return np.array([(mu @ d) / np.sqrt(max(d @ Sg @ d, 1e-300)) for mu, Sg, _, _ in rows])
    best, bd = 0.0, np.ones(N) / N
    starts = [np.ones(N) / N] + list(np.eye(N)) + [rng.dirichlet(np.ones(N)) for _ in range(n_restart)]
    for d0 in starts:
        y0 = np.r_[np.maximum(d0, 1e-9), float(np.min(ratios(d0)))]
        res = minimize(lambda y: -y[-1], y0, jac=lambda y: np.r_[np.zeros(N), -1.0],
                       bounds=[(0.0, 1.0)] * N + [(None, None)],
                       constraints=[{"type": "eq", "fun": lambda y: np.sum(y[:-1]) - 1.0},
                                    {"type": "ineq", "fun": lambda y: ratios(y[:-1]) - y[-1]}],
                       method="SLSQP", options={"maxiter": 600, "ftol": 1e-13})
        v = float(np.min(ratios(res.x[:-1])))
        if v > best:
            best, bd = v, np.maximum(res.x[:-1], 0.0)
    del scale
    return best, bd / bd.sum()


def eta_max_capped(R: Robust, k_hi: float, n_bisect: int = 40) -> float:
    """Largest eta whose guarantee exists within caps (bisection on kappa, max_margin)."""
    if R.max_margin(0.0)[0] < 0:
        return float("nan")
    lo, hi = 0.0, k_hi
    for _ in range(n_bisect):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if R.max_margin(mid)[0] >= 0 else (lo, mid)
    return eta_of(lo)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=float), encoding="utf-8")


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
