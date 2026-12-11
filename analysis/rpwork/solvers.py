"""Multi-constraint convex portfolio problems of the Methods (portfolio optimisation to deployment timing).

Variables v (length V) map to measure totals alpha = G v (G is N x V; G = I
for single-portfolio problems, a block matrix for the multi-basket problem).
Cost is always charged on totals, sum_i C_i(alpha_i) (Supplementary Note 1: never
on per-gas or per-basket shares). Constraints are linear, A v >= c.

Numerics: variables scaled by capacity (or a target-based reference), rows
scaled to unit size, cost scaled by a reference outlay. Linear costs go to
HiGHS; convex costs to SLSQP with a trust-constr fallback. Every solution is
checked for constraint residuals and first-order (KKT) conditions; a failed
check raises SolverError unless the caller asks for the raw result.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, NonlinearConstraint, linprog, minimize, nnls
from cipo.profiles import LinearCost

FEAS_TOL = 1e-7     # scaled constraint residual tolerance
KKT_TOL = 1e-4      # relative stationarity tolerance


class SolverError(RuntimeError):
    pass


@dataclass
class Solution:
    v: np.ndarray                    # decision variables (kg)
    alpha: np.ndarray                # measure totals G v (kg)
    cost: float
    success: bool
    message: str
    slack: np.ndarray                # A v - c (>= 0 when feasible), original units
    multipliers: Optional[np.ndarray] = None   # one per row of A, cost units per row unit
    kkt: Dict[str, float] = field(default_factory=dict)
    extra: Dict[str, object] = field(default_factory=dict)


def total_cost(measures, alpha) -> float:
    return float(sum(m.cost(float(a)) for m, a in zip(measures, alpha)))


def marginal_cost(measures, alpha) -> np.ndarray:
    return np.array([m.marginal_cost(float(a)) for m, a in zip(measures, alpha)])


def _as_rows(A, c) -> Tuple[np.ndarray, np.ndarray]:
    A = np.atleast_2d(np.asarray(A, dtype=float))
    c = np.atleast_1d(np.asarray(c, dtype=float))
    if A.shape[0] != c.shape[0]:
        raise ValueError("A and c disagree in number of rows")
    return A, c


def _scales(A, c, upper) -> np.ndarray:
    """Per-variable scale: capacity if finite, else the deployment that alone meets a row."""
    ref = []
    for a, ci in zip(A, c):
        if ci > 0 and np.any(a > 0):
            ref.append(ci / np.max(a))
    s_ref = max(ref) if ref else 1.0
    return np.where(np.isfinite(upper) & (upper > 0), upper, s_ref)


class _Scaled:
    def __init__(self, measures, G, A, c, lower, upper, cost_ref=None):
        self.measures, self.G = list(measures), np.asarray(G, float)
        self.A, self.c = _as_rows(A, c)
        V = self.G.shape[1]
        self.lower = np.zeros(V) if lower is None else np.asarray(lower, float)
        self.upper = np.full(V, np.inf) if upper is None else np.asarray(upper, float)
        self.s = _scales(self.A, self.c, self.upper)
        As = self.A * self.s
        self.row = np.maximum(np.abs(self.c), np.max(np.abs(As), axis=1))
        self.row[self.row == 0] = 1.0
        self.An, self.cn = As / self.row[:, None], self.c / self.row
        alpha_ref = self.G @ self.s
        self.cost_ref = cost_ref or total_cost(self.measures, alpha_ref) or 1.0

    def alpha(self, x):
        # trust-constr may evaluate slightly outside the bounds; a power cost of a negative
        # deployment is complex, so costs are evaluated at the nearest point inside them
        return self.G @ (np.clip(x, self.lower / self.s, self.upper / self.s) * self.s)

    def f(self, x):
        return total_cost(self.measures, self.alpha(x)) / self.cost_ref

    def g(self, x):
        return (self.G.T @ marginal_cost(self.measures, self.alpha(x))) * self.s / self.cost_ref

    def bounds(self):
        return Bounds(self.lower / self.s, self.upper / self.s)


def max_coverage(A, c, lower=None, upper=None, t_max: float = 1e6) -> Tuple[float, np.ndarray]:
    """max t s.t. A v >= t c (rows with c > 0), lower <= v <= upper, t <= t_max. Returns (t, v)."""
    A, c = _as_rows(A, c)
    V = A.shape[1]
    lower = np.zeros(V) if lower is None else np.asarray(lower, float)
    upper = np.full(V, np.inf) if upper is None else np.asarray(upper, float)
    pos = c > 0
    s = _scales(A, c, upper)
    As = A * s
    # variables (x, t): minimise -t ; -(As x) + t c <= 0 for c>0 rows ; others As x >= c
    A_ub = np.hstack([-As, np.where(pos, c, 0.0)[:, None]])
    b_ub = np.where(pos, 0.0, -c)
    bounds = [(lo / si, (None if not np.isfinite(hi) else hi / si)) for lo, hi, si in zip(lower, upper, s)]
    bounds.append((0.0, t_max))
    res = linprog(np.r_[np.zeros(V), -1.0], A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        return 0.0, lower.copy()
    return float(res.x[-1]), res.x[:-1] * s


def solve(measures, A, c, *, G=None, lower=None, upper=None, budget=None,
          x0=None, check: bool = True) -> Solution:
    """min sum_i C_i((G v)_i) s.t. A v >= c, lower <= v <= upper, [cost <= budget]."""
    N = len(measures)
    G = np.eye(N) if G is None else np.asarray(G, float)
    P = _Scaled(measures, G, A, c, lower, upper)
    V = G.shape[1]
    linear = all(isinstance(m.cost_model, LinearCost) for m in measures) and budget is None
    if linear:
        unit = G.T @ np.array([m.cost_model.unit_cost for m in measures]) * P.s / P.cost_ref
        ub = [None if not np.isfinite(u) else u for u in P.bounds().ub]
        res = linprog(unit, A_ub=-P.An, b_ub=-P.cn, bounds=list(zip(P.bounds().lb, ub)), method="highs")
        if not res.success:
            sol = Solution(np.full(V, np.nan), np.full(N, np.nan), np.inf, False, res.message,
                           np.full(len(P.c), np.nan))
            if check:
                raise SolverError(res.message)
            return sol
        x = res.x
        mult = -res.ineqlin.marginals * P.cost_ref / P.row
        return _finish(P, x, True, "highs", mult, check)

    if x0 is None:
        t, v0 = max_coverage(P.A, P.c, P.lower, P.upper)
        if t < 1.0 - 1e-9:
            raise SolverError(f"infeasible: maximum coverage {t:.4f} < 1")
        # Without caps max_coverage stops at its bound t = 1e6, i.e. 1e6 times the needed
        # deployment, a start from which SLSQP's line search stalls. Scaled by 1/t the start
        # still satisfies every row when there are no lower bounds and no c <= 0 rows.
        if t > 1.0 and not np.any(P.lower) and np.all(P.c > 0):
            v0 = v0 / t
        elif t > 1.5:
            # with lower bounds (augmentation) scaling is not safe; take the LP start
            # with coverage capped at 1.5 instead, feasible by construction
            _, v0 = max_coverage(P.A, P.c, P.lower, P.upper, t_max=1.5)
        x0 = v0 / P.s
    cons = [LinearConstraint(P.An, P.cn, np.inf)]
    if budget is not None:
        cons.append(NonlinearConstraint(lambda x: P.f(x) * P.cost_ref, -np.inf, budget,
                                        jac=lambda x: (P.g(x) * P.cost_ref)[None, :]))
    out = None
    for method in ("SLSQP", "trust-constr"):
        kw = {"maxiter": 2000, "ftol": 1e-13} if method == "SLSQP" else {"maxiter": 5000, "gtol": 1e-11, "xtol": 1e-13}
        res = minimize(P.f, np.clip(x0, P.bounds().lb, P.bounds().ub), jac=P.g, bounds=P.bounds(),
                       constraints=cons, method=method, options=kw)
        out = _finish(P, res.x, bool(res.success), f"{method}: {res.message}", None, False)
        if out.success:
            break
    if check and not out.success:
        raise SolverError(out.message + f" | kkt={out.kkt}")
    return out


def _finish(P: _Scaled, x, ok, message, mult, check) -> Solution:
    v = x * P.s
    alpha = P.G @ v
    slack = P.A @ v - P.c
    scaled = P.An @ x - P.cn
    feasible = bool(np.all(scaled >= -FEAS_TOL))
    kkt = _kkt(P, x, scaled)
    if mult is None:
        mult = kkt.pop("lambda")
    else:
        kkt.pop("lambda")
    success = ok and feasible and kkt["stationarity"] <= KKT_TOL
    msg = message if success else f"{message} | feasible={feasible} stationarity={kkt['stationarity']:.2e}"
    sol = Solution(v, alpha, total_cost(P.measures, alpha), success, msg, slack, mult, kkt)
    if check and not success:
        raise SolverError(msg)
    return sol


def _kkt(P: _Scaled, x, scaled) -> Dict[str, float]:
    """Relative stationarity of grad f = An^T lambda on free variables, lambda >= 0."""
    g = P.g(x)
    lb, ub = P.bounds().lb, P.bounds().ub
    eps = 1e-9
    free = (x > lb + eps) & (x < ub - eps)
    active = scaled <= 1e-6
    lam_full = np.zeros(len(scaled))
    if np.any(active) and np.any(free):
        lam, _ = nnls(P.An[active][:, free].T, g[free])
        lam_full[active] = lam
    r = g - P.An.T @ lam_full
    scale = max(np.max(np.abs(g)), 1e-300)
    stat = float(np.max(np.abs(r[free]))) / scale if np.any(free) else 0.0
    # a variable with lb == ub (e.g. augmentation of a measure already at its cap) is fixed and
    # carries no sign condition
    fixed = (ub - lb) <= eps
    at_lb = (~free) & (~fixed) & (x <= lb + eps)
    at_ub = (~free) & (~fixed) & (x >= ub - eps)
    sign = max([0.0] + list(-r[at_lb] / scale) + list(r[at_ub] / scale))
    # unscale multipliers to cost per original row unit
    lam_orig = lam_full * P.cost_ref / P.row
    return {"stationarity": max(stat, sign), "lambda": lam_orig}


# --------------------------------------------------------------- portfolio problems
def min_cost(measures, rows: Sequence[Tuple[np.ndarray, float]], *, upper=None, lower=None,
             budget=None, check=True) -> Solution:
    """Least cost subject to b_m . alpha >= B_m for every (b_m, B_m) in rows."""
    A = np.array([b for b, _ in rows])
    c = np.array([B for _, B in rows])
    return solve(measures, A, c, lower=lower, upper=upper, budget=budget, check=check)


def caps_of(measures) -> np.ndarray:
    return np.array([np.inf if m.max_scale is None else float(m.max_scale) for m in measures])


def augment(measures, alpha_n, b, B, *, upper=None, check=True) -> Solution:
    """Least cost of augmenting alpha_n until b . alpha >= B."""
    upper = caps_of(measures) if upper is None else upper
    return min_cost(measures, [(b, B)], lower=np.minimum(alpha_n, upper), upper=upper, check=check)


def minimax_shortfall(measures, rows, budget: float, *, upper=None) -> Solution:
    """min_alpha max_m [1 - b_m.alpha / B_m]_+ s.t. cost <= budget."""
    upper = caps_of(measures) if upper is None else np.asarray(upper, float)
    N = len(measures)
    A = np.array([b / B for b, B in rows])
    s = _scales(A, np.ones(len(rows)), upper)
    cref = total_cost(measures, s) or 1.0
    # variables (x, z): minimise z ; A s x + z >= 1 ; cost(s x) <= budget ; z >= 0
    def f(y):
        return y[-1]

    def gf(y):
        out = np.zeros(N + 1)
        out[-1] = 1.0
        return out

    lin = LinearConstraint(np.hstack([A * s, np.ones((len(rows), 1))]), 1.0, np.inf)
    bud = NonlinearConstraint(lambda y: total_cost(measures, y[:-1] * s) / cref, -np.inf, budget / cref,
                              jac=lambda y: np.r_[marginal_cost(measures, y[:-1] * s) * s / cref, 0.0][None, :])
    bounds = Bounds(np.zeros(N + 1), np.r_[np.where(np.isfinite(upper), upper / s, np.inf), 1.0])
    # start: scale the cheapest-per-coverage direction to the budget
    y0 = np.r_[np.full(N, 1e-3), 1.0]
    res = minimize(f, y0, jac=gf, bounds=bounds, constraints=[lin, bud], method="SLSQP",
                   options={"maxiter": 3000, "ftol": 1e-12})
    alpha = res.x[:-1] * s
    cost = total_cost(measures, alpha)
    ok = bool(res.success) and cost <= budget * (1 + 1e-6)
    E = A @ alpha
    return Solution(alpha, alpha, cost, ok, f"SLSQP: {res.message}", E - 1.0,
                    extra={"shortfall": float(max(0.0, 1.0 - E.min())), "E": E})


def multi_basket(measures, credits: np.ndarray, targets: Sequence[float], admissible=None,
                 *, upper=None, check=True) -> Solution:
    """Multi-basket problem: min sum_i C_i(sum_k u_ik) s.t. sum_i u_ik b_ik >= B_k, sum_k u_ik <= cap_i.

    credits: N x K matrix b_{i,k} (metric of basket k); admissible: N x K bool.
    Solution.v is u flattened row-major (N x K); Solution.extra['u'] the matrix.
    Multipliers of the first K rows are the basket shadow prices.
    """
    credits = np.asarray(credits, float)
    N, K = credits.shape
    adm = np.ones((N, K), bool) if admissible is None else np.asarray(admissible, bool)
    caps = caps_of(measures) if upper is None else np.asarray(upper, float)
    G = np.kron(np.eye(N), np.ones((1, K)))           # alpha_i = sum_k u_ik
    A_b = np.zeros((K, N * K))
    for k in range(K):
        A_b[k, np.arange(N) * K + k] = np.where(adm[:, k], credits[:, k], 0.0)
    rows_A, rows_c = [A_b], [np.asarray(targets, float)]
    fin = np.isfinite(caps)
    if np.any(fin):
        rows_A.append(-G[fin])
        rows_c.append(-caps[fin])
    up = np.repeat(np.where(fin, caps, np.inf), K)
    up = np.where(adm.ravel(), up, 0.0)
    sol = solve(measures, np.vstack(rows_A), np.concatenate(rows_c), G=G, upper=up, check=check)
    sol.extra["u"] = sol.v.reshape(N, K)
    sol.extra["shadow_prices"] = None if sol.multipliers is None else sol.multipliers[:K]
    return sol


def path_rows(net_base: np.ndarray, responses: np.ndarray, *, upper: Optional[float] = None,
              lower=None, target=None, band: Optional[float] = None):
    """Linear rows for grid path constraints.

    net_base: Delta T_E on the grid (T,); responses: (T, N) unit responses.
    upper:  Delta T_net <= upper ;  lower: Delta T_net >= lower (scalar or (T,)) ;
    band:   |Delta T_net - target| <= band.
    Returns (A, c) with A alpha >= c.
    """
    A, c = [], []
    if upper is not None:
        A.append(-responses)
        c.append(net_base - upper)
    if lower is not None:
        A.append(responses)
        c.append(np.broadcast_to(lower, net_base.shape) - net_base)
    if band is not None:
        tgt = np.zeros_like(net_base) if target is None else np.broadcast_to(target, net_base.shape)
        A += [-responses, responses]
        c += [net_base - tgt - band, tgt - band - net_base]
    if not A:
        return np.zeros((0, responses.shape[1])), np.zeros(0)
    return np.vstack(A), np.concatenate(c)
