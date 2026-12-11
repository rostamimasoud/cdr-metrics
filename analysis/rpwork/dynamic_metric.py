"""Metric-specific deployment timing and path constraints (Methods, deployment timing; stage wp09).

u_{i,n} >= 0 is the deployment of measure i started at decision time t_n < TH. The net warming is
dT_net(t) = dT_E(t) + sum_{i,n} u_{i,n} AGTP_{F_i}(t - t_n). Written from scratch
(not inheriting cipo DynamicPortfolio) because
  * the neutrality constraint is metric-specific: b_{i,m}(t_n) is the metric-m credit of a unit
    deployed at t_n (rpwork.metrics.credit with start = t_n: shifted response, and shifted
    forcing for CRF);
  * cost is charged on each measure's total deployment, C_i(sum_n u_{i,n}) ; cipo charges every period separately, which under a convex cost
    understates the cost of spreading one measure over periods;
  * capacity applies to the total (as cipo total_caps=True in the upstream dynamic script).
Decision times: every 10 yr from 0 to before TH (the decision spacing of the upstream dynamic case).

Closed form of the least-cost schedule. Cost depends only on the totals alpha_i, and for a given
total the metric-m credit is largest when all of it starts at argmax_n b_{i,m}(t_n). So the
least-cost schedule under one neutrality constraint deploys each measure at its best start time
and its totals solve the static problem with credits max_n b_{i,m}(t_n) (the analytic closed form of the
upstream static problem). Under several constraints at once (simultaneous compliance) or path constraints
this no longer holds and the numerical solver is used.

Path constraints are imposed on a time grid on [0, TH] (rpwork.solvers.path_rows).
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
from scipy.optimize import LinearConstraint, NonlinearConstraint, minimize

from cipo.pathways import EmissionPathway
from cipo.profiles import Intervention

from . import fastint as F
from . import metrics as Mt
from . import solvers as S

GRID_STEP = 0.25        # years, path-constraint and peak grid


class MetricSchedule:
    """Decision variables v = u flattened measure-major: v[i * n_t + k] = u_{i, t_k}."""

    def __init__(self, cm, measures: Sequence[Intervention], pathway: EmissionPathway,
                 horizon: float, times: Optional[Sequence[float]] = None, grid_step: float = GRID_STEP):
        self.cm, self.measures, self.pathway, self.h = cm, list(measures), pathway, float(horizon)
        self.times = np.asarray(times if times is not None else np.arange(0.0, horizon, 10.0), float)
        if np.any(self.times >= self.h):
            raise ValueError("decision times must lie before the horizon")
        self.N, self.T = len(self.measures), len(self.times)
        self.V = self.N * self.T
        self.G = np.kron(np.eye(self.N), np.ones((1, self.T)))        # alpha = G v
        self.caps = np.array([np.inf if m.max_scale is None else float(m.max_scale) for m in self.measures])
        self._b: Dict[str, np.ndarray] = {}
        self.B = {m: Mt.target(cm, pathway, m, self.h) for m in Mt.METRICS}
        base = [iv.response_signal(cm) for iv in self.measures]
        self.basis = [r.shifted(float(t0)) if t0 else r for r in base for t0 in self.times]
        self.dte = pathway.response(cm)
        self.grid = np.arange(0.0, self.h + 1e-9, grid_step)
        self.R = np.column_stack([s.eval(self.grid) for s in self.basis])  # (n_grid, V)
        self.dte_grid = self.dte.eval(self.grid)
        self._Q: Optional[F.Quadratic] = None

    # --------------------------------------------------------------- pieces
    def credits(self, metric: str) -> np.ndarray:
        if metric not in self._b:
            self._b[metric] = np.array([Mt.credit(self.cm, iv, metric, self.h, start=float(t0))
                                        for iv in self.measures for t0 in self.times])
        return self._b[metric]

    @property
    def Q(self) -> F.Quadratic:
        """Residual warming int_0^TH dT_net^2 dt as an exact quadratic form in v."""
        if self._Q is None:
            self._Q = F.Quadratic(self.dte, self.basis, self.h)
        return self._Q

    def u(self, v) -> np.ndarray:
        return np.asarray(v, float).reshape(self.N, self.T)

    def totals(self, v) -> np.ndarray:
        return self.G @ np.asarray(v, float)

    def cost(self, v) -> float:
        return S.total_cost(self.measures, self.totals(v))

    def net_grid(self, v) -> np.ndarray:
        return self.dte_grid + self.R @ np.asarray(v, float)

    def net(self, v, t) -> np.ndarray:
        out = self.dte.eval(t)
        for x, s in zip(np.asarray(v, float), self.basis):
            if x:
                out = out + x * s.eval(t)
        return out

    def evaluate(self, v) -> dict:
        v = np.asarray(v, float)
        net = self.net_grid(v)
        W = self.Q(v)
        return dict(cost=self.cost(v), residual_warming=W, residual_warming_share=W / self.Q.c0,
                    peak_abs=float(np.max(np.abs(net))), max_overshoot=float(max(np.max(net), 0.0)),
                    max_undershoot=float(max(-np.min(net), 0.0)), dT_net_TH=float(self.net(v, self.h)),
                    **{f"E_{m}": float(self.credits(m) @ v) / self.B[m] for m in Mt.METRICS})

    # --------------------------------------------------------------- rows
    def _rows(self, metrics: Sequence[str], capped: bool, path: Optional[dict] = None, scale: float = 1.0):
        A = [np.array([self.credits(m) for m in metrics])]
        c = [scale * np.array([self.B[m] for m in metrics])]
        if capped and np.any(np.isfinite(self.caps)):
            fin = np.isfinite(self.caps)
            A.append(-self.G[fin])
            c.append(-self.caps[fin])
        if path:
            Ap, cp = S.path_rows(self.dte_grid, self.R, **path)
            A.append(Ap)
            c.append(cp)
        return np.vstack(A), np.concatenate(c)

    def coverage(self, metrics: Sequence[str], capped: bool = True) -> float:
        """Largest t with E_m >= t for every m in metrics (LP), timing free."""
        A = np.array([self.credits(m) / self.B[m] for m in metrics])
        up = np.repeat(self.caps, self.T) if capped else np.full(self.V, np.inf)
        if capped and np.any(np.isfinite(self.caps)):
            # caps act on totals: add -G v >= -cap rows with zero target weight
            fin = np.isfinite(self.caps)
            A_all = np.vstack([A, -self.G[fin]])
            c_all = np.concatenate([np.ones(len(metrics)), -self.caps[fin]])
            t, _ = S.max_coverage(A_all, c_all, upper=up, t_max=1e3)
            return float(t)
        t, _ = S.max_coverage(A, np.ones(len(metrics)), upper=up, t_max=1e3)
        return float(t)

    # ------------------------------------------------------------- solvers
    def min_cost(self, metrics: Sequence[str], capped: bool = True, path: Optional[dict] = None,
                 check: bool = True) -> S.Solution:
        """min sum_i C_i(alpha_i) s.t. metric neutrality for every m in metrics, caps on totals,
        optional grid path constraints; KKT-checked (rpwork.solvers)."""
        A, c = self._rows(metrics, capped, path)
        # caps enter only as rows on the totals: a per-variable bound equal to the cap would be
        # redundant and leave the cap multiplier unidentified in the KKT check
        v0 = self.feasible_start(A, c)
        if v0 is None:
            raise S.SolverError("infeasible: no schedule meets every row")
        x0 = v0 / S._Scaled(self.measures, self.G, A, c, None, None).s
        return S.solve(self.measures, A, c, G=self.G, upper=None, x0=x0, check=check)

    def feasible_start(self, A, c, t_max: float = 1.2):
        """A point with A v >= c (rows with c > 0 met with coverage up to t_max), by an LP on
        row-normalised data; None if infeasible. Rows mix caps (~1e13 kg) and metric targets
        (~1 K yr), so the rows are scaled to unit size before HiGHS sees them."""
        from scipy.optimize import linprog
        A, c = np.asarray(A, float), np.asarray(c, float)
        sref = np.full(self.V, max(c[c > 0] / np.max(A[c > 0], axis=1)) if np.any(c > 0) else 1.0)
        As = A * sref
        row = np.maximum(np.abs(c), np.max(np.abs(As), axis=1))
        row[row == 0] = 1.0
        An, cn = As / row[:, None], c / row
        pos = cn > 0
        A_ub = np.hstack([-An, np.where(pos, cn, 0.0)[:, None]])
        b_ub = np.where(pos, 0.0, -cn)
        res = linprog(np.r_[np.zeros(self.V), -1.0], A_ub=A_ub, b_ub=b_ub,
                      bounds=[(0, None)] * self.V + [(0, t_max)], method="highs")
        if not res.success or res.x[-1] < 1.0 - 1e-9:
            return None
        return res.x[:-1] * sref

    def best_start_closed_form(self, metric: str, capped: bool = True):
        """Least-cost schedule for one metric in closed form (module docstring)."""
        b = self.credits(metric).reshape(self.N, self.T)
        k = np.argmax(b, axis=1)
        bb = b[np.arange(self.N), k]
        cms = [m.cost_model for m in self.measures]
        expo = 1.0 / (cms[0].gamma - 1.0)
        u_ = np.array([c.unit_cost for c in cms])
        ref = np.array([c.reference_scale for c in cms])
        caps = self.caps if capped else np.full(self.N, np.inf)
        B = self.B[metric]
        bp = np.maximum(bb, 0.0)
        if np.all(np.isfinite(caps)) and float(bp @ caps) < B:
            return None
        alpha_of = lambda lam: np.minimum(ref * np.power(lam * bp / u_, expo), caps)  # noqa: E731
        lo, hi = 0.0, 1.0
        while alpha_of(hi) @ bb < B:
            hi *= 2.0
        for _ in range(300):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if alpha_of(mid) @ bb < B else (lo, mid)
        alpha = alpha_of(0.5 * (lo + hi))
        v = np.zeros((self.N, self.T))
        v[np.arange(self.N), k] = alpha
        return v.ravel(), self.times[k]

    def min_residual(self, metric: str, capped: bool = True, budget: Optional[float] = None,
                     v0=None, equality: bool = False) -> dict:
        """min int_0^TH dT_net^2 dt s.t. metric-m neutrality, caps on totals, [cost <= budget]
        (J = residual warming). Convex; SLSQP on scaled variables."""
        Q = self.Q
        b, B = self.credits(metric), self.B[metric]
        s = np.full(self.V, B / max(np.max(b), 1e-300))                 # variable scale
        Gq, q, c0 = Q.G * np.outer(s, s), Q.q * s, Q.c0
        f = lambda x: (c0 + 2 * q @ x + x @ Gq @ x) / c0                 # noqa: E731
        g = lambda x: (2 * q + 2 * Gq @ x) / c0                          # noqa: E731
        # neutrality is an inequality; equality=True reproduces cipo DynamicPortfolio
        cons = [LinearConstraint((b * s / B)[None, :], 1.0, 1.0 if equality else np.inf)]
        if capped and np.any(np.isfinite(self.caps)):
            fin = np.isfinite(self.caps)
            cons.append(LinearConstraint(self.G[fin] * s / self.caps[fin][:, None], -np.inf, 1.0))
        if budget is not None:
            cons.append(NonlinearConstraint(lambda x: self.cost(x * s) / budget, -np.inf, 1.0,
                                            jac=lambda x: (self.G.T @ S.marginal_cost(self.measures, self.totals(x * s)))
                                            [None, :] * s / budget))
        x0 = (np.full(self.V, 1.0 / self.V) if v0 is None else np.asarray(v0, float) / s)
        res = minimize(f, x0, jac=g, bounds=[(0.0, None)] * self.V, constraints=cons, method="SLSQP",
                       options={"maxiter": 3000, "ftol": 1e-14})
        v = np.maximum(res.x, 0.0) * s
        return dict(v=v, success=bool(res.success), message=str(res.message), W=Q(v),
                    neutrality=float(b @ v) / B, cost=self.cost(v))

    def min_level(self, metric: str, kind: str, capped: bool = True) -> float:
        """Smallest achievable path level on the grid under metric-m neutrality and caps (LP):
        kind 'upper' -> min max_t dT_net, 'band' -> min max_t |dT_net| (target 0),
        'lower' -> min max_t (-dT_net), i.e. the shallowest floor."""
        from scipy.optimize import linprog
        b, B = self.credits(metric), self.B[metric]
        sv = B / max(np.max(b), 1e-300)
        R, d = self.R * sv, self.dte_grid
        zs = max(float(np.max(np.abs(d))), 1e-300)
        n = len(d)
        rows, rhs = [], []
        if kind in ("upper", "band"):      # d + R x <= z
            rows.append(np.hstack([R / zs, -np.ones((n, 1))])); rhs.append(-d / zs)
        if kind in ("lower", "band"):      # -(d + R x) <= z
            rows.append(np.hstack([-R / zs, -np.ones((n, 1))])); rhs.append(d / zs)
        rows.append(np.r_[-(b * sv / B), 0.0][None, :]); rhs.append(np.array([-1.0]))
        if capped and np.any(np.isfinite(self.caps)):
            fin = np.isfinite(self.caps)
            rows.append(np.hstack([self.G[fin] * sv / self.caps[fin][:, None], np.zeros((fin.sum(), 1))]))
            rhs.append(np.ones(fin.sum()))
        res = linprog(np.r_[np.zeros(self.V), 1.0], A_ub=np.vstack(rows), b_ub=np.concatenate(rhs),
                      bounds=[(0, None)] * self.V + [(None, None)], method="highs")
        if not res.success:
            raise S.SolverError(f"min_level {metric}/{kind}: {res.message}")
        return float(res.x[-1] * zs)
