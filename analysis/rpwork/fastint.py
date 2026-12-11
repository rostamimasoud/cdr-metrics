"""Exact product integrals of cipo Signals, by merging pieces per interval.

cipo's Signal.continuous_product_integral(f, g, T) pairs every piece of f with
every piece of g (P_f x P_g ExpSum products). An inventory pathway has one ramp
atom per annual node, so its temperature response has dozens of pieces and the
residual warming int_0^TH dT_net^2 dt costs about 14 s per evaluation.

Same integral, same closed form, fewer products: split [0, T] at every piece
start time. On each interval [s_j, s_{j+1}) both signals are a single ExpSum
(the sum of the active pieces re-based at s_j, which ExpSum merges by rate), so
the integral is one product per interval. Checked against cipo in
tests/test_fastint.py.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np
from cipo.expsum import ExpSum, Signal, _rebase


def _starts(*signals: Signal) -> List[float]:
    return sorted({t0 for s in signals for t0, _ in s.pieces})


def _segment(sig: Signal, start: float) -> ExpSum:
    """Sum of the pieces of sig active at `start`, as a function of u = t - start."""
    acc = ExpSum()
    for t0, es in sig.pieces:
        if t0 <= start:
            acc = acc + _rebase(es, start - t0)
    return acc


def segments(sig: Signal, T: float, cuts: Sequence[float]) -> List[Tuple[float, float, ExpSum]]:
    """(start, length, ExpSum) on each interval between consecutive cuts below T."""
    if sig.atoms:
        raise ValueError("product integral undefined for signals with Dirac atoms")
    pts = [c for c in cuts if c < T] + [T]
    out = []
    for a, b in zip(pts[:-1], pts[1:]):
        if b > a:
            out.append((a, b - a, _segment(sig, a)))
    return out


def product_integral(f: Signal, g: Signal, T: float) -> float:
    """int_0^T f(t) g(t) dt for Dirac-free signals (= cipo continuous_product_integral)."""
    cuts = sorted(set([0.0] + _starts(f, g)))
    fs = segments(f, T, cuts)
    gs = segments(g, T, cuts)
    total = 0.0
    for (a, L, fa), (_, _, ga) in zip(fs, gs):
        if fa.is_zero or ga.is_zero:
            continue
        total += float(fa.product(ga).definite(L))
    return total


class Quadratic:
    """Residual warming W(alpha) = int_0^TH (dT_E + sum_i alpha_i r_i)^2 dt, exact.

    c0 = <dT_E, dT_E>, q_i = <dT_E, r_i>, G_ij = <r_i, r_j>, all over [0, TH];
    W = c0 + 2 q.alpha + alpha' G alpha (the quadratic form of cipo Portfolio.deviation).
    """

    def __init__(self, dte: Signal, responses: Sequence[Signal], horizon: float) -> None:
        self.horizon = float(horizon)
        sigs = [dte] + list(responses)
        cuts = sorted(set([0.0] + _starts(*sigs)))
        segs = [segments(s, self.horizon, cuts) for s in sigs]
        n = len(sigs)
        M = np.zeros((n, n))
        for i in range(n):
            for j in range(i, n):
                v = 0.0
                for (a, L, fi), (_, _, fj) in zip(segs[i], segs[j]):
                    if not (fi.is_zero or fj.is_zero):
                        v += float(fi.product(fj).definite(L))
                M[i, j] = M[j, i] = v
        self.c0, self.q, self.G = float(M[0, 0]), M[0, 1:].copy(), M[1:, 1:].copy()

    def __call__(self, alpha) -> float:
        a = np.asarray(alpha, float)
        return float(self.c0 + 2.0 * self.q @ a + a @ self.G @ a)
