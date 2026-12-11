"""Shared library of the study (model, metrics, solvers, uncertainty).

Builds on the pinned upstream package ``cipo`` (imported read-only) and
adds the AR6-consistent climate model, metric-generic credits, multi-constraint
solvers and joint uncertainty sampling. Run scripts through ``analysis/py.sh``.
"""

from .climate import AR6M, AR6Model, AR6_OFFICIAL_THERMAL, AR6_TABLE, CH4_CONVENTIONS

__all__ = ["AR6M", "AR6Model", "AR6_OFFICIAL_THERMAL", "AR6_TABLE", "CH4_CONVENTIONS"]
