"""rpwork.gases: the AR6 Table 7.SM.7 gas set and its conversion."""
import sys

import numpy as np
import pytest

from rpwork.env import CORRECTION
from rpwork.gases import atlas_model, load_gases

sys.path.insert(0, str(CORRECTION / "code"))
from validate_metrics import DT, ar6_grid_feedback  # noqa: E402

GASES = load_gases()
BY_KEY = {g.key: g for g in GASES}
M = atlas_model(GASES)


def test_gas_set():
    assert len(GASES) == 251 and sum(g.is_halogen for g in GASES) == 246
    assert len({g.key for g in GASES}) == 251
    assert {"(z)-CH3CH2CH2CH=CHCH2OH", "(e)-CH3CH2CH2CH=CHCH2OH"} <= set(BY_KEY)


def test_cfc_adjustment_and_upstream_species():
    assert BY_KEY["CFC-11"].re_ppb == pytest.approx(0.25941 * 1.12)
    assert BY_KEY["CFC-12"].adjustment == 0.12 and BY_KEY["HFC-134a"].adjustment == 0.0
    # same RE per kg as the upstream species where the inputs agree exactly
    assert M.species["HFC-32"].re_per_kg == pytest.approx(M.species["HFC32"].re_per_kg, rel=1e-12)
    assert M.species["CFC-11"].re_per_kg == pytest.approx(M.species["CFC11"].re_per_kg, rel=1e-12)


@pytest.mark.parametrize("key", ["HFC-32", "HFC-134a", "CFC-11", "SF6", "PFC-14", "HFC-152a", "NF3", "CH4_gas", "N2O"])
def test_official_scheme_reproduces_ar6_notebook(key):
    """With the 0.1-yr carbon-cycle scheme the model reproduces the notebook output to 1e-4."""
    g = BY_KEY[key]
    grid = ar6_grid_feedback(M, key)
    T = M.thermal.kernel()
    fb = M.feedback_rf(key)
    for col, kind, h in (("AGWP100", 0, 100.0), ("AGWP500", 0, 500.0), ("AGTP100", 1, 100.0)):
        own = float(M.agwp(key, h)) if kind == 0 else float(M.agtp(key, h))
        exact = float(fb.definite(h)) if kind == 0 else float(fb.conv(T).eval(h))
        val = own - exact + grid[kind][int(round(h / DT))]
        assert val == pytest.approx(g.official[col], rel=1e-4)


def test_closed_form_within_tier1_limits_except_gwp500():
    for g in GASES:
        if not g.is_halogen or not g.official["AGWP100"]:
            continue
        for col, f, h, lim in (("AGWP20", M.agwp, 20.0, 0.02), ("AGWP100", M.agwp, 100.0, 0.02),
                               ("AGTP50", M.agtp, 50.0, 0.05), ("AGTP100", M.agtp, 100.0, 0.05)):
            assert abs(float(f(g.key, h)) / g.official[col] - 1) <= lim, (g.key, col)


def test_perturbation_reaches_halogen():
    p = M.with_perturbation(re_scale={"SF6": 1.1}, tau_scale={"SF6": 0.9})
    assert p.species["SF6"].re_per_kg == pytest.approx(1.1 * M.species["SF6"].re_per_kg)
    assert p.species["SF6"].tau == pytest.approx(0.9 * M.species["SF6"].tau)
    assert p.ch4 == "non_fossil" and np.isfinite(float(p.iagtp("SF6", 100.0)))
