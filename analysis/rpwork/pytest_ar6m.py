"""pytest plugin: run the upstream test suite against rpwork.AR6M.

  py.sh -m pytest WP1/upstream/tests -p rpwork.pytest_ar6m -p no:cacheprovider
Methane convention from env RPWORK_CH4 (default non_fossil). The patch is
applied when the plugin is loaded, i.e. before test modules are collected and
execute `from cipo import AR6`.
"""
import os

import cipo
import cipo.climate

from rpwork.climate import AR6_AGWP_CO2, AR6M

_CH4 = os.environ.get("RPWORK_CH4", "non_fossil")


def _AR6(feedback: bool = True):
    return AR6M(feedback=feedback, ch4=_CH4)


cipo.AR6 = _AR6
cipo.climate.AR6 = _AR6
cipo.climate.AR6_REFERENCE["AGWP_CO2_20"] = AR6_AGWP_CO2[20]
cipo.climate.AR6_REFERENCE["AGWP_CO2_100"] = AR6_AGWP_CO2[100]


def pytest_report_header(config):
    return f"cipo.AR6 patched to rpwork.AR6M(ch4={_CH4!r}); AR6_REFERENCE AGWP_CO2 set to AR6 values"
