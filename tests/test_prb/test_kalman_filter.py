"""Test of functions in `cfl.kalman_filter`."""

import numpy as np

from fcpy.cfl import ou_generator as ou
from fcpy.prb import kalman_filter as kf
from tests import info
from tests import utils as ut


def _check_make_kalman_stationary() -> ut.Results:
    """Get test results."""
    params = ou.Parameters(
        initial_time=1.5,
        initial_value=0.5,
        rate=0.05,
        level=0.55,
        volatility=0.2,
    )

    std, data, filter_output = None, None, None
    result = kf.make_kalman_stationary(params)
    if result is not None:
        filter_function, std = result
        times = np.array([params.initial_time]) + np.linspace(0.0, 1.0, 10)
        values = np.sin(times)
        data = np.column_stack((times, values))
        filter_output = filter_function(data)

    results: ut.Results = {
        "initial time": params.initial_time,
        "initial value": params.initial_value,
        "mean reversion rate": params.rate,
        "mean reversion level": params.level,
        "volatility": params.volatility,
        "filter error (std)": std,
        "observations: (time,value)": data,
        "filter estimates": filter_output,
    }
    return results


def make_report(output_dir) -> ut.Report:
    """Collect reports from the module."""
    module_results = [
        (
            (_check_make_kalman_stationary(), None),
            "make_kalman_stationary",
            4,
        ),
    ]

    module_name = "test_kalman_filter"
    return ut.make_module_report(
        module_results,
        output_dir,
        module_name,
        atol=1e-4,
        rtol=1e-5,
    )


def test_make_kalman_stationary(ndarrays_regression):
    """Run pytest-regressions."""
    results = _check_make_kalman_stationary()
    ndarrays_regression.check(results)


def test_report(request):
    """Make a report for the module."""
    root_dir = request.path.parent.parent
    output_dir = root_dir / "test_prb" / "output"
    report_dir = root_dir / "reports/test_prb"
    report = make_report(output_dir)
    ut.save_report(report, report_dir, info.STUDENT)
