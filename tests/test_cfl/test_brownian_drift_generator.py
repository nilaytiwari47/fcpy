"""Testing the generators of Brownian motion with drift and bridges."""

import dataclasses
import pathlib

import numpy as np
import pytest

from fcpy.cfl import brownian_drift_generator as bdg
from fcpy.cfl import brownian_generator as bg
from fcpy.cfl import data_functions as df
from fcpy.cfl import process_generator as pg
from fcpy.cfl import utils as cut
from fcpy.cfl.testing import process_generator as tpg
from tests import info
from tests import utils as ut


@dataclasses.dataclass
class _ParametersForTest:
    params: bdg.Parameters
    """Parameters of generator."""

    mean_reversion: float
    """Mean-reversion rate."""

    volatility: float
    """Volatility."""

    times: cut.Array
    """Times for CF."""

    powers: cut.Array
    """Powers for CF."""


def _get_parameters() -> _ParametersForTest:
    """Make parameters for testing."""
    mean_reversion = 0.05
    volatility = 0.2
    initial_time = 1.5
    initial_value = 0.5
    average_variance_function = df.make_average_variance_function(
        initial_time,
        mean_reversion,
        volatility,
    )
    params = bdg.Parameters(
        initial_time=initial_time,
        initial_value=initial_value,
        average_variance_function=average_variance_function,
        average_drift_function=lambda times: -0.5
        * average_variance_function(times),
    )

    times = np.array([initial_time]) + np.linspace(0.0, 1.0, 10)
    powers = np.linspace(0.1, 2.0, 10)
    return _ParametersForTest(params, mean_reversion, volatility, times, powers)


def _check_parameters(
    params: bdg.Parameters, mean_reversion: float, volatility: float
) -> ut.Results:
    """Print parameters of brownian motion with drift."""
    return {
        "initial time": params.initial_time,
        "initial value": params.initial_value,
        "mean reversion rate": mean_reversion,
        "volatility": volatility,
        "average drift = -0.5 * average variance": -0.5 * volatility**2,
    }


def _check_make_cf(
    params: bdg.Parameters,
    times: cut.Array,
    powers: cut.Array,
) -> ut.Results:
    """Compute test results."""
    exact_cf = bdg.make_cf(params)(times, powers)
    out: ut.Results = {
        "times": times,
        "powers": powers,
        "cf (real,imag)": np.array([exact_cf.real, exact_cf.imag]),
    }
    return out


def _eval_generator_cf(
    generator: pg.Generator,
    params: bdg.Parameters,
    times: cut.Array,
    powers: cut.Array,
    npaths: int,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    cf = bdg.make_cf(params)
    return ut.eval_generator_cf(generator, cf, npaths, times, powers)


def _check_make_generator(
    params: bdg.Parameters,
    times: cut.Array,
    powers: cut.Array,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    npaths = 10000
    seed = None
    brownian_factory = bg.make_factory(npaths, seed)
    generator = bdg.make_generator(params, brownian_factory)
    return _eval_generator_cf(generator, params, times, powers, npaths)


def _check_make_bridges_generator(
    params: bdg.Parameters,
    times: cut.Array,
    powers: cut.Array,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    npaths = 10000
    seed = None
    brownian_bridges_factory = bg.make_bridges_factory(npaths, seed)
    brownian_factory = bg.make_factory(npaths, seed)
    brownian_drift_generator = bdg.make_generator(params, brownian_factory)
    bridge_times = np.array([params.initial_time + 0.1]) + np.linspace(
        0.0,
        np.sqrt(2),
        5,
    )
    generator = tpg.make_generator_from_bridges(
        brownian_drift_generator,
        lambda bridge_table: bdg.make_bridges_generator(
            params,
            bridge_table,
            brownian_bridges_factory,
        ),
        bridge_times,
    )
    return _eval_generator_cf(generator, params, times, powers, npaths)


def _make_report(
    output_dir: pathlib.Path, parameters: _ParametersForTest
) -> ut.Report:
    """Collect reports from the module."""
    params, mean_reversion, volatility, times, powers = (
        parameters.params,
        parameters.mean_reversion,
        parameters.volatility,
        parameters.times,
        parameters.powers,
    )
    module_results = [
        (
            (
                _check_parameters(
                    params,
                    mean_reversion,
                    volatility,
                ),
                None,
            ),
            "parameters",
            0,
        ),
        (
            (_check_make_cf(params, times, powers), None),
            "make_cf",
            3,
        ),
        (
            _check_make_generator(params, times, powers),
            "make_generator",
            3,
        ),
        (
            _check_make_bridges_generator(params, times, powers),
            "make_bridges_generator",
            3,
        ),
    ]

    module_name = "test_brownian_drift_generator"
    return ut.make_module_report(
        module_results,
        output_dir,
        module_name,
        atol=1e-5,
        rtol=1e-5,
    )


def make_report(output_dir: pathlib.Path) -> ut.Report:
    """Collect module report for project report.."""
    params = _get_parameters()
    return _make_report(output_dir, params)


@pytest.fixture(scope="module")
def parameters() -> _ParametersForTest:
    """Parameters for testing."""
    return _get_parameters()


def test_parameters(ndarrays_regression, parameters):
    """Run pytest-regressions."""
    results = _check_parameters(
        parameters.params, parameters.mean_reversion, parameters.volatility
    )
    ndarrays_regression.check(results)


def test_make_cf(ndarrays_regression, parameters):
    """Run pytest-regressions."""
    results = _check_make_cf(
        parameters.params, parameters.times, parameters.powers
    )
    ndarrays_regression.check(results)


def test_make_generator(ndarrays_regression, parameters):
    """Run pytest-regressions."""
    results = _check_make_generator(
        parameters.params, parameters.times, parameters.powers
    )
    ndarrays_regression.check(results[0], tolerances=results[1])


def test_make_bridges_generator(ndarrays_regression, parameters):
    """Run pytest-regressions."""
    results = _check_make_bridges_generator(
        parameters.params, parameters.times, parameters.powers
    )
    ndarrays_regression.check(results[0], tolerances=results[1])


def test_report(request, parameters):
    """Make a report for the module."""
    root_dir = request.path.parent.parent
    output_dir = root_dir / "test_cfl" / "output"
    report_dir = root_dir / "reports/test_cfl"
    report = _make_report(output_dir, parameters)
    ut.save_report(report, report_dir, info.STUDENT)
