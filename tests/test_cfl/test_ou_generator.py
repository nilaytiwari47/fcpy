"""Testing the generators of Ornstein-Uhlenbeck process."""

import dataclasses
import pathlib

import numpy as np
import pytest

from fcpy.cfl import brownian_generator as bg
from fcpy.cfl import ou_generator as ou
from fcpy.cfl import process_generator as pg
from fcpy.cfl import utils as cut
from fcpy.cfl.testing import process_generator as tpg
from tests import info
from tests import utils as ut


@dataclasses.dataclass
class _ParametersForTest:
    params: ou.Parameters
    """Parameters of generator."""

    times: cut.Array
    """Times for CF."""

    powers: cut.Array
    """Powers for CF."""


def _get_parameters() -> _ParametersForTest:
    """Make parameters of OU process."""
    initial_time = 1.5
    initial_value = 0.5
    rate = 0.05
    level = 0.55
    volatility = 0.2
    params = ou.Parameters(
        initial_time=initial_time,
        initial_value=initial_value,
        rate=rate,
        level=level,
        volatility=volatility,
    )

    times = np.array([initial_time]) + np.linspace(0.0, 1.0, 10)
    powers = np.linspace(0.1, 2.0, 10)
    return _ParametersForTest(params, times, powers)


def _check_parameters(
    params: ou.Parameters,
) -> ut.Results:
    """Print parameters of OU process."""
    return {
        "initial time": params.initial_time,
        "initial value": params.initial_value,
        "mean reversion rate": params.rate,
        "mean reversion level": params.level,
        "volatility": params.volatility,
    }


def _check_make_cf(
    parameters: _ParametersForTest,
) -> ut.Results:
    """Compute test results."""
    exact_cf = ou.make_cf(parameters.params)(
        parameters.times, parameters.powers
    )
    out: ut.Results = {
        "times": parameters.times,
        "powers": parameters.powers,
        "cf (real,imag)": np.array([exact_cf.real, exact_cf.imag]),
    }
    return out


def _eval_generator_cf(
    generator: pg.Generator,
    parameters: _ParametersForTest,
    npaths: int,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    cf = ou.make_cf(parameters.params)
    return ut.eval_generator_cf(
        generator, cf, npaths, parameters.times, parameters.powers
    )


def _check_make_generator(
    parameters: _ParametersForTest,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    npaths = 10000
    seed = None
    brownian_factory = bg.make_factory(npaths, seed)
    generator = ou.make_generator(parameters.params, brownian_factory)
    return _eval_generator_cf(
        generator,
        parameters,
        npaths,
    )


def _check_make_bridges_generator(
    parameters: _ParametersForTest,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    npaths = 10000
    seed = None
    brownian_bridges_factory = bg.make_bridges_factory(npaths, seed)
    brownian_factory = bg.make_factory(npaths, seed)
    ou_generator = ou.make_generator(parameters.params, brownian_factory)

    bridge_times = np.array(
        [parameters.params.initial_time + 0.1]
    ) + np.linspace(
        0.0,
        np.sqrt(2),
        5,
    )
    generator = tpg.make_generator_from_bridges(
        ou_generator,
        lambda bridge_table: ou.make_bridges_generator(
            parameters.params,
            bridge_table,
            brownian_bridges_factory,
        ),
        bridge_times,
    )
    return _eval_generator_cf(generator, parameters, npaths)


def _make_report(
    output_dir: pathlib.Path,
    parameters: _ParametersForTest,
) -> ut.Report:
    """Collect reports from the module."""
    module_results = [
        (
            (
                _check_parameters(
                    parameters.params,
                ),
                None,
            ),
            "parameters",
            0,
        ),
        (
            (_check_make_cf(parameters), None),
            "make_cf",
            3,
        ),
        (
            _check_make_generator(parameters),
            "make_generator",
            4,
        ),
        (
            _check_make_bridges_generator(parameters),
            "make_bridges_generator",
            4,
        ),
    ]

    module_name = "test_ou_generator"
    return ut.make_module_report(
        module_results,
        output_dir,
        module_name,
        atol=1e-5,
        rtol=1e-5,
    )


def make_report(output_dir: pathlib.Path) -> ut.Report:
    """Collect module report for project report.."""
    parameters = _get_parameters()
    return _make_report(output_dir, parameters)


@pytest.fixture(scope="module")
def parameters() -> _ParametersForTest:
    """Parameters for testing."""
    return _get_parameters()


def test_parameters(ndarrays_regression, parameters):
    """Run pytest-regressions."""
    results = _check_parameters(
        parameters.params,
    )
    ndarrays_regression.check(results)


def test_make_cf(ndarrays_regression, parameters):
    """Run pytest-regressions."""
    results = _check_make_cf(parameters)
    ndarrays_regression.check(results)


def test_make_generator(ndarrays_regression, parameters):
    """Run pytest-regressions."""
    results = _check_make_generator(parameters)
    ndarrays_regression.check(results[0], tolerances=results[1])


def test_make_bridges_generator(ndarrays_regression, parameters):
    """Run pytest-regressions."""
    results = _check_make_bridges_generator(parameters)
    ndarrays_regression.check(results[0], tolerances=results[1])


def test_report(request, parameters) -> None:
    """Make a report for the module."""
    root_dir = request.path.parent.parent
    output_dir = root_dir / "test_cfl" / "output"
    report_dir = root_dir / "reports/test_cfl"
    report = _make_report(output_dir, parameters)
    ut.save_report(report, report_dir, info.STUDENT)
