"""Testing the implementation of Poisson process and bridges."""

import dataclasses
import pathlib

import numpy as np
import pytest

from fcpy.cfl import process_generator as pg
from fcpy.cfl import utils as cut
from fcpy.cfl.testing import process_generator as tpg
from fcpy.prb import poisson_generator as psg
from tests import info
from tests import utils as ut


@dataclasses.dataclass
class _ParametersForTest:
    params: psg.Parameters
    """Parameters of generator."""

    intensity: float
    """Poisson intensity."""

    times: cut.Array
    """Times for CF."""

    powers: cut.Array
    """Powers for CF."""


def _get_parameters() -> _ParametersForTest:
    """Make parameters for testing."""
    initial_time = 1.5
    initial_value = 1
    intensity = 0.75
    params = psg.Parameters(
        initial_time=initial_time,
        initial_value=initial_value,
        average_rate_function=lambda times: np.full_like(times, intensity),
    )

    times = np.array([initial_time]) + np.linspace(0.0, 1.0, 10)
    powers = np.linspace(0.1, 2.0, 10)
    return _ParametersForTest(params, intensity, times, powers)


def _check_parameters(params: psg.Parameters, intensity: float) -> ut.Results:
    """Print parameters of Poisson process."""
    return {
        "initial time": params.initial_time,
        "initial value": params.initial_value,
        "intensity": intensity,
    }


def _check_make_cf(
    params: psg.Parameters,
    times: cut.Array,
    powers: cut.Array,
) -> ut.Results:
    """Compute test results."""
    func = psg.make_cf(params)
    if func is None:
        return ut.result_is_none()
    exact_cf = func(times, powers)

    out: ut.Results = {
        "times": times,
        "powers": powers,
        "cf (real,imag)": np.array([exact_cf.real, exact_cf.imag]),
    }
    return out


def _eval_generator_cf(
    generator: pg.Generator,
    params: psg.Parameters,
    times: cut.Array,
    powers: cut.Array,
    npaths: int,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    cf = psg.make_cf(params)
    return ut.eval_generator_cf(generator, cf, npaths, times, powers)


def _check_make_factory(
    params: psg.Parameters,
    times: cut.Array,
    powers: cut.Array,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    npaths = 10000
    seed = None
    factory = psg.make_factory(npaths, seed)
    if factory is None:
        return (ut.result_is_none(), None)
    generator = factory(params)
    return _eval_generator_cf(generator, params, times, powers, npaths)


def _check_make_bridges_factory(
    params: psg.Parameters,
    times: cut.Array,
    powers: cut.Array,
) -> tuple[ut.Results, ut.Tolerances]:
    """Compute test results."""
    npaths = 10000
    seed = None
    factory = psg.make_factory(npaths, seed)
    if factory is None:
        return (ut.result_is_none(), None)
    poisson_generator = factory(params)
    bridge_times = np.array([params.initial_time + 0.1]) + np.linspace(
        0.0,
        np.sqrt(2),
        5,
    )
    bridge_factory = psg.make_bridges_factory(1, seed)
    if bridge_factory is None:
        return (ut.result_is_none(), None)

    generator = tpg.make_generator_from_bridges(
        poisson_generator,
        lambda bridge_table: bridge_factory(params, bridge_table),
        bridge_times,
    )
    return _eval_generator_cf(generator, params, times, powers, npaths)


def _make_report(
    output_dir: pathlib.Path, parameters: _ParametersForTest
) -> ut.Report:
    """Collect reports from the module."""
    module_results = [
        (
            (_check_parameters(parameters.params, parameters.intensity), None),
            "parameters",
            0,
        ),
        (
            (
                _check_make_cf(
                    parameters.params,
                    parameters.times,
                    parameters.powers,
                ),
                None,
            ),
            "make_cf",
            3,
        ),
        (
            _check_make_factory(
                parameters.params,
                parameters.times,
                parameters.powers,
            ),
            "make_factory",
            4,
        ),
        (
            _check_make_bridges_factory(
                parameters.params,
                parameters.times,
                parameters.powers,
            ),
            "make_bridges_factory",
            4,
        ),
    ]

    module_name = "test_poisson_generator"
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
    results = _check_parameters(parameters.params, parameters.intensity)
    ndarrays_regression.check(results)


def test_make_cf(ndarrays_regression, parameters):
    """Run pytest-regressions."""
    results = _check_make_cf(
        parameters.params,
        parameters.times,
        parameters.powers,
    )
    ndarrays_regression.check(results)


def test_make_factory(ndarrays_regression, parameters):
    """Run pytest-regressions."""
    results = _check_make_factory(
        parameters.params,
        parameters.times,
        parameters.powers,
    )
    ndarrays_regression.check(results[0], tolerances=results[1])


def test_make_bridges_factory(ndarrays_regression, parameters):
    """Run pytest-regressions."""
    results = _check_make_bridges_factory(
        parameters.params,
        parameters.times,
        parameters.powers,
    )
    ndarrays_regression.check(results[0], tolerances=results[1])


def test_report(request, parameters):
    """Make a report for the module."""
    root_dir = request.path.parent.parent
    output_dir = root_dir / "test_prb" / "output"
    report_dir = root_dir / "reports/test_prb"
    report = _make_report(output_dir, parameters)
    ut.save_report(report, report_dir, info.STUDENT)
