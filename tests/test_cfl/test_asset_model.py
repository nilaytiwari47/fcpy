"""Tests for asset models."""

import dataclasses
import pathlib

import numpy as np
import pytest

from fcpy.cfl import asset_model as am
from fcpy.cfl import utils as cut
from tests import info
from tests import utils as ut


@dataclasses.dataclass
class _ParametersForTest:
    initial_time: float
    """Initial time."""

    spot: cut.Array
    """Initial spot prices."""

    interest_rate: float
    """Constant interest rate."""

    carry_rate: float
    """Constant carry rate."""

    event_times: cut.Array
    """Event times for generated model."""

    output_title: str
    """Result table title."""

    atol: float
    """Absolute tolerance for report checks."""

    rtol: float
    """Relative tolerance for report checks."""


def _get_parameters() -> _ParametersForTest:
    """Make parameters for testing."""
    initial_time = 0.25
    spot_mean = 100
    spot = spot_mean * np.linspace(0.9, 1.1, 9)
    interest_rate = 0.07
    carry_rate = 0.02
    maturity = initial_time + 5.0
    event_times = np.linspace(initial_time, maturity, 9)
    output_title = "spot prices at event times"
    atol = 1e-5
    rtol = 1e-6
    return _ParametersForTest(
        initial_time,
        spot,
        interest_rate,
        carry_rate,
        event_times,
        output_title,
        atol,
        rtol,
    )


def _check_determ_parameters(parameters: _ParametersForTest) -> ut.Results:
    """Get parameters of deterministic asset model."""
    return {
        "initial time": parameters.initial_time,
        "spot prices": parameters.spot,
        "carry rate": parameters.carry_rate,
        "interest rate": parameters.interest_rate,
    }


def _make_discount_curve(
    parameters: _ParametersForTest,
) -> cut.FloatArrayFunction:
    """Make discount curve for testing."""
    return lambda time: np.add.outer(
        np.exp(
            -parameters.interest_rate
            * (np.asarray(time) - parameters.initial_time)
        ),
        0.0 * parameters.spot,
    )


def _make_forward_curve(
    parameters: _ParametersForTest,
) -> cut.FloatArrayFunction:
    """Make forward curve for testing."""
    return lambda time: (
        np.multiply.outer(
            np.exp(
                parameters.carry_rate
                * (np.asarray(time) - parameters.initial_time)
            ),
            parameters.spot,
        )
    )


def _make_model_determ(parameters: _ParametersForTest) -> am.Model:
    """Make deterministic asset model."""
    model_params = am.Parameters(
        parameters.initial_time,
        _make_discount_curve(parameters),
        _make_forward_curve(parameters),
    )
    generator = am.make_determ_generator(model_params)
    return next(generator.generate(parameters.event_times))


def _check_make_determ_generator(
    parameters: _ParametersForTest,
) -> tuple[ut.Results, ut.Tolerances]:
    """Make test results for deterministic generator."""
    model = _make_model_determ(parameters)
    indices = np.arange(parameters.event_times.size)
    spots = model.get_spot(indices)
    results: ut.Results = {
        "event times": parameters.event_times,
        parameters.output_title: spots,
    }
    tolerances: ut.Tolerances = (
        {
            parameters.output_title: dict(
                atol=parameters.atol, rtol=parameters.rtol
            )
        }
        if spots is not None
        else None
    )
    return (results, tolerances)


def _make_report(
    output_dir: pathlib.Path, parameters: _ParametersForTest
) -> ut.Report:
    """Collect reports from the module."""
    module_results = [
        (
            (_check_determ_parameters(parameters), None),
            "determ_parameters",
            0,
        ),
        (
            _check_make_determ_generator(parameters),
            "make_determ_generator",
            3,
        ),
    ]

    module_name = "test_asset_model"
    return ut.make_module_report(
        module_results,
        output_dir,
        module_name,
        parameters.atol,
        parameters.rtol,
    )


def make_report(output_dir: pathlib.Path) -> ut.Report:
    """Collect module report for project report."""
    parameters = _get_parameters()
    return _make_report(output_dir, parameters)


@pytest.fixture(scope="module")
def parameters() -> _ParametersForTest:
    """Parameters for testing."""
    return _get_parameters()


def test_determ_parameters(ndarrays_regression, parameters):
    """Run pytest-regressions."""
    results = _check_determ_parameters(parameters)
    ndarrays_regression.check(results)


def test_make_determ_generator(ndarrays_regression, parameters):
    """Run pytest-regressions."""
    results = _check_make_determ_generator(parameters)
    ndarrays_regression.check(results[0], tolerances=results[1])


def test_report(request, parameters) -> None:
    """Make a report for the module."""
    root_dir = request.path.parent.parent
    output_dir = root_dir / "test_cfl" / "output"
    report_dir = root_dir / "reports/test_cfl"
    report = _make_report(output_dir, parameters)
    ut.save_report(report, report_dir, info.STUDENT)
