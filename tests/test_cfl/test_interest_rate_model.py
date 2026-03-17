"""Tests for interest rate models."""

import dataclasses
import pathlib

import numpy as np
import pytest

from fcpy.cfl import interest_rate_model as irm
from fcpy.cfl import utils as cut
from tests import info
from tests import utils as ut


@dataclasses.dataclass
class _ParametersForTest:
    initial_time: float
    """Initial time."""

    interest_rate: cut.Array
    """Constant interest rates for each scenario."""

    maturity: float
    """Maturity for discount factor checks."""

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
    rate_mean = 0.05
    rate_step = 0.01
    interest_rate = np.linspace(
        rate_mean - 4 * rate_step, rate_mean + 4 * rate_step, 9
    )
    maturity = initial_time + 5.0
    event_times = np.linspace(initial_time, maturity, 9)
    output_title = "discount factors at event times"
    atol = 1e-5
    rtol = 1e-6
    return _ParametersForTest(
        initial_time,
        interest_rate,
        maturity,
        event_times,
        output_title,
        atol,
        rtol,
    )


def _check_determ_parameters(parameters: _ParametersForTest) -> ut.Results:
    """Get parameters of deterministic interest rate model."""
    return {
        "initial time": parameters.initial_time,
        "interest rate": parameters.interest_rate,
    }


def _make_discount_curve(
    parameters: _ParametersForTest,
) -> cut.FloatArrayFunction:
    """Make discount curve for testing."""
    return lambda time: np.exp(
        -np.multiply.outer(
            np.asarray(time) - parameters.initial_time, parameters.interest_rate
        )
    )


def _make_model_determ(parameters: _ParametersForTest) -> irm.Model:
    """Make deterministic interest rate model."""
    model_params = irm.Parameters(
        parameters.initial_time, _make_discount_curve(parameters)
    )
    generator = irm.make_determ_generator(model_params)
    return next(generator.generate(parameters.event_times))


def _check_make_determ_generator(
    parameters: _ParametersForTest,
) -> tuple[ut.Results, ut.Tolerances]:
    """Make test results for deterministic generator."""
    model = _make_model_determ(parameters)
    indices = np.arange(parameters.event_times.size)
    discounts = model.get_discount(indices, parameters.maturity)
    results: ut.Results = {
        "event times": parameters.event_times,
        "maturity of discount factor": parameters.maturity,
        parameters.output_title: discounts,
    }
    tolerances: ut.Tolerances = (
        {
            parameters.output_title: dict(
                atol=parameters.atol,
                rtol=parameters.rtol,
            )
        }
        if discounts is not None
        else None
    )
    return (results, tolerances)


def _make_report(
    output_dir: pathlib.Path,
    parameters: _ParametersForTest,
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

    module_name = "test_interest_rate_model"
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
