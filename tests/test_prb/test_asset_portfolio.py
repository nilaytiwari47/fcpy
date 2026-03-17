"""Tests for single asset portfolios."""

import dataclasses
import pathlib

import numpy as np
import pytest

from fcpy.cfl import asset_model as am
from fcpy.cfl import black_model as bm
from fcpy.cfl import brownian_generator as bg
from fcpy.cfl import data_functions as df
from fcpy.cfl import utils as cut
from fcpy.prb import asset_portfolio as ap
from fcpy.prb.testing import asset_portfolio as tap
from tests import info
from tests import utils as ut


@dataclasses.dataclass
class _ParametersForTest:
    """Parameters passed to testing function."""

    model: am.Model
    """A path of single asset model."""

    model_parameters: ut.Results
    """Model parameters to print."""

    model_name: str
    """Model flavor identifier."""

    atol: float = 1e-5
    """Absolute tolerance for report checks."""

    rtol: float = 1e-6
    """Relative tolerance for report checks."""


def _make_discount_curve(
    initial_time: float, interest_rate: float
) -> cut.FloatArrayFunction:
    """Make discount curve for testing."""
    return lambda time: np.exp(
        -interest_rate * (np.asarray(time) - initial_time)
    )


def _make_forward_curve(
    initial_time: float, spot: float, carry_rate: float
) -> cut.FloatArrayFunction:
    """Make forward curve for testing."""
    return lambda time: spot * np.exp(
        carry_rate * (np.asarray(time) - initial_time)
    )


def _make_model_determ(
    spot: float,
    interest_rate: float,
    carry_rate: float,
    event_times: cut.Array,
) -> am.Model:
    """Make deterministic single asset model."""
    params = am.Parameters(
        event_times[0],
        _make_discount_curve(event_times[0], interest_rate),
        _make_forward_curve(event_times[0], spot, carry_rate),
    )
    generator = am.make_determ_generator(params)
    model = next(generator.generate(event_times))
    return model


def _make_model_black(
    spot: float,
    interest_rate: float,
    carry_rate: float,
    mean_reversion: float,
    volatility: float,
    drift: float,
    seed: int | None,
    event_times: cut.Array,
) -> am.Model:
    """Make Black model with deterministic mpr."""
    npaths = 1
    params = bm.Parameters(
        event_times[0],
        discount_curve=_make_discount_curve(event_times[0], interest_rate),
        forward_curve=_make_forward_curve(event_times[0], spot, carry_rate),
        mean_reversion=mean_reversion,
        average_variance_curve=df.make_average_variance_function(
            event_times[0], mean_reversion, volatility
        ),
    )
    aver_drift_curve = df.make_average_drift_function(
        event_times[0], mean_reversion, drift
    )
    generator = bm.make_generator_determ_mpr(
        params=params,
        average_drift_curve=aver_drift_curve,
        brownian_factory=bg.make_factory(npaths, seed),
    )
    model = next(generator.generate(event_times))
    return model


def _get_params_determ() -> _ParametersForTest:
    """Get testing parameters."""
    initial_time = 0.25
    spot = 100
    interest_rate = 0.07
    carry_rate = 0.02
    maturity = initial_time + 5.0
    event_times = np.linspace(initial_time, maturity, 4)
    return _ParametersForTest(
        model=_make_model_determ(spot, interest_rate, carry_rate, event_times),
        model_parameters={
            "initial time": initial_time,
            "spot prices": spot,
            "carry rate": carry_rate,
            "interest rate": interest_rate,
        },
        model_name="determ",
    )


def _get_params_black() -> _ParametersForTest:
    """Get testing parameters."""
    initial_time = 0.25
    spot = 100
    interest_rate = 0.07
    carry_rate = 0.02
    mean_reversion = 0.05
    volatility = 0.1
    market_price_risk = 0.1
    drift = market_price_risk * volatility
    seed = 2026
    maturity = initial_time + 5.0
    event_times = np.linspace(initial_time, maturity, 4)
    return _ParametersForTest(
        model=_make_model_black(
            spot,
            interest_rate,
            carry_rate,
            mean_reversion,
            volatility,
            drift,
            seed,
            event_times,
        ),
        model_parameters={
            "initial time": initial_time,
            "spot prices": spot,
            "carry rate": carry_rate,
            "interest rate": interest_rate,
            "mean reversion": mean_reversion,
            "volatility": volatility,
            "market price of risk": market_price_risk,
            "seed": seed,
        },
        model_name="black",
    )


def _get_parameters(name: str) -> _ParametersForTest:
    """Get testing parameters."""
    match name:
        case "determ":
            return _get_params_determ()
        case "black":
            return _get_params_black()
        case _:
            raise ValueError(f"Unknown model name: {name}")


def _show_portfolio_key(show_portfolio: bool) -> str:
    """Make title for the table of results for strategies."""
    return (
        "Portfolio values if `show_portfolio = True`"
        if show_portfolio
        else "Portfolio values if `show_portfolio = False`"
    )


def _get_portfolio_tols(
    atol: float, rtol: float, strategy: cut.Array | None
) -> ut.Tolerances:
    """Compute tolerances for strategies."""
    return (
        {
            _show_portfolio_key(False): dict(atol=atol, rtol=rtol),
            _show_portfolio_key(True): dict(atol=atol, rtol=rtol),
            "bonds": dict(atol=atol, rtol=rtol),
            "zips": dict(atol=atol, rtol=rtol),
        }
        if strategy is not None
        else None
    )


def _check_portfolio_eval_zips(
    params: _ParametersForTest,
) -> tuple[ut.Results, ut.Tolerances]:
    """Make test results for `Portfolio.eval_bonds`."""
    model = params.model
    idx_event_time = int(model.event_times.size / 2)
    event_time = model.event_times[idx_event_time]
    maturities = event_time + 0.25 * np.arange(6)
    amounts = 100.0 * np.sin(100000 * maturities)
    bonds = np.array([[model.event_times[0], 0.0]])
    zips = np.column_stack((maturities, amounts))
    portfolio = ap.Portfolio(bonds=bonds, zips=zips)
    value = portfolio.eval_zips(idx_event_time, model)
    results: ut.Results = {
        "event times": model.event_times,
        "index of event time": idx_event_time,
        "event time": event_time,
        "bonds": bonds,
        "zips": zips,
        "value of zips": value,
    }
    tolerances: ut.Tolerances = (
        {"value of zips": dict(atol=params.atol, rtol=params.rtol)}
        if value is not None
        else None
    )
    return (results, tolerances)


def _check_eval_strategy1(
    params: _ParametersForTest,
) -> tuple[ut.Results, ut.Tolerances]:
    """Make test results for `eval_strategy1`."""
    model = params.model
    initial_wealth = 100
    stock_proportion = 0.75
    results: ut.Results = {
        "event times": model.event_times,
        "initial wealth": initial_wealth,
        "stock proportion": stock_proportion,
    }
    strategy = ap.eval_strategy1(
        initial_wealth=initial_wealth,
        stock_proportion=stock_proportion,
        model=model,
        show_portfolio=False,
    )
    if strategy is None:
        return (ut.result_is_none(), None)

    assert isinstance(strategy, np.ndarray)
    results[_show_portfolio_key(False)] = strategy

    strategy = ap.eval_strategy1(
        initial_wealth=initial_wealth,
        stock_proportion=stock_proportion,
        model=model,
        show_portfolio=True,
    )

    results[_show_portfolio_key(True)] = strategy[0]

    portfolios: list[ap.Portfolio] = strategy[1]
    results["bonds"] = np.array([portfolio.bonds for portfolio in portfolios])
    results["zips"] = np.array([portfolio.zips for portfolio in portfolios])

    results["Is self-financing?"] = tap.is_self_financing(
        portfolios,
        model,
        start=0,
    )

    tolerances: ut.Tolerances = _get_portfolio_tols(
        atol=params.atol, rtol=params.rtol, strategy=strategy[0]
    )
    return (results, tolerances)


def _check_eval_strategy2(
    params: _ParametersForTest,
) -> tuple[ut.Results, ut.Tolerances]:
    """Make test results for `eval_strategy2`."""
    model = params.model
    initial_wealth = 100
    maturities = model.event_times[-1] + 0.1 * np.arange(1, 4)
    bond_props = 0.4 * np.array([0.4, 0.2, 0.4])
    zip_props = 0.6 * np.array([0.1, 0.5, 0.4])
    proportions = np.column_stack((maturities, bond_props, zip_props))
    results: ut.Results = {
        "event times": model.event_times,
        "initial wealth": initial_wealth,
        "maturities, bond and stock proportions": proportions,
    }
    strategy = ap.eval_strategy2(
        initial_wealth=initial_wealth,
        proportions=proportions,
        model=model,
        show_portfolio=False,
    )
    if strategy is None:
        return (ut.result_is_none(), None)

    assert isinstance(strategy, np.ndarray)
    results[_show_portfolio_key(False)] = strategy

    strategy = ap.eval_strategy2(
        initial_wealth=initial_wealth,
        proportions=proportions,
        model=model,
        show_portfolio=True,
    )
    results[_show_portfolio_key(True)] = strategy[0]

    portfolios: list[ap.Portfolio] = strategy[1]
    results["bonds"] = np.array([portfolio.bonds for portfolio in portfolios])
    results["zips"] = np.array([portfolio.zips for portfolio in portfolios])

    results["Is self-financing?"] = tap.is_self_financing(
        portfolios,
        model,
        start=0,
    )

    tolerances: ut.Tolerances = _get_portfolio_tols(
        atol=params.atol, rtol=params.rtol, strategy=strategy[0]
    )
    return (results, tolerances)


def _check_eval_turnover(
    params: _ParametersForTest,
) -> tuple[ut.Results, ut.Tolerances]:
    """Test of a turnover function."""
    model = params.model
    initial_wealth = 100.0
    float_fx_account = tap.make_float_fx_account(initial_wealth, model)
    strategy = float_fx_account[1]
    is_self_financing = tap.is_self_financing(strategy, model, start=0)
    turnover = ap.eval_turnover(strategy, model, start=0)
    if turnover is None:
        return (ut.result_is_none(), None)
    results: ut.Results = {
        "event times": model.event_times,
        "wealth evolution": float_fx_account[0],
        "zips": np.array([portfolio.zips for portfolio in strategy]),
        "Is self-financing?": is_self_financing,
        "turnover": turnover,
    }
    tolerances: ut.Tolerances = (
        {"turnover": dict(atol=params.atol, rtol=params.rtol)}
        if turnover is not None
        else None
    )
    return (results, tolerances)


def _make_myopic_1f(
    params: _ParametersForTest,
) -> tuple[ap.Myopic1F, ut.Results]:
    """Construct Myopic1F class for testing."""
    model = params.model
    mean_reversion = 0.05
    volatilities = 0.1
    mprs = 0.1
    myopic = ap.Myopic1F(
        initial_wealth=100.0,
        model=model,
        mean_reversion=mean_reversion,
        volatilities=volatilities,
        market_prices_risk=mprs,
        relative_risk_aversion=1.0,
    )
    output: ut.Results = {
        "event times": model.event_times,
        "initial wealth": myopic.initial_wealth,
        "mean reversion": myopic.mean_reversion,
        "volatilities": myopic.volatilities,
        "market prices of risk": myopic.market_prices_risk,
        "relative risk aversion": myopic.relative_risk_aversion,
    }
    return (myopic, output)


def _check_myopic_1f_eval_strategy1(
    params: _ParametersForTest,
) -> tuple[ut.Results, ut.Tolerances]:
    """Make test results for `eval_strategy2`."""
    model = params.model
    myopic, results = _make_myopic_1f(params)
    strategy = myopic.eval_strategy1(
        show_portfolio=False,
    )
    if strategy is None:
        return (ut.result_is_none(), None)

    assert isinstance(strategy, np.ndarray)
    results[_show_portfolio_key(False)] = strategy

    strategy = myopic.eval_strategy1(
        show_portfolio=True,
    )
    results[_show_portfolio_key(True)] = strategy[0]

    portfolios: list[ap.Portfolio] = strategy[1]
    results["bonds"] = np.array([portfolio.bonds for portfolio in portfolios])
    results["zips"] = np.array([portfolio.zips for portfolio in portfolios])

    results["Is self-financing?"] = tap.is_self_financing(
        portfolios,
        model,
        start=0,
    )

    tolerances: ut.Tolerances = _get_portfolio_tols(
        atol=params.atol, rtol=params.rtol, strategy=strategy[0]
    )
    return (results, tolerances)


def _check_myopic_1f_eval_strategy2(
    params: _ParametersForTest,
) -> tuple[ut.Results, ut.Tolerances]:
    """Make test results for `eval_strategy2`."""
    model = params.model
    myopic, results = _make_myopic_1f(params)
    strategy = myopic.eval_strategy2(
        show_portfolio=False,
    )
    if strategy is None:
        return (ut.result_is_none(), None)

    assert isinstance(strategy, np.ndarray)
    results[_show_portfolio_key(False)] = strategy

    strategy = myopic.eval_strategy2(
        show_portfolio=True,
    )
    results[_show_portfolio_key(True)] = strategy[0]

    portfolios: list[ap.Portfolio] = strategy[1]
    results["bonds"] = np.array([portfolio.bonds for portfolio in portfolios])
    results["zips"] = np.array([portfolio.zips for portfolio in portfolios])

    results["Is self-financing?"] = tap.is_self_financing(
        portfolios,
        model,
        start=0,
    )

    tolerances: ut.Tolerances = _get_portfolio_tols(
        atol=params.atol, rtol=params.rtol, strategy=strategy[0]
    )
    return (results, tolerances)


def _make_report(
    output_dir: pathlib.Path, params: _ParametersForTest
) -> ut.Report:
    """Collect reports from the module."""
    module_results = [
        (
            (params.model_parameters, None),
            "parameters",
            0,
        ),
        (
            _check_portfolio_eval_zips(params),
            "portfolio_eval_zips",
            0,
        ),
        (
            _check_eval_strategy1(params),
            "eval_strategy1",
            2,
        ),
        (
            _check_eval_strategy2(params),
            "eval_strategy2",
            2,
        ),
        (
            _check_myopic_1f_eval_strategy1(params),
            "myopic_1f_eval_strategy1",
            2,
        ),
        (
            _check_myopic_1f_eval_strategy2(params),
            "myopic_1f_eval_strategy2",
            2,
        ),
        (
            (_check_eval_turnover(params)),
            "eval_turnover",
            2,
        ),
    ]

    module_name = "test_asset_portfolio"
    model_name = "_" + params.model_name + "_"

    return ut.make_module_report(
        module_results,
        output_dir,
        module_name,
        params.atol,
        params.rtol,
        model_name,
    )


def make_report_determ(output_dir: pathlib.Path) -> ut.Report:
    """Collect report for deterministic model."""
    return _make_report(output_dir, _get_params_determ())


def make_report_black(output_dir: pathlib.Path) -> ut.Report:
    """Collect report for Black model."""
    return _make_report(output_dir, _get_params_black())


parametrize_models = pytest.mark.parametrize(
    argnames="model_name",
    argvalues=["determ", "black"],
)


@parametrize_models
def test_parameters(ndarrays_regression, model_name):
    """Run pytest-regressions."""
    params = _get_parameters(model_name)
    ndarrays_regression.check(params.model_parameters)


@parametrize_models
def test_portfolio_eval_zips(ndarrays_regression, model_name):
    """Run pytest-regressions."""
    params = _get_parameters(model_name)
    results = _check_portfolio_eval_zips(params)
    ndarrays_regression.check(results[0], tolerances=results[1])


@parametrize_models
def test_eval_strategy1(ndarrays_regression, model_name):
    """Run pytest-regressions."""
    params = _get_parameters(model_name)
    results = _check_eval_strategy1(params)
    ndarrays_regression.check(results[0], tolerances=results[1])


@parametrize_models
def test_eval_strategy2(ndarrays_regression, model_name):
    """Run pytest-regressions."""
    params = _get_parameters(model_name)
    results = _check_eval_strategy2(params)
    ndarrays_regression.check(results[0], tolerances=results[1])


@parametrize_models
def test_myopic_1f_eval_strategy1(ndarrays_regression, model_name):
    """Run pytest-regressions."""
    params = _get_parameters(model_name)
    results = _check_myopic_1f_eval_strategy1(params)
    ndarrays_regression.check(
        results[0],
        tolerances=results[1],
    )


@parametrize_models
def test_myopic_1f_eval_strategy2(ndarrays_regression, model_name):
    """Run pytest-regressions."""
    params = _get_parameters(model_name)
    results = _check_myopic_1f_eval_strategy2(params)
    ndarrays_regression.check(
        results[0],
        tolerances=results[1],
    )


@parametrize_models
def test_eval_turnover(ndarrays_regression, model_name):
    """Run pytest-regressions."""
    params = _get_parameters(model_name)
    results = _check_eval_turnover(params)
    ndarrays_regression.check(results[0], tolerances=results[1])


@parametrize_models
def test_report(request, model_name) -> None:
    """Make a report for the module."""
    params = _get_parameters(model_name)
    root_dir = request.path.parent.parent
    output_dir = root_dir / "test_prb" / "output"
    report_dir = root_dir / "reports/test_prb"
    report = _make_report(output_dir, params)
    ut.save_report(report, report_dir, info.STUDENT)
