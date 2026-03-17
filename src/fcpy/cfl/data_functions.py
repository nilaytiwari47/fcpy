"""Data curves."""

import dataclasses
import functools

import numpy as np

from fcpy.cfl import utils as ut


@dataclasses.dataclass
class CashFlow:
    r"""Cash flow at fixed rate over regular time intervals.

    This class describes the constant cash flow taking place at the fixed rate
    $r$ over $M$ periods. The value of the coupon is $N r \delta t$.

    """

    notional: float
    """A notional amount $N$."""

    rate: float
    """A fixed interest rate $r$."""

    period: float
    r"""The interval $\delta t$ between two payments as year fraction."""

    npayments: int
    """The total number of payments $M$."""


@dataclasses.dataclass
class Swap(CashFlow):
    r"""Interest rate swap.

    This class describes the parameters of interest rate swap. One side makes
    fixed payments according to simple fixed `CashFlow` and another side makes
    float payments according to the market float interest rate.
    """

    pay_float: bool
    """ The side of the contract. If True, then we pay float and receive
    fixed. If False, then we pay fixed and receive float."""


def _safe_expm1_ratio(arg: ut.Array) -> ut.Array:
    """Compute np.expm1(arg) / arg with a fill value of 1.0 for arg ~ 0."""
    arg = np.asarray(arg)
    mask = np.isclose(arg, 0.0)
    result = np.ones_like(arg, dtype=float)
    result[~mask] = np.expm1(arg[~mask]) / arg[~mask]
    return result


def make_swap_params(cash_flow: CashFlow, pay_float: bool) -> Swap:
    """Compute swap parameters from `cash_flow`."""
    return Swap(
        notional=cash_flow.notional,
        rate=cash_flow.rate,
        period=cash_flow.period,
        npayments=cash_flow.npayments,
        pay_float=pay_float,
    )


# data functions for time-dependent Brownian motions.
def _compute_average_drift(
    times: ut.FloatOrArray,
    initial_time: float,
    rate: float,
    drift: float,
) -> ut.Array:
    """Computes an array of average drifts."""
    arg = rate * (times - initial_time)
    ratio = _safe_expm1_ratio(np.asarray(arg))
    return drift * ratio


def make_average_drift_function(
    initial_time: float,
    rate: float,
    drift: float,
) -> ut.FloatArrayFunction:
    r"""Make a function computing average drifts.

    The average drift function has the form

    $$
        A(t) = \frac1{t-t_0}\int_{t_0}^t e^{\lambda(s-t_0)} \mu ds
             = \mu \frac{e^{\lambda(t-t_0)}-1}{\lambda(t-t_0)},
             \quad t\geq t_0.
    $$

    If the rate $\lambda = 0$, the formula simplifies to $A(t) = \mu$.  The
    implementation is numerically stable for small values of $\lambda(t-t_0)$.

    Args:
        initial_time (float): The initial time $t_0$.
        rate (float): The mean-reversion rate $\lambda \geq 0$.
        drift (float): The spot drift $\mu$.

    Returns:
        ut.FloatArrayFunction: A function that returns average drifts $A(t)$
            for times $t$ such that $t\geq t_0$.

    """
    assert rate >= 0.0

    return functools.partial(
        _compute_average_drift,
        initial_time=initial_time,
        rate=rate,
        drift=drift,
    )


def _compute_average_variance(
    times: ut.FloatOrArray,
    initial_time: float,
    rate: float,
    volatility: float,
) -> ut.Array:
    """Computes an array of average variances."""
    arg = 2.0 * rate * (times - initial_time)
    ratio = _safe_expm1_ratio(np.asarray(arg))
    return pow(volatility, 2) * ratio


def make_average_variance_function(
    initial_time: float,
    rate: float,
    volatility: float,
) -> ut.FloatArrayFunction:
    r"""Make a function computing average variances.

    The average variance function has the form
    $$
        V(t) = \sigma^2 \frac{e^{2\lambda(t-t_0)}-1}{2\lambda(t-t_0)},
        \quad t\geq t_0.
    $$
    This is the average variance for the time-dependent Brownian motion
    $$
        X(t) = X(t_0) + \sigma \int_{t_0}^t e^{\lambda(s-t_0)} dB(s),
    $$
    where $t_0$ is the initial time, $\lambda$ is the mean-reversion rate,
    $\sigma$ is the volatility, and $B$ is a standard Brownian motion. If the
    rate $\lambda = 0$, the formula simplifies to $V(t) = \sigma^2$.  The
    implementation is numerically stable for small values of $\lambda(t-t_0)$.

    Args:
        initial_time (float): The initial time $t_0$.
        rate (float): The mean-reversion rate $\lambda \geq 0$.
        volatility (float): The spot volatility $\sigma \geq 0$.

    Returns:
        ut.FloatArrayFunction: A function that returns average variances $V(t)$
            for times $t$ such that $t\geq t_0$.

    """
    assert rate >= 0.0
    assert volatility >= 0.0

    return functools.partial(
        _compute_average_variance,
        initial_time=initial_time,
        rate=rate,
        volatility=volatility,
    )


def _compute_average_covariance(
    times: ut.FloatOrArray,
    initial_time: float,
    rates: ut.Array,
    covariances: ut.Array,
) -> ut.Array:
    """Computes an array of average covariance matrices."""
    times = np.asarray(times)
    if times.ndim:
        times = times[:, None, None]
    arg = (times - initial_time) * np.add.outer(rates, rates)
    ratio = _safe_expm1_ratio(arg)
    return ratio * covariances


def make_average_covariance_function(
    initial_time: float,
    rates: ut.Array,
    covariances: ut.Array,
) -> ut.FloatArrayFunction:
    r"""Make a function computing average covariance matrices.

    The $(i,j)$ element of the matrix has the form
    $$
        C_{ij}(t) = C_{ij}(t_0) \frac{1}{(\lambda_i+\lambda_j)(t-t_0)}
            \left(e^{(\lambda_i + \lambda_j)(t-t_0)}-1\right).
    $$
    It is the average covariance matrix of the time-dependent $d$-dimensional
    Brownian motion
    $$
        X(t) = X(t_0) + \int_{t_0}^t e^{\Lambda(s-t_0)} \Sigma dB(s)
    $$
    where $\Lambda = \mathop{\rm Diag}(\lambda)$ is a diagonal matrix whose
    diagonal elements $\lambda = (\lambda_1,\dots, \lambda_d)$ are positive mean
    reversion rates, $B$ is a $d$-dimensional standard Brownian motion, and
    $\Sigma$ is a $d \times d$ constant volatility matrix. The spot covariance
    matrix is $C(t_0) = \Sigma \Sigma^T$.

    Args:
        initial_time (float): The initial time $t_0$.
        rates (ut.Array): Positive mean-reversion rates
            $\lambda = (\lambda_1,\dots,\lambda_d)$ given as 1D NumPy array
            of shape `(d,)`.
        covariances (ut.Array): The spot covariance matrix $C(t_0)$ given as
            as a 2D NumPy array of shape `(d,d)`.

    Returns:
        ut.FloatArrayFunction: A function that returns average covariance
            matrices $C(t)$ for times $t$ such that $t\geq t_0$. If $t$ is a
            vector of length `ntimes`, then the returned array has shape
            `(ntimes,d,d)`.

    """
    assert np.all(rates >= 0.0)
    assert np.allclose(covariances, covariances.T)
    assert np.all(np.linalg.eigvalsh(covariances) >= -1e-7)

    return functools.partial(
        _compute_average_covariance,
        initial_time=initial_time,
        rates=rates,
        covariances=covariances,
    )
