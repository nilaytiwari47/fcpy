r"""Generators for the Ornstein-Uhlenbeck process.

This module provides factory functions for generating sample paths of the
Ornstein-Uhlenbeck (OU) process, its drift and martingale components, and its
bridges.

The OU process $X$ solves the linear stochastic differential equation:
$$
    dX(t) = \lambda (L - X(t)) dt + \sigma dB(t),
$$
where $\lambda \geq 0$ is the mean reversion rate, $L$ is the long-term mean
(level), $\sigma > 0$ is the spot volatility, and $B$ is a standard Brownian
motion.

This module provides three types of generators:

1. Standard OU generator: produces the process $X$.
2. Full OU generator: produces $X$, the drift term $A$, and
  the  martingale term $M$:
$$
A(t) = \lambda \int_{t_0}^t (L-X(s)) ds, \quad M(t) = \sigma B(t).
$$

3. OU bridges generator: produces conditioned paths with fixed values at
   specified times.

"""

import dataclasses
import functools

import numpy as np

from fcpy.cfl import brownian_generator as bg
from fcpy.cfl import data_functions as df
from fcpy.cfl import multi_brownian_generator as mbg
from fcpy.cfl import process_generator as pg
from fcpy.cfl import utils as ut


@dataclasses.dataclass
class Parameters:
    r"""Parameters defining an Ornstein-Uhlenbeck process $X$.

    The OU process $X$ solves the linear SDE:
    $$
        dX(t) = \lambda (L - X(t)) dt + \sigma dB(t)
    $$
    """

    initial_time: float
    r"""Starting time $t_0$ of the process."""
    initial_value: float
    r"""Initial value $X(t_0)$."""
    rate: float
    r"""Mean reversion rate $\lambda \geq 0$."""
    level: float
    r"""Long-term mean $L$."""
    volatility: float
    r"""Diffusion coefficient $\sigma > 0$."""


def _compute_cf(
    times: ut.Array, powers: ut.Array, params: Parameters
) -> complex:
    """Computes the CF for 1D Ornstein-Uhlenbeck process."""
    level_term = params.level * np.sum(powers)
    powers = powers * np.exp(-params.rate * (times - params.initial_time))
    var_function = df.make_average_variance_function(
        initial_time=params.initial_time,
        rate=params.rate,
        volatility=params.volatility,
    )
    brownian_params = bg.Parameters(
        initial_time=params.initial_time,
        initial_value=params.initial_value - params.level,
        average_variance_function=var_function,
    )
    return complex(
        np.exp(1j * level_term) * bg.make_cf(brownian_params)(times, powers)
    )


def make_cf(params: Parameters) -> ut.ChFunction:
    r"""Make the characteristic function for a 1D Ornstein-Uhlenbeck process.

    Args:
        params (Parameters): The parameters of a 1D Ornstein-Uhlenbeck
            process.

    Returns:
        ut.ChFunction: The characteristic function of a 1D Ornstein-Uhlenbeck
            process $X$:
            $$
            \phi((t_n), (\lambda_n)) = \mathbb{E}\left[
            \exp\left(i \sum_n \lambda_n X(t_n)\right)\right]
            $$

    """
    return functools.partial(_compute_cf, params=params)


def _inner_time_func(params: Parameters, event_times: ut.Array) -> ut.Array:
    # in_path[:,0] = e^{-\lambda (t-t_0)}
    times = event_times - params.initial_time
    return np.asarray(np.exp(-params.rate * times))


def _outer_ufunc(params: Parameters, in_path: ut.Array) -> ut.Array:
    assert in_path.shape[1] == 2
    # in_path[:,0] = e^{-\lambda (t-t_0)}
    # in_path[:,1] = Y(t) = e^{\lambda (t-t_0)} (X(t) - L)
    # out_path = X(t) = e^{\lambda (t-t_0)}Y(t) + L
    return in_path[:, 0] * in_path[:, 1] + params.level


def make_generator(
    params: Parameters,
    brownian_factory: bg.Factory,
) -> pg.Generator:
    r"""Creates a generator for Ornstein-Uhlenbeck process paths.

    Constructs a process generator that produces sample paths of the OU
    process by transforming a Brownian motion.

    Args:
        params (Parameters): OU process parameters (initial conditions,
            rate, level, and volatility).
        brownian_factory (bg.Factory): Factory function that creates
            Brownian motion generators. It is used to generate the Brownian
            motion
            $$
                Y(t) = e^{\lambda (t-t_0)} (X(t) - L)
                    = X(t_0) - L + \sigma \int_{t_0}^t e^{\lambda(s-t_0)} dB(s)
            $$
            The OU process $X$ is then constructed from $Y$ as
            $$
                X(t) = L + e^{-\lambda (t-t_0)} Y(t)
            $$
    Returns:
        Generator: A generator yielding OU process paths.  Each path is a
            2D array with shape `(ntimes,1)`, where `ntimes` is the number of
            event times.
    """
    average_variance_function = df.make_average_variance_function(
        params.initial_time, params.rate, params.volatility
    )
    brownian_parameters = bg.Parameters(
        initial_time=params.initial_time,
        initial_value=params.initial_value - params.level,
        average_variance_function=average_variance_function,
    )
    generator = brownian_factory(brownian_parameters)
    inner_time_func = functools.partial(_inner_time_func, params)
    outer_ufunc = functools.partial(_outer_ufunc, params)
    return pg.transform([generator], inner_time_func, outer_ufunc)


def make_full_generator(
    params: Parameters,
    multi_brownian_factory: mbg.Factory,
) -> pg.Generator:
    r"""Creates a generator for OU and its drift and martingale terms.

    Produces the OU process $X$ together with its decomposition into drift and
    martingale components:
    $$
      X(t) - X(t_0) = A(t) + M(t)
      = \lambda \int_{t_0}^t (L - X(s)) ds + \sigma B(t),
    $$
    where $A(t) = \lambda \int_{t_0}^t (L - X(s)) ds$ is the drift and
        $M(t) = \sigma B(t)$ is the martingale.

    Args:
        params (Parameters): OU process parameters (initial conditions,
            rate, level, and volatility).
        multi_brownian_factory (mbg.Factory): Factory of generators for
            multi-dimensional Brownian motions. It is used to generate the
            2-dimensional Brownian motion $(Y,M)$:
            $$
            Y(t) = X(t_0) - L + \sigma \int_{t_0}^t e^{\lambda(s - t_0)} dB(s)
            \quad \text{and} \quad M(t) = \sigma B(t)
            $$

    Returns:
        Generator: A process generator that yields paths with three
            columns:

            - Column 0: The OU process $X$.
            - Column 1: Drift component
              $A(t) = \lambda \int_{t_0}^t (L - X(s)) ds$.
            - Column 2: Martingale component $M(t) = \sigma B(t)$.

            Each path is a 2D array with shape `(ntimes, 3)`.
    """
    rates = np.array([params.rate, 0.0])
    covariances = pow(params.volatility, 2) * np.ones((2, 2))
    average_covariance_function = df.make_average_covariance_function(
        initial_time=params.initial_time, rates=rates, covariances=covariances
    )
    initial_values = np.array([params.initial_value - params.level, 0.0])
    multi_brownian_parameters = mbg.Parameters(
        initial_time=params.initial_time,
        initial_values=initial_values,
        average_covariance_function=average_covariance_function,
    )
    generator = multi_brownian_factory(multi_brownian_parameters)
    inner_time_func = functools.partial(_inner_time_func, params)

    def outer_ufunc(in_path: ut.Array) -> ut.Array:
        assert in_path.shape[1] == 3
        # in_path[:,0] = e^{-\lambda(t-t_0)}
        # in_path[:,1] = Y(t) = e^{\lambda(t-t_)}(X(t) - L)
        # in_path[:,2] = M(t) = \sigma B(t)
        # out_path[:,0] = X(t) = e^{\lambda (t-t_0)}Y(t) + L
        # out_path[:,2] = M(t)
        # out_path[:,1] = X(t) - M(t) - X(t_0)
        out_path = np.empty_like(in_path)
        out_path[:, 0] = in_path[:, 0] * in_path[:, 1] + params.level
        out_path[:, 2] = in_path[:, 2]
        out_path[:, 1] = out_path[:, 0] - out_path[:, 2] - params.initial_value
        return out_path

    return pg.transform([generator], inner_time_func, outer_ufunc)


def make_bridges_generator(
    params: Parameters,
    bridges: ut.Array,
    brownian_bridges_factory: bg.BridgesFactory,
) -> pg.Generator:
    r"""Creates a generator of bridges for a 1D OU process.

    Constructs a generator for OU process paths that are constrained to pass
    through specified values at specified times. This is the OU analogue of
    a Brownian bridge.

    Args:
        params (Parameters): Parameters of a 1D OU process: initial time,
            initial value, mean-reverting rate, long term mean, and volatility.
        bridges (ut.Array): A table `(bridge_times, bridge_values)`. The first
            column contains strictly increasing vector of bridge times. The
            second column contains the corresponding bridge values. The first
            bridge time must be strictly greater than the initial time.
        brownian_bridges_factory (bg.BridgesFactory): Factory for
            Brownian bridge generators. It is used to generate the process of
            Brownian bridges:
            $$
              Y(t) = e^{\lambda (t-t_0)} (X(t) - L)
                   = X(t_0) - L + \sigma \int_{t_0}^t e^{-\lambda(t - s)} dB(s)
            $$
            taking values $Y(t_k) = e^{\lambda (t_k-t_0)}(X(t_k)-L)$ at
            bridge times $t_k$.

    Returns:
        Generator: A process generator that yields OU bridge paths.
            Each path is guaranteed to pass through the specified bridge
            values at the bridge times.

    """
    average_variance_function = df.make_average_variance_function(
        initial_time=params.initial_time,
        rate=params.rate,
        volatility=params.volatility,
    )
    brownian_parameters = bg.Parameters(
        initial_time=params.initial_time,
        initial_value=params.initial_value - params.level,
        average_variance_function=average_variance_function,
    )
    brownian_bridges = bridges.copy()
    # bridges[:,0]: times, bridges[:,1]: values
    brownian_bridges[:, 1] = np.exp(
        params.rate * (bridges[:, 0] - params.initial_time)
    ) * (bridges[:, 1] - params.level)
    generator = brownian_bridges_factory(brownian_parameters, brownian_bridges)
    inner_time_func = functools.partial(_inner_time_func, params)
    outer_ufunc = functools.partial(_outer_ufunc, params)
    return pg.transform([generator], inner_time_func, outer_ufunc)
