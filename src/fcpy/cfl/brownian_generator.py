r"""Generators for Brownian motion and its bridges.

This module provides factory functions for generators of a 1D Brownian motion
and its bridges. A Brownian motion $X$ evolves as
$$
X(t) = X(t_0) + \int_{t_0}^t \sigma(s)dB(s),
$$
where $t_0$ is an initial time, $X(t_0)$ is an initial value, $\sigma(s)$ is
a deterministic volatility function, and $B$ is a standard Brownian motion.

The module contains the following type aliases:

`type Factory = abc.Callable[[Parameters], pg.Generator]`: A factory of
generators for a 1D Brownian motion.

- `Parameters`: The parameters of a 1D Brownian motion.

- `pg.Generator`: A generator of a 1D Brownian motion.

`type BridgesFactory = abc.Callable[[Parameters, ut.Array], pg.Generator]`: A
factory of generators for 1D Brownian bridges.  A Brownian bridge $X$ with
bridges $(t_n,x_n)$ is a Brownian motion $Y$ conditioned to the event $Y(t_n) =
x_n$.

- `Parameters`: The parameters of a Brownian motion.

- `ut.Array`: A table `(bridge_time, bridge_value)`. The column of bridge times
is strictly increasing and its first element is strictly greater than the
initial time.

- `pg.Generator`: A generator of 1D Brownian bridges.

"""

import dataclasses
import functools
from collections import abc

import numpy as np

from fcpy.cfl import _brownian_generator as _bg
from fcpy.cfl import process_generator as pg
from fcpy.cfl import utils as ut


@dataclasses.dataclass
class Parameters:
    r"""Parameters of a 1D Brownian motion with time-dependent volatility.

    A Brownian motion $X$ evolves as
    $$
    X(t) = X(t_0) + \int_{t_0}^t \sigma(s)dB(s),
    $$
    where $t_0$ is the initial time, $X(t_0)$ is the initial value, $\sigma(s)$
    is a deterministic volatility function, and $B$ is a standard Brownian
    motion.

    """

    initial_time: float
    """The initial time $t_0$."""
    initial_value: float
    """The initial value $X(t_0)$."""
    average_variance_function: ut.FloatArrayFunction
    r"""A function that returns average variances
    $$
    V(t) = \frac{1}{t-t_0} \int_{t_0}^t \sigma^2(s) ds
    $$
    for times $t$ such that $t\geq t_0$."""


def _compute_cf(
    times: ut.Array, powers: ut.Array, params: Parameters
) -> complex:
    """Computes the CF for 1D Brownian motion."""
    mean = params.initial_value * np.sum(powers)
    variances = params.average_variance_function(times) * (
        times - params.initial_time
    )
    min_vars = np.minimum(variances[:, None], variances[None, :])
    variance = powers @ min_vars @ powers
    return complex(np.exp(1j * mean - 0.5 * variance))


def make_cf(params: Parameters) -> ut.ChFunction:
    r"""Make the characteristic function for a 1D Brownian motion.

    Args:
        params (Parameters): The parameters of a Brownian motion.

    Returns:
        ut.ChFunction: The characteristic function $\phi$ of a 1D Brownian
            motion $X$:
            $$
            \phi((t_n), (\lambda_n)) = \mathbb{E}\left[
            \exp\left(i \sum_n \lambda_n X(t_n)\right)\right]
            $$

    """
    return functools.partial(_compute_cf, params=params)


type Factory = abc.Callable[[Parameters], pg.Generator]
"""A factory of  generators for a 1D Brownian motion."""


def _build_generator(
    params: Parameters, npaths: int, rng: np.random.Generator
) -> pg.Generator:
    """Build a generator of a 1D Brownian motion."""
    return _bg.Generator(
        initial_time=params.initial_time,
        initial_value=params.initial_value,
        average_variance_function=params.average_variance_function,
        npaths=npaths,
        rng=rng,
    )


def make_factory(
    npaths: int,
    seed: int | None,
) -> Factory:
    """Make a factory of generators for a 1D Brownian motion.

    Given a NumPy vector of event times, the generator is constructed using
    bridge fillings.

    Args:
        npaths (int): The number of paths.
        seed (int | None): An optional initial seed for NumPy random number
            generator. An integer value can be used for testing to generate
            reproducible paths.

    Returns:
       Factory: A factory of generators for a 1D Brownian motion.
    """
    if npaths <= 0:
        raise ValueError(f"number of paths must be positive, got {npaths}")

    rng = np.random.default_rng(seed)
    return functools.partial(
        _build_generator,
        npaths=npaths,
        rng=rng,
    )


type BridgesFactory = abc.Callable[[Parameters, ut.Array], pg.Generator]
"""A factory of generators for 1D Brownian bridges."""


def _build_bridges_generator(
    params: Parameters,
    bridges: ut.Array,
    npaths: int,
    rng: np.random.Generator,
) -> pg.Generator:
    """Build a generator of 1D Brownian bridges."""
    if len(bridges) == 0:
        raise ValueError("bridge times and bridge values must be non-empty")
    if bridges.ndim != 2 or bridges.shape[1] != 2:
        raise ValueError("bridges must be a 2D array with shape (n, 2)")
    if bridges[0, 0] <= params.initial_time:
        raise ValueError("first bridge time must be greater than initial time ")
    if not np.all(bridges[:-1, 0] < bridges[1:, 0]):
        raise ValueError("bridge times must be strictly increasing")

    return _bg.BridgesGenerator(
        initial_time=params.initial_time,
        initial_value=params.initial_value,
        average_variance_function=params.average_variance_function,
        bridge_times=bridges[:, 0],
        bridge_values=bridges[:, 1],
        npaths=npaths,
        rng=rng,
    )


def make_bridges_factory(
    npaths: int,
    seed: int | None = None,
) -> BridgesFactory:
    """Make a factory of generators for 1D Brownian bridges.

    Args:
        npaths (int): The number of paths.
        seed (int | None): An optional initial seed for NumPy random number
            generator. An integer value can be used for testing to generate
            reproducible paths.

    Returns:
        BridgesFactory: A factory of generators for 1D Brownian bridges.
    """
    if npaths <= 0:
        raise ValueError(f"number of paths must be positive, got {npaths}")

    rng = np.random.default_rng(seed)
    return functools.partial(
        _build_bridges_generator,
        npaths=npaths,
        rng=rng,
    )
