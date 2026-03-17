r"""Generators for multi-dimensional Brownian motion.

This module provides factory functions to construct generators for
multi-dimensional Brownian motion with independent and correlated
components. A $d$-dimensional Brownian motion $X$ evolves as
$$
        X(t) = X(t_0) + \int_{t_0}^t \Sigma(s) dB(s),
$$
where $B$ is a $d$-dimensional standard Brownian motion and $\Sigma(t)$ is
a $d \times d$ volatility matrix.

The module contains the following type aliases:

`type Factory = abc.Callable[[Parameters], pg.Generator]`: A factory of
generators for a multi-dimensional Brownian motion with correlated components.


 - `Parameters`: The parameters of a multi-dimensional Brownian motion with
       correlated components.

 - `pg.Generator`: A generator for a multi-dimensional Brownian motion with
   correlated components.

"""

import dataclasses
import functools
from collections import abc

import numpy as np

from fcpy.cfl import _multi_brownian_generator as _mbg
from fcpy.cfl import brownian_generator as bg
from fcpy.cfl import process_generator as pg
from fcpy.cfl import utils as ut


@dataclasses.dataclass
class Parameters:
    r"""Parameters of a $d$-dimensional correlated Brownian motion.

    A $d$-dimensional Brownian motion $X$ evolves as
    $$
        X(t) = X(t_0) + \int_{t_0}^t \Sigma(s) dB(s),
    $$
    where $B$ is a $d$-dimensional standard Brownian motion and $\Sigma(t)$ is
    a $d \times d$ volatility matrix. The spot covariance matrix is
    $C(t) = \Sigma(t) \Sigma(t)^T$.
    """

    initial_time: float
    """The initial time $t_0$."""
    initial_values: ut.Array
    """The vector of initial values $X(t_0)$ is a 1D NumPy array of shape
       $(d,)$.
    """
    average_covariance_function: ut.FloatArrayFunction
    r"""The average covariance function $V$.

    For a 1D array of times $t_1, \dots, t_n$, this callable returns a 3D
    array of shape $(n, d, d)$ containing the average covariance matrices
    $$
        V(t_k) = \frac{1}{t_k-t_0} \int_{t_0}^{t_k} C(s) ds
    $$
    for each time $t_k$.
    """


def _compute_cf(
    times: ut.Array,
    powers: ut.Array,
    params: Parameters,
) -> complex:
    """Computes the CF for a multi-dimensional Brownian motion."""
    mean = np.sum(powers @ params.initial_values, axis=0)
    total_covar = params.average_covariance_function(times) * (
        times[:, None, None] - params.initial_time
    )
    mask = times[None, :, None, None] <= times[:, None, None, None]
    covar = total_covar[None, :] * mask + total_covar[:, None] * (~mask)
    variance = np.einsum("ni,mj,nmij->", powers, powers, covar)
    arg = 1j * mean - 0.5 * variance
    return complex(np.exp(arg))


def make_cf(
    params: Parameters,
) -> ut.ChFunction:
    r"""Make the CF for a multi-dimensional Brownian motion.

    Args:
        params (mbg.Parameters): The parameters of a
            multi-dimensional Brownian motion with correlated components.

    Returns:
        ut.ChFunction: The characteristic function $\phi$ for a
            $d$ Brownian motion $X$:
            $$
            \phi((t_n), (\lambda_n)) = \mathbb{E}\left[
            \exp\left(i \sum_n \langle \lambda_n, X(t_n)\rangle \right)\right],
            \quad t_n\geq t_0, \; \lambda_n \in \mathbb{R}^d,
            $$
            where $\langle x, y\rangle$ is the scalar product on $\mathbb{R}^d$.

    """
    return functools.partial(_compute_cf, params=params)


type Factory = abc.Callable[[Parameters], pg.Generator]
"""A factory of  generators for correlated Brownian motions."""


def _build_generator(
    params: Parameters,
    brownian_factory: bg.Factory,
) -> pg.Generator:
    """Build a generator for correlated Brownian motions."""
    return _mbg.Generator(
        initial_time=params.initial_time,
        initial_values=params.initial_values,
        average_covariance_function=params.average_covariance_function,
        brownian_factory=brownian_factory,
    )


def make_factory(brownian_factory: bg.Factory) -> Factory:
    """Make a factory of generators for a correlated Brownian motions.

    Given a NumPy vector of event times, the generator is constructed from
    independent Brownian motions using rotations of increments between event
    times.

    Args:
        brownian_factory (bg.Factory): Factory for 1D Brownian motion used in
            the construction.

    Returns:
        Factory: A factory of generators for a multi-dimensional Brownian motion
            with correlated components.

    """
    return functools.partial(
        _build_generator, brownian_factory=brownian_factory
    )


def make_independent_generator(
    initial_time: float,
    initial_values: ut.Array,
    average_variance_functions: abc.Sequence[ut.FloatArrayFunction],
    brownian_factory: bg.Factory,
) -> pg.Generator:
    """Construct a generator for Brownian motion with independent components.

    Each component is produced by calling the provided brownian generator
    with its own `Parameters`.

    Args:
        initial_time (float): Common initial time for all components.
        initial_values (ut.Array): Initial values for each component;
            its length defines the dimension.
        average_variance_functions (abc.Sequence[ut.FloatArrayFunction]): Per
            component average variance functions; must have the same length as
            `initial_values`.
        brownian_factory (bg.Factory): Factory for 1D Brownian
            motion.

    Returns:
        pg.Generator: A generator that produces paths of Brownian
            motion with independent components.

    """
    if len(initial_values) != len(average_variance_functions):
        raise ValueError("""Initial values and variance functions have different
        sizes""")

    generators = [
        brownian_factory(
            bg.Parameters(
                initial_time, initial_value, average_variance_function
            )
        )
        for initial_value, average_variance_function in zip(
            initial_values, average_variance_functions
        )
    ]

    return pg.transform(
        generators, inner_time_func=None, outer_ufunc=lambda path: path
    )
