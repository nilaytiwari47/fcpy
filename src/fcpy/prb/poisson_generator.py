r"""Generators for Poisson process and its bridges.

This module provides factory functions for creating generators for 1D Poisson
process and its bridges. A Poisson process $X$ with intensity function
$\lambda(t)\geq 0$ is a positive integer-valued process with unit
jumps:
$$
dX(t) = X(t) - X_{t-} \in \{0,1\}
$$
such that $X(t) - \int_{t_0}^t \lambda(s) ds$ is a martingale.

The module contains the following type aliases:

`type Factory = abc.Callable[[Parameters], pg.Generator]`: A factory of
     generators for a Poisson process.

- `Parameters`: The parameters of a Poisson process.

- `pg.Generator`: A generator for a Poisson process.

`type BridgesFactory = abc.Callable[[Parameters, ut.Array], pg.Generator]`:
     A factory of generators for Poisson bridges.  A Poisson bridge $X$ with
     bridges $(t_1,x_1),\dots,(t_n,x_n)$ is the Poisson process $Y$ conditioned
     to event $Y(t_1) = x_1,\dots,Y(t_n)=x_n$.

- `Parameters`: The parameters of a Poisson process.

- `ut.Array`: A 2D NumPy array of shape `(n,2)`. The first column contains
        strictly increasing vector of bridge times. The second column contains
        the corresponding bridge values. The first bridge time must be strictly
        greater than the initial time.

- `pg.Generator`: A generator for Poisson bridges.

"""

import dataclasses
from collections import abc

import numpy as np

from fcpy.cfl import process_generator as pg
from fcpy.cfl import utils as ut


@dataclasses.dataclass
class Parameters:
    r"""Parameters of a Poisson process with time-dependent intensity.

    A Poisson process $X$ with intensity function $\lambda\geq 0$ is a
    positive integer-valued process with unit jumps:
    $$
        dX(t) = X(t) - X_{t-} \in \{0,1\}
    $$
    such that
    $$
        X(t) - \int_{t_0}^t \lambda(s) ds = X(t) - A(t)(t-t_0)
    $$
    is a martingale, where $A(t) = \frac1{t-t_0} \int_{t_0}^t \lambda(s) ds$ is
        the average intensity function.

    """

    initial_time: float
    """The initial time $t_0$."""
    initial_value: int
    r"""The initial value $X(t_0) \in \{0,1,\dots,\}$."""
    average_rate_function: ut.FloatArrayFunction
    r"""A function  $A(t)$ that returns average intensities for times $t$ such
    that $t\geq t_0$."""


def make_cf(params: Parameters) -> ut.ChFunction:
    r"""Make a CF for a Poisson process.

    Args:
        params (Parameters): The parameters of a Poisson process.

    Returns:
        ut.ChFunction: A characteristic function of a Poisson process $X$:
            $$
            \phi((t_n), (\lambda_n)) = \mathbb{E}\left[
            \exp\left(i \sum_n \lambda_n X(t_n)\right)\right]
            $$.

    """


type Factory = abc.Callable[[Parameters], pg.Generator]
"""A factory of  generators for a 1D Poisson process."""


def make_factory(npaths: int, seed: int | None) -> Factory:
    """Make a factory of generators for a Poisson process.

    Given a NumPy vector of event times, the generator is constructed using
    bridge fillings.

    Args:
        npaths (int): The number of paths.
        seed (int | None): An optional initial seed for NumPy random number
            generator. An integer value can be used for testing to generate
            reproducible paths.

    Returns:
       Factory: A factory of generators for a Poisson process.
    """


type BridgesFactory = abc.Callable[[Parameters, np.ndarray], pg.Generator]
r"""A factory of generators for a Poisson bridges."""


def make_bridges_factory(
    npaths: int, seed: int | None = None
) -> BridgesFactory:
    """Make a factory of generators for Poisson bridges.

    Args:
        npaths (int): The number of paths.
        seed (int | None): An optional initial seed for NumPy random number
            generator. An integer value can be used for testing to generate
            reproducible paths.

    Returns:
        BridgesFactory: A factory of generators for a Poisson bridge process.
    """
