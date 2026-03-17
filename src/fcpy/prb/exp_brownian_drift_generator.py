r"""Generators for exponential Brownian motion with drift and its bridges.

This module provides factory functions for generators of an exponential Brownian
motion with drift and its bridges. An exponential Brownian motion $X$ with drift
solves the linear SDE:
$$
X(t) = X(t_0) + \int_{t_0}^t X(s)\left(\mu(s)ds + \sigma(s)dB(s)\right),
$$
where $t_0$ is an initial time, $X(t_0)$ is an initial value, $\mu(t)$ and
$\sigma(t)$ are deterministic drift and volatility functions, and $B$ is a
standard Brownian motion.

"""

import dataclasses

from fcpy.cfl import brownian_drift_generator as bdg
from fcpy.cfl import brownian_generator as bg
from fcpy.cfl import process_generator as pg
from fcpy.cfl import utils as ut


@dataclasses.dataclass
class Parameters(bdg.Parameters):
    r"""Parameters of an exponential Brownian motion with drift.

    An exponential Brownian motion with drift $X$ evolves as
    $$
    dX(t) = X(t) \left(\mu(t) dt + \sigma(t)dB(t)\right),
    $$
    or, in the integral form,
    $$
    X(t) = X(t_0) + \int_{t_0}^t X(s) \left(\mu(s) ds + \sigma(s)dB(s)\right).
    $$
    Here $t_0$ is the initial time, $X(t_0)>0$ is the initial value,
    $\mu(t)$ and $\sigma(t)$ are deterministic drift and volatility functions,
    and $B$ is the standard Brownian motion.

    """


def make_cf_log(params: Parameters) -> ut.ChFunction:
    r"""Make the CF for the log of exponential Brownian motion with drift.

    Args:
        params (Parameters): The parameters of an exponential  Brownian
            motion with drift.

    Returns:
        ut.ChFunction: The characteristic function $\phi$ of the log of an
            exponential Brownian motion with drift $X$:
            $$
            \phi((t_n), (\lambda_n)) = \mathbb{E}\left[
            \exp\left(i \sum_n \lambda_n \log X(t_n)\right)\right]
            $$

    """


def make_generator(
    params: Parameters,
    brownian_factory: bg.Factory,
) -> pg.Generator:
    r"""Build a generator for an exponential Brownian motion with drift.

    Args:
        params (Parameters): The parameters of exponential
            Brownian motion with drift.
        brownian_factory (bg.Factory): A factory for Brownian
            motion generators.

    Returns:
        pg.Generator: A generator of exponential Brownian motion with
            drift.
    """


def make_bridges_generator(
    params: Parameters,
    bridges: ut.Array,
    brownian_bridges_factory: bg.BridgesFactory,
) -> pg.Generator:
    """Construct a generator of bridges for an exponential Brownian with drift.

    Args:
        params (Parameters): The parameters of exponential
            Brownian motion with drift.
        bridges (ut.Array):  A table `(bridge_times, bridge_values)`. The first
            column contains strictly increasing vector of bridge times. The
            second column contains the corresponding bridge values. The first
            bridge time must be strictly greater than the initial time.
        brownian_bridges_factory (bg.BridgesFactory): Factory
            function that creates generators for 1D Brownian bridges.

    Returns:
        pg.Generator: A generator of bridges for an exponential Brownian motion
            with drift.

    """
