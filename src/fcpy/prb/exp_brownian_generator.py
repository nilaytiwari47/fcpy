r"""Generators for exponential Brownian motion and its bridges.

This module provides factory functions for generators of an exponential Brownian
motion and its bridges. An exponential Brownian motion $X$ solves the linear
SDE:
$$
X(t) = X(t_0) + \int_{t_0}^t X(s)\sigma(s)dB(s),
$$
where $t_0$ is an initial time, $X(t_0)$ is an initial value, $\sigma(s)$ is
a deterministic volatility function, and $B$ is a standard Brownian motion.

"""

import dataclasses

from fcpy.cfl import brownian_generator as bg
from fcpy.cfl import process_generator as pg
from fcpy.cfl import utils as ut


@dataclasses.dataclass
class Parameters(bg.Parameters):
    r"""Parameters of an exponential Brownian motion.

    An exponential Brownian motion $X$ evolves as
    $$
        dX(t) = X(t) \sigma(t)dB(t),
    $$
    or, in the integral form,
    $$
        X(t) = X(t_0) + \int_{t_0}^t X(s) \sigma(s)dB(s).
    $$
    Here $t_0$ is the initial time, $X(t_0)>0$ is the initial value,
    $\sigma(s)$ is a deterministic volatility function, and $B$ is a standard
    Brownian motion.

    """


def make_cf_log(params: Parameters) -> ut.ChFunction:
    r"""Make the CF for the log of exponential Brownian motion.

    Args:
        params (Parameters): The parameters of an exponential  Brownian
            motion.

    Returns:
        ut.ChFunction: The characteristic function $\phi$ of the log of an
            exponential Brownian motion $X$:
            $$
            \phi((t_n), (\lambda_n)) = \mathbb{E}\left[
            \exp\left(i \sum_n \lambda_n \log X(t_n)\right)\right]
            $$

    """


def make_generator(
    params: Parameters,
    brownian_factory: bg.Factory,
) -> pg.Generator:
    """Make a generator of exponential Brownian motion.

    Args:
        params (Parameters): Parameters of an exponential Brownian motion.
        brownian_factory (bg.Factory): Factory function that creates
            generators for 1D Brownian motions.

    Returns:
        pg.Generator: A generator yielding paths of an exponential Brownian
            motion.

    """


def make_bridges_generator(
    params: Parameters,
    bridges: ut.Array,
    brownian_bridges_factory: bg.BridgesFactory,
) -> pg.Generator:
    """Build a generator of bridges for an exponential Brownian motion.

    Args:
        params (Parameters): Parameters of exponential Brownian motion.
        bridges (ut.Array):  A table `(bridge_times, bridge_values)`. The first
            column contains strictly increasing vector of bridge times. The
            second column contains the corresponding bridge values. The first
            bridge time must be strictly greater than the initial time.
        brownian_bridges_factory (bg.BridgesFactory): Factory
            function that creates generators for 1D Brownian bridges.

    Returns:
        pg.Generator: A generator of bridges for an exponential Brownian
            motion.

    """
