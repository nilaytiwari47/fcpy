r"""Generator for multi-dimensional Ornstein-Uhlenbeck process.

This module provides factory functions to construct generators for
multi-dimensional Ornstein-Uhlenbeck process with constant coefficients. A
$d$-dimensional OU process $X$ solves the linear SDE
$$
  dX(t) = \Lambda (L - X(t)) dt + \Sigma(t)dB(t),
$$
where $\Lambda = \mathop{\rm Diag}(\lambda)$ is a diagonal matrix whose diagonal
elements $\lambda = (\lambda_1,\dots, \lambda_d)$ are positive mean reversion
rates, $L = (L_1,\dots,L_d)$ is the vector of long-term means (mean-reversion
levels), $B$ is a $d$-dimensional standard Brownian motion and $\Sigma$ is a $d
\times d$ volatility matrix.

"""

import dataclasses

from fcpy.cfl import multi_brownian_generator as mbg
from fcpy.cfl import process_generator as pg
from fcpy.cfl import utils as ut


@dataclasses.dataclass
class Parameters:
    r"""Parameters of a $d$-dimensional Ornstein-Uhlenbeck process.

    A $d$-dimensional OU process $X$ solves the SDE:
    $$
      dX(t) = \Lambda (L - X(t)) dt + \Sigma(t)dB(t),
    $$
    where $\Lambda = \mathop{\rm Diag}(\lambda)$ is a diagonal matrix whose
    diagonal elements $\lambda = (\lambda_1,\dots, \lambda_d)$ are positive mean
    reversion rates, $L = (L_1,\dots,L_d)$ is the vector of long-term means
    (mean-reversion levels), $B$ is a $d$-dimensional standard Brownian motion
    and $\Sigma$ is a $d \times d$ volatility matrix. The spot covariance matrix
    is $C = \Sigma \Sigma^T$.
    """

    initial_time: float
    "The initial time $t_0$"
    initial_values: ut.Array
    """The vector of initial values $X(t_0)$ as a 1D NumPy array of shape
       `(d,)`.
    """
    rates: ut.Array
    r"""The vector of positive mean reversion rates $\lambda$ as a 1D NumPy
        array of shape `(d,)`.
    """
    levels: ut.Array
    """The vector of mean reversion levels $L$ as a 1D NumPy array of shape
       `(d,)`.
    """
    covariances: ut.Array
    """The spot covariance matrix $C$ as a 2D NumPy array of shape `(d,d)`"""


def make_cf(params: Parameters) -> ut.ChFunction:
    r"""Make the CF for a multi-dimensional Ornstein-Uhlenbeck process.

    Args:
        params (mog.Parameters): The parameters of a multi-dimensional
            Ornstein-Uhlenbeck process.

    Returns:
        ut.ChFunction: The characteristic function for a $d$-dimensional
            Ornstein-Uhlenbeck process $X$:
            $$
              \phi((t_n), (\lambda_n)) = \mathbb{E}\left[
              \exp\left(i \sum_n \langle \lambda_n, X(t_n)\rangle
              \right)\right],
              \quad t_n\geq t_0, \; \lambda_n \in \mathbb{R}^d,
            $$
            where $\langle x, y\rangle$ is the scalar product on $\mathbb{R}^d$.

    """


def make_generator(
    params: Parameters,
    multi_brownian_factory: mbg.Factory,
) -> pg.Generator:
    r"""Construct a generator for a multi-dimensional OU process.

    Args:
        params (Parameters): The parameters of a multi-dimensional OU process.
        multi_brownian_factory (mbg.Factory): Factory function
            that creates $d$-dimensional Brownian motion
            $$
              Y(t) = e^{\Lambda (t-t_0)} (X(t) - L)
              = X(t_0) - L + \sigma \int_{t_0}^t
              e^{\Lambda(s-t_0)} dB(s)
            $$
            The OU process $X$ is then constructed from $Y$ as
            $$
              X(t) = L + e^{-\Lambda (t-t_0)} Y(t).
            $$
    Returns:
        pg.Generator: A generator of paths for multi-dimensional OU
            process.

    """
