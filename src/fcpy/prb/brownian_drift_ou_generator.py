r"""Generators for a 1D diffusion with OU drift and constant volatility.

The diffusion evolves in time as
$$
X(t) = X(t_0) + \int_{t_0}^t Y(s)ds + \sigma B(t),
$$
where the drift rate $Y$ is an OU process:
$$
Y(t) = Y(t_0) + \int_{t_0}^t \lambda (L - Y(s)) ds + \kappa dW(t)
$$
and $B$ and $W$ are standard Brownian motions with zero initial values:
$B(t_0) = W(t_0) = 0$, and constant correlation
$$
\rho = \frac{dB(t)dW(t)}{dt} \in [0,1].
$$
The diffusion of this type appears in Kim-Omberg model.

"""

import dataclasses

from fcpy.cfl import multi_brownian_generator as mbg
from fcpy.cfl import ou_generator as oug
from fcpy.cfl import process_generator as pg
from fcpy.cfl import utils as ut


@dataclasses.dataclass
class Parameters:
    r"""Parameters for a diffusion with OU drift and constant volatility.

    The diffusion evolves in time as
    $$
       X(t) = X(t_0) + \int_{t_0}^t Y(s)ds + \sigma B(t),
    $$
    where the drift rate $Y$ is an OU process:
    $$
        Y(t) = Y(t_0) + \int_{t_0}^t \lambda (L - Y(s)) ds + \kappa dW(t)
    $$
    and $B$ and $W$ are standard Brownian motions with zero initial values:
    $B(t_0) = W(t_0) = 0$, and constant correlation
    $$
        \rho = \frac{dB(t)dW(t)}{dt} \in [0,1].
    $$

    """

    initial_value: float
    r"""The initial value $X(t_0)$."""
    drift_params: oug.Parameters
    r"""The parameters of the OU drift rate process $Y$: the initial time $t_0$,
    the initial value $Y(t_0)$, the mean-reversion rate $\lambda > 0$, the
    long-term mean $L$, and the diffusion coefficient $\kappa > 0$."""
    volatility: float
    r"""The diffusion coefficient $\sigma>0$ of $X$."""
    correlation: float
    r"""The correlation coefficient $\rho$ taking values in [0,1]."""


def make_cf(params: Parameters) -> ut.ChFunction:
    r"""Make the CF for a diffusion with OU drift and constant volatility.

    Computes the characteristic function for the 3-dimensional process $Z =
    (X,Y,A)$, where the diffusion $X$ and its drift rate $Y$ are explained in
    `Parameters` and $A$ is the drift of $X$:
    $$
    A(t) = \int_{t_0}^t Y(s)ds.
    $$

    Args:
        params (Parameters): The parameters of $X$ and $Y$.

    Returns:
        ut.ChFunction: The characteristic function $\phi$ of $Z = (X,Y,A)$:
            $$
            \phi((t_n), (\lambda_n)) = \mathbb{E}\left[
            \exp\left(i \sum_n \langle \lambda_n, Z(t_n)\rangle \right)\right],
            \quad t_n\geq t_0, \; \lambda_n \in \mathbb{R}^3,
            $$
            where $\langle x, y\rangle$ is the scalar product on $\mathbb{R}^3$.


    """


def make_generator(
    params: Parameters,
    multi_brownian_factory: mbg.Factory,
) -> pg.Generator:
    r"""Creates a generator for the 3-dimensional process $(X,Y,A)$.

    Produces the diffusion
    $$
        X(t) = X(t_0) + \int_{t_0}^t Y(s)ds + \sigma B(t),
    $$
    together with the drift rate OU process
    $$
        Y(t) = Y(t_0) + \int_{t_0}^t \lambda (L - Y(s)) ds + \kappa W(t)
    $$
    and the drift process
    $$
        A(t) = \int_{t_0}^t Y(s)ds.
    $$ 

    Args:
        params (Parameters): The parameters of $X$ and $Y$. 
        multi_brownian_factory (mbg.Factory): Factory for generators of 
            multi-dimensional Brownian motions. The factory is used to
            generate the 3-dimensional Brownian motion $Z$:
            $$
            \begin{align*}
                Z_0(t) = \sigma B(t),\quad
                Z_1(t) = \kappa W(t), \quad
                Z_2(t) = \kappa \int_{t_0}^t e^{\lambda (s-t_0)} dW(s).
            \end{align*}
            $$   
            The output process $(X,Y,A)$ is related to $Z$ by the
            formulas:
            $$
            \begin{align*}   
                Y(t) &= L + e^{-\lambda (t-t_0)}(Y(t_0)-L) + e^{-\lambda
                (t-t_0)} Z_2(t), \\   
                A(t) &= L(t-t_0) + \frac1{\lambda}
                      \left(Y(t_0)-Y(t) + Z_1(t) \right)\\
                    &= L(t-t_0) +
                       \frac1{\lambda}\left(1 - e^{-\lambda (t-t_0)}\right)
                        \left(Y(t_0)-L\right)
                      + \frac1\lambda \left(Z_1(t) - e^{-\lambda(t-t_0)}Z_2(t)
                        \right)\\
                X(t) &= X(t_0) + A(t) + Z_0(t) \\
                     &= X(t_0) + L(t-t_0) + \frac1{\lambda}
                        \left(1 - e^{-\lambda (t-t_0)}\right)
                        \left(Y(t_0)-L\right)
                      + Z_0(t) + \frac1\lambda \left(Z_1(t) -
                        e^{-\lambda(t-t_0)}Z_2(t)\right).
            \end{align*}
            $$    

    Returns:
        Generator: A process generator that yields paths with three
            columns:

            - Column 0: The diffusion $X$.
            - Column 1: The OU process $Y$.
            - Column 2: The drift component $A(t) = \int_0^t Y(s) ds$.

            Each path is a 2D array with shape `(ntimes, 3)`.

    """
