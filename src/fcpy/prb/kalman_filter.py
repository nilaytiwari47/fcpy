"""A family of filters for parameters of stochastic processes."""

from fcpy.cfl import ou_generator as oug
from fcpy.cfl import utils as ut


def make_kalman_stationary(
    params: oug.Parameters,
) -> tuple[ut.ArrayFunction, float]:
    r"""Construct a factory of stationary Kalman filters.

    The **observation** process $X$ evolves in time as

    $$
    dX(t) = \theta(t) dt + dB(t),
    $$

    where the process $\theta$ is a **signal** and $B$ is a standard Brownian
    motion. We assume that $X$ and $\theta$ are independent and that $\theta$ is
    a stationary Ornstein-Uhlenbeck process:

    $$
    d\theta(t) = -\lambda (\theta(t) - L)dt + \sigma dW(t),
    $$
    where

    1. $\lambda \geq 0$ is a mean-reversion rate,
    2. $L$ is a mean-reverting level,
    3. $\sigma > 0$ is the volatility,
    4. $W$ is a standard Brownian motion independent of $B$.

    The initial signal $\theta(0)$ is a Gaussian random variable with mean
    $\widehat{\theta}(0)$ and variance $\gamma$. The value of
    $\widehat{\theta}(0)$ is given as an input. The variance $\gamma$ has the
    stationary value:

    $$
    \gamma = \sqrt{\lambda^2 + \sigma^2} - \lambda
    $$

    In continuous time, the filter $\widehat{\theta}$ is also Ornstein-Uhlenbeck
    process:

    $$
    d\widehat{\theta}(t) = - (\gamma + \lambda)\widehat{\theta}(t) dt
    + \lambda L dt  + \gamma dX(t)
    $$

    Given discrete observations over times $t_0,\dots,t_{N-1}$, the function
    returns Euler's approximation:

    $$
    \begin{align*}
    \widehat{\theta}(t_{n+1}) & = \widehat{\theta}(t_n)(1-(\gamma +
    \lambda)(t_{n+1}-t_n)) + \lambda L (t_{n+1}-t_n) \\
    & \quad + \gamma (X(t_{n+1})-X(t_n))
    \end{align*}
    $$

    Args:
        params (oug.Parameters): The parameters of the signal process $\theta$:

        - `params.rate`: the mean reversion rate $\lambda$,
        - `params.level`: the mean-reverting level $L$,
        - `params.volatility`: the volatility $\sigma$,
        - `params.initial_time`: the initial time $t_0$,
        - `params.initial_value`: the initial value $\widehat{\theta}(t_0)$ of
           the optimal estimate.

    Returns:
        tuple[ut.ArrayFunction,float]: The first element of the `tuple` is a
            function mapping two-dimensional NumPy array $(t_n,X(t_n))$ of
            `(times,observations)` into one-dimensional array
            $(\widehat{\theta}(t_n),)$ of signal estimates.  The input initial
            time $t_0$ should be the same as `params.initial_time`. The second
            element of `tuple` is the standard deviation of the error, that is,
            $$
            \sqrt{\gamma} = \sqrt{\sqrt{\lambda^2 +\sigma^2} - \lambda}.
            $$

    """
