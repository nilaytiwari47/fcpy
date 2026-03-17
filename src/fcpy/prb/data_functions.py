"""Data curves."""

from fcpy.cfl import utils as ut


def make_average_ou_drift_function(
    initial_time: float,
    initial_value: float,
    rate: float,
    level: float,
) -> ut.FloatArrayFunction:
    r"""Make a function computing average drifts of an OU process.

    The average drift function has the form
    $$
        A(t) = L + \frac{1-e^{-\lambda(t-t_0)}}{\lambda(t-t_0)}(A(t_0)-L),
        \quad t\geq t_0.
    $$
    This represents the time-average of the expected value of the
    Ornstein-Uhlenbeck process
    $$
    dX(t) = \lambda (L - X(t)) dt + \sigma dB(t),
    $$
    where $\lambda \geq 0$ is the mean reversion rate, $L$ is the long-term mean
    (level), $\sigma > 0$ is the spot volatility, and $B$ is a standard Brownian
    motion. If the rate $\lambda = 0$, the formula for $A(t)$ simplifies to
    $A(t) = A(t_0) = X(t_0)$. The implementation is numerically stable.

    Args:
        initial_time (float): The initial time $t_0$.
        initial_value (float): The initial value $A(t_0) = X(t_0)$.
        rate (float): The mean-reversion rate $\lambda \geq 0$.
        level (float): The mean-reversion level $L$.

    Returns:
        ut.FloatArrayFunction: A function that returns average drifts $A(t)$ of
            an OU process for times $t$ such that $t\geq t_0$.

    """


def make_ou_mean_function(
    initial_time: float,
    initial_value: float,
    rate: float,
    level: float,
) -> ut.FloatArrayFunction:
    r"""Make a function computing means of an OU process.

    The mean function has the form
    $$
        m(t) = \mathbb{E}[X(t)] = L + e^{-\lambda(t-t_0)}(X(t_0)-L),
        \quad t\geq t_0.
    $$
    It represents the expected value of the Ornstein-Uhlenbeck process
    $$
    dX(t) = \lambda (L - X(t)) dt + \sigma dB(t),
    $$
    where $\lambda \geq 0$ is the mean reversion rate, $L$ is the long-term mean
    (level), $\sigma > 0$ is the spot volatility, and $B$ is a standard Brownian
    motion. If the rate $\lambda = 0$, the formula for $m(t)$ simplifies to
    $m(t) = X(t_0)$. If $\lambda >0$, then $m(t) \to L$ as $t\to
    \infty$.

    Args:
        initial_time (float): The initial time $t_0$.
        initial_value (float): The initial value $X(t_0)$.
        rate (float): The mean-reversion rate $\lambda \geq 0$.
        level (float): The mean-reversion level $L$.

    Returns:
        ut.FloatArrayFunction:  A function that returns means $m(t)$ of an OU
            process for times $t$ such that $t\geq t_0$.
    """


def make_ou_var_function(
    initial_time: float,
    rate: float,
    volatility: float,
) -> ut.FloatArrayFunction:
    r"""Make a function computing variances of an OU process.

    The variance function has the form
    $$
        v(t) = \mathbb{E}[(X(t) - \mathbb{E}[X(t)])^2]
         = \frac{\sigma^2}{2\lambda} \left(1 - e^{-2\lambda(t-t_0)}\right),
        \quad t\geq t_0.
    $$
    It represents the variance  of the  Ornstein-Uhlenbeck process
    $$
        dX(t) = \lambda (L - X(t)) dt + \sigma dB(t).
    $$
    If the rate $\lambda = 0$, then the formula for $v(t)$ simplifies to
    $v(t) = \sigma^2(t-t_0)$. If $\lambda >0$, then
    $$
        v(t) \to \frac{\sigma^2}{2\lambda}, \quad t\to\infty.
    $$

    Args:
        initial_time (float): The initial time $t_0$.
        rate (float): The mean-reversion rate $\lambda \geq 0$.
        volatility (float): The  spot volatility $\sigma$.

    Returns:
        ut.FloatArrayFunction: A function that returns variances $v(t)$ of an OU
            process for times $t$ such that $t\geq t_0$.
    """


def make_multi_ou_mean_function(
    initial_time: float,
    initial_values: ut.Array,
    rates: ut.Array,
    levels: ut.Array,
) -> ut.FloatArrayFunction:
    r"""Make a function computing means of a $d$-dimensional OU process.

    The mean function has the form
    $$
        m(t) = L + e^{-\Lambda(t-t_0)}(X(t_0)-L),
        \quad t\geq t_0.
    $$
    It represents the expected value of the $d$-dimensional
    Ornstein-Uhlenbeck process
    $$
    dX(t) = \Lambda (L - X(t)) dt + \Sigma dB(t),
    $$
    where $\Lambda = \mathop{\rm Diag}(\lambda)$ is a diagonal matrix whose
    diagonal elements $\lambda = (\lambda_1,\dots, \lambda_d)$ are positive mean
    reversion rates, $L = (L_1,\dots,L_d)$ is the vector of long-term means
    (mean-reversion levels), $B$ is a $d$-dimensional standard Brownian motion
    and $\Sigma$ is a $d \times d$ volatility matrix.

    Args:
        initial_time (float): The initial time $t_0$.
        initial_values (ut.Array): The vector of initial values $X(t_0)$ as a
            1D NumPy array of shape `(d,)`.
        rates (ut.Array): The vector of positive mean reversion rates
           $\lambda$ as a 1D NumPy array of shape `(d,)`.
        levels (ut.Array): The vector of mean reversion levels $L$ as a 1D
           NumPy array of shape `(d,)`.

    Returns:
        ut.FloatArrayFunction: A function that returns means $m(t)$ of an OU
            process for times $t$ such that $t\geq t_0$. If $t$ is a
            vector of length `ntimes`, then the returned array has shape
            `(ntimes,d)`.

    """


def make_multi_ou_var_function(
    initial_time: float,
    rates: ut.Array,
    covariances: ut.Array,
) -> ut.FloatArrayFunction:
    r"""Make a function computing covariances of an OU process.

    The covariance function has the form
    $$
        C(t) = C_{ij}(t_0) \frac{1}{(\lambda_i+\lambda_j)}
            \left(1 - e^{-(\lambda_i + \lambda_j)(t-t_0)}\right).
        \quad t\geq t_0.
    $$
    It represents the covariance matrix of the $d$-dimensional
    Ornstein-Uhlenbeck process
    $$
    dX(t) = \Lambda (L - X(t)) dt + \Sigma dB(t),
    $$
    where $\Lambda = \mathop{\rm Diag}(\lambda)$ is a diagonal matrix whose
    diagonal elements $\lambda = (\lambda_1,\dots, \lambda_d)$ are positive mean
    reversion rates, $L = (L_1,\dots,L_d)$ is the vector of long-term means
    (mean-reversion levels), $B$ is a $d$-dimensional standard Brownian motion
    and $\Sigma$ is a $d \times d$ volatility matrix. The spot covariance matrix
    is $C(t_0) = \Sigma \Sigma^T$.

    Args:
        initial_time (float): The initial time $t_0$.
        rates (ut.Array): The vector of positive mean reversion rates
           $\lambda$ as a 1D NumPy array of shape `(d,)`.
        covariances (ut.Array): The spot covariance matrix $C$ as a 2D NumPy
           array of shape `(d,d)`.

    Returns:
        ut.FloatArrayFunction: A function that returns covariance matrices
            $C(t)$ of an OU process for times $t$ such that $t\geq t_0$. If $t$
            is a vector of length `ntimes`, then the returned array has shape
            `(ntimes,d,d)`.

    """
