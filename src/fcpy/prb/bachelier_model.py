r"""A family of generators for Bachelier-like models on a single stock.

In these models, forward prices $F(t,T)$ for maturity $T$ evolve as 

$$
\begin{align*}
  dF(t,T) &= F(t_0,T)  e^{-\lambda (T-t_0)} dX(t) \\
          & = F(t_0,T) e^{-\lambda (T-t)}\sigma(t)(\alpha(t) dt + dB(t)), \\
  F(t,T) &= F(t_0,T) \left(1 + e^{-\lambda (T-t_0)}X(t)\right),
\end{align*}
$$
where

- $t_0$ is the initial time.
- $F(t,T)$ is the forward price computed at $t$ for maturity $T$.
- $\lambda\geq 0$ is the mean-reversion rate.
- $X$ is the state process:

$$
  X(t) = \int_{t_0}^t e^{\lambda (s-t_0)}\sigma(s)(\alpha(s) ds + dB(s)).
$$

- $\sigma$ is a deterministic volatility function of the spot price.
- $B$ is the standard Brownian motion.
- $\alpha$ is a deterministic or stochastic process of the market price of risk
  (= the process of Sharpe ratios). This process determines the type of a
  Bachelier-like model. For the risk-neutral version, used in the valuation of
  derivatives, $\alpha = 0$.

Remark:
    For typical not very large values of $\sigma$ the probability that forward
    prices $F(t,T)$ become negative is pretty small.  Such negative values can
    nevertheless affect valuations of financial derivatives, such as variance
    swaps. Thus, for a practical implementation, it is a good idea to
    replace $F(t,T)$  with
    $$
    \widetilde{F}(t,T) = \max(F(t,T),\epsilon)
    $$
    where $\epsilon>0$ is a very small number, say $\epsilon = 10^{-10}$. 

"""

import dataclasses

from fcpy.cfl import asset_model as am
from fcpy.cfl import brownian_generator as bg
from fcpy.cfl import process_generator as pg
from fcpy.cfl import utils as ut


@dataclasses.dataclass
class Parameters(am.Parameters):
    r"""The parameters of the risk-neutral Bachelier model.

    Under the risk-neutral probability, the forward prices $F(t,T)$ for
    maturity $T$ evolve as
    $$
    \begin{align*}
      dF(t,T) &= F(t_0,T) e^{-\lambda (T-t)} \sigma(t) dB(t), \\
      F(t,T) &= F(t_0,T) \left(1 + e^{-\lambda (T-t_0)}X(t)\right),
    \end{align*}      
    $$
    where $B$ is a standard Brownian motion, $\sigma(t)>0$ is the spot
    volatility, and $\lambda \geq 0$ is the mean-reversion rate. In this
    case, the state process is a time-dependent Brownian motion:
    $$
      X(t) = \int_{t_0}^t e^{\lambda (s-t_0)}\sigma(s) dB(s).
    $$

    """

    mean_reversion: float
    r"""The mean-reversion rate $\lambda\geq 0$."""

    average_variance_curve: ut.FloatArrayFunction
    r"""The average quadratic variation of the state process:
    $$
      \Sigma^2(t) = \frac1{t-t_0} \int_{t_0}^t
      e^{2\lambda (s-t_0)} \sigma^2(s) ds
    $$
    """


def make_generator(
    params: Parameters, state_generator: pg.Generator
) -> am.Generator:
    r"""Make a generator of a Bachelier-like model.

    As explained in the module docstring, we return for forward prices
    $$
    \widetilde{F}(t,T) = \max(F(t,T),\epsilon)
    $$
    where $\epsilon = 10^{-10}$.

    Args:
        params (Parameters): Parameters of the Bachelier model.
        state_generator (pg.Generator):  A generator for the state process $X$
            of a Bachelier-like model:
           $$
             X(t) = \int_{t_0}^t e^{\lambda (s-t_0)}
                \sigma(s) (\alpha(s) ds + dB(s))
           $$

    Returns:
        am.Generator: A generator yielding paths of a Bachelier-like
            model.

    """


def make_generator_determ_mpr(
    params: Parameters,
    average_drift_curve: ut.FloatArrayFunction,
    brownian_factory: bg.Factory,
) -> am.Generator:
    r"""Make a generator  with deterministic market price of risk (MPR).

    Args:
        params (Parameters): Parameters of the Bachelier model.
        average_drift_curve (ut.FloatArrayFunction): The deterministic function
            describing the average drift of the state process:
            $$
              A(t) = \frac1{t-t_0} \int_{t_0}^t e^{\lambda (s-t_0)}
              \sigma(s)\alpha(s) ds.
            $$

            If $A=\alpha = 0$, then we get a risk-neutral version of the
            Bachelier model which is used in the valuation of derivatives.

        brownian_factory (bg.Factory): Factory function that creates
            generators for 1D Brownian motions. It is used to create the state
            process
            $$
              X(t) =  \int_{t_0}^t e^{\lambda (s-t_0)}
                  \sigma(s)(\alpha(s) ds  + dB(s))
                = A(t)(t-t_0)
                + \int_{t_0}^t e^{\lambda (s-t_0)} \sigma(s) dB(s)
            $$

    Returns:
        am.Generator: A generator yielding paths of the classical Bachelier
            model with deterministic market price of risk.

    """


def make_generator_risk_neutral(
    params: Parameters,
    brownian_factory: bg.Factory,
) -> am.Generator:
    r"""Make a generator of a risk-neutral (RN) Bachelier model.

    In the risk-neutral Bachelier model, the process $\alpha$ of the market
    price of risk is given by zero. This generator is used for valuation of
    derivatives.

    Args:
        params (Parameters): Parameters of the Bachelier model.
        brownian_factory (bg.Factory): Factory function that creates
            generators for 1D Brownian motions. It is used to create the state
            process
            $$
              X(t) = \int_{t_0}^t e^{\lambda (s-t_0)}\sigma(s) dB(s).
            $$

    Returns:
        am.Generator: A generator yielding paths of the risk-neutral Bachelier
            model.

    Notice:
        In the Bachelier model, interest rates are deterministic. Thus, forward
        martingale measures for every maturity are identical and coincide with
        the money market martingale measure.

    """
