r"""Trading strategies in a model for a single stock.

At every time $t$, a **strategy** is a portfolio containing two parts:

1. A family $(a(t,T_k))_{k=0,\dots,K-1}$ of zero-coupon bonds, where $a(t,T_k)$
is the number of zero-coupon bonds expiring at $T_k$. The value of this family
of bonds is
$$
V^{\text{bonds}}(t) = \sum_{k=0}^{K-1} a(t,T_k)D(t,T_k),
$$
where $D(t,T)$ denotes the price a zero-coupon bond (=discount factor) expiring
at $T$.

2. A family $(b(t,T_l))_{l=0,\dots,L-1}$ of zips, where $b(t,T_l)$ is the number
of zips expiring at $T_l$. A zip or zippo (Zero Price Call Option) with
maturity $T$ is a security paying one stock at time $T$. If the stock is a unit
of foreign currency, then zip is a zero-coupon bond for foreign currency. The
value of this family of zips is
$$
V^{\text{zips}}(t) = \sum_{l=0}^{L-1} b(t,T_l) D(t,T_l) F(t, T_l),
$$
where $F(t,T)$ is the forward price for maturity $T$.

The wealth of the strategy is
$$
V(t) = V^{\text{bonds}}(t) + V^{\text{zips}}(t).
$$
The strategy is *self-financing* if its wealth evolves in time as
$$
dV(t) = \sum_{k=0}^{K-1} a(t,T_k) dD(t,T_k)
         + \sum_{l=0}^{L-1} b(t,T_l) d\left(D(t,T_l)F(t,T_l)\right).
$$

"""

import dataclasses
from collections import abc

import numpy as np

from fcpy.cfl import asset_model as am
from fcpy.cfl import interest_rate_portfolio as irp
from fcpy.cfl import utils as ut


@dataclasses.dataclass
class Portfolio(irp.Portfolio):
    """Portfolio of zero-coupon bonds and stock zips."""

    zips: ut.Array
    """A 2D NumPy array of shape `(npayments,2)` describing the position
    (maturity,quantity) in zips. The column of maturities is strictly
    increasing. """

    def eval_zips(self, idx_event_time: int, model: am.Model) -> float:
        r"""Evaluates the value of zips.

        The computations are done at the event time with index `idx_event_time`
        in the framework of `model`.

        Args:
            idx_event_time (int): The index of event time in `model`. The
                corresponding event time `model.event_times[idx_event_time]`
                needs to be smaller than or equal to every maturity in `zips`.
            model (am.Model): A single asset model.

        Returns:
            float: The value of the `zips`.

        """
        if self.zips.size == 0:
            return 0.0
        maturities = self.zips[:, 0]
        amounts = self.zips[:, 1]
        event_time = model.event_times[idx_event_time]
        assert maturities[0] >= event_time
        assert np.all(np.diff(maturities) > 0)
        zip_values = model.get_discount(
            idx_event_time, maturities
        ) * model.get_forward(idx_event_time, maturities)
        return float(zip_values @ amounts)


@dataclasses.dataclass
class Myopic1F:
    r"""Optimal myopic trading strategies for a 1-factor asset model.

    In a 1-factor asset model, the interest rates are deterministic and the
    forward prices $F(t,U)$ for a maturity $U$ evolve as
    $$
     dF(t,U) = F(t,U)  e^{-\lambda (U-t_0)} dX(t)
             = F(t,U) e^{-\lambda (U-t)}\sigma(t)(\alpha(t) dt + dB(t)),
    $$
    where

    - $t_0$ is the initial time.
    - $\lambda\geq 0$ is the mean-reversion rate.
    - $X$ is the state process:

    $$
    X(t) = \int_{t_0}^t e^{\lambda (s-t_0)}\sigma(s)(\alpha(s) ds + dB(s)).
    $$

    - $\sigma$ is a stochastic volatility process. If $\sigma$ is a
      deterministic process, then we obtain a version of the Black model.

    - $B$ is a standard Brownian motion.
    - $\alpha$ is a stochastic process of the market price of risk ( = process
      of Sharpe ratios).

    The wealth of a self-financing strategy evolves as
    $$
    dV(t) = \Delta(t) dX(t) + r(t)V(t)dt,
    $$
    where $r(t)$ is deterministic short-term interest rate and $\Delta(t)$ is
    the portfolio *delta* with respect to $X$:
    $$
        \Delta(t) =
            \sum_{l=0}^{L-1} b(t,T_l) D(t,T_l)F(t,T_l) e^{-\lambda(T_l-t_0)}.
    $$
    The *myopic* optimal investment problem on time interval $[t_0,T]$ is to
    maximize
    $$
        \lim_{\delta t \to 0} \frac1{\delta t} \mathbb{E}\left[
            \frac{V(t+\delta t)-V(t)}{V(t)} - \frac{\beta}2
        \left(\frac{V(t+\delta t)-V(t)}{V(t)}\right)^2\right]
    $$
    at every time $t$ with respect to $\Delta(t)$, where $\beta>0$ is the
    relative risk-aversion coefficient. Equivalently, we maximize with respect
    to the process $(\Delta(t))$ the mean of the aggregate risk-return:
    $$
        \mathbb{E}\int_{t_0}^T \left[
            \frac{dV(t)}{V(t)} - \frac{\beta}2
        \left(\frac{dV(t)}{V(t)}\right)^2\right]
    $$
    The optimal $\widehat{\Delta}(t)$ equals
    $$
     \widehat{\Delta}(t) =
         \frac{\alpha(t)}{\beta \sigma(t)} e^{-\lambda (t-t_0)} V(t).
    $$
    Given `model`, we trade only at its event times $(t_m)_{m=0,\dots,M-1}$. In
    this case, we use the expression above to determine $\widehat{\Delta}(t_m)$
    at time $t_m$.

    """

    initial_wealth: float
    """The initial wealth $V(t_0)$ for the portfolio."""

    model: am.Model
    r"""The asset model with event times $(t_0,\dots,t_{M})$ and 1D paths. The
    last event time is the maturity for the investment strategy: $T=t_M$."""

    mean_reversion: float
    r"""The mean reversion rate $\lambda\geq 0$."""

    volatilities: ut.FloatOrArray
    r"""The 1D NumPy array of volatilities $(\sigma(t_m))_{m=0,\dots,M-1}$. If
    volatilities are constant, then just a number."""

    market_prices_risk: ut.FloatOrArray
    r"""The 1D NumPy array of market prices of risk (=Sharpe ratios)
    $(\alpha(t_m))_{m=0,\dots,M-1}$. If the market prices of risk are constant,
    then just a number."""

    relative_risk_aversion: float
    r"""The relative risk aversion coefficient $\beta > 0$."""

    def eval_strategy1(
        self, show_portfolio: bool = False
    ) -> ut.Array | tuple[ut.Array, list[Portfolio]]:
        r"""Evaluates the optimal myopic strategy of type 1.

        At event time $t_m$, the optimal myopic strategy of type 1 contains only
        zero-coupon bonds and zips expiring one-step later at event time
        $t_{m+1}$. For $m=0,\dots,M-1$, the optimal number of zips
        $b(t_m,t_{m+1})$ kept in the strategy on $[t_m,t_{m+1}]$ is determined
        from the relation:

        $$
        \begin{align*}
        \widehat{\Delta}(t_m)
        & = b(t_m,t_{m+1})D(t_m,t_{m+1})F(t_m,t_{m+1})
        e^{-\lambda(t_{m+1}-t_0)}
        \\
        & = \frac{\alpha(t_m)}{\beta \sigma(t_m)}
        e^{-\lambda (t_m-t_0)} V(t_m).
        \end{align*}
        $$

        Args:
            show_portfolio (bool): The boolean controlling the output. If
                `True`, then both wealth and portfolio evolutions are shown. If
                `False` (default), then only wealth evolution is shown.

        Returns:
            ut.Array | tuple[ut.Array, list[Portfolio]]: If `show_portfolio =
                False`, then the function returns the portfolio values
                $(V(t_m))_{m=0,\dots,M}$, as a 1D NumPy array with shape
                `(ntimes,)`.

                If `show_portfolio = True`, then the function also returns a
                list of `Portfolio` classes at times
                $(t_m)_{m=0,\dots,M-1}$. The number of elements in the list
                equals `ntimes-1`.

                The element of the list with index $m$ shows the composition of
                the portfolio, that is, the number of zero-coupon bonds and zips
                *between* event times $t_m$ and $t_{m+1}$.

        """

    def eval_strategy2(
        self, show_portfolio: bool = False
    ) -> ut.Array | tuple[ut.Array, list[Portfolio]]:
        r"""Evaluates the optimal myopic strategy of type 2.

        At event time $t_m$, the optimal myopic strategy of type 2 contains only
        zero-coupon bonds and zips expiring at maturity $T=t_M$. For
        $m=0,\dots,M-1$, the optimal number of zips $b(t_m,T)$ kept in the
        strategy on $[t_m,t_{m+1}]$ is determined from the relation:

        $$
        \begin{align*}
        \widehat{\Delta}(t_m)
        & = b(t_m,T)
            D(t_m,T)F(t_m,T) e^{-\lambda(T-t_0)} \\
         & = \frac{\alpha(t_m)}{\beta \sigma(t_m)} e^{-\lambda (t_m-t_0)}
        V(t_m).
         \end{align*}
        $$

        Args:
            show_portfolio (bool): The boolean controlling the output. If
                `True`, then both wealth and portfolio evolutions are shown. If
                `False` (default), then only wealth evolution is shown.

        Returns:
            ut.Array | tuple[ut.Array, list[Portfolio]]: If `show_portfolio =
                False`, then the function returns the portfolio values
                $(V(t_m))_{m=0,\dots,M}$, as a 1D NumPy array with shape
                `(ntimes,)`.

                If `show_portfolio = True`, then the function also returns a
                list of `Portfolio` classes at times
                $(t_m)_{m=0,\dots,M-1}$. The number of elements in the list
                equals `ntimes-1`.

               The element of the list with index $m$ shows the composition of
               the portfolio, that is, the number of zero-coupon bonds and zips
               *between* event times $t_m$ and $t_{m+1}$.

        """


def eval_strategy1(
    initial_wealth: float,
    stock_proportion: float,
    model: am.Model,
    show_portfolio: bool = False,
) -> ut.Array | tuple[ut.Array, list[Portfolio]]:
    r"""Evaluates a self-financing strategy with a fixed proportion in stock.

    After a trade at event time $t_m$, the portfolio contains zero-coupon bond
    and zip expiring at the next event time. The proportion of the portfolio
    wealth invested into zip is constant over time and equals
    `stock_proportion`.

    Args:
        initial_wealth (float): The initial wealth $V(t_0)$ of the strategy.
        stock_proportion (float): The proportion of the portfolio wealth
            invested into the nearest zip.
        model (am.Model): A single asset model with event times
            $(t_0,\dots,t_{M})$ and 1D paths. The last event time is the
            maturity for the investment strategy: $T=t_M$.
        show_portfolio (bool): The boolean controlling the output. If `True`,
            then both wealth and portfolio (families of bonds and zips)
            evolutions are shown. If `False` (default), then only wealth
            evolution is shown.

    Returns:
        ut.Array | tuple[ut.Array, list[Portfolio]]: If `show_portfolio =
            False`, then the function returns the portfolio values
            $(V(t_m))_{m=0,\dots,M}$, as a 1D NumPy array with shape
            `(ntimes,)`.

            If `show_portfolio = True`, then the function also returns a list of
                `Portfolio` classes at times $(t_m)_{m=0,\dots,M-1}$. The
            number of elements in the list equals `ntimes-1`.

            The element of the list with index $m$ shows the composition of the
            portfolio, that is, the number of zero-coupon bonds and zips
            *between* event times $t_m$ and $t_{m+1}$.

    """


def eval_strategy2(
    initial_wealth: float,
    proportions: ut.Array,
    model: am.Model,
    show_portfolio: bool = False,
) -> ut.Array | tuple[ut.Array, list[Portfolio]]:
    r"""Evaluates a strategy with fixed proportions in bonds and zips.

    At every event time $t_m$, the proportions of the portfolio wealth invested
    into zero-coupon bond and stock zip with maturity $T_k$ equal
    $\pi_k^{\text{bond}}$ and $\pi_k^{\text{zip}}$, respectively.

    Args:
        initial_wealth (float): The initial wealth $V(t_0)$ of the strategy.
        proportions (ut.Array): The NumPy array of shape `(n_maturities, 3)`
            representing the table

            `(maturities, bond_proportions, zip_proportions)`,

            where

            - `maturities`: the column of maturities $(T_k)$. This vector is
              strictly increasing and its first element is greater than or equal
              to the last event time $t_M$ in the `model`.
            - `bond_proportions`: the column of bonds proportions
              $(\pi^{\text{bond}}_k)$. At event time $t_m$, the value of the
              position in bonds for maturity $T_k$ is
              $$
              a(t_m,T_k) D(t_m,T_k) = \pi_k^{\text{bond}} V(t_m)
              $$
            - `zip_proportions`: the column of zips proportions
              $(\pi^{\text{zip}}_k)$. At event time $t_m$, the value of the
              position in zips for maturity $T_k$ is
              $$
              b(t_m,T_k) D(t_m,T_k) F(t_m,T_k) = \pi_k^{\text{zip}} V(t_m)
              $$
              Of course, we have
              $$
              \sum_k \left( \pi_k^{\text{bond}}+ \pi_k^{\text{zip}} \right) = 1
              $$

        model (am.Model): A single asset model with event times
            $(t_0,\dots,t_{M})$ and 1D paths. The last event time is the
            maturity for the investment strategy: $T=t_M$.
        show_portfolio (bool): The boolean controlling the output. If `True`,
            then both wealth and portfolio evolutions (families of bonds and
            zips) are shown. If `False` (default), then only wealth evolution is
            shown.

    Returns:
         ut.Array | tuple[ut.Array, list[Portfolio]]: If `show_portfolio =
            False`, then the function returns the portfolio values
            $(V(t_m))_{m=0,\dots,M}$, as a 1D NumPy array with shape
            `(ntimes,)`.

            If `show_portfolio = True`, then the function also returns a list of
                `Portfolio` classes at times $(t_m)_{m=0,\dots,M-1}$. The
            number of elements in the list equals `ntimes-1`.

            The element of the list with index $m$ shows the composition of the
            portfolio, that is, the number of zero-coupon bonds and zips
            *between* event times $t_m$ and $t_{m+1}$.

    """


def eval_turnover(
    strategy: abc.Sequence[Portfolio], model: am.Model, start: int = 0
) -> float:
    r"""Calculates the total turnover of a trading `strategy`.

    The *turnover* at rebalancing time $t_{m+1}$ is defined as
    $$
     \frac{1}{2} \sum_k |a(t_{m+1},T_k) - a(t_m,T_k)| D(t_{m+1}, T_k) \\
     + \frac{1}{2} \sum_l |b(t_{m+1},T_l) - b(t_m,T_l)|
       D(t_{m+1}, T_l)F(t_{m+1}, T_l),
    $$

    where the sums are over all bonds and zips held in the strategy before and
    after the rebalance.

    Args:
        strategy (abc.Sequence[Portfolio]): A trading strategy as a sequence of
            `Portfolio` classes. An element of the sequence with index `idx`
            describes the positions in zero-coupon bonds and zips between event
            times of the `model` having indexes `start + idx` and `start + idx +
            1`.
        model (am.Model): A single asset model.
        start (int): The index $m$ of the event time $t_m$ where `strategy`
            starts. The default is 0, in which case, the strategy starts at the
            initial time of the `model`.

    Returns:
        float: The total turnover of the trading `strategy`, that is, the sum of
            turnovers at event times $t_{m+1},\dots,,t_{M+K-1}$, where $m$ is
            the index `start` and $K$ is the number of elements in the list
            `strategy.`

    """
