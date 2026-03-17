r"""Valuation of options on a single stock.

All contracts are evaluated at the their issue times. Given the vector of event
times $(t_0,t_1,\dots,t_M)$, the model is generated under the forward martingale
measure $\mathbb{P}^{t_M}$ corresponding to the last event time $t_M$. The
numeraire is the trading strategy $Y^{t_M}$ that starts with the initial capital
$Y^{t_M}(t_0)=1$ and takes a long position in the discount factor
$D(t,t_M)$. The wealth of the numeraire evolves in time as
$$
Y^{t_M}(t) = \frac{D(t,T)}{D(t_0,T)}, \; t\in [t_0,t_M].
$$
The pricing functions generate the present value of the $Y^{t_M}$-discounted
payoff of the option, that is, the value of the payoff expressed in terms of the
units of $Y^{t_M}$. For instance, if option's payment takes place at $t_M$ and
is given by $V(t_M)$, then the pricing function returns an iterator to
$$
V^{t_M}(t_M) = \frac{V(t_M)}{Y^{t_M}(t_M)} = D(t_0,t_M)V(t_M).
$$
A mean of the generated values yields an estimate for the arbitrage-free price
of the security.

Notations:
    - $t_0$: the initial time of a model and also the issue time for every
      option. It is the attribute `generator.initial_time` of every
      `interest_rate_model.Generator`.
    - $D(s,t)$: the discount factor computed at time $s$ for maturity $t$.
    - $F(s,T)$: the forward price computed at time $s$ for maturity $t$.
    - $S(t)=F(t,T)$: the spot price at time $t$.
    - $r(s,t)$: the float rate computed at time $s$ for maturity $t$. The
      identity holds:
      $$
          D(s,t)(1+r(s,t)(t-s)) = 1.
      $$

"""

from collections import abc

from fcpy.cfl import asset_model as am
from fcpy.cfl import data_functions as df
from fcpy.cfl import utils as ut


def gen_asian_call(
    strike: float,
    aver_times: ut.Array,
    maturity: float,
    generator: am.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of an **asian call** option.

    The payoff at maturity $T$ is given by
    $$
        V(T) = \max\left(\frac1{M}\sum_{m=1}^M S(t_m) - K, 0\right),
    $$
    where $S(t)$ is stock's price at $t$.

    Args:
        strike (float): The strike $K$.
        aver_times (ut.Array): The strictly increasing vector of averaging
            times $(t_1,\dots,t_M)$. We have $t_1>t_0$.
        maturity (float): The maturity $T$. We have $T>t_M$.
        generator (am.Generator): A generator of an `AssetModel`.

    Returns:
        abc.Iterator[ut.Array]: An iterator of the option values computed
            along the generated model paths.

    """


def gen_boost(
    notional: float,
    lower_barrier: float,
    upper_barrier: float,
    barrier_times: ut.Array,
    maturity: float,
    generator: am.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of a **BOOST** (Banking On Overall Stability) option.

    The option terminates at the first barrier time $t_m$, when the stock price
    $S$ is either above the upper barrier $U$ or below the lower barrier
    $L$. The payoff at that exit time $t_m$ is proportional to the fraction of
    barrier times that $S$ spent inside the barriers:
    $$
        V(t_m) =  N \frac{m-1}M.
    $$
    If $S$ never exits the barriers, the full notional $N$ is paid at maturity
    $T$.

    Args:
        notional (float): The notional amount $N$.
        lower_barrier (float): The lower barrier $L$.
        upper_barrier (float): The upper barrier $U$.
        barrier_times (ut.Array): The sequence of observation times
            $(t_1,\dots,t_M)$. We have $t_1>t_0$.
        maturity (float): The maturity $T$. We have $T>t_M$.
        generator (am.Generator): A generator of an `AssetModel`.

    Returns:
        abc.Iterator[ut.Array]: An iterator of the option values computed
            along the generated model paths.

    """


def gen_capped_clique(
    params: df.CashFlow,
    maturity: float,
    generator: am.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of a **capped clique** option.

    The periodic returns of the spot price are capped at $C\delta t$ and floored
    at zero. The payoff at maturity $T$ is given by
    $$
        V(T) = N  \sum_{m=1}^M \max\left(\min\left(C \delta t,
                 \frac{S(t_m)}{S(t_{m-1})} - 1\right), 0\right),
    $$
    where $t_m = t_0 + m \delta t$.

    Args:
        params (df.CashFlow): The notional amount $N$, the cap rate $C$, the
            time interval $\delta t$, and the number of periods $M$.
        maturity (float): The maturity $T$. We have $T>t_M$.
        generator (am.Generator): A generator of an `AssetModel`.

    Returns:
        abc.Iterator[ut.Array]: An iterator of the option values computed
            along the generated model paths.

    """


def gen_down_range_rebate_maturity(
    lower_barrier: float,
    barrier_times: ut.Array,
    nrange: int,
    rebate: float,
    maturity: float,
    generator: am.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of **down over range and rebate at maturity** option.

    The holder receives a fixed rebate payment $R$ at maturity $T$ if the stock
    price has stayed below the lower barrier $L$ for at least $M$ *consecutive*
    observation times. If no such sequence of consecutive events occurs, the
    option expires worthless.

    Args:
        lower_barrier (float): The lower barrier $L$.
        barrier_times (ut.Array): The strictly increasing sequence of
            observation times $(t_1,\dots,t_N)$. We have $t_1 > t_0$.
        nrange (int): The required number of consecutive barrier events
            $M$ to trigger the rebate ($0 < M \leq N$).
        rebate (float): The rebate amount $R$ paid at maturity $T$.
        maturity (float): The maturity $T$ when the rebate is paid, $T>t_N$.
        generator (am.Generator): A generator of an `AssetModel`.

    Returns:
       abc.Iterator[ut.Array]: An iterator of the option values computed
            along the generated model paths.

    """


def gen_down_up_rebate(
    notional: float,
    lower_barrier: float,
    upper_barrier: float,
    barrier_times: ut.Array,
    generator: am.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of a **down-or-up-and-rebate** barrier option.

    The option pays notional $N$ at the first barrier time when the spot price
    is either below the lower barrier $L$ or above the upper barrier
    $U$. Otherwise, the option expires worthless.

    Args:
        notional (float): The notional amount $N$.
        lower_barrier (float): The lower barrier $L$.
        upper_barrier (float): The upper barrier $U$. We have $U > L$.
        barrier_times (ut.Array): The strictly increasing vector of barrier
            times $(t_1,\dots,t_M)$.
        generator (am.Generator): A generator of an `AssetModel`.

    Returns:
        abc.Iterator[ut.Array]: An iterator of the option values computed
            along the generated model paths.

    """


def gen_forward_average(
    aver_times: ut.Array, maturity: float, generator: am.Generator
) -> abc.Iterator[ut.Array]:
    r"""Generate the forward price on **average spot**.

    At maturity $T>t_M$, the long position in forward pays
    $$
      A(t_M) - F(t_0,T) = \frac1{M} \sum_{m=1}^{M} S(t_m) - F(t_0,T).
    $$
    We generate $F(t_0,T)$ so that $F(t_0,T)D(t_0,T)$ is the value of the
    average stock price $A(t_M)$ paid at $T$. We work in the general case of
    stochastic interest rates.

    Args:
        aver_times (ut.Array): The strictly increasing vector of averaging
            times $(t_1,\dots,t_M)$. We have $t_1>t_0$.
        maturity (float): The maturity $T$. We have $T>t_M$.
        generator (am.Generator): A generator of an `AssetModel`.

    Returns:
        abc.Iterator[ut.Array]: An iterator of the forward prices
            $F(t_0,T)$ computed along the generated model paths.

    """


def gen_put(
    strike: float, maturity: float, generator: am.Generator
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of a **put** option.

    At maturity $T$, a holder can sell the stock at the strike $K$. The payoff
    is given by
    $$
        V(T) = \max\left(K - S(T),0\right),
    $$
    where $S(T)$ is stock's price at $T$.

    Args:
        strike (float): The strike $K$.
        maturity (float): The maturity $T$. We have $T>t_0$.
        generator (am.Generator): A generator of an `AssetModel`.

    Returns:
        abc.Iterator[ut.Array]: An iterator of the option values computed
            along the generated model paths.

    """


def gen_straddle(
    strike: float, maturity: float, generator: am.Generator
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of a **straddle** option.

    A straddle is a combination of put and call options with the same strike $K$
    and maturity $T$. The payoff at maturity $T$ is given by
    $$
        V(T) = |S(T) - K|,
    $$
    where $S(T)$ is stock's price at $T$.

    Args:
        strike (float): The common strike $K$ for both the put and
            call options.
        maturity (float): The maturity $T$. We have $T>t_0$.
        generator (am.Generator): A generator of an `AssetModel`.

    Returns:
        abc.Iterator[ut.Array]: An iterator of the option values computed
            along the generated model paths.

    """


def gen_up_down_out(
    notional: float,
    lower_barrier: float,
    upper_barrier: float,
    barrier_times: ut.Array,
    maturity: float,
    generator: am.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of an **up-or-down-and-out** barrier option.

    The option pays a notional amount $N$ at maturity $T$ if the stock price
    stays above the lower barrier $L$ and below the upper barrier $U$ for all
    barrier times $(t_1,\dots,t_M)$. Otherwise, the option expires worthless.

    Args:
        notional (float): The notional amount $N$.
        lower_barrier (float): The lower barrier $L$.
        upper_barrier (float): The upper barrier $U>L$.
        barrier_times (ut.Array): The strictly increasing vector of barrier
            times $(t_1,\dots,t_M)$. We have $t_1>t_0$.
        maturity (float): The maturity $T$. We have $T>t_M$.
        generator (am.Generator): A generator of an `AssetModel`.

    Returns:
        abc.Iterator[ut.Array]: An iterator of the option values computed
            along the generated model paths.

    """


def gen_variance_call(
    strike: float,
    maturity: float,
    nperiods: int,
    generator: am.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of a **variance call**.

    The payoff at maturity $T=t_M$ is given by
    $$
        V(T) = \max\left(\frac{1}{T - t_0} \sum_{m=1}^M
        \left(\ln\left(\frac{S(t_m)}{S(t_{m-1})} \right)\right)^2
        - K^2,0\right).
    $$
    In this formula, $S(t_m)$ is the spot price at time
    $$
        t_m = t_0 + m \frac{T - t_0}{M}, \quad m=0,1,\dots,M,
    $$
    where $t_0$ is the initial time and $M$ is the number of periods used in the
    computation of the variance.

    Args:
         strike (float): The strike $K$ of the variance call.
         maturity (float): The maturity $T=t_M$ of the variance swap.
         nperiods (int): The number of periods $M$ participating in the
             computation of the variance.
         generator (am.Generator): A generator of an `AssetModel`.

    Returns:
       abc.Iterator[ut.Array]: An iterator of the option value computed
            along the generated model paths.

    """
