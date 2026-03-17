r"""Valuation of interest rate options.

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
    - $t_0$: the initial time of a model and also is the issue time for every
          option. It is the attribute `generator.initial_time` of every
          `interest_rate_model.Generator`.
    - $D(s,t)$: the discount factor computed at time $s$ for maturity $t$.
    - $r(s,t)$: the float rate computed at time $s$ for maturity $t$. We have
      the identity:
      $$
        D(s,t)(1+r(s,t)(t-s)) = 1.
      $$

"""

from collections import abc

from fcpy.cfl import data_functions as df
from fcpy.cfl import interest_rate_model as irm
from fcpy.cfl import utils as ut


def gen_call_average_rate(
    notional: float,
    period: float,
    aver_times: ut.Array,
    maturity: float,
    generator: irm.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of a **call on average rate**.

    At maturity $T$, the holder of the option has the right to invest notional
    $N$ at the average float rate:
    $$
      R(t_M) = \frac1{M} \sum_{m=1}^M r(t_m,t_m + \delta t).
    $$
    In the case of exercise, the owner pays $N$ at time $T$ and receives
    $N(1+R(t_M)\delta t)$ at time $T+\delta t$.

    Args:
        notional (float): The notional $N$.
        period (float): The period $\delta t$ for float rate.
        aver_times (ut.Array): The strictly increasing vector of averaging
            times $(t_1,\dots,t_M)$. We have $t_1>t_0$.
        maturity (float): The maturity $T$. We have $T>t_M$.
        generator (irm.Generator): A generator of an `InterestRateModel`.

    Returns:
        abc.Iterator[ut.Array]: An iterator of the option values computed
            along the generated model paths.

    """


def gen_cap_arrears(
    params: df.CashFlow,
    generator: irm.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of an interest rate **cap set in arrears**.

    The payment times of the cap are given by
    $$
      t_m = t_0 + m \delta t, \quad m=1,\dots,M.
    $$
    At payment time $t_{m}$, the cap pays the *caplet set in arrears*:
    $$
      N\delta t \max(r(t_{m},t_m+\delta t) - R,0).
    $$
    Contrary to the usual cap, the payment at $t_m$ is determined by the
    current float rate $r(t_m,t_{m}+\delta t)$, not the float rate computed a
    period before.

    Args:
        params (df.CashFlow): The notional $N$, the cap rate $R$, the period
            between payments $\delta t$, and the number of payments $M$.
        generator (irm.Generator): A generator of an `InterestRateModel`.

    Returns:
        abc.Iterator[ut.Array]: An iterator of the option values computed
            along the generated model paths.

    """


def gen_cash_flow(
    cash_flow: ut.Array,
    generator: irm.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of a **cash flow**.

    Args:
        cash_flow (ut.Array): A table `(maturity, quantity)` describing the cash
            flow. The column of maturities `cash_flow[:,0]` is strictly
            increasing. Its first element is greater than or equal to the
            initial time.
        generator (irm.Generator): A generator of an `InterestRateModel`.

    Returns:
        abc.Iterator[ut.Array]: An iterator of the option values computed
            along the generated model paths.

    """


def gen_deferred_start_average_rate_swap(
    params: df.Swap,
    aver_times: ut.Array,
    issue_time: float,
    generator: irm.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of a **deferred start average rate swap**.

    The swap starts at $T$ and has the payment times
    $$
      t_m = T + m \delta t, \quad m=1,\dots,M.
    $$
    At time $t_{m+1}$, the side paying float receives the amount
    $$
      N \delta t (R(s_K)-r(t_{m},t_{m+1})).
    $$
    The fixed rate in the swap is given by
    $$
      R(s_K) = \frac1{K+1} \left(R_0 + \sum_{k=1}^K r(s_k, \delta t, M)\right),
    $$
    where $r(s,\delta t, M)$ is the market swap rate at time $s$ for the swap
    with the period $\delta t$ and the number of payments $M$.

    Args:
        params (df.Swap): The notional $N$, the initial fixed rate $R_0$, the
            period between payments $\delta t$, the number of payments $M$, and
            the side of the contract described by the boolean `pay_float`.

        aver_times (ut.Array): A strictly increasing array of averaging times
            $(s_1,\dots,s_K)$ such that $t_0<s_1$ and $s_K<T$.
        issue_time (float): The issue time $T$.
        generator (irm.Generator): A generator of an `InterestRateModel`.

    Returns:
        abc.Iterator[ut.Array]: An iterator of the option values computed
            along the generated model paths.

    """


def gen_forward_start_cap(
    notional: float,
    period: float,
    npayments: int,
    issue_time: float,
    generator: irm.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of a **forward start cap**.

    The cap is initiated at the issue time $T$. The fixed cap rate is set to the
    market *swap rate* $R(T,\delta t, M)$ at time $T$ for period $\delta t$ and
    the number of payments $M$.

    The payment times of the cap are given by
    $$
      t_m = T + m \delta t, \quad m=1,\dots,M.
    $$
    At the payment time $t_{m}$, the cap pays the *caplet*
    $$
      N\delta t \max(r(t_{m-1},t_{m-1}+\delta t) - R(T,\delta t,M),0).
    $$

    Args:
        notional (float): The notional $N$.
        period (float): The period $\delta t$.
        npayments (int): The number of payments $M$.
        issue_time (float): The issue time $T$. We have $T>t_0$.
        generator (irm.Generator): A generator of an `InterestRateModel`.

    Returns:
        abc.Iterator[ut.Array]: An iterator of the option values computed
            along the generated model paths.

    """


def gen_forward_start_swaption(
    notional: float,
    period: float,
    npayments: int,
    pay_float: bool,
    issue_time: float,
    maturity: float,
    generator: irm.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of a **forward start swaption**.

    At the issue time $U$, the fixed rate $R(U,\delta t, M)$ in the swap
    contract is set to the market *swap rate* for period $\delta t$ and number
    of payments $M$.

    At maturity $T$, the owner of the option has the right to enter into the
    swap contract issued at $T$ with notional $N$, period $\delta t$, the number
    of payments $M$, the fixed rate $R(U,\delta t, M)$, and the side determined
    by boolean`pay_float`.

    The payment times of the swap are given by
    $$
      t_m = T + m \delta t, \quad m=1,\dots,M.
    $$
    At time $t_{m+1}$, the side paying float receives the amount
    $$
      N \delta t (R(U,\delta t,M)-r(t_{m},t_{m+1})).
    $$

    Args:
        notional (float): The notional $N$.
        period (float): The period $\delta t$.
        npayments (int): The number of payments $M$.
        pay_float (bool): The side of the contract: if True, then we pay float
            and receive fixed, if False, then we pay fixed and receive float.
        issue_time (float): The issue time $U$ for the swaption, $U>t_0$. At
           this moment, the fixed rate $R(U,\delta t, M)$ in the swap contract
           is determined.
        maturity (float): The maturity $T$ of the swaption, $T\geq U$.
        generator (irm.Generator): A generator of an `InterestRateModel`.

    Returns:
        abc.Iterator[ut.Array]: An iterator of the option values computed
            along the generated model paths.

    """


def gen_futures_rate(
    maturity: float,
    ntimes: int,
    period: float,
    generator: irm.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate $F(t_0)$, the **futures price on float rate**.

    Contracts of these types are traded on EUREX, where the underlying is 3
    month EURO float rate.

    The settlement times in the contract are given by
    $$
      t_m = t_0 + m\delta t, \quad m=1,\dots,M,
    $$
    where $\delta t = \frac{T-t_0}{M}$. At maturity $T = t_M$, the futures
    price is given by
    $$
      F(T) = 1 - r(T,T+\Delta).
    $$

    Every futures contract involves the following transactions:

    1. It costs nothing to take long or short position at any time.
    2. At every settlement time $t_m$, a holder of a long position receives the
       difference $F(t_m)-F(t_{m-1})$ of futures prices.

    We generate $F(t_0)$ as the value of $F(T)B(T)$ paid at $T$, where $B(T)$ is
    the value at $T$ of the float account paying interest at times
    $t_1,\dots,t_M$:
    $$
      B(T) = \prod_{m=0}^{M-1} (1 + r(t_m,t_{m}+\delta t)\delta t).
    $$

    Args:
        maturity (float): The maturity $T$.
        ntimes (int): The number of settlement times $M$.
        period (float): The period $\Delta$ for float rate given as year
            fraction ($\Delta = 0.25$ for 3 months).
        generator (irm.Generator): A generator of an `InterestRateModel`.

    Returns:
        abc.Iterator[ut.Array]: An iterator of the futures prices computed
            along the generated model paths.

    """


def gen_index_amortizing_swap(
    params: df.Swap,
    amortizing_function: ut.ArrayFunction,
    threshold: float,
    generator: irm.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of an **index amortizing swap**.

    As in the standard swap, the sides make interest payments to each
    other. However, the notional $N(t_m)$ is reset at payment times $t_m$ by the
    market float rate $r(t_m,t_m+\delta t)$ according to the amortizing function
    $f=f(r)$. In addition, the swap is canceled as soon as the notional $N(t_m)$
    drops below $q$ percents of its original value $N$.

    The payment times of the swap are given by
    $$
      t_m = t_0 + m \delta t, \quad m=1,\dots,M.
    $$
    The notional amount evolves over time as
    $$
      N(t_{m}) = f(r(t_{m}, t_{m} + \delta t)) N(t_{m-1}), \quad
      m=1,\dots,M-1, \quad N(t_0) = N.
    $$
    The swap is canceled at the first payment time $\tau$ such that
    $N(\tau) \leq qN$ or, if this does not happen, then at maturity $t_M$.

    At payment time $t_{m+1} \leq \tau$,

    1. One side pays *float* interest $N(t_m) r(t_m,t_m+\delta t) \delta t$.
    2. Other side pays *fixed* interest $N(t_m)R\delta t$.

    Args:
        params (df.Swap): The notional $N$, the fixed rate $R$, the period
            between payments $\delta t$, the number of payments $M$, and the
            side of the contract described by the boolean `pay_float`.
        amortizing_function (ut.ArrayFunction): The amortizing function
            $f=f(r)$ taking values in $(0,1)$.
        threshold (float): The threshold $q$ for the cleanup call.
        generator (irm.Generator): A generator of an `InterestRateModel`.

    Returns:
        abc.Iterator[ut.Array]: An iterator of the option values computed
            along the generated model paths.

    """


def gen_put_on_float_account(
    params: df.CashFlow,
    generator: irm.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of a **put on float account**.

    The interest payment times are given by
    $$
      t_m = t_0 + m \delta t, \quad m=1,\dots,M.
    $$
    The capital on the float account evolves as
    $$
      X(t_{m}+\delta t) = X(t_m) \left(1 + r(t_m, t_{m}+\delta t)\delta
      t\right), \quad  X(t_0) = N.  $$
    The account paying the fixed rate $R$ evolves as
    $$
      Y(t_{m+1}) = Y(t_m)(1 + R\delta t), \quad Y(t_0) = N.
    $$
    At maturity $t_M$, the put pays
    $$
      V(t_M) = \max(Y(t_M) - X(t_M), 0).
    $$

    Args:
        params (df.CashFlow): The notional $N$, the fixed rate $R$, the period
            between payments $\delta t$, and the number of payments $M$.
        generator (irm.Generator): A generator of an `InterestRateModel`.

    Returns:
        abc.Iterator[ut.Array]: An iterator of the option values computed
            along the generated model paths.

    """


def gen_swap_average_rate(
    params: df.Swap,
    n_aver_times: int,
    generator: irm.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of a **swap on average rate**.

    The payment times of the swap are given by
    $$
      t_m = t_0 + m \delta t, \quad m=1,\dots,M.
    $$
    At time $t_{m+1}$, the side paying float receives the amount
    $$
      N \delta t (R-Y(t_{m+1}-\delta s)),
    $$
    where $\delta s = \delta t/K$ and $Y(t_{m+1}-\delta s)$ is the average float
    rate on the interval $[t_m,t_{m+1})$ for the period $\delta s$:
    $$
      Y(t_{m+1}-\delta s) = \frac1{K}\sum_{k=0}^{K-1}
      r(t_m+k\delta s,t_m+ (k+1)\delta s).
    $$

    Args:
        params (df.Swap): The parameters of the swap: the notional $N$, the
            fixed rate $R$, the period between payments $\delta t$, the number
            of payments $M$, and the side of the contract described by the
            boolean `pay_float`.
        n_aver_times (int): The number of averaging times $K$ between payments.
        generator (irm.Generator): A generator of an `InterestRateModel`.

    Returns:
        abc.Iterator[ut.Array]: An iterator of the option values computed
            along the generated model paths.

    """


def gen_swaption(
    params: df.Swap,
    maturity: float,
    generator: irm.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of an interest rate **swaption**.

    At maturity $T$, the owner of the option has the right to enter into the
    swap contract issued at $T$ with notional $N$, period $\delta t$, the number
    of payments $M$, the fixed rate $R(U,\delta t, M)$, and the side determined
    by boolean`pay_float`.

    The payment times of the swap are given by
    $$
      t_m = T + m \delta t, \quad m=1,\dots,M.
    $$
    At time $t_{m+1}$, the side paying float receives the amount
    $$
      N \delta t (R-r(t_{m},t_{m+1})).
    $$

    Args:
        params (df.Swap): The parameters of the swap: the notional $N$, the
            fixed rate $R$, the period between payments $\delta t$, the number
            of payments $M$, and the side of the contract described by the
            boolean `pay_float`.
        maturity (float): The maturity $T$ of the swaption.
        generator (irm.Generator): A generator of an `InterestRateModel`.

    Returns:
        abc.Iterator[ut.Array]: An iterator of the option values computed
            along the generated model paths.

    """


def gen_target_redemption_inverse_floater(
    params: df.CashFlow,
    total_coupon: float,
    generator: irm.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of a **target redemption inverse floater**.

    The payments times in the contract are given by
    $$
      t_m = t_0 + m \delta t, \quad m=1,\dots,M.
    $$
    At time $t_m$,

    1. We receive float interest $N r(t_{m-1},t_m)\delta t$.
    2. We pay

        - the coupon (*inverse float interest*):
              $$
                C(t_m) = N \delta t\max(R - r(t_{m-1},t_m),0)
              $$
              if the total coupon
              $$
                C^{total}(t_m) =\sum_{j=1}^m C(t_j)
              $$
              is less than $QN$ and the payment time is not the maturity: $m<M$.

        - $QN-C^{total}(t_{m-1})$ if $C^{total}(t_{m}) > QN$ or if the payment
            time is the last one: $m = M$. In this case, the trade is
            terminated.

    Note that the total coupon paid to the client over the time of the
    trade equals exactly $QN$.

    Args:
        params (df.CashFlow): The parameters: the notional $N$, the strike
            fixed rate $R$, the period between payments $\delta t$, and the
            maximal number of payments $M$.
        total_coupon (float): The total coupon $Q$ paid as percentage of the
            notional.
        generator (irm.Generator): A generator of an `InterestRateModel`.

    Returns:
        abc.Iterator[ut.Array]: An iterator of the option values computed
            along the generated model paths.

    """
