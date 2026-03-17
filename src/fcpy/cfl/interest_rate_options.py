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

import itertools
from collections import abc

import numba as nb
import numpy as np

from fcpy.cfl import data_functions as df
from fcpy.cfl import interest_rate_model as irm
from fcpy.cfl import utils as ut


def gen_cap(
    params: df.CashFlow,
    generator: irm.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of an interest rate **cap**.

    The payment times of the cap are given by
    $$
      t_m = t_0 + m \delta t, \quad m=1,\dots,M.
    $$
    At the payment time $t_{m}$, the cap pays the *caplet*
    $$
      N\delta t \max(r(t_{m-1},t_{m-1}+\delta t) - R,0).
    $$

    Args:
        params (df.CashFlow): The notional $N$, the cap rate $R$, the period
            between payments $\delta t$, and the number of payments $M$.
        generator (irm.Generator): A generator of an `InterestRateModel`.

    Returns:
        abc.Iterator[ut.Array]: An iterator of the option values computed
            along the generated model paths.

    """
    # event times = initial time + payment times except the last
    indices = np.arange(params.npayments)
    event_times = generator.initial_time + indices * params.period
    model_iter = generator.generate(event_times)

    payment_times = event_times + params.period
    last_time = event_times[-1]
    cap_amount = 1.0 + params.rate * params.period
    model = next(model_iter)
    factor = model.get_discount(0, last_time) * params.notional

    for model in itertools.chain([model], model_iter):
        caplets_at_issue = np.maximum(
            1.0 - model.get_discount(indices, payment_times) * cap_amount, 0.0
        )
        payoff = np.sum(
            caplets_at_issue / model.get_discount(indices, last_time),
            axis=0,
        )
        yield factor * payoff


def gen_cap_average_rate(
    params: df.CashFlow,
    n_aver_times: int,
    generator: irm.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of a **cap on average rate**.

    The payment times of the cap are given by
    $$
      t_m = t_0 + m \delta t, \quad m=1,\dots,M.
    $$
    We denote by $\delta s = \delta t/K$ the period for averaging float rates.
    At time $t_{m+1}$, the holder receives the *average rate caplet*:
    $$
      N \delta t \max(Y(t_{m+1}-\delta s) - R, 0),
    $$
    where $Y(t_{m+1}-\delta s)$ is the average float rate in the interval
    $[t_m,t_{m+1})$ for the period $\delta s$:
    $$
       Y(t_{m+1}-\delta s) = \frac1{K}\sum_{k=0}^{K-1}
       r(t_m+k\delta s,t_m+ (k+1)\delta s).
    $$

    Args:
        params (df.CashFlow): The notional $N$, the cap rate $R$, the period
            between payments $\delta t$, and the number of payments $M$.

        n_aver_times (int): The number of averaging times $K$ between payments.
        generator (irm.Generator): A generator of an `InterestRateModel`.

    Returns:
        abc.Iterator[ut.Array]: An iterator of the option values computed
            along the generated model paths.

    """
    # event_times = averaging times
    period = params.period / n_aver_times
    indices = np.arange(params.npayments * n_aver_times)
    event_times = generator.initial_time + indices * period
    model_iter = generator.generate(event_times)

    next_times = event_times + period
    fixed_coupon = params.rate * params.period
    last_time = event_times[-1]
    last_aver_indices = n_aver_times * np.arange(1, params.npayments + 1) - 1
    payment_times = generator.initial_time + params.period * np.arange(
        1, params.npayments + 1
    )
    model = next(model_iter)
    factor = params.notional * model.get_discount(0, last_time)

    for model in itertools.chain([model], model_iter):
        aver_coupons = 1.0 / model.get_discount(indices, next_times) - 1.0
        shape = (params.npayments, n_aver_times) + aver_coupons.shape[1:]
        float_coupons = np.sum(aver_coupons.reshape(shape), axis=1)
        caplets = np.maximum(float_coupons - fixed_coupon, 0.0)
        payoff = (
            caplets
            * model.get_discount(last_aver_indices, payment_times)
            / model.get_discount(last_aver_indices, last_time)
        ).sum(axis=0)
        yield factor * payoff


def gen_coupon_bond(
    params: df.CashFlow,
    generator: irm.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of a **coupon bond**.

    The payment times of the bond are given by
    $$
      t_m = t_0 + m \delta t, \quad m=1,\dots,M.
    $$
    At the payment time $t_{m}$, the bond pays the *coupon* $NR\delta t$. At
    the last payment time $T=t_M$, the bond also pays the notional $N$.

    Args:
        params (df.CashFlow): The notional $N$, the coupon rate $R$, the
            period between payments $\delta t$, and the number of payments $M$.

        generator (irm.Generator): A generator of an `InterestRateModel`.

    Returns:
        abc.Iterator[ut.Array]: An iterator of the option values computed
            along the generated model paths.

    """
    # event times = initial time
    event_times = np.array([generator.initial_time])
    model_iter = generator.generate(event_times)

    payment_times = (
        generator.initial_time
        + np.arange(1, params.npayments + 1) * params.period
    )
    model = next(model_iter)
    discounts = model.get_discount(0, payment_times)
    coupon = params.rate * params.period
    value = params.notional * (discounts.sum(axis=0) * coupon + discounts[-1])

    for model in itertools.chain([model], model_iter):
        yield value


def gen_futures_average_rate(
    maturity: float,
    ntimes: int,
    generator: irm.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate $F(t_0)$, the **futures price on average rate**.

    The futures of these type were traded on EUREX, where they were called
    *EONIA* (Effective Over Night Interest Average) futures.

    The settlement times are given by
    $$
      t_m = t_0 + m\delta t, \quad m=1,\dots,M,
    $$
    where $\delta t = \frac{T-t_0}{M}$. At maturity $T = t_M$, the futures
    price is given by
    $$
      F(T) = 1 - \frac1{M} \sum_{m=1}^M r(t_m,t_m + \delta t).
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
        generator (irm.Generator): A generator of an `InterestRateModel`.

    Returns:
        abc.Iterator[ut.Array]: An iterator of the futures prices computed
            along the generated model paths.

    """
    ## event times = initial time + settlement times
    event_times = np.linspace(generator.initial_time, maturity, ntimes + 1)
    model_iter = generator.generate(event_times)

    indices = np.arange(ntimes + 1)
    period = event_times[1] - event_times[0]
    next_times = event_times + period
    model = next(model_iter)
    discount = model.get_discount(0, maturity)

    for model in itertools.chain([model], model_iter):
        discounts_one_step = model.get_discount(indices, next_times)
        float_account = 1.0 / np.prod(discounts_one_step[:-1], axis=0)
        aver_rates = (1.0 / discounts_one_step[1:] - 1.0) / period
        price = 1.0 - np.mean(aver_rates, axis=0)
        yield discount * float_account * price


@nb.vectorize([nb.float64(nb.float64, nb.float64)])
def _pos_plus(x: float, y: float) -> float:
    """Get ufunc max(x+y,0.) for NumPy."""
    return max(x + y, 0.0)


def gen_ratchet_inverse_floater(
    params: df.CashFlow,
    initial_rate: float,
    leverage: float,
    generator: irm.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of a **ratchet inverse floater**.

    The holder gets coupons $C_m$ at the payments times
    $$
      t_m = t_0 + m \delta t, \quad m=1,\dots,M.
    $$
    The first coupon is
    $$
      C_1 = Nq\delta t.
    $$

    The subsequent coupons are defined recursively as
    $$
      C_m = \max(C_{m-1}+ Np (R-r(t_{m-1},t_m))\delta t,0), \quad m=2,\dots,M.
    $$

    Args:
        params (df.CashFlow): The notional $N$, the fixed rate $R$, the period
            between payments $\delta t$, and the number of payments $M$.
        initial_rate (float): The initial coupon rate $q$
        leverage (float): The leverage factor $p$.
        generator (irm.Generator): A generator of an `InterestRateModel`.

    Returns:
        abc.Iterator[ut.Array]: An iterator of the option values computed
            along the generated model paths.

    """
    # event times = initial time + payment time except the last
    indices = np.arange(params.npayments)
    event_times = generator.initial_time + indices * params.period
    model_iter = generator.generate(event_times)

    last_time = event_times[-1]
    payment_times = event_times + params.period
    fixed_coupon = params.rate * params.period
    initial_coupon = initial_rate * params.period
    model = next(model_iter)
    factor = model.get_discount(0, last_time) * params.notional

    for model in itertools.chain([model], model_iter):
        discount_one_period = model.get_discount(indices, payment_times)
        float_coupons = 1.0 / discount_one_period[1:] - 1.0
        diffs = leverage * (fixed_coupon - float_coupons)
        coupons: ut.Array = _pos_plus.accumulate(  # type: ignore
            np.insert(diffs, 0, initial_coupon, axis=0), axis=0
        )
        discount_last_time = model.get_discount(indices, last_time)
        payoff = np.sum(
            coupons * discount_one_period / discount_last_time, axis=0
        )
        yield factor * payoff


def gen_reset_cap(
    params: df.CashFlow,
    spread: float,
    reset_times: ut.Array,
    generator: irm.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of **resettable cap**.

    The payment times of the cap are given by
    $$
      t_m = t_0 + m\delta t, \quad m=1,\dots,M.
    $$
    At a payment time  $t_{m+1}$, the cap pays the *caplet*
    $$
      N \delta t \max(r(t_{m}, t_{m}+\delta t) - R(t_{m}), 0),
    $$
    where $R(t_m)$ is the *resettable* cap rate given by

    - The initial cap rate $q$ if there are no reset times before $t_m$.

    - The reset value determined at the previous reset time $u(t_m)<t_m$  as
    $$
      R(t_m) = r(u(t_m),u(t_m)+\delta t) + \delta r.
    $$

    Args:
        params (df.CashFlow): The parameters of the cap: the notional $N$,
            the initial cap rate $q$, the period between payments $\delta t$,
            and the number of payments $M$.
        spread (float): The cap spread $\delta r$ over the float rate.
        reset_times (ut.Array): The reset times of the cap. There is at most one
            reset time between every pair of payment times. The first reset time
            is strictly greater than the first payment time. The last reset time
            is strictly less than the last payment time. The set of reset times
            is disjoint with the set of payment times.
        generator (irm.Generator): A generator of an `InterestRateModel`.

    Returns:
        abc.Iterator[ut.Array]: An iterator of the option values computed
            along the generated model paths.

    """
    # event times = initial time + reset times + payment times except the last
    cap_times = (
        generator.initial_time + np.arange(params.npayments) * params.period
    )
    event_times = np.unique(
        np.concatenate(
            (
                cap_times,
                reset_times,
            )
        )
    )
    model_iter = generator.generate(event_times)

    cap_indices = np.searchsorted(event_times, cap_times)
    reset_indices = np.searchsorted(event_times, reset_times)
    repeats = np.diff(reset_indices, prepend=-1, append=event_times.size) - 1

    assert np.all(np.diff(reset_indices) > 1)
    assert np.all(np.diff(cap_indices) > 0)
    assert reset_indices.size + cap_indices.size == event_times.size
    assert repeats.sum() == cap_indices.size
    assert repeats.size == reset_indices.size + 1
    assert np.all(repeats > 0)

    coupon_spread = spread * params.period
    initial_growth_factor = 1.0 + params.rate * params.period
    indices = np.arange(event_times.size)
    next_times = event_times + params.period
    last_time = event_times[-1]
    model = next(model_iter)
    factor = model.get_discount(0, last_time) * params.notional

    for model in itertools.chain([model], model_iter):
        discounts_one_step = model.get_discount(indices, next_times)
        reset_growth_factors = np.insert(
            1.0 / discounts_one_step[reset_indices] + coupon_spread,
            0,
            initial_growth_factor,
            axis=0,
        )
        growth_factors = np.repeat(reset_growth_factors, repeats, axis=0)
        caplets = np.maximum(
            1.0 - discounts_one_step[cap_indices] * growth_factors, 0.0
        )
        discounts_last_time = model.get_discount(cap_indices, last_time)
        payoff = np.sum(caplets / discounts_last_time, axis=0)
        yield payoff * factor


def gen_swap(
    params: df.Swap,
    generator: irm.Generator,
) -> abc.Iterator[ut.Array]:
    r"""Generate the value of an interest rate **swap**.

    The payment times of the swap are given by
    $$
      t_m = t_0 + m \delta t, \quad m=1,\dots,M.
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
        generator (irm.Generator): A generator of an `InterestRateModel`.

    Returns:
        abc.Iterator[ut.Array]: An iterator of the option values computed
            along the generated model paths.

    """
    side = 2 * params.pay_float - 1
    coupon_bond_iter = gen_coupon_bond(params, generator)

    for coupon_bond in coupon_bond_iter:
        yield side * (coupon_bond - params.notional)
