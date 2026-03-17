"""Help functions for testing of strategies in a model for a single stock."""

import itertools
from collections import abc

import numpy as np

from fcpy.cfl import asset_model as am
from fcpy.cfl import utils as ut
from fcpy.prb import asset_portfolio as amp


def make_float_fx_account(
    initial_wealth: float,
    model: am.Model,
) -> tuple[ut.Array, list[amp.Portfolio]]:
    r"""Constructs a rollover strategy for a foreign float account.

    After a trade at event time $t_m$, the portfolio contains zero-coupon bonds
    in foreign currency that expire at the next event time $t_{m+1}$.

    Args:
        initial_wealth (float): The initial wealth $V(t_0)$ of the strategy.
        model (am.Model): A foreign exchange model with event times
            $(t_0,\dots,t_{M})$. The last event time is the horizon of the
            investment strategy. The model has 1D path.

    Returns:
         tuple[ut.Array, list[Portfolio]]: The first argument is the 1D
            NumPy array of portfolio values $(V(t_m))_{m=0,\dots,M}$. The array
            has  shape `(ntimes,)`.

            The second argument is the list of `Portfolio` classes at times
            $(t_m)_{m=0,\dots,M-1}$. The number of elements in the list equals
            `ntimes-1`.

            The element of the list with index $m$ shows the composition of the
            portfolio, that is, the number the zips *between* event times $t_m$
            and $t_{m+1}$.

    """
    times = model.event_times
    indices = np.arange(times.size - 1)
    maturities = times[1:]
    discounts = model.get_discount(indices, maturities)
    forwards = model.get_forward(indices, maturities)
    zips = discounts * forwards
    spots = model.get_spot(indices + 1)
    zip_growth = spots / zips
    portfolio_values = (
        np.cumprod(np.insert(zip_growth, 0, 1.0)) * initial_wealth
    )

    zip_amounts = portfolio_values[:-1] / zips

    portfolios = [
        amp.Portfolio(
            bonds=np.array([[maturity, 0.0]]),
            zips=np.array([[maturity, zip_amount]]),
        )
        for maturity, zip_amount in zip(maturities, zip_amounts)
    ]

    return (portfolio_values, portfolios)


def is_self_financing(
    strategy: abc.Sequence[amp.Portfolio], model: am.Model, start: int = 0
) -> bool:
    """Checks whether the `strategy` is self-financing.

    Args:
        strategy (abc.Sequence[Portfolio]): A trading strategy as a sequence of
            `Portfolio` classes. An element of the sequence with index `idx`
            describes the positions in zero-coupon bonds and zips between event
            times of the `model` having indexes `start + idx` and `start + idx +
            1`. We should have

            `start + len(strategy) <= model.event_times.size`

        model (am.Model): A model for a single stock. The model has 1D paths.
        start (int): The index of the event time where `strategy` starts. The
            default is 0, in which case, the strategy starts at the initial
            time of the `model`.

    Returns:
        bool: `True` if the `strategy` is self-financing and `False` if not.

    """
    return all(
        np.isclose(
            prev.eval_bonds(idx + start + 1, model)
            + prev.eval_zips(idx + start + 1, model),
            curr.eval_bonds(idx + start + 1, model)
            + curr.eval_zips(idx + start + 1, model),
        )
        for idx, (prev, curr) in enumerate(itertools.pairwise(strategy))
    )
