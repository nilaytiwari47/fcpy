r"""Help functions for testing of strategies in interest rate models."""

import itertools
from collections import abc

import numpy as np

from fcpy.cfl import interest_rate_model as irm
from fcpy.cfl import interest_rate_portfolio as irp
from fcpy.cfl import utils as ut


def make_float_account(
    initial_wealth: float,
    model: irm.Model,
) -> tuple[ut.Array, list[irp.Portfolio]]:
    r"""Constructs a rollover strategy for a float account.

    After a trade at event time $t_m$, the portfolio contains zero-coupon bonds
    that expire at the next event time $t_{m+1}$.

    Args:
        initial_wealth (float): The initial wealth $V(t_0)$ of the strategy.
        model (irm.Model): An interest rate model with event times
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
            portfolio, that is, the number of zero-coupon bonds *between* event
            times $t_m$ and $t_{m+1}$.

    """
    times = model.event_times
    indices = np.arange(times.size)

    assert initial_wealth > 0

    bonds = model.get_discount(indices[:-1], times[1:])
    growth = 1.0 / bonds
    values = np.cumprod(np.insert(growth, 0, 1.0)) * initial_wealth
    amounts = values[:-1] / bonds

    portfolios = [
        irp.Portfolio(
            bonds=np.array([[time, amount]]),
        )
        for time, amount in zip(times[1:], amounts)
    ]

    return (values, portfolios)


def is_self_financing(
    strategy: abc.Sequence[irp.Portfolio], model: irm.Model, start: int = 0
) -> bool:
    """Checks whether the `strategy` is self-financing.

    Args:
        strategy (abc.Sequence[irp.Portfolio]): A trading strategy as a sequence
            of `Portfolio` classes. An element of the sequence with index `idx`
            describes the positions in zero-coupon bonds between event times of
            the `model` having indexes `start + idx` and `start + idx + 1`.  We
            should have

            `start + len(strategy) <= model.event_times.size`

        model (irm.Model): An interest rate model. The model has 1D path.
        start (int): The index of the event time where `strategy` starts. The
            default is 0, in which case, the strategy starts at the initial
            time of the `model`.

    Returns:
        bool: `True` if the `strategy` is self-financing and `False` if not.

    """
    return all(
        np.isclose(
            prev.eval_bonds(start + idx + 1, model),
            curr.eval_bonds(start + idx + 1, model),
        )
        for idx, (prev, curr) in enumerate(itertools.pairwise(strategy))
    )
