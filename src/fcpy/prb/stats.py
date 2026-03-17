"""A collection of statistical functions."""

from fcpy.cfl import utils as ut


def eval_max_drawdown(values: ut.Array) -> ut.Array:
    r"""Calculates the **maximum drawdown** of an array.

    The *drawdown* at time $t_m$ is defined as
    $$
      U(t_m) = \frac{V^*(t_m) - V(t_m)}{V^*(t_m)},
    $$
    where $V(t_m)$ is the value at $t_m$ and $V^*(t_m) =
    \max_{k=0,1,\dots,m} V(t_k)$ is the running maximum.

    The *maximum drawdown* over times $(t_0,\dots,t_M)$ is
    $$
       U^*(t_M) = \max_{m=0,1,\dots,M} U(t_m).
    $$

    Args:
        values (ut.Array): A NumPy array of shape `(ntimes,...)` storing values
            $(V(t_m))_{m=0,\dots,M}$. We assume that $V(t_0)>0$.

    Returns:
        ut.Array: The maximum drawdown $U^*(t_M)$ of an array of values
             $V(t_m)$, $m=0,\dots,M$.

    """
