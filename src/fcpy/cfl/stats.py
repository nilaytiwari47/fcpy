"""A collection of statistical functions."""

import collections.abc

import numpy as np
import welford as wl  # type: ignore

from fcpy.cfl import utils as ut


def eval_mean_var(
    iter_path: collections.abc.Iterable[ut.Array],
) -> tuple[ut.Array, ut.Array, int]:
    """Computes mean and variance of data sample from iterator.

    The computation uses the Welford algorithm.

    Args:
        iter_path (abc.Iterator[ut.Array]): The iterator to the data.

    Returns:
        tuple[ut.Array, ut.Array, int]: The tuple containing NumPy arrays of
            means and variances for the data and the number of paths.

    """
    method = wl.Welford()
    for path in iter_path:
        method.add(path)

    return (method.mean, method.var_s, method.count)  # type: ignore


def eval_mean(
    iter_path: collections.abc.Iterable[ut.Array],
) -> tuple[ut.Array, ut.Array, int]:
    r"""Computes mean and the error of the mean from data sample.

    The error of the mean is estimated as
    $$
      \text{mean error} = \sqrt{\frac{\text{sample variance}}{n}},
    $$
    where $n$ is the number of observations. The sample mean and variance are
    estimated using Welford algorithm.

    Args:
        iter_path (abc.Iterator[ut.Array]): The iterator to the data.

    Returns:
        tuple[ut.Array, ut.Array, int]: The tuple `(mean,mean_err,npaths)`
            containing NumPy arrays of estimated means and means errors for the
            data sample and the number of paths $n$.

    """
    mean, var, count = eval_mean_var(iter_path)
    err = np.sqrt(var / count)
    return (mean, err, count)
