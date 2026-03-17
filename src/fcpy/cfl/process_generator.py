"""An interface for a generator of a stochastic process.

This module defines the `Generator` abstract base class, which serves as
a blueprint for generating stochastic processes.  The module also provides the
`transform` utility function for making new process
generators and `eval_cf` function for estimation of full characteristic
functions using Monte Carlo method.

"""

import abc
import collections.abc
import itertools
from dataclasses import dataclass

import numpy as np

from fcpy.cfl import utils as ut


@dataclass(frozen=True)
class Generator(abc.ABC):
    """Abstract base class for a stochastic process generator."""

    initial_time: float
    """ The initial time of the process. It needs to match the first element of
    any vector of `event_times` passed to the `generate` function.  """

    @abc.abstractmethod
    def generate(
        self, event_times: ut.Array
    ) -> collections.abc.Iterator[ut.Array]:
        """Generate process paths for given event times.

        Args:
            event_times (ut.Array): Strictly increasing sequence of
                times at which to generate process values. The first element
                should equal `self.initial_time`.

        Yields:
            ut.Array: Array with shape `(ntimes,)` if $d=1$ and shape`(ntimes,
                d)` if $d>1$, where `ntimes = len(event_times)` and `d` is the
                process dimension. Each yielded path represents one simulated
                trajectory.

        Notes:
            For efficiency, implementations typically yield paths that refer to
            the same underlying NumPy array. If you want to work with several
            paths (e.g., by creating a list), you should make a deep copy of
            each yielded path.

        """


@dataclass(frozen=True)
class _TransformGenerators(Generator):
    """Transform multiple process generators into a single generator."""

    generators: collections.abc.Sequence[Generator]
    inner_time_func: ut.ArrayFunction | None
    outer_ufunc: ut.ArrayFunction

    def generate(
        self,
        event_times: ut.Array,
    ) -> collections.abc.Iterator[ut.Array]:
        """Generate transformed process paths for given event times."""
        if not self.generators:
            raise ValueError("generators sequence must not be empty")
        if event_times[0] != self.initial_time:
            raise ValueError(
                f"First event time {event_times[0]} must equal "
                f"initial_time {self.initial_time}"
            )
        if not all(np.diff(event_times) > 0):
            raise ValueError("event_times must be strictly increasing")

        rows = len(event_times)
        paths_iter = [
            generator.generate(event_times) for generator in self.generators
        ]

        components = []
        current_col = 0

        if self.inner_time_func:
            time_path = self.inner_time_func(event_times).reshape(rows, -1)
            components.append(time_path)
            current_col += time_path.shape[1]

        slices = []
        for path_iter in paths_iter:
            path = next(path_iter).reshape(rows, -1)
            components.append(path)
            width = path.shape[1]
            slices.append(slice(current_col, current_col + width))
            current_col += width

        in_path = np.hstack(components)
        yield self.outer_ufunc(in_path)

        for paths in zip(*paths_iter):
            for slc, path in zip(slices, paths):
                in_path[:, slc] = path.reshape(rows, -1)
            yield self.outer_ufunc(in_path)


def transform(
    generators: collections.abc.Sequence[Generator],
    inner_time_func: ut.ArrayFunction | None,
    outer_ufunc: ut.ArrayFunction,
) -> Generator:
    """Creates a new process generator by transforming existing generators.

    This function acts as a factory, creating a new `Generator` that combines
    and transforms the outputs of one or more input generators.  The
    transformation consists of two steps:

    1. The deterministic time-dependent columns are constructed by
          `inner_time_func`.

    2. The deterministic columns of the first step and new paths from
          `generators` are transformed into the new path by `outer_ufunc`.  For
          maximal efficiency this `outer_ufunc` needs to be implemented using
          NumPy universal functions.

    The input to `outer_ufunc` is structured as a 2D array with columns:

    - `[time_cols | gen0_cols | gen1_cols | ...]` if `inner_time_func` is
      provided.

    - `[gen0_cols | gen1_cols | ...]`, otherwise.

    The `time_cols` contain static time-dependent values, and `gen*_cols` hold
    the dynamic paths from each generator in sequence.

    Args:
        generators (collections.abc.Sequence[Generator]): A sequence of process
            generators to transform. All generators must have the same
            `initial_time`.
        inner_time_func (ut.ArrayFunction | None): An optional callable that
            produces deterministic, path-independent data. It receives the
            `event_times` array of shape `(ntimes,)` and returns a 2D NumPy
            array of shape `(ntimes, d_inner)`. This data is computed only once
            and concatenated with the paths from the input `generators`. If
            `None`, then no deterministic data is added.
        outer_ufunc (ut.ArrayFunction): A callable that computes a new process
            path from a table of inputs. The table consists of columns from
            `inner_time_func` (if any) and columns from the paths of the input
            `generators`. This function should ideally be implemented using
            only NumPy universal functions (ufunc) for performance.

    Returns:
        Generator: A new `Generator` that combines paths from multiple process
           generators and applies a transformation function to produce new
           process paths.

    """
    if not generators:
        raise ValueError("The `generators` sequence must not be empty.")

    initial_time = generators[0].initial_time
    if not all(
        generator.initial_time == initial_time for generator in generators[1:]
    ):
        raise ValueError("All generators must have the same `initial_time`.")

    return _TransformGenerators(
        initial_time=initial_time,
        generators=generators,
        inner_time_func=inner_time_func,
        outer_ufunc=outer_ufunc,
    )


def eval_cf(
    generator: Generator, times: ut.Array, powers: ut.Array
) -> tuple[complex, float, int]:
    r"""Estimate the characteristic function of a process from its generator.

    The characteristic function of a $d$-dimensional stochastic process $X$
    has the form:
    $$
     \phi((t_k),(\lambda_{kl})) =
     \mathbb{E}\left[\exp\left(i \sum_{kl} \lambda_{kl} X_l(t_k)\right)\right]
    $$
    The function can be used for testing of generators for stochastic processes
    with known characteristic functions.

    Args:
        generator (Generator): A generator for a $d$-dimensional process $X$.
        times (ut.Array): A strictly increasing NumPy array of times $(t_k)$ of
            shape `(ntimes,)`. We should have
            `times[0]>=generator.initial_time`.
        powers (ut.Array): A Numpy array of powers $(\lambda_{kl})$ for
            characteristic function of shape `(ntimes,)` if $d=1$ and
            `(ntimes,d)` if $d>1$.`

    Returns:
        tuple[complex, float, int]: The tuple containing

             1. The MC estimate $\widehat{\phi}$ of the characteristic function
             $\phi$.
             2. The MC estimate  $\widehat{\sigma}$ of the standard deviation of
             $|\widehat{\phi}-\phi|$. We use the formula:
             $$
               \widehat{\sigma}^2 = \frac{1 - |\widehat{\phi}|^2}{n}.
             $$
             3. The number of paths $n$ produced by the generator.

    """
    assert times[0] >= generator.initial_time
    assert np.all(np.diff(times) > 0)
    idx = 0
    if times[0] > generator.initial_time:
        times = np.insert(times, 0, generator.initial_time)
        idx = 1

    path_iter = generator.generate(times)
    first_path = next(path_iter)
    powers_view = powers.reshape(first_path.shape)
    sum_val = 0j
    count = 0

    for path in itertools.chain([first_path], path_iter):
        sum_val += np.exp(1j * np.sum(powers_view * path[idx:]))
        count += 1

    mean_val = sum_val / count
    std_val = np.sqrt(np.abs((1.0 - np.abs(mean_val) ** 2) / count))
    return (mean_val, std_val, count)
