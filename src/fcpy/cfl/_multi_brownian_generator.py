"""Implementation of generator for correlated Brownian motions."""

import dataclasses
import functools
from collections import abc

import numpy as np

from fcpy.cfl import brownian_generator as bg
from fcpy.cfl import process_generator as pg
from fcpy.cfl import utils as ut


def compute_average_variances(
    event_times: ut.FloatOrArray,
    total_variances: ut.Array,
) -> ut.Array:
    """Compute average variances for all event times from total variances.

    This helper is used to build per-component average variance functions
    for the underlying independent Brownian generators.

    Args:
        total_variances (ut.Array): Cumulative variances evaluated at
            `event_times[1:]`.
        event_times (ut.Array): Strictly increasing sequence of event
            times starting at the initial time.

    Returns:
        ut.Array: An array of average variances for each time in
             `event_times`.
    """
    event_times = np.asarray(event_times)
    assert len(total_variances) + 1 == len(event_times) > 1

    variances = np.empty((len(event_times),))
    variances[1:] = total_variances / (event_times[1:] - event_times[0])
    # Average variance at initial time equals the one at first event time.
    variances[0] = variances[1]
    return variances


@dataclasses.dataclass(frozen=True)
class Generator(pg.Generator):
    r"""Generator for a multi-dimensional Brownian motion.

    Attributes:
        initial_time (float): Inherited from `Generator`; start time
            of the process.
        initial_values (ut.Array): Starting values for each component
            (dimension `d`).
        average_covariance_function (ut.FloatArrayFunction): The average
            covariance function $V$. For a 1D array of times $t_1, \dots, t_n$,
            It returns a 3D array of shape $(ntimes, d, d)$ containing the
            average covariance matrices for each event time.
        brownian_factory (bg.Factory): Factory for 1D Brownian
            generators used to create the independent components.

    """

    initial_values: ut.Array
    average_covariance_function: ut.FloatArrayFunction
    brownian_factory: bg.Factory

    def generate(
        self,
        event_times: ut.Array,
    ) -> abc.Iterator[ut.Array]:
        """Generate correlated Brownian motion paths.

        Args:
            event_times (ut.Array): Strictly increasing sequence of
                times starting at `self.initial_time`.

        Yields:
            ut.Array: Correlated Brownian motion paths as a 2D array with
                shape `(len(event_times), d)`.

        Algorithm:
            1.  Compute total covariances at each event time from the average
                covariance function.
            2.  Calculate the covariance increments between consecutive times.
            3.  Perform an eigenvalue decomposition on each covariance increment
                to get eigenvalues (variances) and eigenvectors (rotation
                matrices).
            4.  Construct independent 1D Brownian motion generators for each
                component, using the computed eigenvalues as their variances.
            5.  Generate paths from the independent generators and compute their
                increments.
            6.  Rotate the independent increments using the eigenvectors to
                obtain correlated increments.
            7.  Sum the correlated increments, starting from `initial_values`,
                to construct the final correlated Brownian motion path.
        """
        ntimes = len(event_times)
        dim = len(self.initial_values)
        total_covariances = (
            self.average_covariance_function(event_times)
            * (event_times - self.initial_time)[:, None, None]
        )
        assert total_covariances.shape == (ntimes, dim, dim)

        covariances = np.diff(total_covariances, axis=0)

        eigenvalues, eigenvectors = np.linalg.eigh(covariances)
        assert eigenvalues.shape == (ntimes - 1, dim)
        assert eigenvectors.shape == (ntimes - 1, dim, dim)
        assert np.all(eigenvalues + 1e-6 > 0)
        np.maximum(eigenvalues, 0.0, out=eigenvalues)

        total_variances = eigenvalues.cumsum(axis=0)
        assert total_variances.shape == (ntimes - 1, dim)

        average_variance_functions = [
            functools.partial(
                compute_average_variances,
                total_variances=vars,
            )
            for vars in total_variances.T
        ]
        generators = [
            self.brownian_factory(
                bg.Parameters(
                    initial_time=self.initial_time,
                    initial_value=initial_value,
                    average_variance_function=average_variance_function,
                )
            )
            for initial_value, average_variance_function in zip(
                self.initial_values, average_variance_functions
            )
        ]

        inner_time_func = None

        def outer_ufunc(path: ut.Array) -> ut.Array:
            # `path` contains independent Brownian paths.
            assert path.shape == (ntimes, dim)

            increments = np.diff(path, axis=0)
            assert increments.shape == (ntimes - 1, dim)
            assert eigenvectors.shape == (ntimes - 1, dim, dim)
            increments = np.einsum("ijk,ik->ij", eigenvectors, increments)
            assert increments.shape == (ntimes - 1, dim)

            path[1:, :] = increments
            path = path.cumsum(axis=0)
            return path

        generator = pg.transform(generators, inner_time_func, outer_ufunc)
        return generator.generate(event_times)
