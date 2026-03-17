"""Utilities to help with testing of generators of stochastic processes."""

from collections import abc
from dataclasses import dataclass

import numpy as np

from fcpy.cfl import process_generator as pg
from fcpy.cfl import utils as ut


@dataclass(frozen=True)
class _GeneratorFromBridges(pg.Generator):
    """Generator that interpolates paths using bridge constraints.

    This class combines a base stochastic process generator with bridge-based
    interpolation to create smooth paths between specified time points. It is
    primarily used for testing purposes where exact values are needed at
    certain times (bridge_times) and interpolated values are used elsewhere.

    Attributes:
        generator (pg.Generator): The underlying stochastic process generator
            that produces paths at bridge time points.
        bridge_times (ut.Array): Array of time points where the base process
            values serve as bridge endpoints for interpolation.
        bridge_factory (abc.Callable[[ut.Array], pg.Generator]): A callable
            that creates a bridge generator from a constraint table.
    """

    generator: pg.Generator
    bridge_times: ut.Array
    bridge_factory: abc.Callable[[ut.Array], pg.Generator]

    def generate(
        self,
        event_times: ut.Array,
    ) -> abc.Iterator[ut.Array]:
        """Generate interpolated paths at specified event times.

        For each sample path from the base generator:
        1. Generates values at bridge times using the base generator
        2. Creates a bridge constraint table with bridge times and values
        3. Uses the bridge factory to create an interpolating generator
        4. Produces final paths at the requested event times

        Args:
            event_times (ut.Array): The time points where path values are
                requested in the output.

        Yields:
            ut.Array: Array of shape (len(event_times),) or with additional
                dimensions depending on the underlying process, containing
                path values at each requested event time.
        """
        ext_bridge_times = np.insert(self.bridge_times, 0, self.initial_time)
        iter_process = self.generator.generate(ext_bridge_times)

        for process in iter_process:
            bridge_table = np.column_stack((self.bridge_times, process[1:]))
            bridge_generator = self.bridge_factory(bridge_table)
            yield next(bridge_generator.generate(event_times))


def make_generator_from_bridges(
    generator: pg.Generator,
    bridge_factory: abc.Callable[[ut.Array], pg.Generator],
    bridge_times: ut.Array,
) -> pg.Generator:
    """Create a generator that uses bridge interpolation for testing purposes.

    This function constructs a composite generator that combines an initial
    stochastic process generator with bridge-based interpolation at specified
    time points. The resulting generator produces paths that match the original
    process at bridge times and use interpolation (via the bridge factory) to
    fill in values at intermediate event times.

    The bridge factory is a callable that accepts a table of bridge constraints
    (maturity times and endpoint values) and returns a generator that can
    interpolate between those constraints.

    Args:
        generator (pg.Generator): The base stochastic process generator that
            produces paths at the bridge times. Must have an initial_time
            strictly less than the first bridge time.
        bridge_factory (abc.Callable[[ut.Array], pg.Generator]): A callable
            that takes a bridge constraint table and returns a generator.
            The constraint table has shape (n_bridges, 2) where each row
            contains [maturity_time, endpoint_value].
        bridge_times (ut.Array): A strictly increasing array of time points
            where the base process values are used as bridge endpoints.
            Must have all elements greater than generator.initial_time.

    Returns:
        pg.Generator: A composite generator that produces interpolated paths
            by combining the base process with bridge-based interpolation.

    """
    if generator is None:
        return None
    assert generator.initial_time < bridge_times[0]
    assert np.all(np.diff(bridge_times) > 0)
    return _GeneratorFromBridges(
        generator.initial_time, generator, bridge_times, bridge_factory
    )
