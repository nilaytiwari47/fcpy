"""This module implements generators for Brownian motion."""

import bisect
import dataclasses
import math
from collections import abc

import numpy as np

from fcpy.cfl import process_generator as pg
from fcpy.cfl import utils as ut


def get_filling_values(
    variances: ut.Array, idx_left: int, idx_right: int
) -> tuple[int, float, float]:
    """Calculate parameters needed to fill an intermediate point.

    Given a monotone increasing sequence of cumulative variances and two
    indices (left and right), this function finds an intermediate index
    `idx` between `idx_left` and `idx_right` such that
    `variances[idx]` is the first value not less than the midpoint of
    `var_left` and `var_right`.

    It returns a tuple `(idx, wt, std)` where `idx` is the index to fill, `wt`
    is the interpolation weight, and `std` is the conditional standard deviation
    of the midpoint. They are used in the bridge formula::

        path[idx] = (
            wt * path[idx_left] + (1 - wt) * path[idx_right] + std * normal
        )

    Args:
        variances (ut.Array): Increasing sequence of cumulative
            variances.
        idx_left (int): Index of the left endpoint.
        idx_right (int): Index of the right endpoint.

    Returns:
        tuple[int, float, float]: The tuple `(idx, wt, std)` where `idx` is
            the index to fill, `wt` is the interpolation weight, and `std` is
            the conditional standard deviation.

    """
    assert variances[0] == 0.0
    assert np.all(variances[:-1] <= variances[1:])
    assert idx_left + 1 < idx_right

    var_left = variances[idx_left]
    var_right = variances[idx_right]
    if var_left < var_right:
        idx = bisect.bisect_left(
            variances,
            0.5 * (var_left + var_right),
            idx_left + 1,
            idx_right - 1,
        )
        var = variances[idx]
        wt = (var_right - var) / (var_right - var_left)
        assert idx_left < idx < idx_right
        assert var_left < var < var_right
        var_extra = wt * (1.0 - wt) * (var_right - var_left)
        std: float = math.sqrt(var_extra)
    else:
        assert var_left == var_right
        idx, wt, std = idx_left + 1, 1.0, 0.0
    return (idx, wt, std)


# (idx_left,idx_right) -> (idx, weight, std)
type FillingMap = dict[tuple[int, int], tuple[int, float, float]]


def get_filling_map(
    variances: ut.Array, gaps: abc.MutableSequence[tuple[int, int]]
) -> FillingMap:
    """Build a map of intermediate fill parameters for bridge construction.

    Args:
        variances (ut.Array): Strictly increasing variance sequence.
        gaps (MutableSequence[tuple[int, int]]): List of (left, right) index
            pairs to fill. Will be modified during execution and become empty.

    Returns:
        FillingMap: Mapping from (left, right) to (idx, weight, std) for
            each intermediate point needed in bridge construction. The returned
            map will have size len(variances) - 2.

    Note:
        The gaps sequence is modified by this function and will become empty
        at the end.
    """
    filling_map: FillingMap = {}
    while gaps:
        idx_left, idx_right = gaps.pop()
        assert idx_left < idx_right + 1
        idx, wt, std = get_filling_values(variances, idx_left, idx_right)
        filling_map[idx_left, idx_right] = (idx, wt, std)
        new_gaps = [(idx_left, idx), (idx, idx_right)]
        gaps.extend(gap for gap in new_gaps if gap[1] - gap[0] > 1)

    return filling_map


def fill_path(
    path: ut.Array,
    filling_map: FillingMap,
    normals: ut.Array,
) -> None:
    """Fill the path of Brownian bridge according to the filling map.

    Args:
        path (ut.Array): Path array to fill in-place.
        filling_map (FillingMap): Mapping from (left, right) indices to
            (idx, weight, std) for each intermediate point.
        normals (ut.Array): Array of standard normal random variables.
    """
    assert len(normals) == len(filling_map)

    for normal, ((idx_left, idx_right), (idx, wt, std)) in zip(
        normals, filling_map.items()
    ):
        path[idx] = (
            path[idx_left] * wt + path[idx_right] * (1.0 - wt) + std * normal
        )


def assert_variances_times(
    variances: ut.Array,
    event_times: ut.Array,
    initial_time: float,
) -> bool:
    """Check the relations between variances and event times.

    Args:
        variances (ut.Array): Increasing sequence of cumulative variances
            starting at 0.
        event_times (ut.Array): Strictly increasing sequence of
            event times.
        initial_time (float): Initial time matching the first event time.

    Returns:
        bool: Always returns True if all assertions pass.
    """
    assert event_times[0] == initial_time
    assert np.all(event_times[:-1] < event_times[1:])
    assert variances[0] == 0.0
    assert np.all(np.diff(variances) >= 0.0)
    assert len(variances) == len(event_times)
    return True


@dataclasses.dataclass(frozen=True)
class Generator(pg.Generator):
    """Factory for generators of Brownian motion.

    Attributes:
        initial_value (float): The initial value of the Brownian motion.
        average_variance_function (ut.FloatArrayFunction): The average variance
            function.
        npaths (int): Number of paths to generate.
        rng (np.random.Generator): NumPy random number generator.
    """

    initial_value: float
    average_variance_function: ut.FloatArrayFunction
    npaths: int
    rng: np.random.Generator

    def generate(
        self,
        event_times: ut.Array,
    ) -> abc.Iterator[ut.Array]:
        variances = self.average_variance_function(event_times) * (
            event_times - self.initial_time
        )
        assert assert_variances_times(variances, event_times, self.initial_time)
        rows = len(event_times)
        assert rows >= 1
        filling_map = {}
        if rows > 2:
            initial_gaps = [(0, rows - 1)]
            filling_map = get_filling_map(variances, initial_gaps)
            assert len(filling_map) + 2 == len(variances)

        path = np.empty(rows)
        path[0] = self.initial_value
        for _ in range(self.npaths):
            if rows > 1:
                normals = self.rng.standard_normal(rows - 1)
                path[-1] = (
                    self.initial_value + math.sqrt(variances[-1]) * normals[0]
                )
                if rows > 2:
                    fill_path(path, filling_map, normals[1:])
            yield path


def get_subset_indices(subset_list: ut.Array, full_list: ut.Array) -> list[int]:
    """Find indices of subset elements within a larger list.

    Given two strictly increasing sequences, returns the indices where
    each element of subset_list appears in full_list.

    Args:
        subset_list (ut.Array): Strictly increasing sequence that
            is a subset of full_list.
        full_list (ut.Array): Strictly increasing sequence containing
            all elements of subset_list.

    Returns:
        list[int]: Indices where each subset_list element appears in
            full_list.
    """
    indices = []
    idx_subset, idx_full = 0, 0
    len_subset, len_full = len(subset_list), len(full_list)
    while idx_subset < len_subset and idx_full < len_full:
        if subset_list[idx_subset] == full_list[idx_full]:
            indices.append(idx_full)
            idx_subset += 1
        idx_full += 1
    return indices


def get_gaps(
    bridge_indices: abc.Sequence[int], max_idx: int
) -> list[tuple[int, int]]:
    """Compute gaps between bridge points for path filling.

    Identifies intervals (left, right) between bridge indices where
    intermediate points need to be filled during bridge construction.

    Args:
        bridge_indices (Sequence[int]): Sorted indices of bridge points.
        max_idx (int): Maximum index in the full sequence.

    Returns:
        list[tuple[int, int]]: List of (left, right) index pairs where
            right - left > 1, requiring intermediate fills.
    """
    assert bridge_indices
    assert bridge_indices[-1] <= max_idx
    assert bridge_indices[0] > 0

    gap_indices = [0]
    gap_indices.extend(bridge_indices)
    if bridge_indices[-1] < max_idx:
        gap_indices.append(max_idx)

    gaps = [
        (i, j) for i, j in zip(gap_indices[:-1], gap_indices[1:]) if i + 1 < j
    ]
    return gaps


@dataclasses.dataclass(frozen=True)
class BridgesGenerator(pg.Generator):
    """Factory for generators of Brownian bridges.

    Attributes:
        initial_value (float): The initial value of the Brownian motion.
        average_variance_function (ut.FloatArrayFunction): The average variance
            function.
        bridge_times (ut.Array): Times at which the Brownian motion
            takes fixed values.
        bridge_values (ut.Array): Fixed values of the Brownian motion
            at corresponding bridge times.
        npaths (int): Number of paths to generate.
        rng (np.random.Generator): NumPy random number generator.
    """

    initial_value: float
    average_variance_function: ut.FloatArrayFunction
    bridge_times: ut.Array
    bridge_values: ut.Array
    npaths: int
    rng: np.random.Generator

    def generate(
        self,
        event_times: ut.Array,
    ) -> abc.Iterator[ut.Array]:
        # remove unused bridge times
        maturity = event_times[-1]
        idx = bisect.bisect_left(self.bridge_times, maturity)
        bridge_times = self.bridge_times[0 : idx + 1]
        bridge_values = self.bridge_values[0 : idx + 1]

        # merge event times and bridge times
        times = np.union1d(event_times, bridge_times)
        variances = self.average_variance_function(times) * (
            times - self.initial_time
        )
        assert assert_variances_times(variances, times, self.initial_time)

        event_indices = get_subset_indices(event_times, times)
        bridge_indices = get_subset_indices(bridge_times, times)
        rows = len(times)
        assert rows >= 1
        assert set(event_indices) | set(bridge_indices) == set(range(rows))
        filling_map = {}
        if rows > 2:
            initial_gaps = get_gaps(bridge_indices, rows - 1)
            filling_map = get_filling_map(variances, initial_gaps)

        path = np.empty(rows)
        path[0] = self.initial_value
        for i, value in zip(bridge_indices, bridge_values):
            path[i] = value

        for _ in range(self.npaths):
            if maturity > bridge_times[-1]:
                var2 = variances[-1]
                assert var2 == variances[event_indices[-1]]
                assert bridge_indices[-1] < event_indices[-1]
                var1 = variances[bridge_indices[-1]]
                path[-1] = (
                    bridge_values[-1]
                    + math.sqrt(var2 - var1) * self.rng.standard_normal()
                )
            normals = self.rng.standard_normal(len(filling_map))
            fill_path(path, filling_map, normals)
            yield path[event_indices]
