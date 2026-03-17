"""Interface for a generator of an interest-rate model."""

import abc
import collections.abc
import dataclasses

import numpy as np

from fcpy.cfl import utils as ut


@dataclasses.dataclass
class Parameters:
    """Common parameters of interest rate models."""

    initial_time: float
    """The initial time $t_0$."""

    discount_curve: ut.FloatArrayFunction
    r"""The initial discount curve $D(t_0,T)$, $T\geq t_0$."""


@dataclasses.dataclass(frozen=True)
class Model(abc.ABC):
    """Represents a path of an interest rate model.

    This abstract base class defines the interface for a single simulated path
    of an interest rate model over a discrete set of event times.

    """

    event_times: ut.Array
    """A strictly increasing vector of event times.

       The first element is the initial time.
    """

    @abc.abstractmethod
    def get_discount(
        self, indices_event_times: ut.IntOrArray, maturities: ut.FloatOrArray
    ) -> ut.Array:
        """Computes discount factors.

        The discount factors are computed at event times with
        `indices_event_times` for `maturities`. If `indices_event_times` and
        `maturities` have identical shapes, then the forward prices are computed
        element-wise. If not, then `indices_event_times` and `maturities` are
        first broadcasted into common shape.

        Args:
            indices_event_times (ut.IntOrArray): An index or an array of
                indices of event times.
            maturities (ut.FloatOrArray): A float or an array of floats
                representing maturities for discount factors computed at event
                times with indexes from `indices_event_times`. It has to be
                broadcast-compatible with `indices_event_times`.

        Returns:
            ut.Array: The computed discount factors. The shape of this NumPy
                array starts with the broadcasted shape of `indices_event_times`
                and `maturities` and then is followed by the optional (maybe
                empty) shape of initial conditions.

        """


@dataclasses.dataclass(frozen=True)
class Generator(abc.ABC):
    """An abstract factory for generating paths of an interest rate model.

    Subclasses should implement the `generate` method to produce an iterator
    over instances of interest rate `Model`.

    """

    initial_time: float
    """ The initial time of the model. It has to match the first element of
    any vector of `event_times` passed to the `generate` function.  """

    @abc.abstractmethod
    def generate(
        self, event_times: ut.Array
    ) -> collections.abc.Iterator[Model]:
        """Generates paths of an interest rate model.

        Args:
            event_times (ut.Array): A strictly increasing sequence of times
                for which model instances should be produced. The first element
                must be equal to the `initial_time`.

        Yields:
            collections.abc.Iterator[Model]: An iterator that yields instances
                of interest rate `Model`. Each instance represents a simulated
                path of the model over `event_times`.

        """


@dataclasses.dataclass(frozen=True)
class _DetermModel(Model):
    """A deterministic interest rate model."""

    discount_curve: ut.FloatArrayFunction
    r"""The initial discount curve $D(t_0,T)$, $T\geq t_0$."""

    def get_discount(
        self, indices_event_times: ut.IntOrArray, maturities: ut.FloatOrArray
    ) -> ut.Array:
        times = self.event_times[indices_event_times]
        return self.discount_curve(maturities) / self.discount_curve(times)


@dataclasses.dataclass(frozen=True)
class _DetermGenerator(Generator):
    """Generator for a deterministic interest rate model."""

    discount_curve: ut.FloatArrayFunction
    """A function $D(t_0,t)$ that returns the discount factors for maturities
    $t$ at the initial time $t_0$."""

    npaths: int
    """The number of identical paths produced be the model generator. """

    def generate(
        self, event_times: ut.Array
    ) -> collections.abc.Iterator[Model]:
        """Generates identical paths for the deterministic model."""
        event_times = np.atleast_1d(event_times)
        if event_times.size == 0:
            raise ValueError("event_times must be non-empty")
        if not np.all(np.diff(event_times) > 0):
            raise ValueError("event_times must be strictly increasing")
        if event_times[0] != self.initial_time:
            raise ValueError("event_times[0] must equal initial_time")
        paths = [
            _DetermModel(
                event_times=event_times, discount_curve=self.discount_curve
            )
            for _ in range(self.npaths)
        ]
        return iter(paths)


def make_determ_generator(params: Parameters, npaths: int = 2) -> Generator:
    r"""Creates a generator for a deterministic interest rate model.

    In a deterministic model, interest rates are not random. The discount factor
    at event time $t$ for maturity $T$ is given by
    $$
        D(t,T) = \frac{D(t_0,T)}{D(t_0,t)},
    $$
    where $t_0$ is the initial time.

    Args:
        params (Parameters): The parameters of a model with deterministic
            interest rates.
        npaths (int): The number of identical paths produced be the model
              generator. The default number is 2 to avoid division by zero in
              the computation of sample variances.

    Returns:
        Generator: A generator that produces model instances for a
            deterministic interest rate model.

    """
    return _DetermGenerator(
        initial_time=params.initial_time,
        discount_curve=params.discount_curve,
        npaths=npaths,
    )
