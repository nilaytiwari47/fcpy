r"""Utilities module for cfl.

The module contains the following type aliases:

`type Array = npt.NDArray[np.float64]`: NumPy array of floats.

`type ArrayFunction = abc.Callable[[Array], Array]`: a mapping between NumPy
     arrays.

`type ComplexOrArray = complex | npt.NDArray[np.complexfloating]`: A complex
     number or a NumPy array of complex numbers.

`type ChFunction = abc.Callable[[ut.Array,ut.Array],complex]`, where

- first argument (`ut.Array`) is a strictly increasing NumPy array of times
  $(t_k)$ of shape `(ntimes,)`.

- second argument (`ut.Array`) is a NumPy array of powers $(\lambda_{kl})$ of
  shape `(ntimes,)` if $d=1$ and `(ntimes,d)` if $d>1$.

- The function returns the value of a characteristic function which is a complex
number.

`type FloatArrayFunction = abc.Callable[[FloatOrArray], Array]`: a mapping
     taking float or NumPy array and returning NumPy array.

`type FloatOrArray = float | npt.NDArray[np.float64]`: float or NumPy array of
     float.

`type IntOrArray = int | npt.NDArray[np.int64]:` integer or NumPy array of
     integers.

"""

from collections import abc

import numpy as np
import numpy.typing as npt

# types
type Array = npt.NDArray[np.floating]
"""A NumPy array of floats."""

type ArrayFunction = abc.Callable[[Array], Array]
"""A function that maps NumPy array into NumPy array."""

type ComplexOrArray = complex | npt.NDArray[np.complexfloating]
"""A complex number or a NumPy array of complex numbers."""

type ChFunction = abc.Callable[[Array, Array], complex]
"""The type of a characteristic function of a stochastic process.

It follows the pattern (times,powers) -> complex. """

type FloatOrArray = float | np.floating | npt.NDArray[np.floating]
"""A float or NumPy array of floats."""

type IntOrArray = int | np.integer | npt.NDArray[np.integer]
"""An int or NumPy array of integers."""

type FloatArrayFunction = abc.Callable[[FloatOrArray], Array]
"""A function that takes a float or NumPy array and returns a NumPy array."""
