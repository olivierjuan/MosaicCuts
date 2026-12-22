"""Numba compilation with a pure-Python fallback when numba is absent."""

try:
    from numba import njit, prange
except ImportError:
    njit = None
    prange = range


def jit(parallel: bool = False, nogil: bool = False):
    """``njit(cache=True)``, or the undecorated function without numba."""
    if njit is None:
        return lambda function: function
    return njit(cache=True, parallel=parallel, nogil=nogil)
