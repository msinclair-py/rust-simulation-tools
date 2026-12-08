"""Fast algorithms for molecular dynamics trajectories and AMBER workflows."""

from . import rust_simulation_tools as _ext
from .rust_simulation_tools import *  # noqa: F401, F403

__doc__ = _ext.__doc__
if hasattr(_ext, "__all__"):
    __all__ = list(_ext.__all__)
