"""Small numerical tools shared by power-system models."""

from .implicit import attach_implicit_vjp
from .linear_solvers import (
    SPARSE_LINEAR_SOLVERS,
    require_sparse_linear_solver,
)

__all__ = (
    "SPARSE_LINEAR_SOLVERS",
    "attach_implicit_vjp",
    "require_sparse_linear_solver",
)
