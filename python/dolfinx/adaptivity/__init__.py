# Copyright (C) 2025 DOLFINx Project
#
# This file is part of DOLFINx (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later

"""Adaptive error diagnostics and mesh refinement suggestions.

This module provides tools for:
- Computing cell-level error indicators (Zienkiewicz-Zhu, residual-based)
- Analyzing mesh quality (aspect ratio, skewness, angles, Jacobian)
- Checking boundary condition residuals
- Suggesting cells for refinement
- Estimating DOF growth after refinement
- Parallel MPI aggregation of error statistics

Examples:
    >>> from dolfinx import fem, mesh, adaptivity
    >>> from mpi4py import MPI
    >>> import ufl
    >>>
    >>> # Create mesh and solve Poisson equation
    >>> msh = mesh.create_unit_square(MPI.COMM_WORLD, 8, 8)
    >>> V = fem.functionspace(msh, ("Lagrange", 1))
    >>> u = ufl.TrialFunction(V)
    >>> v = ufl.TestFunction(V)
    >>> x = ufl.SpatialCoordinate(msh)
    >>>
    >>> a = ufl.dot(ufl.grad(u), ufl.grad(v)) * ufl.dx
    >>> L = ufl.sin(ufl.pi * x[0]) * ufl.sin(ufl.pi * x[1]) * v * ufl.dx
    >>>
    >>> # Dirichlet BC
    >>> def boundary(x):
    ...     return np.isclose(x[0], 0) | np.isclose(x[0], 1) | np.isclose(x[1], 0) | np.isclose(x[1], 1)
    >>>
    >>> bc = fem.dirichletbc(fem.Constant(msh, 0.0),
    ...                        fem.locate_dofs_geometrical(V, boundary), V)
    >>>
    >>> # Solve
    >>> problem = fem.petsc.LinearProblem(a, L, bcs=[bc])
    >>> uh = problem.solve()
    >>>
    >>> # Run adaptive diagnostics
    >>> diag = adaptivity.compute_diagnostics(uh, problem_type="poisson")
    >>> print(diag.summary())
    >>>
    >>> # Get refinement suggestions
    >>> refine_cells = diag.refinement_suggestion.cells()
    >>> dof_growth = diag.dof_growth_estimate
    >>> print(f"DOFs will grow from {dof_growth.current_dofs_global} to "
    ...       f"{dof_growth.estimated_dofs_global}")
"""

from __future__ import annotations

import typing
from dataclasses import dataclass
from enum import Enum, auto

import numpy as np
import numpy.typing as npt

from dolfinx import cpp as _cpp
from dolfinx.cpp.adaptivity import (
    BCResidualStatus,
    ErrorEstimateType,
    MeshQualityMetric,
    ProblemType,
    RefinementStrategy,
)

if typing.TYPE_CHECKING:
    from mpi4py.MPI import Intracomm

    from dolfinx.fem import Function, FunctionSpace
    from dolfinx.mesh import Mesh


__all__ = [
    "ErrorEstimateType",
    "MeshQualityMetric",
    "RefinementStrategy",
    "ProblemType",
    "BCResidualStatus",
    "compute_diagnostics",
    "compute_error_indicator",
    "compute_zz_gradient_error",
    "compute_residual_error",
    "compute_mesh_quality",
    "select_refinement_cells",
    "estimate_dof_growth",
    "AdaptiveDiagnostics",
]


class AdaptiveDiagnostics:
    """Complete adaptive diagnostics result.

    Contains all computed error estimates, mesh quality metrics,
    refinement suggestions, and DOF growth estimates.

    Attributes:
        problem_type: Type of PDE problem
        error_indicators: Per-cell error indicators (optional)
        mesh_quality: Per-cell mesh quality metrics (optional)
        boundary_residual: Boundary condition residuals (optional)
        refinement_suggestion: Cells suggested for refinement
        dof_growth_estimate: Estimated DOF growth after refinement
        error_statistics: Aggregated error statistics
    """

    def __init__(
        self,
        cpp_diag: typing.Union[
            _cpp.adaptivity.AdaptiveDiagnostics_float32,
            _cpp.adaptivity.AdaptiveDiagnostics_float64,
        ],
    ):
        self._cpp_object = cpp_diag

    @property
    def problem_type(self) -> ProblemType:
        return self._cpp_object.problem_type

    @problem_type.setter
    def problem_type(self, value: ProblemType):
        self._cpp_object.problem_type = value

    @property
    def error_indicators(self):
        return self._cpp_object.error_indicators

    @property
    def mesh_quality(self):
        return self._cpp_object.mesh_quality

    @property
    def boundary_residual(self):
        return self._cpp_object.boundary_residual

    @property
    def refinement_suggestion(self):
        return self._cpp_object.refinement_suggestion

    @property
    def dof_growth_estimate(self):
        return self._cpp_object.dof_growth_estimate

    @property
    def error_statistics(self):
        return self._cpp_object.error_statistics

    def summary(self) -> str:
        """Generate human-readable summary of diagnostics.

        Returns:
            Multi-line string with summary of all diagnostics.
        """
        return self._cpp_object.summary()

    def __repr__(self) -> str:
        stats = self.error_statistics
        return (
            f"AdaptiveDiagnostics("
            f"num_cells={stats.total_num_cells}, "
            f"max_error={stats.max_cell_error:.3e}, "
            f"cells_to_refine={len(self.refinement_suggestion)})"
        )


def compute_zz_gradient_error(u: Function) -> typing.Any:
    """Compute Zienkiewicz-Zhu (ZZ) gradient recovery error estimator.

    The ZZ estimator uses recovered (smoothed) gradients to estimate
    the discretization error in each cell.

    Args:
        u: Finite element solution function.

    Returns:
        CellErrorIndicators object with per-cell error estimates.
    """
    return _cpp.adaptivity.compute_zz_gradient_error(u._cpp_object)


def compute_residual_error(u: Function) -> typing.Any:
    """Compute residual-based error estimator.

    The residual estimator uses the PDE residual (interior and facet jumps)
    to estimate the discretization error.

    Args:
        u: Finite element solution function.

    Returns:
        CellErrorIndicators object with per-cell error estimates.
    """
    return _cpp.adaptivity.compute_residual_error(u._cpp_object)


def compute_error_indicator(
    u: Function, problem_type: ProblemType = ProblemType.generic
) -> typing.Any:
    """Compute problem-specific error indicator.

    Automatically selects appropriate error estimator based on problem type:
    - Poisson/Helmholtz: ZZ gradient recovery
    - Linear elasticity: Residual-based
    - Stokes/Navier-Stokes: Combined ZZ + residual

    Args:
        u: Finite element solution function.
        problem_type: Type of PDE problem.

    Returns:
        CellErrorIndicators object with per-cell error estimates.
    """
    return _cpp.adaptivity.compute_error_indicator(u._cpp_object, problem_type)


def compute_mesh_quality(
    msh: Mesh,
    threshold_aspect_ratio: float = 20.0,
    threshold_skewness: float = 0.8,
) -> typing.Any:
    """Compute mesh quality metrics for all cells.

    Computes:
    - Aspect ratio (h_max / h_min)
    - Skewness (0 = ideal, 1 = worst)
    - Radius ratio (circumradius / inradius)
    - Minimum/maximum angles
    - Jacobian determinant

    Args:
        msh: The mesh to analyze.
        threshold_aspect_ratio: Aspect ratio above which cells are flagged.
        threshold_skewness: Skewness above which cells are flagged.

    Returns:
        MeshQualityMetrics object with per-cell quality metrics.
    """
    return _cpp.adaptivity.compute_mesh_quality(
        msh._cpp_object, threshold_aspect_ratio, threshold_skewness
    )


def select_refinement_cells(
    indicators: typing.Any,
    strategy: RefinementStrategy = RefinementStrategy.error_fraction,
    fraction: float = 0.5,
    mesh_quality: typing.Optional[typing.Any] = None,
) -> typing.Any:
    """Select cells for refinement based on error indicators.

    Available strategies:
    - error_fraction: Select cells where error > max_error * fraction
    - cell_fraction: Select top fraction of cells by error
    - combined: Select high error cells AND poor quality cells

    Args:
        indicators: Cell error indicators.
        strategy: Refinement selection strategy.
        fraction: Threshold fraction (depends on strategy).
        mesh_quality: Optional mesh quality metrics for 'combined' strategy.

    Returns:
        RefinementSuggestion object with cells to refine.
    """
    if strategy == RefinementStrategy.error_fraction:
        return _cpp.adaptivity.select_by_error_fraction(indicators, fraction)
    elif strategy == RefinementStrategy.cell_fraction:
        return _cpp.adaptivity.select_cell_fraction(indicators, fraction)
    elif strategy == RefinementStrategy.combined and mesh_quality is not None:
        return _cpp.adaptivity.select_combined(indicators, mesh_quality, fraction)
    else:
        return _cpp.adaptivity.select_by_error_fraction(indicators, fraction)


def estimate_dof_growth(
    V: FunctionSpace,
    cells_to_refine: npt.NDArray[np.int32],
    strategy: RefinementStrategy = RefinementStrategy.error_threshold,
) -> typing.Any:
    """Estimate DOF growth after refining given cells.

    The estimate assumes uniform refinement of marked cells:
    - 2D: Each refined cell becomes 4 cells
    - 3D: Each refined cell becomes 8 cells

    Args:
        V: The function space.
        cells_to_refine: Array of cell indices to refine.
        strategy: Refinement strategy (for metadata).

    Returns:
        DOFGrowthEstimate with current and estimated DOF counts.
    """
    return _cpp.adaptivity.estimate_dof_growth(
        V._cpp_object, cells_to_refine, strategy
    )


def compute_diagnostics(
    u: Function,
    problem_type: typing.Union[str, ProblemType] = ProblemType.generic,
    refinement_strategy: typing.Union[str, RefinementStrategy] = RefinementStrategy.combined,
    error_fraction: float = 0.5,
) -> AdaptiveDiagnostics:
    """Compute complete adaptive diagnostics for a solution.

    This is the main entry point for post-solve adaptive analysis.
    It computes:
    1. Cell-level error indicators (problem-specific)
    2. Mesh quality metrics
    3. Refinement suggestions
    4. DOF growth estimate

    Args:
        u: Finite element solution function.
        problem_type: Type of PDE problem. Can be string:
            - "generic", "poisson", "helmholtz", "linear_elasticity",
              "hyperelasticity", "stokes", "navier_stokes", "maxwell",
              "advection_diffusion"
        refinement_strategy: Strategy for selecting refinement cells.
            Can be string: "error_threshold", "error_fraction",
            "fixed_number", "cell_fraction", "combined"
        error_fraction: Fraction for refinement threshold (0-1).

    Returns:
        AdaptiveDiagnostics object containing all computed metrics.

    Example:
        >>> diag = adaptivity.compute_diagnostics(uh, problem_type="poisson")
        >>> print(diag.summary())
        >>> refine_cells = diag.refinement_suggestion.cells()
    """
    if isinstance(problem_type, str):
        problem_type = ProblemType[problem_type]

    if isinstance(refinement_strategy, str):
        refinement_strategy = RefinementStrategy[refinement_strategy]

    cpp_diag = _cpp.adaptivity.compute_adaptive_diagnostics(
        u._cpp_object, problem_type, refinement_strategy, error_fraction
    )

    return AdaptiveDiagnostics(cpp_diag)


def aggregate_global_statistics(
    local_stats: typing.Any, comm: Intracomm
) -> typing.Any:
    """Aggregate error statistics across MPI processes.

    Args:
        local_stats: ErrorStatistics from local rank.
        comm: MPI communicator.

    Returns:
        Global ErrorStatistics across all ranks.
    """
    return _cpp.adaptivity.aggregate_error_statistics(local_stats, comm)


def gather_global_refinement_suggestions(
    local_suggestion: typing.Any, comm: Intracomm
) -> list[tuple[int, int, str, float]]:
    """Gather refinement suggestions from all MPI processes.

    Args:
        local_suggestion: RefinementSuggestion from local rank.
        comm: MPI communicator.

    Returns:
        List of (rank, local_cell_idx, reason, priority) from all ranks.
    """
    return _cpp.adaptivity.gather_refinement_suggestions(local_suggestion, comm)
