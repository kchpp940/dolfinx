# Copyright (C) 2025 DOLFINx Project
#
# This file is part of DOLFINx (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later

from mpi4py import MPI

import numpy as np
import pytest
from petsc4py.PETSc import ScalarType

import ufl
from dolfinx import adaptivity, fem, mesh
from dolfinx.cpp.adaptivity import (
    BCResidualStatus,
    ErrorEstimateType,
    MeshQualityMetric,
    ProblemType,
    RefinementStrategy,
)
from dolfinx.fem.petsc import LinearProblem


def test_enum_values():
    """Test that all enum types are correctly exposed."""
    assert ErrorEstimateType.zienkiewicz_zhu != ErrorEstimateType.residual
    assert RefinementStrategy.combined != RefinementStrategy.error_threshold
    assert ProblemType.poisson != ProblemType.navier_stokes
    assert MeshQualityMetric.aspect_ratio != MeshQualityMetric.skewness
    assert BCResidualStatus.ok != BCResidualStatus.error


def test_error_indicators_basic():
    """Test basic error indicator computation."""
    msh = mesh.create_unit_square(MPI.COMM_WORLD, 8, 8)
    V = fem.functionspace(msh, ("Lagrange", 1))

    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)
    x = ufl.SpatialCoordinate(msh)
    f = ufl.sin(ufl.pi * x[0]) * ufl.sin(ufl.pi * x[1])

    a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
    L = ufl.inner(f, v) * ufl.dx

    def boundary(x):
        return np.isclose(x[0], 0) | np.isclose(x[0], 1) | np.isclose(x[1], 0) | np.isclose(x[1], 1)

    facets = mesh.locate_entities_boundary(msh, msh.topology.dim - 1, boundary)
    dofs = fem.locate_dofs_topological(V, msh.topology.dim - 1, facets)
    bc = fem.dirichletbc(ScalarType(0), dofs, V)

    problem = LinearProblem(a, L, bcs=[bc])
    uh = problem.solve()

    indicators = adaptivity.compute_error_indicator(uh, ProblemType.poisson)
    assert indicators is not None

    owned = indicators.indicators_owned()
    assert len(owned) > 0

    stats = indicators.compute_statistics()
    assert stats.total_num_cells > 0
    assert stats.max_cell_error >= stats.min_cell_error

    normalized = indicators.normalize()
    normalized_owned = normalized.indicators_owned()
    assert np.max(normalized_owned) <= 1.0 + 1e-10


def test_mesh_quality():
    """Test mesh quality computation."""
    msh = mesh.create_unit_square(MPI.COMM_WORLD, 8, 8)

    quality = adaptivity.compute_mesh_quality(msh)
    assert quality is not None

    aspect_ratios = quality.aspect_ratios()
    assert len(aspect_ratios) > 0

    skewnesses = quality.skewnesses()
    assert len(skewnesses) == len(aspect_ratios)

    poor = quality.poor_quality_cells()
    assert isinstance(poor, list)

    for i in range(min(5, len(aspect_ratios))):
        ar = quality.aspect_ratio(i)
        sk = quality.skewness(i)
        assert ar >= 1.0
        assert sk >= 0.0


def test_refinement_selection():
    """Test refinement cell selection."""
    msh = mesh.create_unit_square(MPI.COMM_WORLD, 8, 8)
    V = fem.functionspace(msh, ("Lagrange", 1))

    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)
    x = ufl.SpatialCoordinate(msh)
    f = ufl.sin(ufl.pi * x[0]) * ufl.sin(ufl.pi * x[1])

    a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
    L = ufl.inner(f, v) * ufl.dx

    def boundary(x):
        return np.isclose(x[0], 0) | np.isclose(x[0], 1) | np.isclose(x[1], 0) | np.isclose(x[1], 1)

    facets = mesh.locate_entities_boundary(msh, msh.topology.dim - 1, boundary)
    dofs = fem.locate_dofs_topological(V, msh.topology.dim - 1, facets)
    bc = fem.dirichletbc(ScalarType(0), dofs, V)

    problem = LinearProblem(a, L, bcs=[bc])
    uh = problem.solve()

    indicators = adaptivity.compute_error_indicator(uh, ProblemType.poisson)

    suggestion = adaptivity.select_refinement_cells(
        indicators, RefinementStrategy.error_fraction, 0.5
    )
    assert suggestion is not None

    cells = suggestion.cells()
    assert isinstance(cells, np.ndarray)

    reasons = suggestion.reasons()
    assert len(reasons) == len(cells)

    if len(cells) > 0:
        sorted_cells = suggestion.sorted_by_priority()
        assert len(sorted_cells) == len(cells)


def test_dof_growth_estimate():
    """Test DOF growth estimation."""
    msh = mesh.create_unit_square(MPI.COMM_WORLD, 8, 8)
    V = fem.functionspace(msh, ("Lagrange", 1))

    cells_to_refine = np.array([0, 1, 2], dtype=np.int32)
    estimate = adaptivity.estimate_dof_growth(V, cells_to_refine)

    assert estimate.current_dofs_local > 0
    assert estimate.current_dofs_global >= estimate.current_dofs_local
    assert estimate.estimated_dofs_local >= estimate.current_dofs_local
    assert estimate.refinement_factor in [2, 4, 8]


def test_compute_diagnostics():
    """Test the main compute_diagnostics entry point."""
    msh = mesh.create_unit_square(MPI.COMM_WORLD, 8, 8)
    V = fem.functionspace(msh, ("Lagrange", 1))

    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)
    x = ufl.SpatialCoordinate(msh)
    f = ufl.sin(ufl.pi * x[0]) * ufl.sin(ufl.pi * x[1])

    a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
    L = ufl.inner(f, v) * ufl.dx

    def boundary(x):
        return np.isclose(x[0], 0) | np.isclose(x[0], 1) | np.isclose(x[1], 0) | np.isclose(x[1], 1)

    facets = mesh.locate_entities_boundary(msh, msh.topology.dim - 1, boundary)
    dofs = fem.locate_dofs_topological(V, msh.topology.dim - 1, facets)
    bc = fem.dirichletbc(ScalarType(0), dofs, V)

    problem = LinearProblem(a, L, bcs=[bc])
    uh = problem.solve()

    diag = adaptivity.compute_diagnostics(uh, problem_type="poisson")
    assert diag is not None

    stats = diag.error_statistics
    assert stats.total_num_cells > 0

    summary = diag.summary()
    assert isinstance(summary, str)
    assert "Error Indicators" in summary
    assert "Mesh Quality" in summary

    refine_suggestion = diag.refinement_suggestion
    assert refine_suggestion is not None

    dof_growth = diag.dof_growth_estimate
    assert dof_growth.current_dofs_global > 0

    repr_str = repr(diag)
    assert "AdaptiveDiagnostics" in repr_str


def test_problem_type_string():
    """Test that problem_type can be passed as string."""
    msh = mesh.create_unit_square(MPI.COMM_WORLD, 4, 4)
    V = fem.functionspace(msh, ("Lagrange", 1))

    uh = fem.Function(V)
    uh.x.array[:] = 0.0

    diag = adaptivity.compute_diagnostics(uh, problem_type="poisson")
    assert diag.problem_type == ProblemType.poisson

    diag = adaptivity.compute_diagnostics(uh, problem_type="navier_stokes")
    assert diag.problem_type == ProblemType.navier_stokes

    diag = adaptivity.compute_diagnostics(uh, problem_type="linear_elasticity")
    assert diag.problem_type == ProblemType.linear_elasticity


def test_different_problem_types():
    """Test different problem types for error estimation."""
    msh = mesh.create_unit_square(MPI.COMM_WORLD, 4, 4)
    V = fem.functionspace(msh, ("Lagrange", 1))

    uh = fem.Function(V)
    uh.x.array[:] = 0.0

    problem_types = [
        ProblemType.generic,
        ProblemType.poisson,
        ProblemType.helmholtz,
        ProblemType.linear_elasticity,
        ProblemType.stokes,
        ProblemType.navier_stokes,
        ProblemType.maxwell,
        ProblemType.advection_diffusion,
    ]

    for pt in problem_types:
        indicators = adaptivity.compute_error_indicator(uh, pt)
        assert indicators is not None
        stats = indicators.compute_statistics()
        assert stats.total_num_cells > 0


def test_cell_indicators_top_n():
    """Test top_n cell selection from indicators."""
    msh = mesh.create_unit_square(MPI.COMM_WORLD, 8, 8)
    V = fem.functionspace(msh, ("Lagrange", 1))

    uh = fem.Function(V)
    uh.x.array[:] = 0.0

    indicators = adaptivity.compute_error_indicator(uh, ProblemType.poisson)

    top_5 = indicators.top_n(5)
    assert len(top_5) <= 5

    top_100 = indicators.top_n(100)
    assert len(top_100) <= len(indicators.indicators_owned())


def test_cells_above_threshold():
    """Test cells_above threshold selection."""
    msh = mesh.create_unit_square(MPI.COMM_WORLD, 8, 8)
    V = fem.functionspace(msh, ("Lagrange", 1))

    uh = fem.Function(V)
    uh.x.array[:] = 0.0

    indicators = adaptivity.compute_error_indicator(uh, ProblemType.poisson)

    stats = indicators.compute_statistics()
    threshold = stats.mean_cell_error

    cells_above = indicators.cells_above(threshold)
    assert isinstance(cells_above, list)


def test_combined_strategy():
    """Test combined refinement strategy (error + mesh quality)."""
    msh = mesh.create_unit_square(MPI.COMM_WORLD, 8, 8)
    V = fem.functionspace(msh, ("Lagrange", 1))

    uh = fem.Function(V)
    uh.x.array[:] = 0.0

    indicators = adaptivity.compute_error_indicator(uh, ProblemType.poisson)
    quality = adaptivity.compute_mesh_quality(msh)

    suggestion = adaptivity.select_refinement_cells(
        indicators, RefinementStrategy.combined, 0.5, quality
    )
    assert suggestion is not None


def test_zz_gradient_error():
    """Test ZZ gradient error estimator directly."""
    msh = mesh.create_unit_square(MPI.COMM_WORLD, 4, 4)
    V = fem.functionspace(msh, ("Lagrange", 1))

    uh = fem.Function(V)
    uh.x.array[:] = 0.0

    indicators = adaptivity.compute_zz_gradient_error(uh)
    assert indicators is not None

    stats = indicators.compute_statistics()
    assert stats.total_num_cells > 0


def test_residual_error():
    """Test residual error estimator directly."""
    msh = mesh.create_unit_square(MPI.COMM_WORLD, 4, 4)
    V = fem.functionspace(msh, ("Lagrange", 1))

    uh = fem.Function(V)
    uh.x.array[:] = 0.0

    indicators = adaptivity.compute_residual_error(uh)
    assert indicators is not None

    stats = indicators.compute_statistics()
    assert stats.total_num_cells > 0


def test_3d_mesh_quality():
    """Test mesh quality on 3D tetrahedral mesh."""
    msh = mesh.create_unit_cube(MPI.COMM_WORLD, 4, 4, 4)

    quality = adaptivity.compute_mesh_quality(msh)
    assert quality is not None

    aspect_ratios = quality.aspect_ratios()
    assert len(aspect_ratios) > 0

    for i in range(min(3, len(aspect_ratios))):
        ar = quality.aspect_ratio(i)
        rr = quality.radius_ratio(i)
        assert ar >= 1.0
        assert rr >= 1.0


def test_empty_refinement_suggestion():
    """Test behavior with empty refinement suggestion."""
    msh = mesh.create_unit_square(MPI.COMM_WORLD, 4, 4)
    V = fem.functionspace(msh, ("Lagrange", 1))

    cells_to_refine = np.array([], dtype=np.int32)
    estimate = adaptivity.estimate_dof_growth(V, cells_to_refine)

    assert estimate.fraction_refined == 0.0
    assert estimate.estimated_dofs_local == estimate.current_dofs_local
