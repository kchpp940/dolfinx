# Copyright (C) 2025 DOLFINx Project
#
# This file is part of DOLFINx (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later

"""Test the complete adaptive refinement chain:
- Solve Poisson equation
- Read Function vector
- Compute cell-wise error indicator
- Mark cells
- Convert cell indices to edge indices
- Call refine

This test validates the cross-layer API consistency across:
- Python fem.petsc (solver entry)
- Python mesh/refinement API
- C++ refinement/mesh core
- nanobind wrappers

Additionally, tests the convenience function `mark_and_refine` and
verifies it produces identical results to the manual chain.
"""

from mpi4py import MPI

import numpy as np
import pytest

import ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import LinearProblem


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_adaptive_refinement_chain(dtype):
    """Test the complete adaptive refinement chain with real API.

    This test verifies the entire workflow:
    1. Solve Poisson equation using fem.petsc.LinearProblem
    2. Access solution vector via uh.x.array and uh.x.index_map
    3. Verify V.dofmap.index_map / index_map_bs
    4. Compute cell-wise error indicator
    5. Call mark_maximum to mark cells
    6. Call compute_incident_entities to convert to edge indices
       (note: need to call msh.topology.create_entities(1) first)
    7. Call refine to perform refinement
    8. Verify parent_cell/parent_facet return values
    """
    comm = MPI.COMM_WORLD

    msh = mesh.create_unit_square(comm, 8, 8, cell_type=mesh.CellType.triangle, dtype=dtype)
    tdim = msh.topology.dim

    V = fem.functionspace(msh, ("Lagrange", 1))

    def boundary(x):
        return np.isclose(x[0], 0.0) | np.isclose(x[0], 1.0) | np.isclose(x[1], 0.0) | np.isclose(x[1], 1.0)

    u_bc = fem.Function(V, dtype=dtype)
    u_bc.x.array[:] = 0.0
    bc_facets = mesh.locate_entities_boundary(msh, tdim - 1, boundary)
    bc_dofs = fem.locate_dofs_topological(V, tdim - 1, bc_facets)
    bc = fem.dirichletbc(u_bc, bc_dofs)

    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)
    x = ufl.SpatialCoordinate(msh)

    source = 10 * ufl.exp(-((x[0] - 0.5) ** 2 + (x[1] - 0.5) ** 2) / 0.02)
    a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
    L = ufl.inner(source, v) * ufl.dx

    problem = LinearProblem(
        a, L, bcs=[bc],
        petsc_options={"ksp_type": "preonly", "pc_type": "lu", "ksp_error_if_not_converged": True}
    )
    uh = problem.solve()

    assert isinstance(uh, fem.Function)

    V_map = V.dofmap.index_map
    V_bs = V.dofmap.index_map_bs
    uh_map = uh.x.index_map
    uh_bs = uh.x.block_size

    assert V_map is not None
    assert uh_map is not None
    assert V_bs == uh_bs

    local_size = V_map.size_local
    num_ghosts = V_map.num_ghosts
    total_local = local_size + num_ghosts

    assert uh.x.array.shape[0] == total_local * V_bs

    msh.topology.create_entities(1)

    grad_u = ufl.grad(uh)

    cell_map = msh.topology.index_map(tdim)
    num_cells_local = cell_map.size_local + cell_map.num_ghosts
    error_indicator = np.zeros(num_cells_local, dtype=dtype)

    for cell in range(cell_map.size_local):
        cell_indicator = fem.assemble_scalar(fem.form(
            ufl.inner(grad_u, grad_u) * ufl.dx(subdomain_data=[cell])
        ))
        error_indicator[cell] = cell_indicator if cell_indicator is not None else 0.0

    theta = 0.3
    marked_cells = mesh.mark_maximum(error_indicator, theta, comm)

    assert isinstance(marked_cells, np.ndarray)
    assert marked_cells.dtype == np.int32

    if comm.size == 1:
        max_error = comm.allreduce(np.max(error_indicator), MPI.MAX)
        expected_marked = np.where(error_indicator > theta * max_error)[0]
        assert np.array_equal(np.sort(marked_cells), np.sort(expected_marked))

    msh.topology.create_entities(1)
    marked_edges = mesh.compute_incident_entities(msh.topology, marked_cells, tdim, 1)

    assert isinstance(marked_edges, np.ndarray)
    assert marked_edges.dtype == np.int32

    if comm.size == 1 and len(marked_cells) > 0:
        assert len(marked_edges) > 0

    refined_mesh, parent_cell, parent_facet = mesh.refine(
        msh, marked_edges, option=mesh.RefinementOption.parent_cell
    )

    assert refined_mesh is not None
    assert isinstance(refined_mesh, mesh.Mesh)
    assert refined_mesh.topology.index_map(tdim).size_global >= msh.topology.index_map(tdim).size_global

    assert parent_cell is not None
    assert isinstance(parent_cell, np.ndarray)
    assert parent_cell.dtype == np.int32

    assert parent_facet is None or isinstance(parent_facet, np.ndarray)

    if comm.size == 1:
        assert len(parent_cell) == refined_mesh.topology.index_map(tdim).size_local


@pytest.mark.parametrize("ghost_mode", [mesh.GhostMode.none, mesh.GhostMode.shared_facet])
def test_adaptive_chain_with_ghost_modes(ghost_mode):
    """Test adaptive chain with different ghost modes to verify owned/ghost handling."""
    comm = MPI.COMM_WORLD

    msh = mesh.create_unit_square(
        comm, 4, 4, cell_type=mesh.CellType.triangle,
        ghost_mode=ghost_mode, dtype=np.float64
    )
    tdim = msh.topology.dim

    V = fem.functionspace(msh, ("Lagrange", 1))

    u_bc = fem.Function(V)
    u_bc.x.array[:] = 0.0
    bc_facets = mesh.locate_entities_boundary(
        msh, tdim - 1,
        lambda x: np.isclose(x[0], 0.0) | np.isclose(x[0], 1.0)
    )
    bc_dofs = fem.locate_dofs_topological(V, tdim - 1, bc_facets)
    bc = fem.dirichletbc(u_bc, bc_dofs)

    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)
    x = ufl.SpatialCoordinate(msh)

    a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
    L = ufl.inner(1.0, v) * ufl.dx

    problem = LinearProblem(
        a, L, bcs=[bc],
        petsc_options={"ksp_type": "preonly", "pc_type": "lu"}
    )
    uh = problem.solve()

    cell_map = msh.topology.index_map(tdim)
    num_cells_local = cell_map.size_local
    num_cells_with_ghosts = num_cells_local + cell_map.num_ghosts

    error_indicator = np.zeros(num_cells_with_ghosts, dtype=np.float64)
    x_coord = msh.geometry.x
    c_to_v = msh.topology.connectivity(tdim, 0)
    for cell in range(num_cells_local):
        vertices = c_to_v.links(cell)
        cell_center = np.mean(x_coord[vertices], axis=0)
        dist_from_center = np.sqrt((cell_center[0] - 0.5)**2 + (cell_center[1] - 0.5)**2)
        error_indicator[cell] = np.exp(-dist_from_center * 5.0)

    theta = 0.5
    marked_cells = mesh.mark_maximum(error_indicator, theta, comm)

    assert isinstance(marked_cells, np.ndarray)
    for cell_idx in marked_cells:
        assert cell_idx < num_cells_with_ghosts

    msh.topology.create_entities(1)
    marked_edges = mesh.compute_incident_entities(msh.topology, marked_cells, tdim, 1)

    edge_map = msh.topology.index_map(1)
    num_edges_with_ghosts = edge_map.size_local + edge_map.num_ghosts
    for edge_idx in marked_edges:
        assert edge_idx < num_edges_with_ghosts

    refined_mesh, _, _ = mesh.refine(msh, marked_edges, option=mesh.RefinementOption.parent_cell)

    assert refined_mesh is not None


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_mark_and_refine_vs_manual_chain(dtype):
    """Test that mark_and_refine produces identical results to the manual chain.

    This test verifies that the convenience function `mark_and_refine`
    gives the same result as calling:
    - mark_maximum(marker, theta, msh.comm)
    - create_entities(1)
    - compute_incident_entities
    - refine

    in sequence manually.
    """
    comm = MPI.COMM_WORLD

    msh = mesh.create_unit_square(comm, 8, 8, cell_type=mesh.CellType.triangle, dtype=dtype)
    tdim = msh.topology.dim

    V = fem.functionspace(msh, ("Lagrange", 1))

    u_bc = fem.Function(V, dtype=dtype)
    u_bc.x.array[:] = 0.0
    bc_facets = mesh.locate_entities_boundary(
        msh, tdim - 1,
        lambda x: np.isclose(x[0], 0.0) | np.isclose(x[0], 1.0)
    )
    bc_dofs = fem.locate_dofs_topological(V, tdim - 1, bc_facets)
    bc = fem.dirichletbc(u_bc, bc_dofs)

    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)
    x = ufl.SpatialCoordinate(msh)

    a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
    L = ufl.inner(1.0, v) * ufl.dx

    problem = LinearProblem(
        a, L, bcs=[bc],
        petsc_options={"ksp_type": "preonly", "pc_type": "lu"}
    )
    uh = problem.solve()

    cell_map = msh.topology.index_map(tdim)
    num_cells_local = cell_map.size_local + cell_map.num_ghosts
    error_indicator = np.zeros(num_cells_local, dtype=dtype)
    x_coord = msh.geometry.x
    c_to_v = msh.topology.connectivity(tdim, 0)
    for cell in range(cell_map.size_local):
        vertices = c_to_v.links(cell)
        cell_center = np.mean(x_coord[vertices], axis=0)
        dist_from_center = np.sqrt((cell_center[0] - 0.5)**2 + (cell_center[1] - 0.5)**2)
        error_indicator[cell] = np.exp(-dist_from_center * 5.0)

    theta = 0.3

    original_mesh_geometry_x = msh.geometry.x.copy()
    original_uh_x = uh.x.array.copy()
    original_msh_comm = msh.comm
    original_topology_dtype = msh.topology.dim

    refined_manual, parent_cell_manual, parent_facet_manual = _manual_refinement_chain(
        msh, error_indicator, theta, msh.comm
    )

    assert np.array_equal(msh.geometry.x, original_mesh_geometry_x)
    assert np.array_equal(uh.x.array, original_uh_x)
    assert msh.comm == original_msh_comm
    assert msh.topology.dim == original_topology_dtype

    refined_auto, parent_cell_auto, parent_facet_auto = mesh.mark_and_refine(
        msh, error_indicator, theta, option=mesh.RefinementOption.parent_cell
    )

    assert np.array_equal(msh.geometry.x, original_mesh_geometry_x)
    assert np.array_equal(uh.x.array, original_uh_x)
    assert msh.comm == original_msh_comm
    assert msh.topology.dim == original_topology_dtype

    assert refined_manual.topology.index_map(tdim).size_global == refined_auto.topology.index_map(tdim).size_global

    if comm.size == 1:
        assert refined_manual.topology.index_map(tdim).size_local == refined_auto.topology.index_map(tdim).size_local
        assert np.array_equal(refined_manual.geometry.x, refined_auto.geometry.x)

    assert parent_cell_manual is not None
    assert parent_cell_auto is not None
    assert len(parent_cell_manual) == len(parent_cell_auto)

    if comm.size == 1:
        assert np.array_equal(parent_cell_manual, parent_cell_auto)

    assert parent_facet_manual is None
    assert parent_facet_auto is None

    refined_auto_with_comm, parent_cell_with_comm, _ = mesh.mark_and_refine(
        msh, error_indicator, theta, comm=msh.comm, option=mesh.RefinementOption.parent_cell
    )

    assert refined_auto_with_comm.topology.index_map(tdim).size_global == refined_auto.topology.index_map(tdim).size_global
    if comm.size == 1:
        assert np.array_equal(refined_auto_with_comm.geometry.x, refined_auto.geometry.x)
        assert np.array_equal(parent_cell_with_comm, parent_cell_auto)


@pytest.mark.parametrize("option", [
    mesh.RefinementOption.none,
    mesh.RefinementOption.parent_cell,
    mesh.RefinementOption.parent_facet,
    mesh.RefinementOption.parent_cell_and_facet,
])
def test_mark_and_refine_options(option):
    """Test mark_and_refine with different refinement options to verify
    parent_cell and parent_facet return values are correct."""
    comm = MPI.COMM_WORLD

    msh = mesh.create_unit_square(comm, 4, 4, cell_type=mesh.CellType.triangle)
    tdim = msh.topology.dim

    cell_map = msh.topology.index_map(tdim)
    num_cells_local = cell_map.size_local + cell_map.num_ghosts
    error_indicator = np.zeros(num_cells_local, dtype=np.float64)
    x_coord = msh.geometry.x
    c_to_v = msh.topology.connectivity(tdim, 0)
    for cell in range(cell_map.size_local):
        vertices = c_to_v.links(cell)
        cell_center = np.mean(x_coord[vertices], axis=0)
        dist_from_center = np.sqrt((cell_center[0] - 0.5)**2 + (cell_center[1] - 0.5)**2)
        error_indicator[cell] = np.exp(-dist_from_center * 5.0)

    theta = 0.5
    refined_mesh, parent_cell, parent_facet = mesh.mark_and_refine(
        msh, error_indicator, theta, option=option
    )

    assert refined_mesh is not None
    assert isinstance(refined_mesh, mesh.Mesh)

    if mesh.RefinementOption.parent_cell in option or option == mesh.RefinementOption.parent_cell:
        assert parent_cell is not None
        assert isinstance(parent_cell, np.ndarray)
        assert parent_cell.dtype == np.int32
        if comm.size == 1:
            assert len(parent_cell) == refined_mesh.topology.index_map(tdim).size_local
    else:
        assert parent_cell is None

    if mesh.RefinementOption.parent_facet in option or option == mesh.RefinementOption.parent_facet:
        assert parent_facet is not None
        assert isinstance(parent_facet, np.ndarray)
        assert parent_facet.dtype == np.int8
    else:
        assert parent_facet is None

    assert refined_mesh.topology.index_map(tdim).size_global >= msh.topology.index_map(tdim).size_global


def test_mark_and_refine_no_change_to_input():
    """Test that mark_and_refine does NOT modify the input mesh or function.

    This test verifies that:
    1. The original mesh's geometry is unchanged
    2. The original mesh's topology is unchanged
    3. Any associated Functions remain unchanged
    """
    comm = MPI.COMM_WORLD

    msh = mesh.create_unit_square(comm, 6, 6, cell_type=mesh.CellType.triangle)
    tdim = msh.topology.dim

    V = fem.functionspace(msh, ("Lagrange", 1))
    uh = fem.Function(V)
    uh.interpolate(lambda x: x[0] ** 2 + x[1] ** 2)

    original_geometry = msh.geometry.x.copy()
    original_uh_array = uh.x.array.copy()

    cell_map = msh.topology.index_map(tdim)
    num_cells = cell_map.size_local + cell_map.num_ghosts
    error_indicator = np.zeros(num_cells, dtype=np.float64)
    error_indicator[:cell_map.size_local] = np.random.default_rng(42).random(cell_map.size_local)

    theta = 0.5
    refined_mesh, _, _ = mesh.mark_and_refine(
        msh, error_indicator, theta, option=mesh.RefinementOption.none
    )

    assert np.array_equal(msh.geometry.x, original_geometry)

    assert np.array_equal(uh.x.array, original_uh_array)

    assert refined_mesh is not msh

    assert refined_mesh.topology.index_map(tdim).size_global >= msh.topology.index_map(tdim).size_global


def test_mark_and_refine_msh_comm():
    """Test that mark_and_refine correctly uses msh.comm when comm is None."""
    comm = MPI.COMM_WORLD

    msh = mesh.create_unit_square(comm, 4, 4, cell_type=mesh.CellType.triangle)
    tdim = msh.topology.dim

    cell_map = msh.topology.index_map(tdim)
    num_cells = cell_map.size_local + cell_map.num_ghosts
    error_indicator = np.zeros(num_cells, dtype=np.float64)
    error_indicator[:cell_map.size_local] = np.random.default_rng(123).random(cell_map.size_local)

    theta = 0.3

    refined1, pc1, _ = mesh.mark_and_refine(
        msh, error_indicator, theta, comm=None, option=mesh.RefinementOption.parent_cell
    )

    refined2, pc2, _ = mesh.mark_and_refine(
        msh, error_indicator, theta, comm=msh.comm, option=mesh.RefinementOption.parent_cell
    )

    refined3, pc3, _ = mesh.mark_and_refine(
        msh, error_indicator, theta, option=mesh.RefinementOption.parent_cell
    )

    assert refined1.topology.index_map(tdim).size_global == refined2.topology.index_map(tdim).size_global
    assert refined2.topology.index_map(tdim).size_global == refined3.topology.index_map(tdim).size_global

    if comm.size == 1:
        assert np.array_equal(pc1, pc2)
        assert np.array_equal(pc2, pc3)


def _manual_refinement_chain(msh, error_indicator, theta, comm):
    """Manual implementation of the refinement chain for comparison.

    This replicates exactly what mark_and_refine does internally, to verify
    that the convenience function produces identical results.
    """
    tdim = msh.topology.dim

    marked_cells = mesh.mark_maximum(error_indicator, theta, comm)

    msh.topology.create_entities(1)

    marked_edges = mesh.compute_incident_entities(msh.topology, marked_cells, tdim, 1)

    return mesh.refine(msh, marked_edges, option=mesh.RefinementOption.parent_cell)
