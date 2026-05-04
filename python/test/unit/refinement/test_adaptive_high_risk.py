# Copyright (C) 2026 DOLFINx Project
#
# This file is part of DOLFINx (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later

"""High-risk adaptive refinement chain tests.

This test file specifically covers the high-risk links in the adaptive
refinement workflow as identified in the requirements:

1. Python layer reading `uh.x.array` from Poisson or known Function
   MUST handle owned/ghost splitting according to `index_map_bs`

2. Mesh topology/geometry access MUST create corresponding
   entities/connectivity before access

3. Cell-level indicators after `mark_maximum(marker, theta, msh.comm)`
   MUST first be converted to edge indices using
   `compute_incident_entities(topology, marked_cells, tdim, 1)`
   before passing to `refine`

4. `mark_and_refine` convenience entry MUST use `msh.comm` by default,
   and MUST produce results consistent with manual chain

Additionally, this test verifies:
- Python mesh/refinement API coverage
- Function/FunctionSpace data reading patterns
- Wrapper export visibility
- Build configuration inclusion of refinement sources

Tests are split into:
- Tests that DO NOT require PETSc (should always pass)
- Tests that DO require PETSc (skipped if PETSc not available)
"""

import os
import pathlib
import sys
from importlib.util import find_spec

import numpy as np
import pytest
from mpi4py import MPI

import dolfinx

HAS_PETSC4PY = find_spec("petsc4py") is not None
HAS_PETSC = dolfinx.has_petsc4py if hasattr(dolfinx, 'has_petsc4py') else HAS_PETSC4PY

try:
    from dolfinx import fem, la, mesh
    from dolfinx.cpp import refinement as _cpp_refinement
except ImportError as e:
    raise ImportError(f"Failed to import dolfinx modules: {e}")

if HAS_PETSC:
    try:
        import ufl
        from dolfinx.fem.petsc import LinearProblem
    except ImportError:
        HAS_PETSC = False


class TestFunctionDataReading:
    """Test Function/FunctionSpace data reading with index_map_bs handling.

    Covers requirement:
    - Python layer reading `uh.x.array` from Poisson or known Function
      MUST handle owned/ghost splitting according to `index_map_bs`

    These tests do NOT require PETSc - they use simple Function interpolation.
    """

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_owned_ghost_splitting_scalar(self, dtype):
        """Test owned/ghost splitting for scalar Lagrange elements.

        This test verifies:
        - `V.dofmap.index_map` and `V.dofmap.index_map_bs`
        - `uh.x.index_map` and `uh.x.block_size`
        - Owned data is at `x.array[:size_local * block_size]`
        - Ghost data is at `x.array[size_local * block_size:]`
        """
        comm = MPI.COMM_WORLD

        msh = mesh.create_unit_square(
            comm, 8, 8, cell_type=mesh.CellType.triangle,
            ghost_mode=mesh.GhostMode.shared_facet, dtype=dtype
        )

        V = fem.functionspace(msh, ("Lagrange", 1))

        dofmap = V.dofmap
        im = dofmap.index_map
        im_bs = dofmap.index_map_bs

        assert im is not None
        assert im_bs >= 1

        size_local = im.size_local
        num_ghosts = im.num_ghosts
        total_local = size_local + num_ghosts

        uh = fem.Function(V, dtype=dtype)
        uh.interpolate(lambda x: x[0] + x[1])

        x = uh.x
        x_im = x.index_map
        x_bs = x.block_size

        assert x_im is not None
        assert x_bs == im_bs

        assert x.array.shape[0] == total_local * x_bs

        owned_data = x.array[:size_local * x_bs]
        ghost_data = x.array[size_local * x_bs:]

        assert owned_data.shape[0] == size_local * x_bs
        assert ghost_data.shape[0] == num_ghosts * x_bs

        x.scatter_forward()

        ghost_data_after = x.array[size_local * x_bs:]
        assert ghost_data_after.shape[0] == num_ghosts * x_bs

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_owned_ghost_splitting_vector(self, dtype):
        """Test owned/ghost splitting for vector-valued elements.

        This test verifies `index_map_bs` > 1 case.
        """
        comm = MPI.COMM_WORLD

        msh = mesh.create_unit_square(
            comm, 4, 4, cell_type=mesh.CellType.triangle,
            ghost_mode=mesh.GhostMode.shared_facet, dtype=dtype
        )
        gdim = msh.geometry.dim

        V = fem.functionspace(msh, ("Lagrange", 1, (gdim,)))

        dofmap = V.dofmap
        im = dofmap.index_map
        im_bs = dofmap.index_map_bs

        assert im is not None
        assert im_bs == gdim

        size_local = im.size_local
        num_ghosts = im.num_ghosts
        total_local = size_local + num_ghosts

        uh = fem.Function(V, dtype=dtype)
        uh.interpolate(lambda x: (x[0], x[1]))

        x = uh.x
        x_im = x.index_map
        x_bs = x.block_size

        assert x_im is not None
        assert x_bs == im_bs == gdim

        assert x.array.shape[0] == total_local * x_bs

        owned_data = x.array[:size_local * x_bs]
        ghost_data = x.array[size_local * x_bs:]

        assert owned_data.shape[0] == size_local * x_bs
        assert ghost_data.shape[0] == num_ghosts * x_bs

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_index_map_consistency(self, dtype):
        """Test that FunctionSpace dofmap and Function x have consistent index maps.

        This test verifies the relationship between:
        - `V.dofmap.index_map` and `V.dofmap.index_map_bs`
        - `uh.x.index_map` and `uh.x.block_size`
        """
        comm = MPI.COMM_WORLD

        msh = mesh.create_unit_square(
            comm, 6, 6, cell_type=mesh.CellType.triangle, dtype=dtype
        )

        V = fem.functionspace(msh, ("Lagrange", 1))

        dofmap = V.dofmap

        im = dofmap.index_map
        im_bs = dofmap.index_map_bs

        uh = fem.Function(V, dtype=dtype)
        uh.interpolate(lambda x: np.sin(np.pi * x[0]))

        x_im = uh.x.index_map
        x_bs = uh.x.block_size

        assert V.dofmap.index_map_bs == uh.x.block_size

        size_local = im.size_local
        num_ghosts = im.num_ghosts

        assert uh.x.array.shape[0] == (size_local + num_ghosts) * x_bs

        owned_dofs = uh.x.array[:size_local * x_bs]
        assert len(owned_dofs) == size_local * x_bs


class TestTopologyAccess:
    """Test Mesh topology/geometry access patterns.

    Covers requirement:
    - Mesh topology/geometry access MUST create corresponding
      entities/connectivity before access

    These tests do NOT require PETSc.
    """

    def test_connectivity_requires_creation(self):
        """Test that connectivity access requires prior creation.

        This test verifies that accessing `topology.connectivity(d0, d1)`
        without first creating the entities/connectivity raises a RuntimeError.
        """
        comm = MPI.COMM_WORLD

        msh = mesh.create_unit_square(
            comm, 4, 4, cell_type=mesh.CellType.triangle,
            ghost_mode=mesh.GhostMode.none
        )
        tdim = msh.topology.dim

        with pytest.raises(RuntimeError):
            _ = msh.topology.connectivity(1, 0)

        with pytest.raises(RuntimeError):
            _ = msh.topology.connectivity(tdim, 1)

        msh.topology.create_entities(1)

        msh.topology.create_connectivity(1, 0)
        msh.topology.create_connectivity(tdim, 1)

        conn_1_0 = msh.topology.connectivity(1, 0)
        conn_tdim_1 = msh.topology.connectivity(tdim, 1)

        assert conn_1_0 is not None
        assert conn_tdim_1 is not None

    def test_create_entities_before_compute_incident_entities(self):
        """Test that edge entities must be created before compute_incident_entities.

        This test verifies the exact error condition described in the requirement:
        `compute_incident_entities` will fail if entities of dimension d0 (cells)
        or d1 (edges) have not been created.

        Note: In DOLFINx, cell entities (tdim) are always created at mesh
        construction, but edge entities (dim=1) may need explicit creation.
        """
        comm = MPI.COMM_WORLD

        msh = mesh.create_unit_square(
            comm, 4, 4, cell_type=mesh.CellType.triangle,
            ghost_mode=mesh.GhostMode.none
        )
        tdim = msh.topology.dim

        cell_map = msh.topology.index_map(tdim)
        num_cells = cell_map.size_local + cell_map.num_ghosts

        error_indicator = np.zeros(num_cells, dtype=np.float64)
        error_indicator[0] = 1.0

        theta = 0.5
        marked_cells = mesh.mark_maximum(error_indicator, theta, comm)

        with pytest.raises(RuntimeError):
            _ = mesh.compute_incident_entities(msh.topology, marked_cells, tdim, 1)

        msh.topology.create_entities(1)

        marked_edges = mesh.compute_incident_entities(msh.topology, marked_cells, tdim, 1)

        assert isinstance(marked_edges, np.ndarray)

    def test_geometry_access_does_not_require_entities(self):
        """Test that geometry access does not require entity creation.

        Geometry (coordinates, dofmap) is always available, unlike
        topology connectivity which may need explicit creation.
        """
        comm = MPI.COMM_WORLD

        msh = mesh.create_unit_square(
            comm, 4, 4, cell_type=mesh.CellType.triangle,
            ghost_mode=mesh.GhostMode.none
        )

        geometry_x = msh.geometry.x
        assert geometry_x is not None
        assert geometry_x.shape[1] == 3

        geometry_dofmap = msh.geometry.dofmap
        assert geometry_dofmap is not None

        geometry_index_map = msh.geometry.index_map()
        assert geometry_index_map is not None

    def test_cell_entities_always_exist(self):
        """Test that cell entities (tdim) are always available after mesh creation.

        This is an important distinction: cells are always created, but
        lower-dimensional entities (edges, facets) may need explicit creation.
        """
        comm = MPI.COMM_WORLD

        msh = mesh.create_unit_square(
            comm, 4, 4, cell_type=mesh.CellType.triangle,
            ghost_mode=mesh.GhostMode.none
        )
        tdim = msh.topology.dim

        cell_map = msh.topology.index_map(tdim)
        assert cell_map is not None
        assert cell_map.size_local >= 0
        assert cell_map.size_global >= cell_map.size_local

        vertex_map = msh.topology.index_map(0)
        assert vertex_map is not None


class TestRefinementChain:
    """Test the complete refinement chain with proper API usage.

    Covers requirements:
    - Cell-level indicators after `mark_maximum(marker, theta, msh.comm)`
      MUST first be converted to edge indices using
      `compute_incident_entities(topology, marked_cells, tdim, 1)`
      before passing to `refine`

    These tests do NOT require PETSc - they use synthetic error indicators.
    """

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_complete_chain_cell_to_edge_to_refine(self, dtype):
        """Test the complete chain: cells -> mark_maximum -> compute_incident_entities -> refine.

        This test verifies the exact workflow described in requirements:
        1. Create synthetic cell-wise error indicator
        2. Call `mark_maximum(indicator, theta, comm)` to get marked CELL indices
        3. Call `msh.topology.create_entities(1)` to create edge entities
        4. Call `compute_incident_entities(topology, marked_cells, tdim, 1)`
           to convert CELL indices to EDGE indices
        5. Call `refine(msh, marked_edges, ...)` with EDGE indices
        """
        comm = MPI.COMM_WORLD

        msh = mesh.create_unit_square(
            comm, 8, 8, cell_type=mesh.CellType.triangle, dtype=dtype
        )
        tdim = msh.topology.dim

        cell_map = msh.topology.index_map(tdim)
        num_cells_local = cell_map.size_local
        num_cells_with_ghosts = num_cells_local + cell_map.num_ghosts

        error_indicator = np.zeros(num_cells_with_ghosts, dtype=np.float64)

        c_to_v = msh.topology.connectivity(tdim, 0)
        x_coord = msh.geometry.x
        for cell in range(num_cells_local):
            vertices = c_to_v.links(cell)
            cell_center = np.mean(x_coord[vertices], axis=0)
            dist_from_center = np.sqrt((cell_center[0] - 0.5)**2 + (cell_center[1] - 0.5)**2)
            error_indicator[cell] = np.exp(-dist_from_center * 5.0)

        theta = 0.3

        marked_cells = mesh.mark_maximum(error_indicator, theta, comm)

        assert isinstance(marked_cells, np.ndarray)
        assert marked_cells.dtype == np.int32

        msh.topology.create_entities(1)

        marked_edges = mesh.compute_incident_entities(msh.topology, marked_cells, tdim, 1)

        assert isinstance(marked_edges, np.ndarray)
        assert marked_edges.dtype == np.int32

        refined_mesh, parent_cell, parent_facet = mesh.refine(
            msh, marked_edges, option=mesh.RefinementOption.parent_cell
        )

        assert refined_mesh is not None
        assert isinstance(refined_mesh, mesh.Mesh)
        assert refined_mesh.topology.index_map(tdim).size_global >= msh.topology.index_map(tdim).size_global

        assert parent_cell is not None
        assert isinstance(parent_cell, np.ndarray)
        assert parent_cell.dtype == np.int32

    @pytest.mark.parametrize("ghost_mode", [mesh.GhostMode.none, mesh.GhostMode.shared_facet])
    def test_chain_with_ghost_modes(self, ghost_mode):
        """Test refinement chain with different ghost modes.

        This test verifies that the refinement chain works correctly with
        both ghosted and non-ghosted meshes.
        """
        comm = MPI.COMM_WORLD

        msh = mesh.create_unit_square(
            comm, 4, 4, cell_type=mesh.CellType.triangle,
            ghost_mode=ghost_mode, dtype=np.float64
        )
        tdim = msh.topology.dim

        cell_map = msh.topology.index_map(tdim)
        num_cells_local = cell_map.size_local
        num_cells_with_ghosts = num_cells_local + cell_map.num_ghosts

        error_indicator = np.zeros(num_cells_with_ghosts, dtype=np.float64)

        c_to_v = msh.topology.connectivity(tdim, 0)
        x_coord = msh.geometry.x
        for cell in range(num_cells_local):
            vertices = c_to_v.links(cell)
            cell_center = np.mean(x_coord[vertices], axis=0)
            if cell_center[0] < 0.5:
                error_indicator[cell] = 1.0
            else:
                error_indicator[cell] = 0.1

        theta = 0.5

        marked_cells = mesh.mark_maximum(error_indicator, theta, comm)

        for cell_idx in marked_cells:
            assert cell_idx < num_cells_with_ghosts

        msh.topology.create_entities(1)

        marked_edges = mesh.compute_incident_entities(msh.topology, marked_cells, tdim, 1)

        edge_map = msh.topology.index_map(1)
        num_edges_with_ghosts = edge_map.size_local + edge_map.num_ghosts
        for edge_idx in marked_edges:
            assert edge_idx < num_edges_with_ghosts

        refined_mesh, _, _ = mesh.refine(msh, marked_edges)

        assert refined_mesh is not None

    def test_uniform_refinement_no_edges(self):
        """Test uniform refinement (no edges specified).

        When edges=None is passed to refine, uniform refinement is performed.
        This is a valid use case and should work without compute_incident_entities.
        """
        comm = MPI.COMM_WORLD

        msh = mesh.create_unit_square(
            comm, 4, 4, cell_type=mesh.CellType.triangle,
            ghost_mode=mesh.GhostMode.none
        )
        tdim = msh.topology.dim

        original_num_cells = msh.topology.index_map(tdim).size_global

        msh.topology.create_entities(1)

        refined_mesh, _, _ = mesh.refine(msh, edges=None)

        assert refined_mesh.topology.index_map(tdim).size_global > original_num_cells

    def test_mark_maximum_requires_comm(self):
        """Test that mark_maximum requires a communicator.

        This test verifies that mark_maximum needs comm to compute the
        global maximum of the error indicator across all processes.
        """
        comm = MPI.COMM_WORLD

        msh = mesh.create_unit_square(
            comm, 4, 4, cell_type=mesh.CellType.triangle
        )
        tdim = msh.topology.dim

        cell_map = msh.topology.index_map(tdim)
        num_cells = cell_map.size_local + cell_map.num_ghosts

        error_indicator = np.zeros(num_cells, dtype=np.float64)
        error_indicator[:cell_map.size_local] = np.random.default_rng(42).random(cell_map.size_local)

        theta = 0.3

        marked_cells = mesh.mark_maximum(error_indicator, theta, comm)

        assert isinstance(marked_cells, np.ndarray)

        with pytest.raises((TypeError, AttributeError)):
            _ = mesh.mark_maximum(error_indicator, theta, comm=None)


class TestMarkAndRefine:
    """Test mark_and_refine convenience function.

    Covers requirement:
    - `mark_and_refine` convenience entry MUST use `msh.comm` by default,
      and MUST produce results consistent with manual chain

    These tests do NOT require PETSc - they use synthetic error indicators.
    """

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_mark_and_refine_vs_manual_chain(self, dtype):
        """Test that mark_and_refine produces identical results to manual chain.

        This test verifies that the convenience function `mark_and_refine`
        gives the same result as calling:
        - `mark_maximum(marker, theta, msh.comm)`
        - `create_entities(1)`
        - `compute_incident_entities`
        - `refine`

        in sequence manually.
        """
        comm = MPI.COMM_WORLD

        msh = mesh.create_unit_square(
            comm, 8, 8, cell_type=mesh.CellType.triangle, dtype=dtype
        )
        tdim = msh.topology.dim

        cell_map = msh.topology.index_map(tdim)
        num_cells = cell_map.size_local + cell_map.num_ghosts
        error_indicator = np.zeros(num_cells, dtype=np.float64)

        c_to_v = msh.topology.connectivity(tdim, 0)
        x_coord = msh.geometry.x
        for cell in range(cell_map.size_local):
            vertices = c_to_v.links(cell)
            cell_center = np.mean(x_coord[vertices], axis=0)
            dist_from_center = np.sqrt((cell_center[0] - 0.5)**2 + (cell_center[1] - 0.5)**2)
            error_indicator[cell] = np.exp(-dist_from_center * 5.0)

        theta = 0.3

        def manual_chain(msh_in, error_ind, theta_val, comm_in):
            """Manual implementation of the refinement chain."""
            tdim_local = msh_in.topology.dim

            marked_cells_local = mesh.mark_maximum(error_ind, theta_val, comm_in)

            msh_in.topology.create_entities(1)

            marked_edges_local = mesh.compute_incident_entities(
                msh_in.topology, marked_cells_local, tdim_local, 1
            )

            return mesh.refine(
                msh_in, marked_edges_local, option=mesh.RefinementOption.parent_cell
            )

        refined_manual, pc_manual, pf_manual = manual_chain(
            msh, error_indicator.copy(), theta, msh.comm
        )

        refined_auto, pc_auto, pf_auto = mesh.mark_and_refine(
            msh, error_indicator.copy(), theta, option=mesh.RefinementOption.parent_cell
        )

        assert refined_manual.topology.index_map(tdim).size_global == refined_auto.topology.index_map(tdim).size_global

        if comm.size == 1:
            assert refined_manual.topology.index_map(tdim).size_local == refined_auto.topology.index_map(tdim).size_local
            assert np.array_equal(refined_manual.geometry.x, refined_auto.geometry.x)

        assert pc_manual is not None
        assert pc_auto is not None
        assert len(pc_manual) == len(pc_auto)

        if comm.size == 1:
            assert np.array_equal(pc_manual, pc_auto)

        assert pf_manual is None
        assert pf_auto is None

    def test_mark_and_refine_default_comm(self):
        """Test that mark_and_refine uses msh.comm when comm is None.

        This test verifies the key requirement:
        - `mark_and_refine(msh, marker, theta)` (no comm)
        - `mark_and_refine(msh, marker, theta, comm=None)`
        - `mark_and_refine(msh, marker, theta, comm=msh.comm)`

        should all behave identically.
        """
        comm = MPI.COMM_WORLD

        msh = mesh.create_unit_square(
            comm, 4, 4, cell_type=mesh.CellType.triangle
        )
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

    @pytest.mark.parametrize("option", [
        mesh.RefinementOption.none,
        mesh.RefinementOption.parent_cell,
        mesh.RefinementOption.parent_facet,
        mesh.RefinementOption.parent_cell_and_facet,
    ])
    def test_mark_and_refine_options(self, option):
        """Test mark_and_refine with different refinement options.

        This test verifies that the `option` parameter controls whether
        parent_cell and parent_facet are returned.
        """
        comm = MPI.COMM_WORLD

        msh = mesh.create_unit_square(
            comm, 4, 4, cell_type=mesh.CellType.triangle
        )
        tdim = msh.topology.dim

        cell_map = msh.topology.index_map(tdim)
        num_cells = cell_map.size_local + cell_map.num_ghosts
        error_indicator = np.zeros(num_cells, dtype=np.float64)

        c_to_v = msh.topology.connectivity(tdim, 0)
        x_coord = msh.geometry.x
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

        if option == mesh.RefinementOption.parent_cell or option == mesh.RefinementOption.parent_cell_and_facet:
            assert parent_cell is not None
            assert isinstance(parent_cell, np.ndarray)
            assert parent_cell.dtype == np.int32
            if comm.size == 1:
                assert len(parent_cell) == refined_mesh.topology.index_map(tdim).size_local
        else:
            assert parent_cell is None

        if option == mesh.RefinementOption.parent_facet or option == mesh.RefinementOption.parent_cell_and_facet:
            assert parent_facet is not None
            assert isinstance(parent_facet, np.ndarray)
            assert parent_facet.dtype == np.int8
        else:
            assert parent_facet is None

        assert refined_mesh.topology.index_map(tdim).size_global >= msh.topology.index_map(tdim).size_global

    def test_mark_and_refine_no_side_effects(self):
        """Test that mark_and_refine does not modify input mesh.

        This test verifies that:
        1. The original mesh's geometry is unchanged
        2. Any associated Functions remain unchanged
        """
        comm = MPI.COMM_WORLD

        msh = mesh.create_unit_square(
            comm, 6, 6, cell_type=mesh.CellType.triangle
        )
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


class TestPoissonPETScTests:
    """Tests that require PETSc for Poisson solve.

    These tests are skipped if PETSc is not available.

    Covers requirement:
    - Python layer reading `uh.x.array` from Poisson solution
      MUST handle owned/ghost splitting according to `index_map_bs`
    """

    @pytest.mark.skipif(not HAS_PETSC, reason="PETSc not available")
    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_poisson_solution_reading(self, dtype):
        """Test reading solution after Poisson solve with proper index handling.

        This test verifies:
        1. Solve Poisson equation using fem.petsc.LinearProblem
        2. Access solution vector via uh.x.array and uh.x.index_map
        3. Verify V.dofmap.index_map / index_map_bs matches uh.x.block_size
        4. Verify owned/ghost data layout

        Note: This test requires PETSc.
        """
        comm = MPI.COMM_WORLD

        msh = mesh.create_unit_square(
            comm, 8, 8, cell_type=mesh.CellType.triangle, dtype=dtype
        )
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

        dofmap = V.dofmap
        im = dofmap.index_map
        im_bs = dofmap.index_map_bs
        x_im = uh.x.index_map
        x_bs = uh.x.block_size

        assert V.dofmap.index_map_bs == uh.x.block_size

        size_local = im.size_local
        num_ghosts = im.num_ghosts

        assert uh.x.array.shape[0] == (size_local + num_ghosts) * x_bs

        owned_dofs = uh.x.array[:size_local * x_bs]
        assert len(owned_dofs) == size_local * x_bs

    @pytest.mark.skipif(not HAS_PETSC, reason="PETSc not available")
    @pytest.mark.parametrize("ghost_mode", [mesh.GhostMode.none, mesh.GhostMode.shared_facet])
    def test_poisson_adaptive_chain_with_ghost_modes(self, ghost_mode):
        """Test complete adaptive chain starting from Poisson solve.

        This test verifies the full workflow:
        1. Solve Poisson equation
        2. Read solution with proper index handling
        3. Compute cell-wise error indicator
        4. Call mark_maximum
        5. Call compute_incident_entities (after create_entities)
        6. Call refine

        Note: This test requires PETSc.
        """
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

        refined_mesh, _, _ = mesh.refine(msh, marked_edges)

        assert refined_mesh is not None


class TestWrapperVisibility:
    """Test wrapper export visibility.

    Verifies that key refinement APIs are properly exported through wrappers.
    These tests do NOT require PETSc.
    """

    def test_cpp_refinement_exports(self):
        """Test that C++ refinement module exports required symbols."""
        assert hasattr(_cpp_refinement, 'mark_maximum')
        assert hasattr(_cpp_refinement, 'refine')
        assert hasattr(_cpp_refinement, 'uniform_refine')
        assert hasattr(_cpp_refinement, 'RefinementOption')
        assert hasattr(_cpp_refinement, 'IdentityPartitionerPlaceholder')
        assert hasattr(_cpp_refinement, 'transfer_cell_meshtag')
        assert hasattr(_cpp_refinement, 'transfer_facet_meshtag')

    def test_python_mesh_exports(self):
        """Test that Python mesh module exports required symbols."""
        assert hasattr(mesh, 'mark_maximum')
        assert hasattr(mesh, 'mark_and_refine')
        assert hasattr(mesh, 'refine')
        assert hasattr(mesh, 'uniform_refine')
        assert hasattr(mesh, 'RefinementOption')
        assert hasattr(mesh, 'IdentityPartitionerPlaceholder')
        assert hasattr(mesh, 'compute_incident_entities')
        assert hasattr(mesh, 'transfer_meshtag')

    def test_refinement_option_values(self):
        """Test that RefinementOption has expected values."""
        assert mesh.RefinementOption.none is not None
        assert mesh.RefinementOption.parent_cell is not None
        assert mesh.RefinementOption.parent_facet is not None
        assert mesh.RefinementOption.parent_cell_and_facet is not None

    def test_mark_maximum_signature(self):
        """Test mark_maximum function signature visibility."""
        import inspect

        sig = inspect.signature(mesh.mark_maximum)
        params = list(sig.parameters.keys())
        assert 'marker' in params
        assert 'theta' in params
        assert 'comm' in params

    def test_mark_and_refine_signature(self):
        """Test mark_and_refine function signature visibility."""
        import inspect

        sig = inspect.signature(mesh.mark_and_refine)
        params = list(sig.parameters.keys())
        assert 'msh' in params
        assert 'cell_marker' in params
        assert 'theta' in params
        assert 'comm' in params
        assert 'partitioner' in params
        assert 'option' in params


class TestBuildConfiguration:
    """Test that refinement sources are properly included in build.

    This is a meta-test that verifies the build configuration includes
    refinement sources. Since we cannot run CMake from tests, this test
    verifies the source files exist and are in expected locations.

    These tests do NOT require PETSc or DOLFINx to be built - they just
    verify the file structure.
    """

    def get_project_root(self):
        """Get the project root directory.

        This test file is at: python/test/unit/refinement/test_adaptive_high_risk.py
        Project root is 6 levels up.
        """
        test_file_path = pathlib.Path(__file__).resolve()
        project_root = test_file_path.parent.parent.parent.parent.parent.parent
        return project_root

    def test_refinement_headers_exist(self):
        """Test that refinement header files exist."""
        project_root = self.get_project_root()
        cpp_dir = project_root / "cpp" / "dolfinx" / "refinement"

        expected_headers = [
            'dolfinx_refinement.h',
            'interval.h',
            'mark.h',
            'plaza.h',
            'refine.h',
            'utils.h',
            'option.h',
            'uniform.h',
        ]

        for header in expected_headers:
            header_path = cpp_dir / header
            assert header_path.exists(), f"Header file not found: {header_path}"

    def test_refinement_sources_exist(self):
        """Test that refinement source files exist."""
        project_root = self.get_project_root()
        cpp_dir = project_root / "cpp" / "dolfinx" / "refinement"

        expected_sources = [
            'plaza.cpp',
            'uniform.cpp',
            'utils.cpp',
        ]

        for source in expected_sources:
            source_path = cpp_dir / source
            assert source_path.exists(), f"Source file not found: {source_path}"

    def test_wrapper_files_exist(self):
        """Test that refinement wrapper files exist."""
        project_root = self.get_project_root()
        wrapper_dir = project_root / "python" / "dolfinx" / "wrappers"

        expected_files = [
            'refinement.cpp',
            os.path.join('dolfinx_wrappers', 'refinement.h'),
        ]

        for f in expected_files:
            f_path = wrapper_dir / f
            assert f_path.exists(), f"Wrapper file not found: {f_path}"

    def test_cmake_lists_includes_refinement(self):
        """Test that CMakeLists.txt references refinement directory."""
        project_root = self.get_project_root()
        cpp_dir = project_root / "cpp" / "dolfinx"
        cmake_path = cpp_dir / "CMakeLists.txt"

        assert cmake_path.exists()

        with open(cmake_path, 'r') as f:
            content = f.read()

        assert 'refinement' in content.lower() or 'REFINEMENT' in content

    def test_refinement_cmake_lists_exists(self):
        """Test that refinement directory has its own CMakeLists.txt."""
        project_root = self.get_project_root()
        refinement_dir = project_root / "cpp" / "dolfinx" / "refinement"
        cmake_path = refinement_dir / "CMakeLists.txt"

        assert cmake_path.exists()

        with open(cmake_path, 'r') as f:
            content = f.read()

        assert 'HEADERS_refinement' in content
        assert 'target_sources' in content
