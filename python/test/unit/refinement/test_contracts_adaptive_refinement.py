# Copyright (C) 2026 DOLFINx Developers
#
# This file is part of DOLFINx (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
"""
Quality contracts tests for the adaptive refinement pipeline.

This module provides contract tests that enforce engineering conventions
for the critical pipeline from "finite element solve → postprocessing →
adaptive refinement". These tests verify API contracts without changing
existing solver behavior or refinement behavior.

Key conventions enforced:
1. When reading uh.x.array, block size must be considered
2. refine() can only receive edge indices, not cell indices directly
3. Connectivity access requires prior entity/connectivity creation
4. New Python helper entry points must default to msh.comm
5. C++/wrapper/CMake export chain must not be missing
6. mark_and_refine convenience wrapper must be consistent with manual chain
"""

from __future__ import annotations

import typing

import numpy as np
import pytest
import ufl
from mpi4py import MPI

from dolfinx import fem, la, mesh
from dolfinx.cpp.mesh import CellType
from dolfinx.cpp.refinement import RefinementOption
from dolfinx.fem import Function, FunctionSpace, assemble_matrix, assemble_vector, form
from dolfinx.mesh import (
    GhostMode,
    compute_incident_entities,
    create_unit_square,
    locate_entities,
    mark_and_refine,
    mark_maximum,
    refine,
)

if typing.TYPE_CHECKING:
    from dolfinx.mesh import Mesh


class TestVectorBlockSizeContract:
    """Contract tests for Function/FunctionSpace vector reading.

    Convention: When reading uh.x.array, block size must be considered.

    These tests verify that:
    1. Vector.block_size is correctly reported
    2. Array length respects block_size
    3. IndexMap operations work correctly with block_size

    Dependencies: Only dolfinx.fem.Function, FunctionSpace, and basic mesh.
    No PETSc required.
    """

    @pytest.fixture
    def scalar_space(self) -> FunctionSpace:
        """Create a scalar function space."""
        msh = create_unit_square(MPI.COMM_WORLD, 4, 4, cell_type=CellType.triangle)
        return fem.functionspace(msh, ("Lagrange", 1))

    @pytest.fixture
    def vector_space(self) -> FunctionSpace:
        """Create a vector function space (blocked)."""
        msh = create_unit_square(MPI.COMM_WORLD, 4, 4, cell_type=CellType.triangle)
        return fem.functionspace(msh, ("Lagrange", 1, (2,)))

    def test_scalar_vector_block_size(self, scalar_space):
        """Contract: Scalar space vector has block_size 1."""
        u = Function(scalar_space)
        assert u.x.block_size == 1

        index_map = u.x.index_map
        expected_length = (index_map.size_local + index_map.num_ghosts) * u.x.block_size
        assert len(u.x.array) == expected_length

    def test_vector_space_block_size(self, vector_space):
        """Contract: Vector space vector has correct block_size.

        For a vector Lagrange space, the block size should be the
        value_size of the space. This test enforces that block_size
        is properly tracked and accessible.
        """
        u = Function(vector_space)
        assert u.x.block_size == 2

        index_map = u.x.index_map
        expected_length = (index_map.size_local + index_map.num_ghosts) * u.x.block_size
        assert len(u.x.array) == expected_length

    def test_array_reading_respects_block_size(self, vector_space):
        """Contract: Reading array must consider block_size.

        This test demonstrates the correct pattern for accessing
        vector values when block_size > 1. It serves as documentation
        for the expected API usage pattern.
        """
        u = Function(vector_space)
        bs = u.x.block_size

        u.x.array[:] = np.arange(len(u.x.array), dtype=u.x.array.dtype)

        local_size = u.x.index_map.size_local
        for i in range(local_size):
            block_values = u.x.array[i * bs : (i + 1) * bs]
            assert len(block_values) == bs

    def test_index_map_bs_relationship(self, vector_space):
        """Contract: IndexMap and block_size work together.

        The IndexMap describes the parallel distribution of entities,
        and block_size describes how many values per entity. This test
        verifies that these concepts work correctly together.
        """
        u = Function(vector_space)
        im = u.x.index_map
        bs = u.x.block_size

        assert im.size_local >= 0
        assert im.size_global >= im.size_local
        assert bs > 0

        local_with_ghosts = im.size_local + im.num_ghosts
        assert len(u.x.array) == local_with_ghosts * bs


class TestMeshTopologyContract:
    """Contract tests for Mesh topology/geometry access.

    Convention: Accessing connectivity requires prior entity/connectivity creation.

    These tests verify that:
    1. Topology dimension is correctly reported
    2. Entity creation is required before connectivity access
    3. Connectivity throws appropriate error if not created

    Dependencies: Only dolfinx.mesh and basic numpy.
    No PETSc required.
    """

    @pytest.fixture
    def basic_mesh(self) -> Mesh:
        """Create a basic mesh for topology tests."""
        return create_unit_square(MPI.COMM_WORLD, 4, 4, cell_type=CellType.triangle)

    def test_topology_dimension(self, basic_mesh):
        """Contract: Topology dimension must be correct."""
        tdim = basic_mesh.topology.dim
        assert tdim == 2

    def test_geometry_access(self, basic_mesh):
        """Contract: Geometry must be accessible and have correct shape."""
        geom = basic_mesh.geometry
        assert geom.x is not None
        assert geom.x.shape[1] == 3
        assert geom.dim == 2

    def test_connectivity_requires_creation(self, basic_mesh):
        """Contract: Accessing uncreated connectivity raises error.

        This test verifies the convention that connectivity must be
        created before access. This is a key contract that users must
        follow when working with mesh topology.
        """
        msh = create_unit_square(MPI.COMM_WORLD, 2, 2, cell_type=CellType.triangle)

        tdim = msh.topology.dim
        fdim = tdim - 1

        with pytest.raises(RuntimeError, match="Connectivity between dimension"):
            msh.topology.connectivity(tdim, fdim)

        msh.topology.create_entities(fdim)
        msh.topology.create_connectivity(tdim, fdim)
        conn = msh.topology.connectivity(tdim, fdim)
        assert conn is not None

    def test_index_map_per_dimension(self, basic_mesh):
        """Contract: Each dimension has its own IndexMap.

        This verifies that different entity dimensions (vertices, edges,
        cells) have their own parallel distribution described by IndexMap.
        """
        msh = basic_mesh
        tdim = msh.topology.dim

        for d in range(tdim + 1):
            msh.topology.create_entities(d)
            im = msh.topology.index_map(d)
            assert im is not None
            assert im.size_local >= 0
            assert im.size_global >= im.size_local

    def test_entity_creation_idempotent(self, basic_mesh):
        """Contract: Creating entities multiple times is safe.

        Calling create_entities when entities already exist should
        not raise errors and should return appropriate status.
        """
        msh = basic_mesh
        tdim = msh.topology.dim
        fdim = tdim - 1

        result1 = msh.topology.create_entities(fdim)
        result2 = msh.topology.create_entities(fdim)

        assert isinstance(result1, bool)
        assert isinstance(result2, bool)


class TestAdaptiveRefinementContract:
    """Contract tests for the adaptive refinement pipeline.

    Key conventions enforced:
    1. mark_maximum returns cell indices that can be used as input
    2. compute_incident_entities converts cell indices to edge indices
    3. refine() can only receive edge indices, not cell indices directly

    Dependencies: Only dolfinx.mesh.refinement API.
    No PETSc required.
    """

    @pytest.fixture
    def refinement_mesh(self) -> Mesh:
        """Create a mesh suitable for refinement tests."""
        msh = create_unit_square(
            MPI.COMM_WORLD, 4, 4, cell_type=CellType.triangle, ghost_mode=GhostMode.none
        )
        msh.topology.create_entities(1)
        return msh

    def test_mark_maximum_contract(self, refinement_mesh):
        """Contract: mark_maximum returns valid entity indices.

        The mark_maximum function takes a marker array (usually an
        error indicator per entity) and returns indices where the
        marker exceeds a threshold relative to the global maximum.
        """
        msh = refinement_mesh
        tdim = msh.topology.dim
        cell_im = msh.topology.index_map(tdim)
        cell_count = cell_im.size_local + cell_im.num_ghosts

        marker = np.random.default_rng(0).random(cell_count)
        theta = 0.5

        marked = mark_maximum(marker, theta, msh.comm)

        assert isinstance(marked, np.ndarray)
        assert marked.dtype == np.int32
        if len(marked) > 0:
            assert np.all(marked >= 0)
            assert np.all(marked < cell_count)

    def test_compute_incident_entities_contract(self, refinement_mesh):
        """Contract: compute_incident_entities maps between dimensions.

        This is a key function in the adaptive refinement pipeline:
        - It takes cell indices (from mark_maximum)
        - It returns edge indices (for refine)

        Convention: Cells (d0=2) -> Edges (d1=1) for refinement.
        """
        msh = refinement_mesh
        tdim = msh.topology.dim

        cell_im = msh.topology.index_map(tdim)
        num_cells = cell_im.size_local

        test_cells = np.arange(min(2, num_cells), dtype=np.int32)

        edges = compute_incident_entities(msh.topology, test_cells, tdim, 1)

        assert isinstance(edges, np.ndarray)
        assert edges.dtype == np.int32

        edge_im = msh.topology.index_map(1)
        num_edges = edge_im.size_local + edge_im.num_ghosts
        if len(edges) > 0:
            assert np.all(edges >= 0)
            assert np.all(edges < num_edges)

    def test_compute_incident_entities_dimension_contract(self):
        """Contract: compute_incident_entities requires valid connectivity.

        This test verifies that the function respects the mesh's
        connectivity state. If connectivity d0->d1 doesn't exist,
        the behavior should be consistent.
        """
        msh = create_unit_square(
            MPI.COMM_WORLD, 2, 2, cell_type=CellType.triangle, ghost_mode=GhostMode.none
        )
        tdim = msh.topology.dim

        msh.topology.create_entities(1)

        test_cells = np.array([0], dtype=np.int32)
        msh.topology.create_connectivity(tdim, 1)

        edges = compute_incident_entities(msh.topology, test_cells, tdim, 1)
        assert len(edges) > 0

    def test_refine_requires_edge_indices_contract(self, refinement_mesh):
        """Contract: refine() only accepts edge indices.

        This is a critical convention:
        - refine() expects edge indices (dimension 1)
        - Passing cell indices directly is WRONG
        - Users must use compute_incident_entities to convert cell->edge

        This test documents the correct API usage pattern.
        """
        msh = refinement_mesh
        tdim = msh.topology.dim

        cell_im = msh.topology.index_map(tdim)
        num_cells = cell_im.size_local

        test_cells = np.arange(min(2, num_cells), dtype=np.int32)

        edges = compute_incident_entities(msh.topology, test_cells, tdim, 1)

        refined, parent_cell, parent_facet = refine(msh, edges)

        assert refined is not None
        assert refined.topology.dim == msh.topology.dim
        assert refined.topology.index_map(tdim).size_global >= msh.topology.index_map(tdim).size_global

    def test_uniform_refinement_contract(self, refinement_mesh):
        """Contract: refine() without edges performs uniform refinement."""
        msh = refinement_mesh
        tdim = msh.topology.dim

        original_cells = msh.topology.index_map(tdim).size_global

        refined, _, _ = refine(msh)

        assert refined.topology.index_map(tdim).size_global > original_cells

    def test_refinement_option_contract(self, refinement_mesh):
        """Contract: RefinementOption controls parent data computation."""
        msh = refinement_mesh

        msh_refined, parent_cell, parent_facet = refine(
            msh, option=RefinementOption.parent_cell_and_facet
        )

        assert parent_cell is not None
        assert parent_facet is not None
        assert len(parent_cell) == msh_refined.topology.index_map(msh.topology.dim).size_local


class TestMarkAndRefineContract:
    """Contract tests for the mark_and_refine convenience wrapper.

    Convention: mark_and_refine must be consistent with manual chain.

    Key conventions enforced:
    1. mark_and_refine defaults to msh.comm when comm=None
    2. mark_and_refine produces identical results to manual chain
    3. mark_and_refine does not modify input mesh
    4. mark_and_refine respects RefinementOption

    Dependencies: Only dolfinx.mesh.refinement API.
    No PETSc required.
    """

    @pytest.fixture
    def simple_mesh(self) -> Mesh:
        """Create a simple mesh for mark_and_refine tests."""
        return create_unit_square(
            MPI.COMM_WORLD, 4, 4, cell_type=CellType.triangle, ghost_mode=GhostMode.none
        )

    def test_mark_and_refine_exported(self):
        """Contract: mark_and_refine must be accessible from dolfinx.mesh."""
        from dolfinx.mesh import mark_and_refine as exported_mark_and_refine

        assert exported_mark_and_refine is not None
        assert callable(exported_mark_and_refine)

    def test_mark_and_refine_defaults_to_msh_comm(self, simple_mesh):
        """Contract: mark_and_refine uses msh.comm when comm=None.

        This verifies the convention: new Python helper entry points
        must default to msh.comm.
        """
        msh = simple_mesh
        tdim = msh.topology.dim
        cell_im = msh.topology.index_map(tdim)
        num_cells = cell_im.size_local + cell_im.num_ghosts

        error_indicator = np.zeros(num_cells, dtype=np.float64)
        error_indicator[:cell_im.size_local] = np.random.default_rng(42).random(cell_im.size_local)

        theta = 0.3

        refined1, pc1, _ = mark_and_refine(
            msh, error_indicator, theta, comm=None, option=RefinementOption.parent_cell
        )

        refined2, pc2, _ = mark_and_refine(
            msh, error_indicator, theta, comm=msh.comm, option=RefinementOption.parent_cell
        )

        refined3, pc3, _ = mark_and_refine(
            msh, error_indicator, theta, option=RefinementOption.parent_cell
        )

        assert refined1.topology.index_map(tdim).size_global == refined2.topology.index_map(tdim).size_global
        assert refined2.topology.index_map(tdim).size_global == refined3.topology.index_map(tdim).size_global

        if MPI.COMM_WORLD.size == 1:
            assert np.array_equal(pc1, pc2)
            assert np.array_equal(pc2, pc3)

    def test_mark_and_refine_vs_manual_chain(self, simple_mesh):
        """Contract: mark_and_refine produces same results as manual chain.

        This test verifies that mark_and_refine is equivalent to calling:
        1. mark_maximum(marker, theta, comm)
        2. create_entities(1)
        3. compute_incident_entities
        4. refine

        This ensures the convenience wrapper is consistent with the
        underlying API.
        """
        msh = simple_mesh
        tdim = msh.topology.dim
        cell_im = msh.topology.index_map(tdim)
        num_cells = cell_im.size_local + cell_im.num_ghosts

        error_indicator = np.zeros(num_cells, dtype=np.float64)
        x_coord = msh.geometry.x
        c_to_v = msh.topology.connectivity(tdim, 0)
        for cell in range(cell_im.size_local):
            vertices = c_to_v.links(cell)
            cell_center = np.mean(x_coord[vertices], axis=0)
            dist_from_center = np.sqrt((cell_center[0] - 0.5)**2 + (cell_center[1] - 0.5)**2)
            error_indicator[cell] = np.exp(-dist_from_center * 5.0)

        theta = 0.3

        original_geometry_x = msh.geometry.x.copy()

        def _manual_refinement_chain(msh_inner, error_indicator_inner, theta_inner, comm):
            """Manual implementation for comparison."""
            tdim_inner = msh_inner.topology.dim
            marked_cells_inner = mark_maximum(error_indicator_inner, theta_inner, comm)
            msh_inner.topology.create_entities(1)
            marked_edges_inner = compute_incident_entities(msh_inner.topology, marked_cells_inner, tdim_inner, 1)
            return refine(msh_inner, marked_edges_inner, option=RefinementOption.parent_cell)

        refined_manual, parent_cell_manual, parent_facet_manual = _manual_refinement_chain(
            msh, error_indicator, theta, msh.comm
        )

        assert np.array_equal(msh.geometry.x, original_geometry_x)

        refined_auto, parent_cell_auto, parent_facet_auto = mark_and_refine(
            msh, error_indicator, theta, option=RefinementOption.parent_cell
        )

        assert np.array_equal(msh.geometry.x, original_geometry_x)

        assert refined_manual.topology.index_map(tdim).size_global == refined_auto.topology.index_map(tdim).size_global

        if MPI.COMM_WORLD.size == 1:
            assert refined_manual.topology.index_map(tdim).size_local == refined_auto.topology.index_map(tdim).size_local
            assert np.array_equal(refined_manual.geometry.x, refined_auto.geometry.x)

        assert parent_cell_manual is not None
        assert parent_cell_auto is not None
        assert len(parent_cell_manual) == len(parent_cell_auto)

        if MPI.COMM_WORLD.size == 1:
            assert np.array_equal(parent_cell_manual, parent_cell_auto)

        assert parent_facet_manual is None
        assert parent_facet_auto is None

    def test_mark_and_refine_does_not_modify_input(self, simple_mesh):
        """Contract: mark_and_refine does NOT modify the input mesh.

        This test verifies that:
        1. The original mesh's geometry is unchanged
        2. The original mesh is not the same object as the refined mesh
        """
        msh = simple_mesh
        tdim = msh.topology.dim

        original_geometry = msh.geometry.x.copy()

        cell_im = msh.topology.index_map(tdim)
        num_cells = cell_im.size_local + cell_im.num_ghosts
        error_indicator = np.zeros(num_cells, dtype=np.float64)
        error_indicator[:cell_im.size_local] = np.random.default_rng(42).random(cell_im.size_local)

        theta = 0.5
        refined_mesh, _, _ = mark_and_refine(
            msh, error_indicator, theta, option=RefinementOption.none
        )

        assert np.array_equal(msh.geometry.x, original_geometry)

        assert refined_mesh is not msh

        assert refined_mesh.topology.index_map(tdim).size_global >= msh.topology.index_map(tdim).size_global

    def test_mark_and_refine_respects_options(self, simple_mesh):
        """Contract: mark_and_refine respects RefinementOption.

        This test verifies that parent_cell and parent_facet return
        values are correctly controlled by the RefinementOption parameter.
        """
        msh = simple_mesh
        tdim = msh.topology.dim

        cell_im = msh.topology.index_map(tdim)
        num_cells = cell_im.size_local + cell_im.num_ghosts
        error_indicator = np.zeros(num_cells, dtype=np.float64)
        x_coord = msh.geometry.x
        c_to_v = msh.topology.connectivity(tdim, 0)
        for cell in range(cell_im.size_local):
            vertices = c_to_v.links(cell)
            cell_center = np.mean(x_coord[vertices], axis=0)
            dist_from_center = np.sqrt((cell_center[0] - 0.5)**2 + (cell_center[1] - 0.5)**2)
            error_indicator[cell] = np.exp(-dist_from_center * 5.0)

        theta = 0.5

        refined_none, pc_none, pf_none = mark_and_refine(
            msh, error_indicator, theta, option=RefinementOption.none
        )
        assert pc_none is None
        assert pf_none is None

        refined_cell, pc_cell, pf_cell = mark_and_refine(
            msh, error_indicator, theta, option=RefinementOption.parent_cell
        )
        assert pc_cell is not None
        assert isinstance(pc_cell, np.ndarray)
        assert pc_cell.dtype == np.int32
        assert pf_cell is None

        refined_facet, pc_facet, pf_facet = mark_and_refine(
            msh, error_indicator, theta, option=RefinementOption.parent_facet
        )
        assert pc_facet is None
        assert pf_facet is not None
        assert isinstance(pf_facet, np.ndarray)
        assert pf_facet.dtype == np.int8

        refined_both, pc_both, pf_both = mark_and_refine(
            msh, error_indicator, theta, option=RefinementOption.parent_cell_and_facet
        )
        assert pc_both is not None
        assert pf_both is not None

        assert refined_none.topology.index_map(tdim).size_global == refined_cell.topology.index_map(tdim).size_global
        assert refined_cell.topology.index_map(tdim).size_global == refined_facet.topology.index_map(tdim).size_global


class TestCommConventionContract:
    """Contract tests for MPI communicator conventions.

    Convention: New Python helper entry points must default to msh.comm.

    These tests verify that:
    1. Mesh.comm is accessible
    2. Functions that need comm can use msh.comm
    3. The communicator convention is consistent

    Dependencies: Only dolfinx.mesh and MPI.
    No PETSc required.
    """

    @pytest.fixture
    def comm_mesh(self) -> Mesh:
        """Create a mesh with accessible communicator."""
        return create_unit_square(MPI.COMM_WORLD, 2, 2, cell_type=CellType.triangle)

    def test_mesh_comm_accessible(self, comm_mesh):
        """Contract: Mesh.comm must be accessible."""
        assert comm_mesh.comm is not None

    def test_mesh_comm_usable(self, comm_mesh):
        """Contract: Mesh.comm must be usable for MPI operations."""
        comm = comm_mesh.comm
        rank = comm.rank
        size = comm.size

        assert isinstance(rank, int)
        assert isinstance(size, int)
        assert 0 <= rank < size

    def test_topology_comm_available(self, comm_mesh):
        """Contract: Topology.comm should also be accessible."""
        assert comm_mesh.topology.comm is not None

    def test_mark_maximum_uses_comm(self, comm_mesh):
        """Contract: mark_maximum requires comm (from msh.comm convention).

        This demonstrates the pattern: users should pass msh.comm
        to functions that need a communicator.
        """
        msh = comm_mesh
        tdim = msh.topology.dim
        cell_im = msh.topology.index_map(tdim)
        cell_count = cell_im.size_local + cell_im.num_ghosts

        marker = np.ones(cell_count, dtype=np.float64)

        marked = mark_maximum(marker, 0.5, msh.comm)

        assert isinstance(marked, np.ndarray)


class TestWrapperExportContract:
    """Contract tests for Python wrapper exports.

    Convention: C++/wrapper/CMake export chain must not be missing.

    These tests verify that key functions are properly exported
    from C++ through wrappers to Python.

    Dependencies: Only dolfinx module imports.
    No PETSc required.
    """

    def test_refinement_functions_exported(self):
        """Contract: Refinement functions must be accessible from Python."""
        from dolfinx.mesh import refine
        from dolfinx.mesh import compute_incident_entities
        from dolfinx.mesh import mark_maximum
        from dolfinx.mesh import mark_and_refine

        assert refine is not None
        assert compute_incident_entities is not None
        assert mark_maximum is not None
        assert mark_and_refine is not None

    def test_mesh_functions_exported(self):
        """Contract: Mesh functions must be accessible from Python."""
        from dolfinx.mesh import Topology
        from dolfinx.mesh import create_unit_square
        from dolfinx.mesh import locate_entities
        from dolfinx.mesh import locate_entities_boundary

        assert create_unit_square is not None
        assert locate_entities is not None
        assert locate_entities_boundary is not None
        assert hasattr(Topology, "create_connectivity")
        assert hasattr(Topology, "create_entities")

    def test_fem_functions_exported(self):
        """Contract: FEM functions must be accessible from Python."""
        from dolfinx.fem import functionspace
        from dolfinx.fem import Function
        from dolfinx.fem import form
        from dolfinx.fem import assemble_matrix
        from dolfinx.fem import assemble_vector

        assert functionspace is not None
        assert Function is not None
        assert form is not None
        assert assemble_matrix is not None
        assert assemble_vector is not None

    def test_la_functions_exported(self):
        """Contract: Linear algebra functions must be accessible."""
        from dolfinx.la import Vector
        from dolfinx.la import vector

        assert Vector is not None
        assert vector is not None

    def test_cpp_module_exports(self):
        """Contract: C++ wrapper module must have key exports."""
        from dolfinx import cpp

        assert hasattr(cpp, "mesh")
        assert hasattr(cpp, "refinement")
        assert hasattr(cpp, "fem")
        assert hasattr(cpp, "common")

        assert hasattr(cpp.refinement, "mark_maximum")
        assert hasattr(cpp.refinement, "refine")
        assert hasattr(cpp.mesh, "compute_incident_entities")


class TestLightweightAdaptivePipelineContract:
    """Lightweight end-to-end contract tests without PETSc.

    These tests verify the adaptive refinement workflow WITHOUT solving
    a full PDE. They use simulated error indicators to test the pipeline.

    Dependencies: Only dolfinx.mesh.refinement API.
    No PETSc required.
    """

    def test_lightweight_pipeline_manual_chain(self):
        """Contract: The manual lightweight adaptive refinement pipeline must work.

        This test documents the CORRECT usage pattern for adaptive
        refinement without requiring a full PDE solve. It enforces:

        1. Create mesh and function space
        2. Create a Function (simulating a solution)
        3. Read uh.x.array WITH block_size consideration
        4. Simulate error indicator per cell
        5. Mark cells using mark_maximum
        6. Convert cells to edges using compute_incident_entities
        7. Call refine with edge indices

        This serves as both a test and documentation of the expected
        API usage pattern, without PETSc dependencies.
        """
        msh = create_unit_square(
            MPI.COMM_WORLD, 4, 4, cell_type=CellType.triangle, ghost_mode=GhostMode.none
        )
        tdim = msh.topology.dim

        V = fem.functionspace(msh, ("Lagrange", 1))
        uh = Function(V)

        bs = uh.x.block_size
        assert bs == 1

        im = uh.x.index_map
        local_size = im.size_local
        for i in range(min(local_size, 5)):
            _ = uh.x.array[i * bs : (i + 1) * bs]

        cell_im = msh.topology.index_map(tdim)
        num_cells = cell_im.size_local + cell_im.num_ghosts
        error_indicator = np.zeros(num_cells, dtype=np.float64)
        error_indicator[:cell_im.size_local] = np.ones(cell_im.size_local, dtype=np.float64)

        theta = 0.5
        marked_cells = mark_maximum(error_indicator, theta, msh.comm)

        assert isinstance(marked_cells, np.ndarray)
        assert marked_cells.dtype == np.int32

        msh.topology.create_entities(1)

        if len(marked_cells) > 0:
            edges_to_refine = compute_incident_entities(msh.topology, marked_cells, tdim, 1)

            assert isinstance(edges_to_refine, np.ndarray)
            assert edges_to_refine.dtype == np.int32

            msh_refined, _, _ = refine(msh, edges_to_refine, option=RefinementOption.parent_cell)
        else:
            msh_refined, _, _ = refine(msh, option=RefinementOption.parent_cell)

        assert msh_refined is not None
        assert msh_refined.topology.dim == tdim

    def test_lightweight_pipeline_mark_and_refine(self):
        """Contract: The mark_and_refine convenience pipeline must work.

        This test documents the usage of mark_and_refine convenience
        function, which encapsulates the manual chain. It verifies:

        1. mark_and_refine is accessible
        2. mark_and_refine produces a valid refined mesh
        3. mark_and_refine defaults to msh.comm (convention)

        This serves as both a test and documentation of the convenience
        API usage pattern.
        """
        msh = create_unit_square(
            MPI.COMM_WORLD, 4, 4, cell_type=CellType.triangle, ghost_mode=GhostMode.none
        )
        tdim = msh.topology.dim

        V = fem.functionspace(msh, ("Lagrange", 1))
        uh = Function(V)

        bs = uh.x.block_size
        assert bs == 1

        cell_im = msh.topology.index_map(tdim)
        num_cells = cell_im.size_local + cell_im.num_ghosts
        error_indicator = np.zeros(num_cells, dtype=np.float64)
        error_indicator[:cell_im.size_local] = np.random.default_rng(123).random(cell_im.size_local)

        theta = 0.3

        refined_mesh, parent_cell, _ = mark_and_refine(
            msh, error_indicator, theta, option=RefinementOption.parent_cell
        )

        assert refined_mesh is not None
        assert refined_mesh.topology.dim == tdim

        assert parent_cell is not None
        assert isinstance(parent_cell, np.ndarray)
        assert parent_cell.dtype == np.int32

        refined_mesh2, _, _ = mark_and_refine(
            msh, error_indicator, theta, comm=None, option=RefinementOption.none
        )
        assert refined_mesh2 is not None
        assert refined_mesh2.topology.dim == tdim

        refined_mesh3, _, _ = mark_and_refine(
            msh, error_indicator, theta, comm=msh.comm, option=RefinementOption.none
        )
        assert refined_mesh3 is not None


class TestPoissonSolveWithPetscContract:
    """Contract tests for Poisson solve with PETSc.

    These tests require PETSc and petsc4py. They will be skipped
    if PETSc is not available.

    These tests verify the full solve workflow for documentation purposes.
    """

    @pytest.fixture
    def poisson_solution(self) -> tuple[Function, Mesh]:
        """Create a Poisson solution for contract testing.

        This fixture mirrors the demo_poisson.py workflow but is minimal
        for contract testing. It does not modify solver behavior.

        Requires: PETSc/petsc4py
        """
        pytest.importorskip("petsc4py")
        from dolfinx.fem.petsc import LinearProblem

        msh = create_unit_square(MPI.COMM_WORLD, 8, 8, cell_type=CellType.triangle)
        V = fem.functionspace(msh, ("Lagrange", 1))

        tdim = msh.topology.dim
        fdim = tdim - 1
        facets = mesh.locate_entities_boundary(
            msh,
            dim=fdim,
            marker=lambda x: np.isclose(x[0], 0.0) | np.isclose(x[0], 1.0),
        )
        dofs = fem.locate_dofs_topological(V=V, entity_dim=fdim, entities=facets)
        bc = fem.dirichletbc(value=0.0, dofs=dofs, V=V)

        u = ufl.TrialFunction(V)
        v = ufl.TestFunction(V)
        x = ufl.SpatialCoordinate(msh)
        f = 10 * ufl.exp(-((x[0] - 0.5) ** 2 + (x[1] - 0.5) ** 2) / 0.02)
        a = form(ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx)
        L = form(ufl.inner(f, v) * ufl.dx)

        problem = LinearProblem(
            a,
            L,
            bcs=[bc],
            petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
        )
        uh = problem.solve()
        return uh, msh

    def test_poisson_solve_produces_valid_function(self, poisson_solution):
        """Contract: Poisson solve must produce a valid Function.

        This verifies that the basic solve workflow remains functional.
        It does not test convergence or accuracy - just API contract.

        Requires: PETSc/petsc4py
        """
        uh, msh = poisson_solution
        assert isinstance(uh, Function)
        assert uh.function_space.mesh is msh
        assert uh.x.array is not None
        assert len(uh.x.array) > 0

    def test_solution_vector_has_correct_block_size(self, poisson_solution):
        """Contract: Solution vector block size must match space.

        For a scalar Lagrange space, block size should be 1.
        This test enforces that block size is correctly tracked.

        Requires: PETSc/petsc4py
        """
        uh, msh = poisson_solution
        assert uh.x.block_size == 1

        local_size = uh.x.index_map.size_local
        array_len = len(uh.x.array)
        assert array_len == local_size * uh.x.block_size + uh.x.index_map.num_ghosts * uh.x.block_size

    def test_solution_can_be_evaluated(self, poisson_solution):
        """Contract: Solution must be evaluable at points.

        Postprocessing often requires evaluating the solution at
        specific points. This test verifies that capability.

        Requires: PETSc/petsc4py
        """
        uh, msh = poisson_solution
        cells = np.array([0], dtype=np.int32)
        points = np.array([[0.5, 0.5, 0.0]], dtype=uh.x.array.dtype)
        values = uh.eval(points, cells)
        assert values is not None
        assert len(values) == 1


class TestFullAdaptivePipelineWithPetscContract:
    """End-to-end contract tests with full PETSc solve.

    These tests require PETSc and petsc4py. They will be skipped
    if PETSc is not available.

    These tests verify the complete workflow with a real PDE solve.
    """

    def test_full_pipeline_with_petsc_manual_chain(self):
        """Contract: The full adaptive refinement pipeline with PETSc must work.

        This test documents the CORRECT usage pattern for adaptive
        refinement with a full PDE solve, enforcing all conventions:

        1. Solve Poisson -> get uh (Function) using PETSc
        2. Read uh.x.array WITH block_size consideration
        3. Mark cells using mark_maximum
        4. Convert cells to edges using compute_incident_entities
        5. Call refine with edge indices

        This serves as both a test and documentation of the expected
        API usage pattern.

        Requires: PETSc/petsc4py
        """
        pytest.importorskip("petsc4py")
        from dolfinx.fem.petsc import LinearProblem

        msh = create_unit_square(
            MPI.COMM_WORLD, 4, 4, cell_type=CellType.triangle, ghost_mode=GhostMode.none
        )
        tdim = msh.topology.dim
        fdim = tdim - 1

        V = fem.functionspace(msh, ("Lagrange", 1))

        facets = mesh.locate_entities_boundary(
            msh, dim=fdim, marker=lambda x: np.isclose(x[0], 0.0) | np.isclose(x[0], 1.0)
        )
        dofs = fem.locate_dofs_topological(V=V, entity_dim=fdim, entities=facets)
        bc = fem.dirichletbc(value=0.0, dofs=dofs, V=V)

        u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
        x = ufl.SpatialCoordinate(msh)
        f = ufl.sin(ufl.pi * x[0]) * ufl.sin(ufl.pi * x[1])
        a = form(ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx)
        L = form(ufl.inner(f, v) * ufl.dx)

        problem = LinearProblem(
            a, L, bcs=[bc], petsc_options={"ksp_type": "preonly", "pc_type": "lu"}
        )
        uh = problem.solve()

        bs = uh.x.block_size
        assert bs == 1

        im = uh.x.index_map
        local_size = im.size_local
        for i in range(min(local_size, 5)):
            _ = uh.x.array[i * bs : (i + 1) * bs]

        cell_im = msh.topology.index_map(tdim)
        num_cells = cell_im.size_local + cell_im.num_ghosts
        error_indicator = np.zeros(num_cells, dtype=np.float64)
        error_indicator[:cell_im.size_local] = np.ones(cell_im.size_local, dtype=np.float64)

        theta = 0.5
        marked_cells = mark_maximum(error_indicator, theta, msh.comm)

        assert isinstance(marked_cells, np.ndarray)
        assert marked_cells.dtype == np.int32

        msh.topology.create_entities(1)

        if len(marked_cells) > 0:
            edges_to_refine = compute_incident_entities(msh.topology, marked_cells, tdim, 1)

            assert isinstance(edges_to_refine, np.ndarray)
            assert edges_to_refine.dtype == np.int32

            msh_refined, _, _ = refine(msh, edges_to_refine, option=RefinementOption.parent_cell)
        else:
            msh_refined, _, _ = refine(msh, option=RefinementOption.parent_cell)

        assert msh_refined is not None
        assert msh_refined.topology.dim == tdim

    def test_full_pipeline_with_petsc_mark_and_refine(self):
        """Contract: Full pipeline using mark_and_refine convenience wrapper.

        This test documents the usage of mark_and_refine with a full
        PDE solve, verifying the convenience function works correctly
        in a real workflow.

        Requires: PETSc/petsc4py
        """
        pytest.importorskip("petsc4py")
        from dolfinx.fem.petsc import LinearProblem

        msh = create_unit_square(
            MPI.COMM_WORLD, 4, 4, cell_type=CellType.triangle, ghost_mode=GhostMode.none
        )
        tdim = msh.topology.dim
        fdim = tdim - 1

        V = fem.functionspace(msh, ("Lagrange", 1))

        facets = mesh.locate_entities_boundary(
            msh, dim=fdim, marker=lambda x: np.isclose(x[0], 0.0) | np.isclose(x[0], 1.0)
        )
        dofs = fem.locate_dofs_topological(V=V, entity_dim=fdim, entities=facets)
        bc = fem.dirichletbc(value=0.0, dofs=dofs, V=V)

        u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
        x = ufl.SpatialCoordinate(msh)
        f = ufl.sin(ufl.pi * x[0]) * ufl.sin(ufl.pi * x[1])
        a = form(ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx)
        L = form(ufl.inner(f, v) * ufl.dx)

        problem = LinearProblem(
            a, L, bcs=[bc], petsc_options={"ksp_type": "preonly", "pc_type": "lu"}
        )
        uh = problem.solve()

        bs = uh.x.block_size
        assert bs == 1

        cell_im = msh.topology.index_map(tdim)
        num_cells = cell_im.size_local + cell_im.num_ghosts
        error_indicator = np.zeros(num_cells, dtype=np.float64)
        error_indicator[:cell_im.size_local] = np.random.default_rng(456).random(cell_im.size_local)

        theta = 0.3

        refined_mesh, parent_cell, _ = mark_and_refine(
            msh, error_indicator, theta, option=RefinementOption.parent_cell
        )

        assert refined_mesh is not None
        assert refined_mesh.topology.dim == tdim

        assert parent_cell is not None
        assert isinstance(parent_cell, np.ndarray)
