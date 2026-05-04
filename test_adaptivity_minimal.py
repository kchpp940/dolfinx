#!/usr/bin/env python3
"""
Minimal validation test for adaptivity module.
This test verifies that the adaptivity module can be imported and
the basic API is accessible.

To run:
    pytest test_adaptivity_minimal.py -v
"""

import pytest
import numpy as np


class TestAdaptivityMinimal:
    """Minimal tests for adaptivity module."""

    def test_import_module(self):
        """Test that the adaptivity module can be imported."""
        try:
            from dolfinx import adaptivity
            assert adaptivity is not None
            print("✓ dolfinx.adaptivity imported successfully")
        except ImportError as e:
            pytest.skip(f"Cannot import dolfinx.adaptivity: {e}")

    def test_import_enums(self):
        """Test that enum types are accessible."""
        try:
            from dolfinx.cpp.adaptivity import (
                ErrorEstimateType,
                MeshQualityMetric,
                RefinementStrategy,
                ProblemType,
                BCResidualStatus,
            )

            assert ErrorEstimateType.zienkiewicz_zhu != ErrorEstimateType.residual
            assert RefinementStrategy.combined != RefinementStrategy.error_threshold
            assert ProblemType.poisson != ProblemType.navier_stokes
            assert MeshQualityMetric.aspect_ratio != MeshQualityMetric.skewness
            assert BCResidualStatus.ok != BCResidualStatus.error

            print("✓ All enum types accessible")
        except ImportError as e:
            pytest.skip(f"Cannot import enums: {e}")

    def test_compute_diagnostics_signature(self):
        """Test that compute_diagnostics function exists with correct signature."""
        try:
            from dolfinx import adaptivity

            assert hasattr(adaptivity, "compute_diagnostics")
            assert callable(adaptivity.compute_diagnostics)

            import inspect
            sig = inspect.signature(adaptivity.compute_diagnostics)
            params = list(sig.parameters.keys())
            assert "u" in params
            assert "problem_type" in params
            assert "refinement_strategy" in params
            assert "error_fraction" in params

            print("✓ compute_diagnostics signature verified")
        except ImportError as e:
            pytest.skip(f"Cannot check signature: {e}")

    def test_adaptive_diagnostics_class(self):
        """Test that AdaptiveDiagnostics class exists."""
        try:
            from dolfinx import adaptivity

            assert hasattr(adaptivity, "AdaptiveDiagnostics")
            assert isinstance(adaptivity.AdaptiveDiagnostics, type)

            print("✓ AdaptiveDiagnostics class exists")
        except ImportError as e:
            pytest.skip(f"Cannot check class: {e}")


def run_integration_test():
    """
    Integration test that requires a full DOLFINx installation.
    This test creates a unit square mesh, solves a Poisson problem,
    and runs compute_diagnostics.
    """
    try:
        from mpi4py import MPI
        import ufl
        from dolfinx import fem, mesh, adaptivity
        from dolfinx.fem.petsc import LinearProblem
        from petsc4py.PETSc import ScalarType

        print("\n=== Running Integration Test ===")
        print(f"MPI rank: {MPI.COMM_WORLD.rank}")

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
        print(f"✓ Poisson problem solved, DOFs: {V.dofmap.index_map.size_global}")

        diag = adaptivity.compute_diagnostics(uh, problem_type="poisson")
        print(f"✓ compute_diagnostics returned: {type(diag)}")

        stats = diag.error_statistics
        print(f"  Error stats: {stats.total_num_cells} cells, "
              f"max_error={stats.max_cell_error:.3e}")

        refine_cells = diag.refinement_suggestion.cells()
        print(f"  Refinement suggestion: {len(refine_cells)} cells")

        dof_growth = diag.dof_growth_estimate
        print(f"  DOF growth: {dof_growth.current_dofs_global} -> "
              f"{dof_growth.estimated_dofs_global} "
              f"(factor={dof_growth.refinement_factor})")

        summary = diag.summary()
        assert "Error Indicators" in summary
        assert "Mesh Quality" in summary
        print(f"✓ Summary generated ({len(summary)} chars)")

        mq = diag.mesh_quality
        if mq:
            aspect_ratios = mq.aspect_ratios()
            print(f"  Mesh quality: {len(aspect_ratios)} cells analyzed")

        print("\n=== Integration Test PASSED ===")
        return True

    except ImportError as e:
        print(f"\n=== Integration Test Skipped: {e} ===")
        return None
    except Exception as e:
        print(f"\n=== Integration Test FAILED: {e} ===")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    print("=" * 60)
    print("DOLFINx Adaptivity Module Validation Test")
    print("=" * 60)

    import sys
    sys.exit(run_integration_test() is not False)
