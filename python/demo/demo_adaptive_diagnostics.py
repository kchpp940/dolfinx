# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: light
#       format_version: '1.5'
#       jupytext_version: 1.13.6
# ---

# # Adaptive Error Diagnostics and Mesh Refinement Suggestions
#
# This demo illustrates how to use the adaptive error diagnostics module
# to analyze finite element solutions and obtain mesh refinement suggestions.
#
# ## Overview
#
# After solving a PDE, you can use `dolfinx.adaptivity` to:
# 1. Compute cell-level error indicators (Zienkiewicz-Zhu or residual-based)
# 2. Analyze mesh quality (aspect ratio, skewness, angles, Jacobian)
# 3. Get refinement suggestions based on error and/or mesh quality
# 4. Estimate how many DOFs will be added after refinement
# 5. Aggregate statistics across MPI processes in parallel
#
# ```{admonition} Download sources
# :class: download
# * {download}`Python script <./demo_adaptive_diagnostics.py>`
# * {download}`Jupyter notebook <./demo_adaptive_diagnostics.ipynb>`
# ```

# +
from mpi4py import MPI
from pathlib import Path
from petsc4py.PETSc import ScalarType

import numpy as np

import ufl
from dolfinx import adaptivity, fem, io, mesh, plot
from dolfinx.adaptivity import ProblemType, RefinementStrategy
from dolfinx.fem.petsc import LinearProblem
from dolfinx.mesh import CellType, create_unit_cube, create_unit_square
# -

# ## 1. Problem Setup
#
# We'll solve a Poisson equation with a smooth solution and then
# run adaptive diagnostics on the solution.

# +
out_folder = Path("out_adaptive")
out_folder.mkdir(parents=True, exist_ok=True)

def solve_poisson(msh, degree=1):
    """Solve Poisson equation on given mesh."""
    V = fem.functionspace(msh, ("Lagrange", degree))
    tdim = msh.topology.dim
    fdim = tdim - 1

    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)
    x = ufl.SpatialCoordinate(msh)

    f = ufl.sin(ufl.pi * x[0]) * ufl.sin(ufl.pi * x[1])
    if tdim == 3:
        f *= ufl.sin(ufl.pi * x[2])

    a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
    L = ufl.inner(f, v) * ufl.dx

    def boundary(x):
        return (np.isclose(x[0], 0) | np.isclose(x[0], 1)
                | np.isclose(x[1], 0) | np.isclose(x[1], 1)
                | (tdim == 3 and (np.isclose(x[2], 0) | np.isclose(x[2], 1))))

    facets = mesh.locate_entities_boundary(msh, fdim, boundary)
    dofs = fem.locate_dofs_topological(V, fdim, facets)
    bc = fem.dirichletbc(ScalarType(0), dofs, V)

    problem = LinearProblem(
        a, L, bcs=[bc],
        petsc_options={"ksp_type": "preonly", "pc_type": "lu"}
    )
    uh = problem.solve()

    return uh, V


msh = create_unit_square(MPI.COMM_WORLD, 8, 8, CellType.triangle)
uh, V = solve_poisson(msh, degree=1)
# -

# ## 2. Compute Adaptive Diagnostics
#
# The main entry point is `adaptivity.compute_diagnostics()`, which computes
# all metrics in one call.

# +
print("=" * 60)
print("Running adaptive diagnostics...")
print("=" * 60)

diag = adaptivity.compute_diagnostics(
    uh,
    problem_type=ProblemType.poisson,
    refinement_strategy=RefinementStrategy.combined,
    error_fraction=0.3
)

print(diag.summary())
# -

# ## 3. Access Individual Components
#
# You can also access individual components of the diagnostics:

# +
stats = diag.error_statistics
print(f"\nError Statistics:")
print(f"  Total cells: {stats.total_num_cells}")
print(f"  Max error: {stats.max_cell_error:.3e}")
print(f"  Mean error: {stats.mean_cell_error:.3e}")
print(f"  Std dev: {stats.std_cell_error:.3e}")

quality = diag.mesh_quality
if quality:
    aspect_ratios = quality.aspect_ratios()
    print(f"\nMesh Quality:")
    print(f"  Mean aspect ratio: {np.mean(aspect_ratios):.2f}")
    print(f"  Max aspect ratio: {np.max(aspect_ratios):.2f}")

suggestion = diag.refinement_suggestion
print(f"\nRefinement Suggestion:")
print(f"  Cells to refine: {len(suggestion)}")
if len(suggestion) > 0:
    print(f"  Top 5 cells: {suggestion.cells()[:5]}")
    print(f"  Reasons: {suggestion.reasons()[:5]}")

dof_growth = diag.dof_growth_estimate
print(f"\nDOF Growth Estimate:")
print(f"  Current DOFs (local): {dof_growth.current_dofs_local}")
print(f"  Current DOFs (global): {dof_growth.current_dofs_global}")
print(f"  Estimated DOFs (local): {dof_growth.estimated_dofs_local}")
print(f"  Estimated DOFs (global): {dof_growth.estimated_dofs_global}")
print(f"  Refinement factor: {dof_growth.refinement_factor}x per cell")
# -

# ## 4. Visualization
#
# We can visualize the error indicators and mesh quality.

# +
try:
    import pyvista

    cells, types, x = plot.vtk_mesh(V)
    grid = pyvista.UnstructuredGrid(cells, types, x)

    error_indicators = diag.error_indicators
    if error_indicators:
        errors = error_indicators.indicators_owned()
        if len(errors) == grid.n_cells:
            grid.cell_data["error_indicator"] = errors

    if quality:
        ars = quality.aspect_ratios()
        if len(ars) == grid.n_cells:
            grid.cell_data["aspect_ratio"] = ars

    refine_cells = suggestion.cells()
    refine_flag = np.zeros(grid.n_cells, dtype=np.int32)
    for c in refine_cells:
        if c < len(refine_flag):
            refine_flag[c] = 1
    grid.cell_data["refine_suggested"] = refine_flag

    grid.cell_data["solution"] = uh.x.array.real

    if pyvista.OFF_SCREEN:
        plotter = pyvista.Plotter(shape=(2, 2), off_screen=True)

        plotter.subplot(0, 0)
        plotter.add_mesh(grid, scalars="error_indicator", show_edges=True, cmap="hot")
        plotter.add_title("Error Indicators")

        plotter.subplot(0, 1)
        plotter.add_mesh(grid, scalars="aspect_ratio", show_edges=True, cmap="coolwarm")
        plotter.add_title("Aspect Ratio")

        plotter.subplot(1, 0)
        plotter.add_mesh(grid, scalars="refine_suggested", show_edges=True, cmap="RdYlGn")
        plotter.add_title("Refinement Suggestions")

        plotter.subplot(1, 1)
        plotter.add_mesh(grid, scalars="solution", show_edges=True)
        plotter.add_title("Solution")

        plotter.screenshot(out_folder / "adaptive_diagnostics.png")
        print(f"\nSaved visualization to {out_folder / 'adaptive_diagnostics.png'}")
    else:
        print("\nVisualization skipped (not in offscreen mode)")

except ModuleNotFoundError:
    print("\n'pyvista' is required for visualization.")
# -

# ## 5. Save Results
#
# Save the mesh, solution, and error indicators for later analysis.

# +
with io.XDMFFile(msh.comm, out_folder / "adaptive_results.xdmf", "w") as file:
    file.write_mesh(msh)
    file.write_function(uh)

print(f"\nSaved results to {out_folder / 'adaptive_results.xdmf'}")
# -

# ## 6. Example: Adaptive Loop (Conceptual)
#
# Here's how you might use these diagnostics in an adaptive refinement loop.
# This is a conceptual example - actual refinement would use `dolfinx.refinement`.

# +
print("\n" + "=" * 60)
print("Conceptual Adaptive Loop Example")
print("=" * 60)


def adaptive_poisson_solve(comm, max_iterations=3, target_dofs=10000):
    """Conceptual adaptive Poisson solver."""
    msh = create_unit_square(comm, 4, 4)

    for iteration in range(max_iterations):
        print(f"\nIteration {iteration + 1}:")

        uh, V = solve_poisson(msh)

        diag = adaptivity.compute_diagnostics(uh, problem_type="poisson")

        dof_est = diag.dof_growth_estimate
        print(f"  Current DOFs: {dof_est.current_dofs_global}")

        suggestion = diag.refinement_suggestion
        print(f"  Cells to refine: {len(suggestion)}")

        if dof_est.current_dofs_global > target_dofs:
            print(f"  Reached target DOFs. Stopping.")
            break

        if len(suggestion) == 0:
            print(f"  No refinement suggested. Stopping.")
            break

        print(f"  Estimated DOFs after refinement: {dof_est.estimated_dofs_global}")

    return uh, diag


if MPI.COMM_WORLD.rank == 0:
    print("Running conceptual adaptive loop example...")

uh_final, diag_final = adaptive_poisson_solve(MPI.COMM_WORLD, max_iterations=2)

print(f"\nFinal solution:")
print(diag_final.summary())
# -

# ## Summary
#
# The `dolfinx.adaptivity` module provides:
#
# 1. **Error Indicators**: `compute_zz_gradient_error()`, `compute_residual_error()`,
#    `compute_error_indicator()` (problem-specific)
#
# 2. **Mesh Quality**: `compute_mesh_quality()` - aspect ratio, skewness, angles, Jacobian
#
# 3. **Refinement Selection**: `select_refinement_cells()` with strategies:
#    - `error_fraction`: error > max_error * fraction
#    - `cell_fraction`: top fraction by error
#    - `combined`: high error + poor quality cells
#
# 4. **DOF Estimation**: `estimate_dof_growth()` - estimates DOF growth
#
# 5. **Main Entry Point**: `compute_diagnostics()` - computes everything at once
#
# 6. **Parallel Utilities**: `aggregate_global_statistics()`, `gather_global_refinement_suggestions()`
#
# All functionality maintains full compatibility with existing DOLFINx APIs
# and works in MPI parallel environments.

print("\n" + "=" * 60)
print("Adaptive diagnostics demo complete!")
print("=" * 60)
