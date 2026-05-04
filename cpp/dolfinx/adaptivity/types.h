// Copyright (C) 2025 DOLFINx Project
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include <cstdint>

namespace dolfinx::adaptivity
{

/// @brief Error estimate type enumeration
enum class ErrorEstimateType : std::int8_t
{
  unknown = 0,
  /// Zienkiewicz-Zhu gradient recovery based error estimator
  zienkiewicz_zhu = 1,
  /// Residual-based error estimator (interior + boundary residuals)
  residual = 2,
  /// Recovery-based estimator using patch recovery
  patch_recovery = 3,
  /// Hierarchical basis error estimator
  hierarchical = 4,
  /// Goal-oriented error estimator
  goal_oriented = 5
};

/// @brief Mesh quality metric type
enum class MeshQualityMetric : std::int8_t
{
  unknown = 0,
  /// Aspect ratio (longest edge / shortest edge)
  aspect_ratio = 1,
  /// Skewness (deviation from equilateral/equiangular)
  skewness = 2,
  /// Cell volume / circumradius ratio
  radius_ratio = 3,
  /// Minimum angle
  min_angle = 4,
  /// Maximum angle
  max_angle = 5,
  /// Jacobian determinant at quadrature points
  jacobian = 6,
  /// Orthogonality quality
  orthogonality = 7,
  /// Warpage (for 3D cells)
  warpage = 8
};

/// @brief Refinement strategy for suggested cells
enum class RefinementStrategy : std::int8_t
{
  /// Refine cells where error exceeds threshold
  error_threshold = 0,
  /// Refine cells where error > max_error * fraction
  error_fraction = 1,
  /// Refine fixed number of worst cells
  fixed_number = 2,
  /// Refine fraction of total cells
  cell_fraction = 3,
  /// Combine error and mesh quality
  combined = 4
};

/// @brief Problem type for specialized error estimation
enum class ProblemType : std::int8_t
{
  generic = 0,
  /// Poisson equation (scalar elliptic)
  poisson = 1,
  /// Linear elasticity
  linear_elasticity = 2,
  /// Stokes flow (incompressible, steady)
  stokes = 3,
  /// Navier-Stokes flow (incompressible, unsteady)
  navier_stokes = 4,
  /// Helmholtz equation (time-harmonic wave)
  helmholtz = 5,
  /// Maxwell equations (electromagnetics)
  maxwell = 6,
  /// Hyperelasticity
  hyperelasticity = 7,
  /// Advection-diffusion equation
  advection_diffusion = 8
};

/// @brief Status of boundary condition residual check
enum class BCResidualStatus : std::int8_t
{
  /// No issues detected
  ok = 0,
  /// Warning level issue detected
  warning = 1,
  /// Error level issue detected
  error = 2,
  /// Severe violation detected
  violation = 3
};

/// @brief Structure to hold error estimate statistics
template <std::floating_point T>
struct ErrorStatistics
{
  /// Global L2 error norm
  T error_norm_L2;

  /// Global H1 (energy) error norm
  T error_norm_H1;

  /// Maximum cell error
  T max_cell_error;

  /// Minimum cell error
  T min_cell_error;

  /// Mean cell error
  T mean_cell_error;

  /// Standard deviation of cell errors
  T std_cell_error;

  /// Effectivity index (estimated error / exact error, if known)
  T effectivity_index;

  /// Number of cells with error above tolerance
  std::int64_t num_cells_above_tol;

  /// Total number of cells considered
  std::int64_t total_num_cells;
};

/// @brief Structure to hold estimated degrees of freedom growth
template <std::floating_point T>
struct DOFGrowthEstimate
{
  /// Current number of owned DOFs
  std::int64_t current_dofs_local;

  /// Current total global DOFs
  std::int64_t current_dofs_global;

  /// Estimated owned DOFs after refinement
  std::int64_t estimated_dofs_local;

  /// Estimated global DOFs after refinement
  std::int64_t estimated_dofs_global;

  /// Estimated refinement factor (new DOFs / old DOFs)
  T refinement_factor;

  /// Fraction of cells being refined
  T fraction_refined;

  /// Refinement strategy used
  RefinementStrategy strategy;

  /// Estimated memory increase in bytes
  std::int64_t estimated_memory_increase;

  /// Estimated solution time increase factor
  T estimated_time_factor;
};

} // namespace dolfinx::adaptivity
