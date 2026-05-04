// Copyright (C) 2025 DOLFINx Project
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include "indicators.h"
#include "types.h"
#include <algorithm>
#include <dolfinx/common/MPI.h>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

namespace dolfinx::mesh
{
template <std::floating_point T>
class Mesh;
}

namespace dolfinx::fem
{
template <dolfinx::scalar T, std::floating_point U>
class Function;
template <std::floating_point T>
class FunctionSpace;
}

namespace dolfinx::adaptivity
{

/// @brief Refinement suggestion for cells
///
/// Contains information about which cells to refine and why.
///
/// @tparam T Floating point type
template <std::floating_point T>
class RefinementSuggestion
{
public:
  /// @brief Create refinement suggestion
  RefinementSuggestion() = default;

  /// @brief Add a cell to refine
  /// @param[in] cell_idx Local cell index
  /// @param[in] reason Reason for refinement
  /// @param[in] priority Priority (higher = more urgent)
  void add_cell(std::int32_t cell_idx, const std::string& reason = "error",
                T priority = T(1))
  {
    _cells.push_back(cell_idx);
    _reasons.push_back(reason);
    _priorities.push_back(priority);
  }

  /// @brief Get suggested cell indices to refine
  /// @return Span of cell indices
  std::span<const std::int32_t> cells() const { return _cells; }

  /// @brief Get reasons for each suggested refinement
  /// @return Span of reason strings
  std::span<const std::string> reasons() const { return _reasons; }

  /// @brief Get priorities for each suggested refinement
  /// @return Span of priority values
  std::span<const T> priorities() const { return _priorities; }

  /// @brief Number of cells suggested for refinement
  std::size_t size() const { return _cells.size(); }

  /// @brief Check if any cells are suggested
  bool empty() const { return _cells.empty(); }

  /// @brief Get cells by priority (highest first)
  /// @return Vector of (cell_idx, reason, priority), sorted by priority descending
  std::vector<std::tuple<std::int32_t, std::string, T>>
  sorted_by_priority() const
  {
    std::vector<std::tuple<std::int32_t, std::string, T>> result;
    result.reserve(_cells.size());
    for (std::size_t i = 0; i < _cells.size(); ++i)
    {
      result.emplace_back(_cells[i], _reasons[i], _priorities[i]);
    }
    std::ranges::sort(result,
                       [](auto& a, auto& b) { return std::get<2>(a) > std::get<2>(b); });
    return result;
  }

  /// @brief Set refinement strategy used
  void set_strategy(RefinementStrategy strategy) { _strategy = strategy; }

  /// @brief Get refinement strategy
  RefinementStrategy strategy() const { return _strategy; }

private:
  std::vector<std::int32_t> _cells;
  std::vector<std::string> _reasons;
  std::vector<T> _priorities;
  RefinementStrategy _strategy = RefinementStrategy::error_threshold;
};

/// @brief Complete adaptive diagnostics result
///
/// Aggregates all error estimates, mesh quality metrics, boundary condition
/// residuals, refinement suggestions, and DOF growth estimates.
///
/// @tparam T Floating point type
template <std::floating_point T>
class AdaptiveDiagnostics
{
public:
  /// @brief Create adaptive diagnostics result
  /// @param[in] comm MPI communicator
  explicit AdaptiveDiagnostics(MPI_Comm comm) : _comm(comm) {}

  /// @brief MPI communicator
  MPI_Comm comm() const { return _comm.comm(); }

  /// @brief Set cell error indicators
  void set_error_indicators(std::optional<CellErrorIndicators<T>> indicators)
  {
    _error_indicators = std::move(indicators);
  }

  /// @brief Get cell error indicators (may be null)
  std::optional<CellErrorIndicators<T>>& error_indicators()
  {
    return _error_indicators;
  }

  /// @brief Get cell error indicators (const, may be null)
  const std::optional<CellErrorIndicators<T>>& error_indicators() const
  {
    return _error_indicators;
  }

  /// @brief Set mesh quality metrics
  void set_mesh_quality(std::optional<MeshQualityMetrics<T>> quality)
  {
    _mesh_quality = std::move(quality);
  }

  /// @brief Get mesh quality metrics
  std::optional<MeshQualityMetrics<T>>& mesh_quality() { return _mesh_quality; }

  /// @brief Get mesh quality metrics (const)
  const std::optional<MeshQualityMetrics<T>>& mesh_quality() const
  {
    return _mesh_quality;
  }

  /// @brief Set boundary condition residual
  void
  set_boundary_residual(std::optional<BoundaryConditionResidual<T>> residual)
  {
    _boundary_residual = std::move(residual);
  }

  /// @brief Get boundary condition residual
  std::optional<BoundaryConditionResidual<T>>& boundary_residual()
  {
    return _boundary_residual;
  }

  /// @brief Get boundary condition residual (const)
  const std::optional<BoundaryConditionResidual<T>>& boundary_residual() const
  {
    return _boundary_residual;
  }

  /// @brief Set refinement suggestion
  void set_refinement_suggestion(RefinementSuggestion<T> suggestion)
  {
    _refinement_suggestion = std::move(suggestion);
  }

  /// @brief Get refinement suggestion
  RefinementSuggestion<T>& refinement_suggestion()
  {
    return _refinement_suggestion;
  }

  /// @brief Get refinement suggestion (const)
  const RefinementSuggestion<T>& refinement_suggestion() const
  {
    return _refinement_suggestion;
  }

  /// @brief Set DOF growth estimate
  void set_dof_growth_estimate(DOFGrowthEstimate<T> estimate)
  {
    _dof_growth = estimate;
  }

  /// @brief Get DOF growth estimate
  DOFGrowthEstimate<T>& dof_growth_estimate() { return _dof_growth; }

  /// @brief Get DOF growth estimate (const)
  const DOFGrowthEstimate<T>& dof_growth_estimate() const { return _dof_growth; }

  /// @brief Set error statistics
  void set_error_statistics(ErrorStatistics<T> stats) { _error_stats = stats; }

  /// @brief Get error statistics
  ErrorStatistics<T>& error_statistics() { return _error_stats; }

  /// @brief Get error statistics (const)
  const ErrorStatistics<T>& error_statistics() const { return _error_stats; }

  /// @brief Set problem type
  void set_problem_type(ProblemType type) { _problem_type = type; }

  /// @brief Get problem type
  ProblemType problem_type() const { return _problem_type; }

  /// @brief Generate summary string of diagnostics
  /// @return Human-readable summary
  std::string summary() const
  {
    std::ostringstream oss;
    oss << "=== Adaptive Diagnostics Summary ===\n";

    if (_error_indicators)
    {
      auto stats = _error_indicators->compute_statistics();
      oss << "Error Indicators:\n";
      oss << "  - Min error: " << stats.min_cell_error << "\n";
      oss << "  - Max error: " << stats.max_cell_error << "\n";
      oss << "  - Mean error: " << stats.mean_cell_error << "\n";
      oss << "  - Std dev: " << stats.std_cell_error << "\n";
      oss << "  - Total cells: " << stats.total_num_cells << "\n";
    }
    else
    {
      oss << "Error Indicators: Not computed\n";
    }

    if (_mesh_quality)
    {
      auto bad = _mesh_quality->poor_quality_cells();
      oss << "Mesh Quality:\n";
      oss << "  - Poor quality cells: " << bad.size() << "\n";
    }
    else
    {
      oss << "Mesh Quality: Not computed\n";
    }

    if (_boundary_residual)
    {
      oss << "Boundary Condition Residuals:\n";
      oss << "  - Max residual: " << _boundary_residual->max_residual() << "\n";
      if (_boundary_residual->has_issues())
        oss << "  - Status: Issues detected!\n";
      else
        oss << "  - Status: OK\n";
    }
    else
    {
      oss << "Boundary Condition Residuals: Not checked\n";
    }

    oss << "Refinement Suggestion:\n";
    oss << "  - Cells to refine: " << _refinement_suggestion.size() << "\n";

    oss << "DOF Growth Estimate:\n";
    oss << "  - Current DOFs (local): " << _dof_growth.current_dofs_local << "\n";
    oss << "  - Current DOFs (global): " << _dof_growth.current_dofs_global
        << "\n";
    oss << "  - Estimated DOFs (local): " << _dof_growth.estimated_dofs_local
        << "\n";
    oss << "  - Estimated DOFs (global): " << _dof_growth.estimated_dofs_global
        << "\n";
    oss << "  - Refinement factor: " << _dof_growth.refinement_factor << "\n";

    return oss.str();
  }

private:
  dolfinx::MPI::Comm _comm;
  std::optional<CellErrorIndicators<T>> _error_indicators;
  std::optional<MeshQualityMetrics<T>> _mesh_quality;
  std::optional<BoundaryConditionResidual<T>> _boundary_residual;
  RefinementSuggestion<T> _refinement_suggestion;
  DOFGrowthEstimate<T> _dof_growth = {};
  ErrorStatistics<T> _error_stats = {};
  ProblemType _problem_type = ProblemType::generic;
};

} // namespace dolfinx::adaptivity
