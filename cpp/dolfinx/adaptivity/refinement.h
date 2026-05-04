// Copyright (C) 2025 DOLFINx Project
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include "diagnostics.h"
#include "indicators.h"
#include "mesh_quality.h"
#include "types.h"
#include <dolfinx/common/IndexMap.h>
#include <dolfinx/fem/FunctionSpace.h>
#include <dolfinx/mesh/Mesh.h>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <span>
#include <vector>

namespace dolfinx::adaptivity
{

/// @brief Estimate DOF growth after refinement
///
/// @tparam T Floating point type
/// @param[in] V The function space
/// @param[in] cells_to_refine Indices of cells to refine
/// @param[in] strategy Refinement strategy
/// @return DOFGrowthEstimate structure
template <std::floating_point T>
DOFGrowthEstimate<T>
estimate_dof_growth(const fem::FunctionSpace<T>& V,
                     std::span<const std::int32_t> cells_to_refine,
                     RefinementStrategy strategy = RefinementStrategy::error_threshold)
{
  using value_type = T;

  auto mesh = V.mesh();
  auto dofmap = V.dofmap();

  const int tdim = mesh->topology()->dim();
  auto cell_map = mesh->topology()->index_map(tdim);

  std::int64_t current_dofs_local = dofmap->index_map->size_local();
  std::int64_t current_dofs_global = dofmap->index_map->size_global();

  value_type refinement_factor;
  if (tdim == 2)
  {
    refinement_factor = value_type(4);
  }
  else if (tdim == 3)
  {
    refinement_factor = value_type(8);
  }
  else
  {
    refinement_factor = value_type(2);
  }

  std::int64_t num_cells = cell_map->size_local();
  value_type fraction_refined
      = cells_to_refine.empty()
            ? value_type(0)
            : static_cast<value_type>(cells_to_refine.size())
                  / static_cast<value_type>(num_cells);

  value_type dof_multiplier
      = value_type(1) + fraction_refined * (refinement_factor - value_type(1));

  std::int64_t estimated_dofs_local
      = static_cast<std::int64_t>(current_dofs_local * dof_multiplier);

  MPI_Comm comm = mesh->comm();
  std::int64_t estimated_dofs_global;
  MPI_Allreduce(&estimated_dofs_local, &estimated_dofs_global, 1,
                dolfinx::MPI::mpi_t<std::int64_t>(), MPI_SUM, comm);

  std::int64_t estimated_memory_increase
      = (estimated_dofs_local - current_dofs_local) * sizeof(T);
  T estimated_time_factor
      = static_cast<T>(estimated_dofs_global) / static_cast<T>(current_dofs_global);

  return {.current_dofs_local = current_dofs_local,
          .current_dofs_global = current_dofs_global,
          .estimated_dofs_local = estimated_dofs_local,
          .estimated_dofs_global = estimated_dofs_global,
          .refinement_factor = refinement_factor,
          .fraction_refined = fraction_refined,
          .strategy = strategy,
          .estimated_memory_increase = estimated_memory_increase,
          .estimated_time_factor = estimated_time_factor};
}

/// @brief Select cells to refine based on error indicator threshold
///
/// Uses η_K > η_max * fraction to select cells.
///
/// @tparam T Floating point type
/// @param[in] indicators Cell error indicators
/// @param[in] fraction Fraction of max error as threshold (0-1)
/// @return RefinementSuggestion
template <std::floating_point T>
RefinementSuggestion<T>
select_by_error_fraction(const CellErrorIndicators<T>& indicators,
                          T fraction = T(0.5))
{
  RefinementSuggestion<T> suggestion;
  suggestion.set_strategy(RefinementStrategy::error_fraction);

  auto stats = indicators.compute_statistics();
  T threshold = stats.max_cell_error * fraction;

  auto cells = indicators.cells_above(threshold);
  for (auto c : cells)
  {
    T error_ratio = indicators[c] / stats.max_cell_error;
    suggestion.add_cell(c, "high_error", error_ratio);
  }

  return suggestion;
}

/// @brief Select top N cells with highest error to refine
///
/// @tparam T Floating point type
/// @param[in] indicators Cell error indicators
/// @param[in] N Number of cells to select
/// @return RefinementSuggestion
template <std::floating_point T>
RefinementSuggestion<T>
select_top_n(const CellErrorIndicators<T>& indicators, std::int32_t N)
{
  RefinementSuggestion<T> suggestion;
  suggestion.set_strategy(RefinementStrategy::error_threshold);

  auto top = indicators.top_n(N);
  for (auto& [c, err] : top)
  {
    suggestion.add_cell(c, "top_error", err);
  }

  return suggestion;
}

/// @brief Select a fixed fraction of cells with highest error
///
/// @tparam T Floating point type
/// @param[in] indicators Cell error indicators
/// @param[in] fraction Fraction of cells to refine (0-1)
/// @return RefinementSuggestion
template <std::floating_point T>
RefinementSuggestion<T>
select_cell_fraction(const CellErrorIndicators<T>& indicators,
                      T fraction = T(0.3))
{
  RefinementSuggestion<T> suggestion;
  suggestion.set_strategy(RefinementStrategy::error_threshold);

  auto owned = indicators.indicators_owned();
  std::int32_t N
      = static_cast<std::int32_t>(owned.size() * std::clamp(fraction, T(0), T(1)));

  if (N > 0)
  {
    auto top = indicators.top_n(N);
    for (auto& [c, err] : top)
    {
      suggestion.add_cell(c, "cell_fraction", err);
    }
  }

  return suggestion;
}

/// @brief Select cells for refinement combining error and mesh quality
///
/// Marks cells with high error AND low quality cells.
///
/// @tparam T Floating point type
/// @param[in] indicators Cell error indicators
/// @param[in] quality Mesh quality metrics
/// @param[in] error_fraction Error threshold fraction
/// @return RefinementSuggestion
template <std::floating_point T>
RefinementSuggestion<T>
select_combined(const CellErrorIndicators<T>& indicators,
                const MeshQualityMetrics<T>& quality,
                T error_fraction = T(0.5))
{
  RefinementSuggestion<T> suggestion;
  suggestion.set_strategy(RefinementStrategy::combined);

  auto error_selection = select_by_error_fraction(indicators, error_fraction);
  auto poor_quality = quality.poor_quality_cells();

  std::set<std::int32_t> all_cells;

  for (std::size_t i = 0; i < error_selection.cells().size(); ++i)
  {
    all_cells.insert(error_selection.cells()[i]);
  }
  for (auto& [c, reason] : poor_quality)
  {
    all_cells.insert(c);
  }

  for (std::int32_t c : all_cells)
  {
    bool is_error = (indicators.indicators_owned().size() > c
                     && indicators[c] > indicators.compute_statistics().max_cell_error
                                              * error_fraction);
    bool is_quality = false;
    for (auto& [qc, r] : poor_quality)
    {
      if (qc == c)
      {
        is_quality = true;
        break;
      }
    }

    std::string reason;
    if (is_error && is_quality)
      reason = "error_and_quality";
    else if (is_error)
      reason = "high_error";
    else
      reason = "poor_quality";

    T priority = indicators.indicators_owned().size() > c ? indicators[c] : T(1);
    suggestion.add_cell(c, reason, priority);
  }

  return suggestion;
}

/// @brief Generate complete adaptive diagnostic report
///
/// This is the main entry point for post-solve diagnostics.
///
/// @tparam T Scalar type of solution
/// @tparam U Geometry type
/// @param[in] u Solution function
/// @param[in] problem_type Type of PDE problem
/// @param[in] refinement_strategy Strategy for selecting refinement cells
/// @param[in] error_fraction Fraction of max error for threshold
/// @return AdaptiveDiagnostics containing all computed metrics
template <dolfinx::scalar T, std::floating_point U = dolfinx::scalar_value_t<T>>
AdaptiveDiagnostics<U>
compute_adaptive_diagnostics(const fem::Function<T, U>& u,
                              ProblemType problem_type = ProblemType::generic,
                              RefinementStrategy refinement_strategy
                              = RefinementStrategy::error_threshold,
                              U error_fraction = U(0.5))
{
  auto V = u.function_space();
  auto mesh = V->mesh();
  MPI_Comm comm = mesh->comm();

  AdaptiveDiagnostics<U> diagnostics(comm);
  diagnostics.set_problem_type(problem_type);

  auto indicators = compute_error_indicator(u, problem_type);
  diagnostics.set_error_indicators(std::move(indicators));

  if (diagnostics.error_indicators())
  {
    auto stats = diagnostics.error_indicators()->compute_statistics();
    diagnostics.set_error_statistics(stats);
  }

  auto quality = compute_mesh_quality(*mesh);
  diagnostics.set_mesh_quality(std::move(quality));

  RefinementSuggestion<U> suggestion;
  if (diagnostics.error_indicators())
  {
    switch (refinement_strategy)
    {
    case RefinementStrategy::error_fraction:
      suggestion = select_by_error_fraction(*diagnostics.error_indicators(),
                                              error_fraction);
      break;

    case RefinementStrategy::combined:
      if (diagnostics.mesh_quality())
      {
        suggestion = select_combined(*diagnostics.error_indicators(),
                                      *diagnostics.mesh_quality(), error_fraction);
      }
      else
      {
        suggestion = select_by_error_fraction(*diagnostics.error_indicators(),
                                                error_fraction);
      }
      break;

    case RefinementStrategy::error_threshold:
    default:
      suggestion = select_by_error_fraction(*diagnostics.error_indicators(),
                                              error_fraction);
      break;
    }
  }

  diagnostics.set_refinement_suggestion(std::move(suggestion));

  auto dof_estimate = estimate_dof_growth(
      *V, diagnostics.refinement_suggestion().cells(), refinement_strategy);
  diagnostics.set_dof_growth_estimate(dof_estimate);

  return diagnostics;
}

} // namespace dolfinx::adaptivity
