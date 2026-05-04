// Copyright (C) 2025 DOLFINx Project
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include "indicators.h"
#include "mesh_quality.h"
#include "types.h"
#include <dolfinx/common/MPI.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <ranges>
#include <span>
#include <vector>

namespace dolfinx::adaptivity
{

template <std::floating_point T>
ErrorStatistics<T>
aggregate_error_statistics(const ErrorStatistics<T>& local_stats, MPI_Comm comm)
{
  ErrorStatistics<T> global{};

  T local_L2_sq = local_stats.error_norm_L2 * local_stats.error_norm_L2;
  MPI_Allreduce(&local_L2_sq, &global.error_norm_L2, 1,
                dolfinx::MPI::mpi_t<T>(), MPI_SUM, comm);
  global.error_norm_L2 = std::sqrt(global.error_norm_L2);

  T local_H1_sq = local_stats.error_norm_H1 * local_stats.error_norm_H1;
  MPI_Allreduce(&local_H1_sq, &global.error_norm_H1, 1,
                dolfinx::MPI::mpi_t<T>(), MPI_SUM, comm);
  global.error_norm_H1 = std::sqrt(global.error_norm_H1);

  T local_max = local_stats.max_cell_error;
  MPI_Allreduce(&local_max, &global.max_cell_error, 1,
                dolfinx::MPI::mpi_t<T>(), MPI_MAX, comm);

  T local_min = local_stats.min_cell_error;
  MPI_Allreduce(&local_min, &global.min_cell_error, 1,
                dolfinx::MPI::mpi_t<T>(), MPI_MIN, comm);

  std::int64_t local_num_cells = local_stats.total_num_cells;
  T local_error_sum = local_stats.mean_cell_error * static_cast<T>(local_stats.num_cells_above_tol);

  T global_sum;
  MPI_Allreduce(&local_error_sum, &global_sum, 1,
                dolfinx::MPI::mpi_t<T>(), MPI_SUM, comm);

  std::int64_t local_above = local_stats.num_cells_above_tol;
  MPI_Allreduce(&local_above, &global.num_cells_above_tol, 1,
                dolfinx::MPI::mpi_t<std::int64_t>(), MPI_SUM, comm);

  MPI_Allreduce(&local_num_cells, &global.total_num_cells, 1,
                dolfinx::MPI::mpi_t<std::int64_t>(), MPI_SUM, comm);

  if (global.total_num_cells > 0)
  {
    global.mean_cell_error = global_sum / static_cast<T>(global.total_num_cells);
  }
  else
  {
    global.mean_cell_error = T(0);
  }

  T local_variance = local_stats.std_cell_error * local_stats.std_cell_error;
  T local_sum_sq
      = local_variance * static_cast<T>(local_stats.total_num_cells)
        + local_stats.mean_cell_error * local_stats.mean_cell_error
              * static_cast<T>(local_stats.total_num_cells);

  T global_sum_sq;
  MPI_Allreduce(&local_sum_sq, &global_sum_sq, 1,
                dolfinx::MPI::mpi_t<T>(), MPI_SUM, comm);

  if (global.total_num_cells > 1)
  {
    T global_mean_sq = global.mean_cell_error * global.mean_cell_error;
    global.std_cell_error = std::sqrt(
        (global_sum_sq / static_cast<T>(global.total_num_cells) - global_mean_sq)
        * static_cast<T>(global.total_num_cells)
        / static_cast<T>(global.total_num_cells - 1));
  }
  else
  {
    global.std_cell_error = T(0);
  }

  if (local_stats.effectivity_index > 0)
  {
    T local_eff = local_stats.effectivity_index;
    T global_eff_sum;
    MPI_Allreduce(&local_eff, &global_eff_sum, 1,
                  dolfinx::MPI::mpi_t<T>(), MPI_SUM, comm);
    int size;
    MPI_Comm_size(comm, &size);
    global.effectivity_index = global_eff_sum / static_cast<T>(size);
  }
  else
  {
    global.effectivity_index = T(1);
  }

  return global;
}

template <std::floating_point T>
std::vector<std::tuple<int, std::int32_t, T>>
global_top_error_cells(const CellErrorIndicators<T>& indicators, std::int32_t N,
                        MPI_Comm comm)
{
  int rank;
  MPI_Comm_rank(comm, &rank);

  auto local_top = indicators.top_n(N);

  std::vector<T> local_errors(N, T(-1));
  std::vector<std::int32_t> local_indices(N, -1);

  for (std::size_t i = 0; i < local_top.size() && i < static_cast<std::size_t>(N);
       ++i)
  {
    local_errors[i] = local_top[i].second;
    local_indices[i] = local_top[i].first;
  }

  int size;
  MPI_Comm_size(comm, &size);

  std::vector<T> all_errors(size * N);
  std::vector<std::int32_t> all_indices(size * N);
  std::vector<int> all_ranks(size * N);

  MPI_Allgather(local_errors.data(), N, dolfinx::MPI::mpi_t<T>(),
                all_errors.data(), N, dolfinx::MPI::mpi_t<T>(), comm);

  MPI_Allgather(local_indices.data(), N, dolfinx::MPI::mpi_t<std::int32_t>(),
                all_indices.data(), N, dolfinx::MPI::mpi_t<std::int32_t>(), comm);

  for (int r = 0; r < size; ++r)
  {
    for (std::int32_t i = 0; i < N; ++i)
    {
      all_ranks[r * N + i] = r;
    }
  }

  std::vector<std::size_t> sort_indices(size * N);
  std::iota(sort_indices.begin(), sort_indices.end(), 0);
  std::ranges::sort(sort_indices,
                     [&](std::size_t a, std::size_t b)
                     { return all_errors[a] > all_errors[b]; });

  std::vector<std::tuple<int, std::int32_t, T>> result;
  for (std::int32_t i = 0; i < N && i < static_cast<std::int32_t>(sort_indices.size());
       ++i)
  {
    std::size_t idx = sort_indices[i];
    if (all_errors[idx] > T(-1))
    {
      result.emplace_back(all_ranks[idx], all_indices[idx], all_errors[idx]);
    }
  }

  return result;
}

template <std::floating_point T>
std::tuple<T, T, T, T, std::int64_t, std::int64_t>
aggregate_mesh_quality_stats(T local_mean_ar, T local_max_ar, T local_mean_skew,
                              T local_max_skew, std::int64_t local_num_bad,
                              std::int64_t local_num_cells, MPI_Comm comm)
{
  T local_weighted_ar = local_mean_ar * static_cast<T>(local_num_cells);
  T local_weighted_skew = local_mean_skew * static_cast<T>(local_num_cells);

  T global_weighted_ar;
  MPI_Allreduce(&local_weighted_ar, &global_weighted_ar, 1,
                dolfinx::MPI::mpi_t<T>(), MPI_SUM, comm);

  T global_weighted_skew;
  MPI_Allreduce(&local_weighted_skew, &global_weighted_skew, 1,
                dolfinx::MPI::mpi_t<T>(), MPI_SUM, comm);

  T global_max_ar;
  MPI_Allreduce(&local_max_ar, &global_max_ar, 1,
                dolfinx::MPI::mpi_t<T>(), MPI_MAX, comm);

  T global_max_skew;
  MPI_Allreduce(&local_max_skew, &global_max_skew, 1,
                dolfinx::MPI::mpi_t<T>(), MPI_MAX, comm);

  std::int64_t global_num_bad;
  MPI_Allreduce(&local_num_bad, &global_num_bad, 1,
                dolfinx::MPI::mpi_t<std::int64_t>(), MPI_SUM, comm);

  std::int64_t global_num_cells;
  MPI_Allreduce(&local_num_cells, &global_num_cells, 1,
                dolfinx::MPI::mpi_t<std::int64_t>(), MPI_SUM, comm);

  T global_mean_ar = global_num_cells > 0
                         ? global_weighted_ar / static_cast<T>(global_num_cells)
                         : T(1);
  T global_mean_skew = global_num_cells > 0
                            ? global_weighted_skew / static_cast<T>(global_num_cells)
                            : T(0);

  return {global_mean_ar, global_max_ar, global_mean_skew,
          global_max_skew, global_num_bad, global_num_cells};
}

template <std::floating_point T>
std::vector<std::tuple<int, std::int32_t, std::string, T>>
gather_refinement_suggestions(const RefinementSuggestion<T>& local_suggestion,
                               MPI_Comm comm)
{
  int rank;
  MPI_Comm_rank(comm, &rank);
  int size;
  MPI_Comm_size(comm, &size);

  std::int32_t local_count
      = static_cast<std::int32_t>(local_suggestion.cells().size());

  std::vector<std::int32_t> all_counts(size);
  MPI_Allgather(&local_count, 1, dolfinx::MPI::mpi_t<std::int32_t>(),
                all_counts.data(), 1, dolfinx::MPI::mpi_t<std::int32_t>(), comm);

  std::vector<std::int32_t> displs(size + 1, 0);
  for (int i = 0; i < size; ++i)
  {
    displs[i + 1] = displs[i] + all_counts[i];
  }

  std::int32_t total_count = displs[size];

  std::vector<std::int32_t> all_cells(total_count);
  std::vector<T> all_priorities(total_count);

  std::vector<std::int32_t> local_cells(local_count);
  std::vector<T> local_priorities(local_count);

  for (std::int32_t i = 0; i < local_count; ++i)
  {
    local_cells[i] = local_suggestion.cells()[i];
    local_priorities[i] = local_suggestion.priorities()[i];
  }

  MPI_Allgatherv(local_cells.data(), local_count,
                 dolfinx::MPI::mpi_t<std::int32_t>(), all_cells.data(),
                 all_counts.data(), displs.data(),
                 dolfinx::MPI::mpi_t<std::int32_t>(), comm);

  MPI_Allgatherv(local_priorities.data(), local_count, dolfinx::MPI::mpi_t<T>(),
                 all_priorities.data(), all_counts.data(), displs.data(),
                 dolfinx::MPI::mpi_t<T>(), comm);

  std::vector<std::tuple<int, std::int32_t, std::string, T>> result;
  for (int r = 0; r < size; ++r)
  {
    for (std::int32_t i = 0; i < all_counts[r]; ++i)
    {
      std::int32_t idx = displs[r] + i;
      result.emplace_back(r, all_cells[idx], "refine", all_priorities[idx]);
    }
  }

  return result;
}

template <std::floating_point T>
bool check_parallel_boundary_issues(const CellErrorIndicators<T>& indicators,
                                      std::span<const std::int32_t> ghost_cells,
                                      T threshold_fraction)
{
  auto stats = indicators.compute_statistics();
  T threshold = stats.max_cell_error * threshold_fraction;

  const auto& owned = indicators.indicators_owned();
  std::size_t owned_size = owned.size();

  for (std::int32_t ghost_idx : ghost_cells)
  {
    if (ghost_idx >= static_cast<std::int32_t>(owned_size))
    {
      std::size_t ghost_local = ghost_idx - static_cast<std::int32_t>(owned_size);
      const auto& all = indicators.indicators();
      if (owned_size + ghost_local < all.size()
          && all[owned_size + ghost_local] > threshold)
      {
        return true;
      }
    }
  }

  return false;
}

} // namespace dolfinx::adaptivity
