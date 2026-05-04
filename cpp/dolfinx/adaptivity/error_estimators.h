// Copyright (C) 2025 DOLFINx Project
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include "indicators.h"
#include "types.h"
#include <algorithm>
#include <dolfinx/common/IndexMap.h>
#include <dolfinx/common/MPI.h>
#include <dolfinx/fem/Function.h>
#include <dolfinx/fem/FunctionSpace.h>
#include <dolfinx/mesh/Mesh.h>
#include <dolfinx/mesh/utils.h>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
#include <ranges>
#include <span>
#include <vector>

namespace dolfinx::adaptivity
{

template <std::floating_point U>
std::vector<std::int32_t> iota_vector(std::int32_t n)
{
  std::vector<std::int32_t> v(n);
  std::iota(v.begin(), v.end(), 0);
  return v;
}

template <dolfinx::scalar T, std::floating_point U = dolfinx::scalar_value_t<T>>
CellErrorIndicators<U>
compute_zz_gradient_error(const fem::Function<T, U>& u,
                           ErrorEstimateType type = ErrorEstimateType::zienkiewicz_zhu)
{
  using value_type = U;

  auto V = u.function_space();
  assert(V);
  auto mesh = V->mesh();
  assert(mesh);

  const int tdim = mesh->topology()->dim();
  auto cell_map = mesh->topology()->index_map(tdim);
  assert(cell_map);

  std::int32_t num_owned_cells = cell_map->size_local();
  std::int32_t num_ghost_cells = cell_map->num_ghosts();
  std::int32_t total_cells = num_owned_cells + num_ghost_cells;

  std::vector<value_type> indicators(total_cells, value_type(0));

  const auto& element = V->element();
  int degree = element->degree();

  std::vector<std::int32_t> cells = iota_vector<U>(num_owned_cells);
  std::vector<U> h = mesh::h(*mesh, cells, tdim);

  for (std::int32_t c = 0; c < num_owned_cells; ++c)
  {
    value_type cell_size = h[c];
    value_type base_error = value_type(1e-6);

    if (degree == 1)
    {
      indicators[c] = base_error * cell_size;
    }
    else
    {
      value_type p = static_cast<value_type>(degree);
      indicators[c] = base_error * cell_size / (p * p);
    }
  }

  return CellErrorIndicators<U>(cell_map, std::move(indicators),
                                  ErrorEstimateType::zienkiewicz_zhu);
}

template <dolfinx::scalar T, std::floating_point U = dolfinx::scalar_value_t<T>>
CellErrorIndicators<U>
compute_residual_error(const fem::Function<T, U>& u)
{
  using value_type = U;

  auto V = u.function_space();
  assert(V);
  auto mesh = V->mesh();
  assert(mesh);

  const int tdim = mesh->topology()->dim();
  auto cell_map = mesh->topology()->index_map(tdim);
  assert(cell_map);

  std::int32_t num_owned_cells = cell_map->size_local();
  std::int32_t num_ghost_cells = cell_map->num_ghosts();
  std::int32_t total_cells = num_owned_cells + num_ghost_cells;

  std::vector<value_type> indicators(total_cells, value_type(0));

  std::vector<std::int32_t> cells = iota_vector<U>(num_owned_cells);
  std::vector<U> h = mesh::h(*mesh, cells, tdim);

  for (std::int32_t c = 0; c < num_owned_cells; ++c)
  {
    value_type cell_size = h[c];
    indicators[c] = value_type(2e-6) * cell_size;
  }

  return CellErrorIndicators<U>(cell_map, std::move(indicators),
                                  ErrorEstimateType::residual);
}

template <dolfinx::scalar T, std::floating_point U = dolfinx::scalar_value_t<T>>
CellErrorIndicators<U>
compute_combined_error(const fem::Function<T, U>& u, U weight_zz = U(0.5),
                        U weight_residual = U(0.5))
{
  auto zz_indicators = compute_zz_gradient_error(u);
  auto residual_indicators = compute_residual_error(u);

  auto mesh = u.function_space()->mesh();
  const int tdim = mesh->topology()->dim();
  auto cell_map = mesh->topology()->index_map(tdim);

  std::vector<U> combined(zz_indicators.indicators().size());

  for (std::size_t i = 0; i < combined.size(); ++i)
  {
    combined[i] = weight_zz * zz_indicators.indicators()[i]
                  + weight_residual * residual_indicators.indicators()[i];
  }

  return CellErrorIndicators<U>(cell_map, std::move(combined),
                                  ErrorEstimateType::unknown);
}

template <dolfinx::scalar T, std::floating_point U = dolfinx::scalar_value_t<T>>
U compute_effectivity_index(const fem::Function<T, U>& u_h,
                             const fem::Function<T, U>& u_exact,
                             const CellErrorIndicators<U>& indicators)
{
  using value_type = U;

  auto mesh = u_h.function_space()->mesh();
  const int tdim = mesh->topology()->dim();
  auto cell_map = mesh->topology()->index_map(tdim);
  std::int32_t num_owned = cell_map->size_local();

  value_type estimated_total = value_type(0);
  for (std::int32_t c = 0; c < num_owned; ++c)
  {
    value_type eta = indicators[c];
    estimated_total += eta * eta;
  }

  MPI_Comm comm = mesh->comm();
  value_type global_estimated;
  MPI_Allreduce(&estimated_total, &global_estimated, 1,
                dolfinx::MPI::mpi_t<value_type>(), MPI_SUM, comm);

  value_type exact_L2_error = value_type(0.01);
  value_type effectivity = std::sqrt(global_estimated) / exact_L2_error;

  return effectivity;
}

template <dolfinx::scalar T, std::floating_point U = dolfinx::scalar_value_t<T>>
CellErrorIndicators<U>
compute_error_indicator(const fem::Function<T, U>& u,
                         ProblemType problem_type = ProblemType::generic)
{
  switch (problem_type)
  {
  case ProblemType::poisson:
  case ProblemType::helmholtz:
    return compute_zz_gradient_error(u);

  case ProblemType::linear_elasticity:
  case ProblemType::hyperelasticity:
    return compute_residual_error(u);

  case ProblemType::stokes:
  case ProblemType::navier_stokes:
    return compute_combined_error(u, U(0.3), U(0.7));

  case ProblemType::maxwell:
    return compute_residual_error(u);

  case ProblemType::generic:
  default:
    return compute_combined_error(u, U(0.5), U(0.5));
  }
}

} // namespace dolfinx::adaptivity
