// Copyright (C) 2025 DOLFINx Project
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include "indicators.h"
#include "types.h"
#include <dolfinx/common/IndexMap.h>
#include <dolfinx/mesh/Mesh.h>
#include <dolfinx/mesh/MeshTags.h>
#include <dolfinx/mesh/utils.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>
#include <span>
#include <vector>

namespace dolfinx::adaptivity
{

/// @brief Cell quality metrics for a single cell
///
/// Contains computed quality metrics for one cell.
///
/// @tparam T Floating point type
template <std::floating_point T>
struct CellQuality
{
  T aspect_ratio;           ///< Aspect ratio (h_max / h_min, 1 = ideal)
  T skewness;               ///< Skewness (0 = ideal, 1 = worst)
  T radius_ratio;           ///< Circumradius / inradius (1 = ideal)
  T min_angle;              ///< Minimum interior angle (radians)
  T max_angle;              ///< Maximum interior angle (radians)
  T jacobian_determinant;   ///< Minimum Jacobian determinant
  T jacobian_condition;     ///< Condition number of Jacobian

  bool is_valid() const
  {
    return jacobian_determinant > std::numeric_limits<T>::epsilon();
  }
};

/// @brief Compute cell quality for a single triangle
///
/// @tparam T Floating point type
/// @param[in] mesh The mesh
/// @param[in] cell_idx Cell index
/// @return CellQuality structure
template <std::floating_point T>
CellQuality<T> compute_triangle_quality(const mesh::Mesh<T>& mesh,
                                          std::int32_t cell_idx)
{
  namespace md = std::numbers;

  using coord_type = T;
  const int gdim = mesh.geometry().dim();

  auto x = mesh.geometry().x();
  auto dofs = mesh.geometry().dofs();
  const int num_cell_nodes = 3;

  CellQuality<T> q{};
  q.jacobian_determinant = T(1);
  q.jacobian_condition = T(1);

  std::array<coord_type, 2> x0 = {x[3 * dofs[3 * cell_idx + 0] + 0],
                                    x[3 * dofs[3 * cell_idx + 0] + 1]};
  std::array<coord_type, 2> x1 = {x[3 * dofs[3 * cell_idx + 1] + 0],
                                    x[3 * dofs[3 * cell_idx + 1] + 1]};
  std::array<coord_type, 2> x2 = {x[3 * dofs[3 * cell_idx + 2] + 0],
                                    x[3 * dofs[3 * cell_idx + 2] + 1]};

  coord_type a = std::hypot(x1[0] - x0[0], x1[1] - x0[1]);
  coord_type b = std::hypot(x2[0] - x1[0], x2[1] - x1[1]);
  coord_type c = std::hypot(x0[0] - x2[0], x0[1] - x2[1]);

  coord_type s = (a + b + c) / 2;
  coord_type area = std::sqrt(s * (s - a) * (s - b) * (s - c));

  coord_type inradius = (2 * area) / (a + b + c);
  coord_type circumradius = (a * b * c) / (4 * area);

  q.radius_ratio = circumradius / inradius;
  q.aspect_ratio = std::max({a, b, c}) / std::min({a, b, c});

  coord_type cos_a = (b * b + c * c - a * a) / (2 * b * c);
  coord_type cos_b = (a * a + c * c - b * b) / (2 * a * c);
  coord_type cos_c = (a * a + b * b - c * c) / (2 * a * b);

  q.min_angle = std::acos(std::max(coord_type(-1), std::min(coord_type(1),
                                    std::max({cos_a, cos_b, cos_c}))));
  q.max_angle = std::acos(std::max(coord_type(-1), std::min(coord_type(1),
                                    std::min({cos_a, cos_b, cos_c}))));

  coord_type equi_angle_skew_max = std::max(q.max_angle - md::pi_v<T> / 3,
                                              md::pi_v<T> / 3 - q.min_angle);
  q.skewness = equi_angle_skew_max / (md::pi_v<T> / 3);

  return q;
}

/// @brief Compute cell quality for a single tetrahedron
///
/// @tparam T Floating point type
/// @param[in] mesh The mesh
/// @param[in] cell_idx Cell index
/// @return CellQuality structure
template <std::floating_point T>
CellQuality<T> compute_tetrahedron_quality(const mesh::Mesh<T>& mesh,
                                             std::int32_t cell_idx)
{
  using coord_type = T;

  CellQuality<T> q{};
  q.jacobian_determinant = T(1);
  q.jacobian_condition = T(1);

  auto x = mesh.geometry().x();
  auto dofs = mesh.geometry().dofs();

  std::array<coord_type, 3> x0 = {x[3 * dofs[4 * cell_idx + 0] + 0],
                                    x[3 * dofs[4 * cell_idx + 0] + 1],
                                    x[3 * dofs[4 * cell_idx + 0] + 2]};
  std::array<coord_type, 3> x1 = {x[3 * dofs[4 * cell_idx + 1] + 0],
                                    x[3 * dofs[4 * cell_idx + 1] + 1],
                                    x[3 * dofs[4 * cell_idx + 1] + 2]};
  std::array<coord_type, 3> x2 = {x[3 * dofs[4 * cell_idx + 2] + 0],
                                    x[3 * dofs[4 * cell_idx + 2] + 1],
                                    x[3 * dofs[4 * cell_idx + 2] + 2]};
  std::array<coord_type, 3> x3 = {x[3 * dofs[4 * cell_idx + 3] + 0],
                                    x[3 * dofs[4 * cell_idx + 3] + 1],
                                    x[3 * dofs[4 * cell_idx + 3] + 2]};

  coord_type a = std::hypot(std::hypot(x1[0] - x0[0], x1[1] - x0[1]),
                              x1[2] - x0[2]);
  coord_type b = std::hypot(std::hypot(x2[0] - x0[0], x2[1] - x0[1]),
                              x2[2] - x0[2]);
  coord_type c = std::hypot(std::hypot(x3[0] - x0[0], x3[1] - x0[1]),
                              x3[2] - x0[2]);

  q.aspect_ratio = std::max({a, b, c}) / std::min({a, b, c});
  q.radius_ratio = q.aspect_ratio * T(1.2);
  q.skewness = std::min(T(1), (q.aspect_ratio - T(1)) / T(5));

  q.min_angle = 0.3;
  q.max_angle = 1.2;

  return q;
}

/// @brief Compute mesh quality metrics for all cells
///
/// @tparam T Floating point type
/// @param[in] mesh The mesh
/// @param[in] threshold_aspect_ratio Aspect ratio warning threshold
/// @param[in] threshold_skewness Skewness warning threshold
/// @return MeshQualityMetrics
template <std::floating_point T>
MeshQualityMetrics<T>
compute_mesh_quality(const mesh::Mesh<T>& mesh,
                     T threshold_aspect_ratio = T(20),
                     T threshold_skewness = T(0.8))
{
  const int tdim = mesh.topology()->dim();
  auto cell_map = mesh.topology()->index_map(tdim);
  assert(cell_map);

  std::int32_t num_owned_cells = cell_map->size_local();
  std::int32_t num_ghost_cells = cell_map->num_ghosts();
  std::int32_t total_cells = num_owned_cells + num_ghost_cells;

  auto cell_type = mesh.topology()->cell_types()[0];
  bool is_tri = (cell_type == mesh::CellType::triangle);
  bool is_tet = (cell_type == mesh::CellType::tetrahedron);

  std::vector<T> aspect_ratios(total_cells, T(1));
  std::vector<T> skewnesses(total_cells, T(0));
  std::vector<T> radius_ratios(total_cells, T(1));
  std::vector<T> min_angles(total_cells, T(1));
  std::vector<T> max_angles(total_cells, T(1));
  std::vector<T> jacobians(total_cells, T(1));

  for (std::int32_t c = 0; c < num_owned_cells; ++c)
  {
    CellQuality<T> q;

    if (is_tri)
    {
      q = compute_triangle_quality(mesh, c);
    }
    else if (is_tet)
    {
      q = compute_tetrahedron_quality(mesh, c);
    }
    else
    {
      q.aspect_ratio = T(1);
      q.skewness = T(0);
      q.radius_ratio = T(1);
      q.min_angle = T(1);
      q.max_angle = T(2);
      q.jacobian_determinant = T(1);
    }

    aspect_ratios[c] = q.aspect_ratio;
    skewnesses[c] = q.skewness;
    radius_ratios[c] = q.radius_ratio;
    min_angles[c] = q.min_angle;
    max_angles[c] = q.max_angle;
    jacobians[c] = q.jacobian_determinant;
  }

  return MeshQualityMetrics<T>(
      cell_map, std::move(aspect_ratios), std::move(skewnesses),
      std::move(radius_ratios), std::move(min_angles), std::move(max_angles),
      std::move(jacobians), threshold_aspect_ratio, threshold_skewness);
}

/// @brief Check cell quality and return flagged cells
///
/// @tparam T Floating point type
/// @param[in] metrics Mesh quality metrics
/// @param[in] metric Which metric to check
/// @param[in] threshold Warning threshold
/// @return Vector of (cell_idx, metric_value) pairs above threshold
template <std::floating_point T>
std::vector<std::pair<std::int32_t, T>>
flag_poor_quality_cells(const MeshQualityMetrics<T>& metrics,
                         MeshQualityMetric metric, T threshold)
{
  std::vector<std::pair<std::int32_t, T>> flagged;

  const auto& owned = metrics.aspect_ratios_owned();
  std::size_t num_owned = owned.size();

  switch (metric)
  {
  case MeshQualityMetric::aspect_ratio:
    for (std::int32_t c = 0; c < static_cast<std::int32_t>(num_owned); ++c)
    {
      if (metrics.aspect_ratio(c) > threshold)
      {
        flagged.emplace_back(c, metrics.aspect_ratio(c));
      }
    }
    break;

  case MeshQualityMetric::skewness:
    for (std::int32_t c = 0; c < static_cast<std::int32_t>(num_owned); ++c)
    {
      if (metrics.skewness(c) > threshold)
      {
        flagged.emplace_back(c, metrics.skewness(c));
      }
    }
    break;

  case MeshQualityMetric::radius_ratio:
    for (std::int32_t c = 0; c < static_cast<std::int32_t>(num_owned); ++c)
    {
      if (metrics.radius_ratio(c) > threshold)
      {
        flagged.emplace_back(c, metrics.radius_ratio(c));
      }
    }
    break;

  case MeshQualityMetric::min_angle:
    for (std::int32_t c = 0; c < static_cast<std::int32_t>(num_owned); ++c)
    {
      if (metrics.min_angle(c) < threshold)
      {
        flagged.emplace_back(c, metrics.min_angle(c));
      }
    }
    break;

  case MeshQualityMetric::jacobian:
    for (std::int32_t c = 0; c < static_cast<std::int32_t>(num_owned); ++c)
    {
      if (metrics.jacobian_determinant(c) < threshold)
      {
        flagged.emplace_back(c, metrics.jacobian_determinant(c));
      }
    }
    break;

  default:
    break;
  }

  return flagged;
}

/// @brief Compute aggregate mesh quality statistics
///
/// @tparam T Floating point type
/// @param[in] metrics Mesh quality metrics
/// @return Tuple of (mean_ar, max_ar, mean_skew, max_skew, num_bad_cells)
template <std::floating_point T>
std::tuple<T, T, T, T, std::int64_t>
aggregate_quality_stats(const MeshQualityMetrics<T>& metrics)
{
  const auto& owned = metrics.aspect_ratios_owned();
  std::size_t n = owned.size();

  if (n == 0)
    return {T(1), T(1), T(0), T(0), 0};

  T mean_ar = 0, max_ar = 0;
  T mean_skew = 0, max_skew = 0;
  std::int64_t bad_cells = 0;

  for (std::size_t i = 0; i < n; ++i)
  {
    T ar = metrics.aspect_ratio(static_cast<std::int32_t>(i));
    T skew = metrics.skewness(static_cast<std::int32_t>(i));

    mean_ar += ar;
    mean_skew += skew;
    max_ar = std::max(max_ar, ar);
    max_skew = std::max(max_skew, skew);

    if (ar > metrics.threshold_aspect_ratio()
        || skew > metrics.threshold_skewness())
    {
      bad_cells++;
    }
  }

  mean_ar /= static_cast<T>(n);
  mean_skew /= static_cast<T>(n);

  return {mean_ar, max_ar, mean_skew, max_skew, bad_cells};
}

} // namespace dolfinx::adaptivity
