// Copyright (C) 2025 DOLFINx Project
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include "types.h"
#include <algorithm>
#include <dolfinx/common/IndexMap.h>
#include <dolfinx/common/MPI.h>
#include <dolfinx/mesh/Geometry.h>
#include <limits>
#include <memory>
#include <numeric>
#include <ranges>
#include <span>
#include <string>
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
}

namespace dolfinx::adaptivity
{

/// @brief Cell error indicators for a finite element solution
///
/// This class holds per-cell error estimates computed by an error estimator.
/// It supports MPI-distributed meshes with owned and ghost entries.
///
/// @tparam T Floating point type for error values
template <std::floating_point T>
class CellErrorIndicators
{
public:
  /// @brief Create cell error indicators
  ///
  /// @param[in] index_map Index map for distributed indicator values
  /// @param[in] indicators Error indicator values (size: owned + ghost)
  /// @param[in] type Type of error estimate used
  CellErrorIndicators(std::shared_ptr<const common::IndexMap> index_map,
                      std::vector<T> indicators,
                      ErrorEstimateType type = ErrorEstimateType::unknown)
      : _index_map(index_map), _indicators(std::move(indicators)), _type(type)
  {
    if (!_index_map)
      throw std::runtime_error("CellErrorIndicators requires valid IndexMap.");
  }

  /// @brief Get the index map for distributed indicators
  /// @return Shared pointer to IndexMap
  std::shared_ptr<const common::IndexMap> index_map() const { return _index_map; }

  /// @brief Get owned error indicator values (read-only)
  /// @return Span of owned indicator values
  std::span<const T> indicators_owned() const
  {
    return std::span(_indicators.data(), _index_map->size_local());
  }

  /// @brief Get owned error indicator values (mutable)
  /// @return Span of owned indicator values
  std::span<T> indicators_owned()
  {
    return std::span(_indicators.data(), _index_map->size_local());
  }

  /// @brief Get all indicator values (owned + ghost, read-only)
  /// @return Span of all indicator values
  std::span<const T> indicators() const { return _indicators; }

  /// @brief Get all indicator values (owned + ghost, mutable)
  /// @return Span of all indicator values
  std::span<T> indicators() { return _indicators; }

  /// @brief Get the error estimate type
  /// @return ErrorEstimateType enum value
  ErrorEstimateType estimate_type() const { return _type; }

  /// @brief Get error indicator for a specific cell
  /// @param[in] cell_idx Local cell index (may be owned or ghost)
  /// @return Error indicator value
  T operator[](std::int32_t cell_idx) const { return _indicators[cell_idx]; }

  /// @brief Compute statistics of error indicators
  /// @return ErrorStatistics containing min, max, mean, std, etc.
  ErrorStatistics<T> compute_statistics() const
  {
    ErrorStatistics<T> stats;
    auto owned = indicators_owned();

    if (owned.empty())
    {
      stats.min_cell_error = T(0);
      stats.max_cell_error = T(0);
      stats.mean_cell_error = T(0);
      stats.std_cell_error = T(0);
      stats.total_num_cells = 0;
      stats.num_cells_above_tol = 0;
      return stats;
    }

    stats.min_cell_error = *std::ranges::min_element(owned);
    stats.max_cell_error = *std::ranges::max_element(owned);

    T sum = std::accumulate(owned.begin(), owned.end(), T(0));
    stats.mean_cell_error = sum / owned.size();

    T sum_sq = std::accumulate(
        owned.begin(), owned.end(), T(0),
        [mean = stats.mean_cell_error](T acc, T val)
        { return acc + (val - mean) * (val - mean); });
    stats.std_cell_error = std::sqrt(sum_sq / owned.size());

    stats.total_num_cells = owned.size();
    stats.num_cells_above_tol = 0;
    stats.error_norm_L2 = T(0);
    stats.error_norm_H1 = T(0);
    stats.effectivity_index = T(1);

    return stats;
  }

  /// @brief Find cells with error above threshold
  /// @param[in] threshold Error threshold value
  /// @return Vector of local cell indices exceeding threshold
  std::vector<std::int32_t> cells_above(T threshold) const
  {
    std::vector<std::int32_t> cells;
    auto owned = indicators_owned();
    for (std::size_t i = 0; i < owned.size(); ++i)
    {
      if (owned[i] > threshold)
        cells.push_back(static_cast<std::int32_t>(i));
    }
    return cells;
  }

  /// @brief Find top N cells with highest error
  /// @param[in] N Number of cells to find (use N < 0 for all cells sorted)
  /// @return Vector of (cell_index, error) pairs, sorted by error descending
  std::vector<std::pair<std::int32_t, T>> top_n(std::int32_t N) const
  {
    auto owned = indicators_owned();
    std::vector<std::pair<std::int32_t, T>> indexed;
    indexed.reserve(owned.size());
    for (std::size_t i = 0; i < owned.size(); ++i)
    {
      indexed.emplace_back(static_cast<std::int32_t>(i), owned[i]);
    }

    std::ranges::sort(indexed, [](auto& a, auto& b) { return a.second > b.second; });

    if (N >= 0 and static_cast<std::size_t>(N) < indexed.size())
      indexed.resize(N);

    return indexed;
  }

  /// @brief Normalize indicators by maximum error
  /// @return New CellErrorIndicators with normalized values
  CellErrorIndicators normalize() const
  {
    auto owned = indicators_owned();
    if (owned.empty())
      return *this;

    T max_err = *std::ranges::max_element(owned);
    if (max_err <= std::numeric_limits<T>::epsilon())
      return *this;

    std::vector<T> normalized = _indicators;
    for (auto& val : normalized)
      val /= max_err;

    return CellErrorIndicators(_index_map, std::move(normalized), _type);
  }

private:
  std::shared_ptr<const common::IndexMap> _index_map;
  std::vector<T> _indicators;
  ErrorEstimateType _type;
};

/// @brief Boundary condition residual information
///
/// This class holds residual information for boundary conditions, including
/// warnings about potential issues and suggested corrections.
///
/// @tparam T Floating point type
template <std::floating_point T>
class BoundaryConditionResidual
{
public:
  /// @brief Create empty boundary condition residual object
  BoundaryConditionResidual() = default;

  /// @brief Add a residual measurement for a boundary facet
  /// @param[in] facet_index Local facet index
  /// @param[in] residual Residual value
  /// @param[in] bc_type Type of boundary condition at this facet
  void add_facet_residual(std::int32_t facet_index, T residual,
                          const std::string& bc_type = "unknown")
  {
    _facet_indices.push_back(facet_index);
    _residuals.push_back(residual);
    _bc_types.push_back(bc_type);
  }

  /// @brief Get all facet indices with residuals
  /// @return Span of facet indices
  std::span<const std::int32_t> facet_indices() const { return _facet_indices; }

  /// @brief Get all residual values
  /// @return Span of residuals
  std::span<const T> residuals() const { return _residuals; }

  /// @brief Get BC types for each facet
  /// @return Span of BC type strings
  std::span<const std::string> bc_types() const { return _bc_types; }

  /// @brief Add a status flag
  /// @param[in] status Status flag to add
  void add_status(BCResidualStatus status) { _status.push_back(status); }

  /// @brief Get all status flags
  /// @return Vector of status flags
  std::vector<BCResidualStatus> status() const { return _status; }

  /// @brief Check if any issues were detected
  /// @return True if any status other than 'ok' exists
  bool has_issues() const
  {
    return std::ranges::any_of(
        _status, [](BCResidualStatus s) { return s != BCResidualStatus::ok; });
  }

  /// @brief Get maximum residual magnitude
  /// @return Maximum absolute residual value
  T max_residual() const
  {
    if (_residuals.empty())
      return T(0);
    T max_val = std::numeric_limits<T>::lowest();
    for (T r : _residuals)
      max_val = std::max(max_val, std::abs(r));
    return max_val;
  }

  /// @brief Get mean residual magnitude
  /// @return Mean absolute residual value
  T mean_residual() const
  {
    if (_residuals.empty())
      return T(0);
    T sum = T(0);
    for (T r : _residuals)
      sum += std::abs(r);
    return sum / static_cast<T>(_residuals.size());
  }

  /// @brief Get number of facets measured
  /// @return Number of facets with residual measurements
  std::size_t num_facets_measured() const { return _facet_indices.size(); }

  /// @brief Set message describing issue
  /// @param[in] msg Message string
  void set_message(const std::string& msg) { _message = msg; }

  /// @brief Get issue message
  /// @return Message string
  std::string message() const { return _message; }

private:
  std::vector<std::int32_t> _facet_indices;
  std::vector<T> _residuals;
  std::vector<std::string> _bc_types;
  std::vector<BCResidualStatus> _status;
  std::string _message;
};

/// @brief Mesh quality metrics per cell
///
/// Holds various mesh quality metrics computed for each cell.
///
/// @tparam T Floating point type
template <std::floating_point T>
class MeshQualityMetrics
{
public:
  /// @brief Create mesh quality metrics
  /// @param[in] index_map Index map for cell distribution
  /// @param[in] num_cells Number of cells (owned + ghost)
  MeshQualityMetrics(std::shared_ptr<const common::IndexMap> index_map,
                     std::size_t num_cells)
      : _index_map(index_map), _num_cells(num_cells),
        _threshold_aspect_ratio(T(20)), _threshold_skewness(T(0.8))
  {
    _aspect_ratios.resize(num_cells, T(1));
    _skewness.resize(num_cells, T(0));
    _radius_ratios.resize(num_cells, T(1));
    _min_angles.resize(num_cells, T(0));
    _max_angles.resize(num_cells, T(0));
    _jacobian_determinants.resize(num_cells, T(1));
  }

  /// @brief Create mesh quality metrics with precomputed values
  /// @param[in] index_map Index map for cell distribution
  /// @param[in] aspect_ratios Aspect ratios for all cells
  /// @param[in] skewnesses Skewness values for all cells
  /// @param[in] radius_ratios Radius ratios for all cells
  /// @param[in] min_angles Minimum angles for all cells
  /// @param[in] max_angles Maximum angles for all cells
  /// @param[in] jacobian_determinants Jacobian determinants for all cells
  /// @param[in] threshold_aspect_ratio Warning threshold for aspect ratio
  /// @param[in] threshold_skewness Warning threshold for skewness
  MeshQualityMetrics(std::shared_ptr<const common::IndexMap> index_map,
                     std::vector<T> aspect_ratios, std::vector<T> skewnesses,
                     std::vector<T> radius_ratios, std::vector<T> min_angles,
                     std::vector<T> max_angles, std::vector<T> jacobian_determinants,
                     T threshold_aspect_ratio = T(20),
                     T threshold_skewness = T(0.8))
      : _index_map(index_map), _num_cells(aspect_ratios.size()),
        _aspect_ratios(std::move(aspect_ratios)), _skewness(std::move(skewnesses)),
        _radius_ratios(std::move(radius_ratios)), _min_angles(std::move(min_angles)),
        _max_angles(std::move(max_angles)),
        _jacobian_determinants(std::move(jacobian_determinants)),
        _threshold_aspect_ratio(threshold_aspect_ratio),
        _threshold_skewness(threshold_skewness)
  {
  }

  /// @brief Index map for distributed cells
  std::shared_ptr<const common::IndexMap> index_map() const { return _index_map; }

  /// @brief Number of cells (owned + ghost)
  std::size_t num_cells() const { return _num_cells; }

  /// @brief Get aspect ratio for a cell (longest edge / shortest edge)
  /// @param[in] cell_idx Local cell index
  T aspect_ratio(std::int32_t cell_idx) const { return _aspect_ratios[cell_idx]; }

  /// @brief Get skewness measure (0 = perfect, 1 = worst)
  /// @param[in] cell_idx Local cell index
  T skewness(std::int32_t cell_idx) const { return _skewness[cell_idx]; }

  /// @brief Get radius ratio (inradius / circumradius)
  /// @param[in] cell_idx Local cell index
  T radius_ratio(std::int32_t cell_idx) const { return _radius_ratios[cell_idx]; }

  /// @brief Get minimum interior angle in radians
  /// @param[in] cell_idx Local cell index
  T min_angle(std::int32_t cell_idx) const { return _min_angles[cell_idx]; }

  /// @brief Get maximum interior angle in radians
  /// @param[in] cell_idx Local cell index
  T max_angle(std::int32_t cell_idx) const { return _max_angles[cell_idx]; }

  /// @brief Get Jacobian determinant at cell center
  /// @param[in] cell_idx Local cell index
  T jacobian_determinant(std::int32_t cell_idx) const
  {
    return _jacobian_determinants[cell_idx];
  }

  /// @brief Get owned aspect ratios
  std::span<const T> aspect_ratios_owned() const
  {
    if (!_index_map)
      return _aspect_ratios;
    return std::span(_aspect_ratios.data(), _index_map->size_local());
  }

  /// @brief Get owned skewness values
  std::span<const T> skewnesses_owned() const
  {
    if (!_index_map)
      return _skewness;
    return std::span(_skewness.data(), _index_map->size_local());
  }

  /// @brief Get owned radius ratios
  std::span<const T> radius_ratios_owned() const
  {
    if (!_index_map)
      return _radius_ratios;
    return std::span(_radius_ratios.data(), _index_map->size_local());
  }

  /// @brief Get aspect ratio warning threshold
  T threshold_aspect_ratio() const { return _threshold_aspect_ratio; }

  /// @brief Get skewness warning threshold
  T threshold_skewness() const { return _threshold_skewness; }

  /// @brief Set aspect ratio for a cell
  void set_aspect_ratio(std::int32_t cell_idx, T value)
  {
    _aspect_ratios[cell_idx] = value;
  }

  /// @brief Set skewness for a cell
  void set_skewness(std::int32_t cell_idx, T value) { _skewness[cell_idx] = value; }

  /// @brief Set radius ratio for a cell
  void set_radius_ratio(std::int32_t cell_idx, T value)
  {
    _radius_ratios[cell_idx] = value;
  }

  /// @brief Set minimum angle for a cell
  void set_min_angle(std::int32_t cell_idx, T value) { _min_angles[cell_idx] = value; }

  /// @brief Set maximum angle for a cell
  void set_max_angle(std::int32_t cell_idx, T value) { _max_angles[cell_idx] = value; }

  /// @brief Set Jacobian determinant for a cell
  void set_jacobian_determinant(std::int32_t cell_idx, T value)
  {
    _jacobian_determinants[cell_idx] = value;
  }

  /// @brief Find cells with quality issues
  /// @param[in] max_aspect_ratio Threshold for aspect ratio
  /// @param[in] max_skewness Threshold for skewness
  /// @param[in] min_radius_ratio Threshold for radius ratio (minimum acceptable)
  /// @return Vector of cell indices with quality issues
  std::vector<std::pair<std::int32_t, std::string>>
  poor_quality_cells() const
  {
    std::vector<std::pair<std::int32_t, std::string>> bad_cells;
    std::int32_t num_owned = _index_map ? _index_map->size_local()
                                        : static_cast<std::int32_t>(_num_cells);

    for (std::int32_t i = 0; i < num_owned; ++i)
    {
      std::string reason;
      if (_aspect_ratios[i] > _threshold_aspect_ratio)
        reason = "high_aspect_ratio";
      if (_skewness[i] > _threshold_skewness)
      {
        if (!reason.empty())
          reason += "_and_";
        reason += "high_skewness";
      }

      if (!reason.empty())
        bad_cells.emplace_back(i, reason);
    }
    return bad_cells;
  }

private:
  std::shared_ptr<const common::IndexMap> _index_map;
  std::size_t _num_cells;
  std::vector<T> _aspect_ratios;
  std::vector<T> _skewness;
  std::vector<T> _radius_ratios;
  std::vector<T> _min_angles;
  std::vector<T> _max_angles;
  std::vector<T> _jacobian_determinants;
  T _threshold_aspect_ratio;
  T _threshold_skewness;
};

} // namespace dolfinx::adaptivity
