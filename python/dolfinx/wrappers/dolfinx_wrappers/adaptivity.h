// Copyright (C) 2025 DOLFINx Project
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include "MPICommWrapper.h"
#include "array.h"
#include <dolfinx/adaptivity/dolfinx_adaptivity.h>
#include <dolfinx/fem/Function.h>
#include <dolfinx/fem/FunctionSpace.h>
#include <memory>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>
#include <span>
#include <string>
#include <tuple>
#include <vector>

namespace nb = nanobind;

namespace dolfinx_wrappers
{

template <typename T>
void declare_adaptivity_types(nb::module_& m, const std::string& suffix)
{
  using error_statistics = dolfinx::adaptivity::ErrorStatistics<T>;
  std::string class_name = "ErrorStatistics_" + suffix;
  nb::class_<error_statistics>(m, class_name.c_str(), "Error statistics")
      .def_ro("error_norm_L2", &error_statistics::error_norm_L2)
      .def_ro("error_norm_H1", &error_statistics::error_norm_H1)
      .def_ro("max_cell_error", &error_statistics::max_cell_error)
      .def_ro("min_cell_error", &error_statistics::min_cell_error)
      .def_ro("mean_cell_error", &error_statistics::mean_cell_error)
      .def_ro("std_cell_error", &error_statistics::std_cell_error)
      .def_ro("effectivity_index", &error_statistics::effectivity_index)
      .def_ro("num_cells_above_tol", &error_statistics::num_cells_above_tol)
      .def_ro("total_num_cells", &error_statistics::total_num_cells);

  using dof_estimate = dolfinx::adaptivity::DOFGrowthEstimate<T>;
  class_name = "DOFGrowthEstimate_" + suffix;
  nb::class_<dof_estimate>(m, class_name.c_str(), "DOF growth estimate")
      .def_ro("current_dofs_local", &dof_estimate::current_dofs_local)
      .def_ro("current_dofs_global", &dof_estimate::current_dofs_global)
      .def_ro("estimated_dofs_local", &dof_estimate::estimated_dofs_local)
      .def_ro("estimated_dofs_global", &dof_estimate::estimated_dofs_global)
      .def_ro("refinement_factor", &dof_estimate::refinement_factor)
      .def_ro("fraction_refined", &dof_estimate::fraction_refined);

  using cell_indicators = dolfinx::adaptivity::CellErrorIndicators<T>;
  class_name = "CellErrorIndicators_" + suffix;
  nb::class_<cell_indicators>(m, class_name.c_str(), "Cell error indicators")
      .def("indicators_owned",
           [](const cell_indicators& self)
           {
             auto ind = self.indicators_owned();
             return nb::ndarray<const T, nb::numpy>(ind.data(), {ind.size()});
           })
      .def("indicators",
           [](const cell_indicators& self)
           {
             auto ind = self.indicators();
             return nb::ndarray<const T, nb::numpy>(ind.data(), {ind.size()});
           })
      .def("__getitem__", &cell_indicators::operator[], nb::arg("cell_idx"))
      .def("compute_statistics", &cell_indicators::compute_statistics)
      .def("cells_above", &cell_indicators::cells_above, nb::arg("threshold"))
      .def("top_n", &cell_indicators::top_n, nb::arg("N"))
      .def("normalize", &cell_indicators::normalize);

  using mesh_quality = dolfinx::adaptivity::MeshQualityMetrics<T>;
  class_name = "MeshQualityMetrics_" + suffix;
  nb::class_<mesh_quality>(m, class_name.c_str(), "Mesh quality metrics")
      .def("aspect_ratio", &mesh_quality::aspect_ratio, nb::arg("cell_idx"))
      .def("skewness", &mesh_quality::skewness, nb::arg("cell_idx"))
      .def("radius_ratio", &mesh_quality::radius_ratio, nb::arg("cell_idx"))
      .def("min_angle", &mesh_quality::min_angle, nb::arg("cell_idx"))
      .def("max_angle", &mesh_quality::max_angle, nb::arg("cell_idx"))
      .def("jacobian_determinant", &mesh_quality::jacobian_determinant,
           nb::arg("cell_idx"))
      .def("aspect_ratios",
           [](const mesh_quality& self)
           {
             std::span<const T> ar = self.aspect_ratios_owned();
             return nb::ndarray<const T, nb::numpy>(ar.data(), {ar.size()});
           })
      .def("skewnesses",
           [](const mesh_quality& self)
           {
             std::span<const T> s = self.skewnesses_owned();
             return nb::ndarray<const T, nb::numpy>(s.data(), {s.size()});
           })
      .def("radius_ratios",
           [](const mesh_quality& self)
           {
             std::span<const T> rr = self.radius_ratios_owned();
             return nb::ndarray<const T, nb::numpy>(rr.data(), {rr.size()});
           })
      .def("poor_quality_cells", &mesh_quality::poor_quality_cells)
      .def_prop_ro("threshold_aspect_ratio",
                    &mesh_quality::threshold_aspect_ratio)
      .def_prop_ro("threshold_skewness", &mesh_quality::threshold_skewness);

  using boundary_residual = dolfinx::adaptivity::BoundaryConditionResidual<T>;
  class_name = "BoundaryConditionResidual_" + suffix;
  nb::class_<boundary_residual>(m, class_name.c_str(),
                                  "Boundary condition residual")
      .def("max_residual", &boundary_residual::max_residual)
      .def("mean_residual", &boundary_residual::mean_residual)
      .def("num_facets_measured", &boundary_residual::num_facets_measured)
      .def("has_issues", &boundary_residual::has_issues)
      .def("status", &boundary_residual::status);

  using refinement_suggestion = dolfinx::adaptivity::RefinementSuggestion<T>;
  class_name = "RefinementSuggestion_" + suffix;
  nb::class_<refinement_suggestion>(m, class_name.c_str(),
                                      "Refinement suggestion")
      .def("__init__", [](refinement_suggestion* self) { new (self) refinement_suggestion(); })
      .def("add_cell", &refinement_suggestion::add_cell, nb::arg("cell_idx"),
           nb::arg("reason") = "error", nb::arg("priority") = T(1))
      .def("cells",
           [](const refinement_suggestion& self)
           {
             auto c = self.cells();
             return nb::ndarray<const std::int32_t, nb::numpy>(c.data(),
                                                                   {c.size()});
           })
      .def("reasons",
           [](const refinement_suggestion& self)
           {
             std::vector<std::string> reasons;
             for (const auto& r : self.reasons())
               reasons.push_back(r);
             return reasons;
           })
      .def("priorities",
           [](const refinement_suggestion& self)
           {
             auto p = self.priorities();
             return nb::ndarray<const T, nb::numpy>(p.data(), {p.size()});
           })
      .def("__len__", &refinement_suggestion::size)
      .def("empty", &refinement_suggestion::empty)
      .def("sorted_by_priority", &refinement_suggestion::sorted_by_priority)
      .def_prop_rw("strategy", &refinement_suggestion::strategy,
                    &refinement_suggestion::set_strategy);

  using diagnostics = dolfinx::adaptivity::AdaptiveDiagnostics<T>;
  class_name = "AdaptiveDiagnostics_" + suffix;
  nb::class_<diagnostics>(m, class_name.c_str(), "Adaptive diagnostics")
      .def("comm",
           [](const diagnostics& self)
           { return MPICommWrapper(self.comm()); })
      .def_prop_rw("error_indicators",
                    nb::overload_cast<>(&diagnostics::error_indicators),
                    nb::overload_cast<std::optional<
                        dolfinx::adaptivity::CellErrorIndicators<T>>>(
                        &diagnostics::set_error_indicators))
      .def_prop_rw("mesh_quality",
                    nb::overload_cast<>(&diagnostics::mesh_quality),
                    nb::overload_cast<
                        std::optional<dolfinx::adaptivity::MeshQualityMetrics<T>>>(
                        &diagnostics::set_mesh_quality))
      .def_prop_rw("boundary_residual",
                    nb::overload_cast<>(&diagnostics::boundary_residual),
                    nb::overload_cast<std::optional<
                        dolfinx::adaptivity::BoundaryConditionResidual<T>>>(
                        &diagnostics::set_boundary_residual))
      .def_prop_rw("refinement_suggestion",
                    nb::overload_cast<>(&diagnostics::refinement_suggestion),
                    nb::overload_cast<
                        dolfinx::adaptivity::RefinementSuggestion<T>>(
                        &diagnostics::set_refinement_suggestion))
      .def_prop_rw("dof_growth_estimate",
                    nb::overload_cast<>(&diagnostics::dof_growth_estimate),
                    nb::overload_cast<
                        dolfinx::adaptivity::DOFGrowthEstimate<T>>(
                        &diagnostics::set_dof_growth_estimate))
      .def_prop_rw("error_statistics",
                    nb::overload_cast<>(&diagnostics::error_statistics),
                    nb::overload_cast<
                        dolfinx::adaptivity::ErrorStatistics<T>>(
                        &diagnostics::set_error_statistics))
      .def_prop_rw("problem_type", &diagnostics::problem_type,
                    &diagnostics::set_problem_type)
      .def("summary", &diagnostics::summary);
}

void adaptivity(nb::module_& m);

} // namespace dolfinx_wrappers
