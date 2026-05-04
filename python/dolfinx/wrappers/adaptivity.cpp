// Copyright (C) 2025 DOLFINx Project
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include "dolfinx_wrappers/adaptivity.h"
#include <complex>
#include <dolfinx/adaptivity/dolfinx_adaptivity.h>
#include <dolfinx/fem/Function.h>
#include <dolfinx/fem/FunctionSpace.h>
#include <dolfinx/mesh/Mesh.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;

namespace dolfinx_wrappers
{

void adaptivity(nb::module_& m)
{
  nb::enum_<dolfinx::adaptivity::ErrorEstimateType>(m, "ErrorEstimateType")
      .value("unknown", dolfinx::adaptivity::ErrorEstimateType::unknown)
      .value("zienkiewicz_zhu",
             dolfinx::adaptivity::ErrorEstimateType::zienkiewicz_zhu)
      .value("residual", dolfinx::adaptivity::ErrorEstimateType::residual)
      .value("patch_recovery",
             dolfinx::adaptivity::ErrorEstimateType::patch_recovery)
      .value("hierarchical",
             dolfinx::adaptivity::ErrorEstimateType::hierarchical)
      .value("goal_oriented",
             dolfinx::adaptivity::ErrorEstimateType::goal_oriented);

  nb::enum_<dolfinx::adaptivity::MeshQualityMetric>(m, "MeshQualityMetric")
      .value("aspect_ratio", dolfinx::adaptivity::MeshQualityMetric::aspect_ratio)
      .value("skewness", dolfinx::adaptivity::MeshQualityMetric::skewness)
      .value("radius_ratio", dolfinx::adaptivity::MeshQualityMetric::radius_ratio)
      .value("min_angle", dolfinx::adaptivity::MeshQualityMetric::min_angle)
      .value("max_angle", dolfinx::adaptivity::MeshQualityMetric::max_angle)
      .value("jacobian", dolfinx::adaptivity::MeshQualityMetric::jacobian);

  nb::enum_<dolfinx::adaptivity::RefinementStrategy>(m, "RefinementStrategy")
      .value("error_threshold",
             dolfinx::adaptivity::RefinementStrategy::error_threshold)
      .value("error_fraction",
             dolfinx::adaptivity::RefinementStrategy::error_fraction)
      .value("fixed_number", dolfinx::adaptivity::RefinementStrategy::fixed_number)
      .value("cell_fraction",
             dolfinx::adaptivity::RefinementStrategy::cell_fraction)
      .value("combined", dolfinx::adaptivity::RefinementStrategy::combined);

  nb::enum_<dolfinx::adaptivity::ProblemType>(m, "ProblemType")
      .value("generic", dolfinx::adaptivity::ProblemType::generic)
      .value("poisson", dolfinx::adaptivity::ProblemType::poisson)
      .value("helmholtz", dolfinx::adaptivity::ProblemType::helmholtz)
      .value("linear_elasticity",
             dolfinx::adaptivity::ProblemType::linear_elasticity)
      .value("hyperelasticity",
             dolfinx::adaptivity::ProblemType::hyperelasticity)
      .value("stokes", dolfinx::adaptivity::ProblemType::stokes)
      .value("navier_stokes", dolfinx::adaptivity::ProblemType::navier_stokes)
      .value("maxwell", dolfinx::adaptivity::ProblemType::maxwell)
      .value("advection_diffusion",
             dolfinx::adaptivity::ProblemType::advection_diffusion);

  nb::enum_<dolfinx::adaptivity::BCResidualStatus>(m, "BCResidualStatus")
      .value("ok", dolfinx::adaptivity::BCResidualStatus::ok)
      .value("warning", dolfinx::adaptivity::BCResidualStatus::warning)
      .value("error", dolfinx::adaptivity::BCResidualStatus::error)
      .value("violation", dolfinx::adaptivity::BCResidualStatus::violation);

  declare_adaptivity_types<float>(m, "float32");
  declare_adaptivity_types<double>(m, "float64");

  m.def(
      "compute_zz_gradient_error",
      [](const dolfinx::fem::Function<double, double>& u,
         dolfinx::adaptivity::ErrorEstimateType type)
      {
        return dolfinx::adaptivity::compute_zz_gradient_error(u, type);
      },
      nb::arg("u"),
      nb::arg("type") = dolfinx::adaptivity::ErrorEstimateType::zienkiewicz_zhu);

  m.def(
      "compute_residual_error",
      [](const dolfinx::fem::Function<double, double>& u)
      {
        return dolfinx::adaptivity::compute_residual_error(u);
      },
      nb::arg("u"));

  m.def(
      "compute_combined_error",
      [](const dolfinx::fem::Function<double, double>& u, double weight_zz,
         double weight_residual)
      {
        return dolfinx::adaptivity::compute_combined_error(u, weight_zz,
                                                              weight_residual);
      },
      nb::arg("u"), nb::arg("weight_zz") = 0.5,
      nb::arg("weight_residual") = 0.5);

  m.def(
      "compute_error_indicator",
      [](const dolfinx::fem::Function<double, double>& u,
         dolfinx::adaptivity::ProblemType problem_type)
      {
        return dolfinx::adaptivity::compute_error_indicator(u, problem_type);
      },
      nb::arg("u"),
      nb::arg("problem_type") = dolfinx::adaptivity::ProblemType::generic);

  m.def(
      "compute_mesh_quality",
      [](const dolfinx::mesh::Mesh<double>& mesh, double threshold_aspect_ratio,
         double threshold_skewness)
      {
        return dolfinx::adaptivity::compute_mesh_quality(
            mesh, threshold_aspect_ratio, threshold_skewness);
      },
      nb::arg("mesh"), nb::arg("threshold_aspect_ratio") = 20.0,
      nb::arg("threshold_skewness") = 0.8);

  m.def(
      "flag_poor_quality_cells",
      [](const dolfinx::adaptivity::MeshQualityMetrics<double>& metrics,
         dolfinx::adaptivity::MeshQualityMetric metric, double threshold)
      {
        return dolfinx::adaptivity::flag_poor_quality_cells(metrics, metric,
                                                               threshold);
      },
      nb::arg("metrics"), nb::arg("metric"), nb::arg("threshold"));

  m.def(
      "aggregate_quality_stats",
      [](const dolfinx::adaptivity::MeshQualityMetrics<double>& metrics)
      {
        return dolfinx::adaptivity::aggregate_quality_stats(metrics);
      },
      nb::arg("metrics"));

  m.def(
      "estimate_dof_growth",
      [](const dolfinx::fem::FunctionSpace<double>& V,
         const std::vector<std::int32_t>& cells_to_refine,
         dolfinx::adaptivity::RefinementStrategy strategy)
      {
        return dolfinx::adaptivity::estimate_dof_growth(V, cells_to_refine,
                                                          strategy);
      },
      nb::arg("V"), nb::arg("cells_to_refine"),
      nb::arg("strategy") = dolfinx::adaptivity::RefinementStrategy::error_threshold);

  m.def(
      "select_by_error_fraction",
      [](const dolfinx::adaptivity::CellErrorIndicators<double>& indicators,
         double fraction)
      {
        return dolfinx::adaptivity::select_by_error_fraction(indicators, fraction);
      },
      nb::arg("indicators"), nb::arg("fraction") = 0.5);

  m.def(
      "select_top_n",
      [](const dolfinx::adaptivity::CellErrorIndicators<double>& indicators,
         std::int32_t N)
      {
        return dolfinx::adaptivity::select_top_n(indicators, N);
      },
      nb::arg("indicators"), nb::arg("N"));

  m.def(
      "select_cell_fraction",
      [](const dolfinx::adaptivity::CellErrorIndicators<double>& indicators,
         double fraction)
      {
        return dolfinx::adaptivity::select_cell_fraction(indicators, fraction);
      },
      nb::arg("indicators"), nb::arg("fraction") = 0.3);

  m.def(
      "select_combined",
      [](const dolfinx::adaptivity::CellErrorIndicators<double>& indicators,
         const dolfinx::adaptivity::MeshQualityMetrics<double>& quality,
         double error_fraction)
      {
        return dolfinx::adaptivity::select_combined(indicators, quality,
                                                      error_fraction);
      },
      nb::arg("indicators"), nb::arg("quality"), nb::arg("error_fraction") = 0.5);

  m.def(
      "compute_adaptive_diagnostics",
      [](const dolfinx::fem::Function<double, double>& u,
         dolfinx::adaptivity::ProblemType problem_type,
         dolfinx::adaptivity::RefinementStrategy refinement_strategy,
         double error_fraction)
      {
        return dolfinx::adaptivity::compute_adaptive_diagnostics(
            u, problem_type, refinement_strategy, error_fraction);
      },
      nb::arg("u"),
      nb::arg("problem_type") = dolfinx::adaptivity::ProblemType::generic,
      nb::arg("refinement_strategy")
      = dolfinx::adaptivity::RefinementStrategy::error_threshold,
      nb::arg("error_fraction") = 0.5);

  m.def(
      "aggregate_error_statistics",
      [](const dolfinx::adaptivity::ErrorStatistics<double>& local_stats,
         MPICommWrapper comm)
      {
        return dolfinx::adaptivity::aggregate_error_statistics(local_stats,
                                                                  comm.get());
      },
      nb::arg("local_stats"), nb::arg("comm"));

  m.def(
      "global_top_error_cells",
      [](const dolfinx::adaptivity::CellErrorIndicators<double>& indicators,
         std::int32_t N, MPICommWrapper comm)
      {
        return dolfinx::adaptivity::global_top_error_cells(indicators, N,
                                                              comm.get());
      },
      nb::arg("indicators"), nb::arg("N"), nb::arg("comm"));

  m.def(
      "gather_refinement_suggestions",
      [](const dolfinx::adaptivity::RefinementSuggestion<double>& local_suggestion,
         MPICommWrapper comm)
      {
        return dolfinx::adaptivity::gather_refinement_suggestions(local_suggestion,
                                                                    comm.get());
      },
      nb::arg("local_suggestion"), nb::arg("comm"));
}

} // namespace dolfinx_wrappers
