#pragma once

/// @brief Adaptive error diagnosis and mesh refinement suggestion.
///
/// Classes and algorithms for error estimation, mesh quality analysis,
/// boundary condition residual checking, and adaptive refinement suggestions
/// for finite element solutions.
namespace dolfinx::adaptivity
{
}

// DOLFINx adaptivity interface

#include <dolfinx/adaptivity/types.h>
#include <dolfinx/adaptivity/indicators.h>
#include <dolfinx/adaptivity/diagnostics.h>
#include <dolfinx/adaptivity/error_estimators.h>
#include <dolfinx/adaptivity/mesh_quality.h>
#include <dolfinx/adaptivity/refinement.h>
#include <dolfinx/adaptivity/parallel.h>
