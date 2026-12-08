/*
  Copyright 2026 SINTEF Digital, Mathematics and Cybernetics.

  This file is part of the Open Porous Media project (OPM).

  OPM is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  OPM is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with OPM.  If not, see <http://www.gnu.org/licenses/>.
*/
/*!
 * \file
 * \brief flow_adjoint: blackoil simulator with adjoint state recording and
 *        backward replay, built as a downstream module against unmodified
 *        opm-simulators.
 *
 * Workflow (single binary):
 *   1. forward + record:
 *        flow_adjoint CASE.DATA --adjoint-save=true --adjoint-save-system=true \
 *            --enable-storage-cache=false --threads-per-process=1
 *   2. backward replay + verification:
 *        flow_adjoint CASE.DATA --adjoint-mode=replay \
 *            --enable-storage-cache=false --threads-per-process=1
 *
 * The TypeTag mirrors the production blackoil TPFA setup
 * (flow/flow_blackoil.cpp) and adds the adjoint problem/well-model
 * extensions via property overrides.
 */
#include "config.h"

#include <opm/material/common/ResetLocale.hpp>
#include <opm/grid/CpGrid.hpp>

#include <opm/models/blackoil/blackoilconvectivemixingmodule.hh>

#include "FlowAdjointMain.hpp"

int main(int argc, char** argv)
{
    using TypeTag = Opm::Properties::TTag::FlowAdjointProblem;
    return Opm::flowAdjointMain<TypeTag>(argc, argv);
}
