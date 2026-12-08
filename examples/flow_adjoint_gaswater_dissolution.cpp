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
 * \brief flow_adjoint_gaswater_dissolution: flow_adjoint_gaswater with gas
 *        dissolved in water (DISGASW) and vaporized water (VAPWAT).
 */
#include "config.h"

#include "FlowAdjointGasWater.hpp"

int main(int argc, char** argv)
{
    using TypeTag = Opm::Properties::TTag::FlowAdjointGasWaterDissolutionProblem;
    return Opm::flowAdjointMain<TypeTag>(argc, argv);
}
