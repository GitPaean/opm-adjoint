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
 * \brief flow_adjoint_gaswater: flow_adjoint for two-phase gas-water decks
 *        (e.g. CO2STORE). Same options and run modes as flow_adjoint.
 *
 * The TypeTag disables the oil component as flow/flow_gaswater.cpp does.
 */
#include "config.h"

#include <opm/material/common/ResetLocale.hpp>
#include <opm/grid/CpGrid.hpp>

#include <opm/models/blackoil/blackoilconvectivemixingmodule.hh>
#include <opm/models/blackoil/blackoilenergymodules.hh>
#include <opm/models/blackoil/blackoiltwophaseindices.hh>

#include "FlowAdjointMain.hpp"

namespace Opm::Properties {

namespace TTag {
struct FlowAdjointGasWaterProblem {
    using InheritsFrom = std::tuple<FlowAdjointProblem>;
};
}

template<class TypeTag>
struct EnergyModuleType<TypeTag, TTag::FlowAdjointGasWaterProblem>
{ static constexpr EnergyModules value = EnergyModules::ConstantTemperature; };

template<class TypeTag>
struct Indices<TypeTag, TTag::FlowAdjointGasWaterProblem>
{
private:
    // The fluid system comes from the base TypeTag to avoid cyclic property
    // definitions, as in flow/flow_gaswater.cpp.
    using BaseTypeTag = TTag::FlowProblem;
    using FluidSystem = GetPropType<BaseTypeTag, Properties::FluidSystem>;
    static constexpr EnergyModules energyModuleType = getPropValue<TypeTag, Properties::EnergyModuleType>();
    static constexpr int numEnergyVars = energyModuleType == EnergyModules::FullyImplicitThermal ? 1 : 0;

public:
    using type = BlackOilTwoPhaseIndices<getPropValue<TypeTag, Properties::EnableSolvent>(),
                                         getPropValue<TypeTag, Properties::EnableExtbo>(),
                                         getPropValue<TypeTag, Properties::EnablePolymer>(),
                                         numEnergyVars,
                                         getPropValue<TypeTag, Properties::EnableFoam>(),
                                         getPropValue<TypeTag, Properties::EnableBrine>(),
                                         /*PVOffset=*/0,
                                         /*disabledCompIdx=*/FluidSystem::oilCompIdx,
                                         getPropValue<TypeTag, Properties::EnableBioeffects>()>;
};

} // namespace Opm::Properties

int main(int argc, char** argv)
{
    using TypeTag = Opm::Properties::TTag::FlowAdjointGasWaterProblem;
    return Opm::flowAdjointMain<TypeTag>(argc, argv);
}
