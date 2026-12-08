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
 * \brief TypeTags of the gas-water flow_adjoint variants.
 *
 * FlowAdjointGasWaterProblem disables the oil component as
 * flow/flow_gaswater.cpp does. FlowAdjointGasWaterDissolutionProblem adds
 * gas dissolved in water (DISGASW) and vaporized water (VAPWAT), as
 * flow/flow_gaswater_dissolution.cpp does.
 */
#ifndef OPM_FLOW_ADJOINT_GASWATER_HPP
#define OPM_FLOW_ADJOINT_GASWATER_HPP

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
struct FlowAdjointGasWaterDissolutionProblem {
    using InheritsFrom = std::tuple<FlowAdjointGasWaterProblem>;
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

template<class TypeTag>
struct EnableDisgasInWater<TypeTag, TTag::FlowAdjointGasWaterDissolutionProblem>
{ static constexpr bool value = true; };

template<class TypeTag>
struct EnableVapwat<TypeTag, TTag::FlowAdjointGasWaterDissolutionProblem>
{ static constexpr bool value = true; };

} // namespace Opm::Properties

#endif // OPM_FLOW_ADJOINT_GASWATER_HPP
