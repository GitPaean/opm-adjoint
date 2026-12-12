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
 * \brief Per-face blend of a cell's relative permeabilities with those of a
 *        segregated layer, as a coarse-grid flux correction.
 *
 * A coarse cell whose gas has risen to its top behaves, for flow along the
 * layer, like a gas layer over water (vertical equilibrium, no capillary
 * pressure): its relative permeabilities are linear in the saturation,
 *
 *   krg = krgMax (Sg - sc)^+ / (1 - swl - sc),   krw = krwMax (Sw - swl) / (1 - swl).
 *
 * On a face with weight w the phase mobility of the upstream cell becomes
 * (1 - w) * (its own mobility) + w * (the layer mobility), so the flux is
 * the same blend of the two fluxes, and dR/dw = R(w = 1) - R(w = 0). The
 * correction depends on the state through the upstream saturation, at
 * every Newton iteration, and conserves mass: a face flux is one number
 * shared by its two cells.
 *
 * The weights come from a text file: a line "swl krgMax krwMax sc", then
 * one line "I J w" per face, I and J the cells' indices from 0. Faces not
 * listed have w = 0. Lines starting with '#' are ignored. The indices are
 * those of the simulator's cells, which are the grid's cartesian indices
 * only if every cell is active, and the run must be serial.
 */
#ifndef OPM_ADJOINT_FACE_BLEND_HPP
#define OPM_ADJOINT_FACE_BLEND_HPP

#include <opm/common/ErrorMacros.hpp>

#include <opm/models/blackoil/blackoillocalresidualtpfa.hh>

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>

namespace Opm::Adjoint {

class FaceBlend
{
public:
    static FaceBlend& instance()
    {
        static FaceBlend blend;
        return blend;
    }

    void load(const std::string& path)
    {
        std::ifstream is(path);
        if (!is) {
            OPM_THROW(std::runtime_error, "Cannot open face blend file " + path);
        }
        weights_.clear();
        bool header = true;
        std::string line;
        while (std::getline(is, line)) {
            if (line.empty() || line[0] == '#') {
                continue;
            }
            std::istringstream ls(line);
            if (header) {
                ls >> swl >> krgMax >> krwMax >> sc;
                header = false;
            }
            else {
                unsigned i = 0;
                unsigned j = 0;
                double w = 0.0;
                ls >> i >> j >> w;
                if (w != 0.0) {
                    weights_[key_(i, j)] = w;
                }
            }
            if (!ls) {
                OPM_THROW(std::runtime_error, "Bad line in " + path + ": " + line);
            }
        }
        if (!(swl >= 0.0 && sc >= 0.0 && swl + sc < 1.0)) {
            OPM_THROW(std::runtime_error, "Bad layer curve in " + path);
        }
        loaded_ = true;
    }

    //! Whether a file was loaded: the weights' gradient is then wanted for
    //! every face, including those whose weight is zero.
    bool active() const
    { return loaded_; }

    double weight(unsigned i, unsigned j) const
    {
        if (weights_.empty()) {
            return 0.0;
        }
        const auto it = weights_.find(key_(i, j));
        return it == weights_.end() ? 0.0 : it->second;
    }

    double swl{0.0};
    double krgMax{1.0};
    double krwMax{1.0};
    double sc{0.0};

private:
    static std::uint64_t key_(unsigned i, unsigned j)
    {
        return (std::uint64_t{std::min(i, j)} << 32) | std::max(i, j);
    }

    std::unordered_map<std::uint64_t, double> weights_;
    bool loaded_{false};
};

} // namespace Opm::Adjoint

namespace Opm {

//! \brief The TPFA blackoil local residual with the face blend applied to
//!        the face fluxes. Without blend weights it is the base residual.
template<class TypeTag>
class BlackOilLocalResidualTPFABlend : public BlackOilLocalResidualTPFA<TypeTag>
{
    using Base = BlackOilLocalResidualTPFA<TypeTag>;
    using FluidSystem = GetPropType<TypeTag, Properties::FluidSystem>;
    using Evaluation = GetPropType<TypeTag, Properties::Evaluation>;

public:
    static constexpr bool hasFaceBlend = true;

    using Base::computeFlux;

    template <class ModuleParamsT, class RateVectorT, class IntensiveQuantitiesT,
              class ResidualNBInfoT>
    static void computeFlux(RateVectorT& flux,
                            RateVectorT& darcy,
                            const unsigned globalIndexIn,
                            const unsigned globalIndexEx,
                            const IntensiveQuantitiesT& intQuantsIn,
                            const IntensiveQuantitiesT& intQuantsEx,
                            const ResidualNBInfoT& nbInfo,
                            const ModuleParamsT& moduleParams)
    {
        computeFluxWeighted(flux, darcy, globalIndexIn, globalIndexEx, intQuantsIn,
                            intQuantsEx, nbInfo, moduleParams,
                            Adjoint::FaceBlend::instance().weight(globalIndexIn,
                                                                  globalIndexEx));
    }

    //! \brief The face flux with blend weight \p w.
    template <class ModuleParamsT, class RateVectorT, class IntensiveQuantitiesT,
              class ResidualNBInfoT>
    static void computeFluxWeighted(RateVectorT& flux,
                                    RateVectorT& darcy,
                                    const unsigned globalIndexIn,
                                    const unsigned globalIndexEx,
                                    const IntensiveQuantitiesT& intQuantsIn,
                                    const IntensiveQuantitiesT& intQuantsEx,
                                    const ResidualNBInfoT& nbInfo,
                                    const ModuleParamsT& moduleParams,
                                    const double w)
    {
        Base::computeFlux(flux, darcy, globalIndexIn, globalIndexEx, intQuantsIn,
                          intQuantsEx, nbInfo, moduleParams);
        if (w == 0.0) {
            return;
        }
        // The flux of a phase is linear in the upstream mobility, so the
        // blended flux is the blend of the flux with the cells' own
        // mobilities and the flux with the layer mobilities.
        IntensiveQuantitiesT layerIn = intQuantsIn;
        IntensiveQuantitiesT layerEx = intQuantsEx;
        setLayerMobility_(layerIn);
        setLayerMobility_(layerEx);
        RateVectorT layerFlux(0.0);
        RateVectorT layerDarcy(0.0);
        Base::computeFlux(layerFlux, layerDarcy, globalIndexIn, globalIndexEx,
                          layerIn, layerEx, nbInfo, moduleParams);
        for (unsigned eq = 0; eq < flux.size(); ++eq) {
            flux[eq] = flux[eq] * (1.0 - w) + layerFlux[eq] * w;
            darcy[eq] = darcy[eq] * (1.0 - w) + layerDarcy[eq] * w;
        }
    }

private:
    template <class IntensiveQuantitiesT>
    static void setLayerMobility_(IntensiveQuantitiesT& iq)
    {
        constexpr auto water = FluidSystem::waterPhaseIdx;
        constexpr auto gas = FluidSystem::gasPhaseIdx;
        // The flux reads the cell mobility through mobility(phase, dir);
        // with directional relative permeabilities that is another array.
        if (&iq.mobility(gas) != &iq.mobility(gas, FaceDir::DirEnum::XPlus)) {
            OPM_THROW(std::logic_error,
                      "The face blend does not support directional relative "
                      "permeabilities");
        }
        const auto& blend = Adjoint::FaceBlend::instance();
        const auto& fs = iq.fluidState();
        Evaluation sg = fs.saturation(gas) - blend.sc;
        if (sg < 0.0) {
            sg = 0.0;
        }
        Evaluation krg = sg * (blend.krgMax / (1.0 - blend.swl - blend.sc));
        if (krg > blend.krgMax) {
            krg = blend.krgMax;
        }
        Evaluation sw = fs.saturation(water) - blend.swl;
        if (sw < 0.0) {
            sw = 0.0;
        }
        Evaluation krw = sw * (blend.krwMax / (1.0 - blend.swl));
        if (krw > blend.krwMax) {
            krw = blend.krwMax;
        }
        // mobility() hands out the cell's own array; iq is a copy.
        const_cast<Evaluation&>(iq.mobility(gas)) = krg / fs.viscosity(gas);
        const_cast<Evaluation&>(iq.mobility(water)) = krw / fs.viscosity(water);
    }
};

} // namespace Opm

#endif // OPM_ADJOINT_FACE_BLEND_HPP
